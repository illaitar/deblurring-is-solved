"""The full network of TSRN-RTVD: TSRNRTVD (TSRNN_BT1, the authors' models/tsrnn_bt1.py, with ShiftWarp in their
"exact" shift mode, plus the TinyDelta3D trajectory network that gives its displacements; restore() and step())
and fold() (the authors' three files -> one state dict). See dbis/tsrnrtvd/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FA
from .blocks.common import lrelu, make_rb_stack, pad_dp
from .blocks.fusion import PoseEmbed, UpBlock
from .blocks.shift import ShiftWarp
from .blocks.trajectory import Trajectory
from .encoder import TSRNRTVDEncoder

P = 4
MULT = 8


class TSRNRTVD(Restorer, TSRNRTVDEncoder):
    """Causal recurrent with a one-frame look-ahead (k = 1): frame t is restored from blurry frames t-1, t, t+1, the
    two last states at 1/4 and 1/8 and the displacements t-1 -> t and t+1 -> t that the trajectory network (traj)
    estimates from the three frames at 108x192. As the benchmark (eval/adapters/nb_tsrnrtvd.py = the package's
    streaming API): at the first frame the previous frame is the frame itself and dp_neg = 0, at the last frame the
    next frame is the frame itself and dp_pos = 0; every frame is emitted. Frames are replicate-padded to a multiple
    of 8 and cropped back.

    step(nxt, state) -> (out, state): the network's step (frame t+1 in, restored frame t out); start() makes the state
    from frame 0. Options: window (None: one pass per clip, the benchmark; n: the recurrence restarts every n frames),
    precision ("fp16" = the benchmark: the restoration network under fp16 autocast, the trajectory net in float32).

    fast=True (dbisf-TSRN-RTVD, blocks/fast.py): the same network on a float16 copy of the restoration weights (made
    in place by fast_setup() on the first call: such a net runs in "fp16" only), the trajectory descriptors cached per
    frame, the pose maps folded (fold_pose), channels_last, one function per streamed frame (fast_step, compiled by
    restore(compile=...)); fast_start() / fast_advance() are its start() / step()."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("RB",)

    def __init__(self, update8_blocks=10, update4_blocks=10, traj_size=(108, 192), fx=1000.0, fy=1000.0, z_ref=10.0,
                 precision="fp16", fast=False, channels_last=True, fold_pose=True):
        super().__init__()                                   # encoder (encoder.py)
        self.fast, self.channels_last, self.fold_pose = fast, channels_last, fold_pose
        self.sw4 = ShiftWarp(scale=4, P=P)
        self.sw8 = ShiftWarp(scale=8, P=P)
        self.pe8_neg, self.pe8_pos = PoseEmbed(P, 96), PoseEmbed(P, 96)
        self.pe4_neg, self.pe4_pos = PoseEmbed(P, 64), PoseEmbed(P, 64)
        self.cn8 = nn.Sequential(nn.Conv2d(192, 96, 1, bias=True), lrelu())
        self.ch8 = nn.Sequential(nn.Conv2d(192, 96, 1, bias=True), lrelu())
        self.cp8 = nn.Sequential(nn.Conv2d(192, 96, 1, bias=True), lrelu())
        self.update8_in = nn.Sequential(nn.Conv2d(384, 96, 3, 1, 1, bias=True), lrelu())
        self.update8_rbs = make_rb_stack(96, update8_blocks)
        self.lift8to4 = nn.Sequential(nn.Conv2d(96, 64, 3, 1, 1, bias=True), lrelu())
        self.cn4 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=True), lrelu())
        self.ch4 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=True), lrelu())
        self.cp4 = nn.Sequential(nn.Conv2d(128, 64, 1, bias=True), lrelu())
        self.update4_in = nn.Sequential(nn.Conv2d(320, 64, 3, 1, 1, bias=True), lrelu())
        self.update4_rbs = make_rb_stack(64, update4_blocks)
        self.up_d2 = UpBlock(64, 32, 48, nRB=4)
        self.up_d1 = nn.Sequential(nn.Conv2d(48, 24, 3, 1, 1, bias=True), lrelu())
        self.dec_d1 = make_rb_stack(24, 3)
        self.head = nn.Conv2d(24, 3, 3, 1, 1, bias=True)
        self.traj = Trajectory(traj_size, fx, fy, z_ref)
        self.precision = precision

    # ------------------------------------------------------------ the network (tsrnn_bt1.py)
    def _fuse8(self, F8, N8n, N8p, A8_1, A8_2, dn, dpos):
        CN8 = self.cn8(torch.cat([N8n, N8p], 1))
        CH8 = self.ch8(torch.cat([A8_1, A8_2], 1))
        CP8 = self.cp8(torch.cat([self.pe8_neg.as_map(dn, F8), self.pe8_pos.as_map(dpos, F8)], 1))
        return self.update8_rbs(self.update8_in(torch.cat([F8, CN8, CH8, CP8], 1)))

    def _fuse4(self, F4, U, N4n, N4p, A4_1, A4_2, dn, dpos):
        CN4 = self.cn4(torch.cat([N4n, N4p], 1))
        CH4 = self.ch4(torch.cat([A4_1, A4_2], 1))
        CP4 = self.cp4(torch.cat([self.pe4_neg.as_map(dn, F4), self.pe4_pos.as_map(dpos, F4)], 1))
        return self.update4_rbs(self.update4_in(torch.cat([F4, U, CN4, CH4, CP4], 1)))

    def _decode(self, H4, X2, B_t):
        D2 = F.interpolate(self.up_d2(H4, X2), scale_factor=2, mode="bilinear", align_corners=False)
        return B_t + self.head(self.dec_d1(self.up_d1(D2)))

    def _step_from_feats(self, fp, fc, fn, B_cur, state, dn, dpos, dcum):
        X2_c, F4_c, F8_c = fc
        _, F4_n, F8_n = fn
        _, F4_p, F8_p = fp
        H8 = self._fuse8(F8_c, self.sw8(F8_p, dn), self.sw8(F8_n, dpos), self.sw8(state["h8"], dn),
                         self.sw8(state["h8_prev"], dcum), dn, dpos)
        U = self.lift8to4(F.interpolate(H8, scale_factor=2, mode="bilinear", align_corners=False))
        H4 = self._fuse4(F4_c, U, self.sw4(F4_p, dn), self.sw4(F4_n, dpos), self.sw4(state["h4"], dn),
                         self.sw4(state["h4_prev"], dcum), dn, dpos)
        pred = self._decode(H4, X2_c, B_cur)
        return pred, {"h4": H4, "h4_prev": state["h4"], "h8": H8, "h8_prev": state["h8"], "dp_prev": dn.detach()}

    def forward(self, B_next, state, dp, dp_next):
        """The authors' TSRNN_BT1.step: B_next (B, 3, H, W) (H, W multiples of 8), dp = dp_{t-1->t}, dp_next =
        dp_{t+1->t} (B, 2) -> (restored frame t, new state)."""
        dn, dpos = pad_dp(dp, P), pad_dp(dp_next, P)
        dcum = state["dp_prev"] + dn
        fn = tuple(f.detach() for f in self.encoder(B_next))
        pred, new = self._step_from_feats(state["feat_prev"], state["feat_cur"], fn, state["B_cur"], state, dn, dpos,
                                          dcum)
        new["feat_prev"], new["feat_cur"], new["B_cur"] = state["feat_cur"], fn, B_next
        return pred, new

    def train_forward(self, x):
        """Training (dbis/train.py): x (B, T, 3, H, W) -> (B, T, 3, H, W), H and W multiples of 8, one pass over the
        clip as restore() runs it (displacements from the trajectory net, no gradient through it)."""
        outs = []
        st = self.start(x[:, 0])
        for t in range(x.shape[1]):
            out, st = self.step(x[:, min(t + 1, x.shape[1] - 1)], st, last=t == x.shape[1] - 1, grad=True)
            outs.append(out)
        return torch.stack(outs, 1)

    # ------------------------------------------------------------ the streaming loop (nb_tsrnrtvd.py restore)
    def start(self, x0, precision=None):
        """x0 (B, 3, H, W) frame 0 in [0, 1] -> state (frame 0 is its own previous frame)."""
        precision = precision or self.precision
        b, _, h, w = x0.shape
        xp = F.pad(x0, (0, -w % MULT, 0, -h % MULT), mode="replicate")
        H, W = xp.shape[-2:]
        z4 = torch.zeros(b, 64, H // 4, W // 4, device=x0.device)
        z8 = torch.zeros(b, 96, H // 8, W // 8, device=x0.device)
        with torch.autocast(x0.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            feats = tuple(f.detach() for f in self.encoder(xp))
        return {"h4": z4, "h4_prev": z4.clone(), "h8": z8, "h8_prev": z8.clone(),
                "dp_prev": torch.zeros(b, P, device=x0.device), "feat_prev": feats, "feat_cur": feats, "B_cur": xp,
                "prev": x0, "cur": x0, "first": True, "precision": precision, "hw": (h, w)}

    def step(self, nxt, state, last=False, grad=False):
        """nxt (B, 3, H, W) frame t+1 (at the last frame: frame t itself, last=True) -> (restored frame t float32,
        state)."""
        with torch.set_grad_enabled(grad):
            with torch.no_grad():
                dn, dpos = self.traj(state["prev"], state["cur"], nxt)      # float32, outside autocast
            if state["first"]:
                dn = torch.zeros_like(dn)
            if last:
                dpos = torch.zeros_like(dpos)
            h, w = state["hw"]
            xp = F.pad(nxt, (0, -w % MULT, 0, -h % MULT), mode="replicate")
            fwd = getattr(self, "_compiled", None) or self.forward
            with torch.autocast(nxt.device.type, dtype=torch.float16, enabled=state["precision"] == "fp16"):
                pred, new = fwd(xp, {k: state[k] for k in ("h4", "h4_prev", "h8", "h8_prev", "dp_prev", "feat_prev",
                                                           "feat_cur", "B_cur")}, dn, dpos)
        new.update(prev=state["cur"], cur=nxt, first=False, precision=state["precision"], hw=state["hw"])
        return pred[:, :, :h, :w].float(), new

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("TSRN-RTVD runs on the whole frame (tile must be None)")
        if self.fast and o["precision"] != "fp16":
            raise ValueError("dbisf TSRN-RTVD (fast=True) runs in fp16 only (its restoration weights are float16)")

    def _restore_video(self, x, y, o, prep, put):
        """Clip by clip (the batch rows together), one pass from the first frame; with window n the recurrence
        restarts every n frames (each piece is its own sequence)."""
        t = x.shape[1]
        n = o["window"] or t
        for s in range(0, t, n):
            e = min(s + n, t)
            if self.fast:
                st = self.fast_start(prep(x[:, s]))
                fc = getattr(self, "_fc", None)
                if fc is not None and fc[1]:                  # CUDA graphs: one GraphStep per frame shape
                    gs = self._graphs.get(tuple(x.shape[-3:]) + (x.shape[0],))
                    if gs is None:
                        gs = self._graphs[tuple(x.shape[-3:]) + (x.shape[0],)] = FA.GraphStep(fc[0], st, prep(x[:, s]))
                    gs.load(st)
                    for j in range(s, e):
                        put(y[:, j], gs.step(prep(x[:, min(j + 1, e - 1)]), first=j == s, last=j == e - 1))
                    continue
                for j in range(s, e):
                    out, st = self.fast_advance(prep(x[:, min(j + 1, e - 1)]), st, first=j == s, last=j == e - 1)
                    put(y[:, j], out)                  # uint8 rounding on the GPU, then one copy
                continue
            st = self.start(prep(x[:, s]), o["precision"])
            for j in range(s, e):
                last = j == e - 1
                out, st = self.step(prep(x[:, min(j + 1, e - 1)]), st, last=last)
                put(y[:, j], out.to(y.device))

    def _compile(self, mode):
        if self.fast:
            if getattr(self, "_fc", None) is None:
                cfg = torch._dynamo.config
                key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
                setattr(cfg, key, max(getattr(cfg, key), 64))
                graphs = mode in ("reduce-overhead", "max-autotune")   # own CUDA graphs (blocks/fast.py GraphStep)
                cmode = {"reduce-overhead": "default", "max-autotune": "max-autotune-no-cudagraphs"}.get(mode, mode)
                object.__setattr__(self, "_fc", (torch.compile(self.fast_step, mode=cmode, dynamic=False), graphs))
                object.__setattr__(self, "_graphs", {})
            return
        if getattr(self, "_compiled", None) is None:
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    # ------------------------------------------------------------ dbisf (fast=True, blocks/fast.py)
    @torch.no_grad()
    def fast_setup(self):
        """Once, before the first fast call: the restoration network's weights to float16 (in place; the trajectory
        net stays float32) and channels_last."""
        if getattr(self, "_fast_ready", False):
            return
        for name, m in self.named_children():
            if name != "traj":
                m.half()
        if self.channels_last:
            FA.widen(self)                                # 8-channel stem input and head output (exact)
            self.to(memory_format=torch.channels_last)
        object.__setattr__(self, "_fast_ready", True)

    def fast_step(self, nxt, *state):
        """blocks/fast.py fast_step: (frame t+1, state tensors) -> (restored frame t, new state tensors)."""
        return FA.fast_step(self, nxt, *state)

    @torch.no_grad()
    def fast_start(self, x0):
        """x0 (B, 3, H, W) frame 0 in [0, 1] -> the fast state (frame 0 is its own previous frame)."""
        self.fast_setup()
        b, _, h, w = x0.shape
        xp = FA.pad8(x0, MULT)
        H, W = xp.shape[-2:]
        mf = torch.channels_last if self.channels_last else torch.contiguous_format
        z = lambda c, s: torch.zeros(b, c, H // s, W // s, device=x0.device, dtype=torch.float16).contiguous(
            memory_format=mf)
        with torch.autocast(x0.device.type, enabled=False):
            X2, F4, F8 = self.encoder(FA.to_half(xp, self.channels_last))
            f0 = FA.traj_feat(self.traj, x0)
        one = torch.ones(b, 1, device=x0.device)
        return {"f_prev": f0, "f_cur": f0, "dp_prev": torch.zeros(b, P, device=x0.device), "h4": z(64, 4),
                "h4_prev": z(64, 4), "h8": z(96, 8), "h8_prev": z(96, 8), "X2": X2, "F4": F4, "F8": F8, "F4_prev": F4,
                "F8_prev": F8, "B": xp, "one": one, "zero": torch.zeros_like(one)}

    @torch.no_grad()
    def fast_advance(self, nxt, st, first=False, last=False, fn=None, graphs=None):
        """nxt (B, 3, H, W) frame t+1 (at the last frame: frame t itself, last=True) -> (restored frame t float32,
        state). fn: the step function (default: the compiled one of restore(compile=...), else fast_step)."""
        if fn is None:
            fn, graphs = getattr(self, "_fc", None) or (self.fast_step, False)
        if graphs:                                        # CUDA graphs: outputs live in the graph's pool
            torch.compiler.cudagraph_mark_step_begin()
        res = fn(nxt, st["f_prev"], st["f_cur"], st["dp_prev"], st["h4"], st["h4_prev"], st["h8"], st["h8_prev"],
                 st["X2"], st["F4"], st["F8"], st["F4_prev"], st["F8_prev"], st["B"], st["zero"] if first else st["one"],
                 st["zero"] if last else st["one"])
        if graphs:
            res = [r.clone() for r in res]
        out, f_n, dn, X2, F4, F8, H4, H8, xp = res
        return out, {"f_prev": st["f_cur"], "f_cur": f_n, "dp_prev": dn, "h4": H4, "h4_prev": st["h4"], "h8": H8,
                     "h8_prev": st["h8"], "X2": X2, "F4": F4, "F8": F8, "F4_prev": st["F4"], "F8_prev": st["F8"],
                     "B": xp, "one": st["one"], "zero": st["zero"]}


def fold(tsrnn, traj, stats):
    """The authors' files -> the state dict of TSRNRTVD: tsrnn = key "model" of tsrnn_bt1_exact_ft.pth (same names),
    traj = key "model" of tinydelta3d_k3_108x192.pt (-> traj.net.*), stats = tinydelta3d_k3_108x192_stats.pt
    (preprocess_mean/std, delta_mean/std -> traj.in_mean, in_std, out_mean, out_std)."""
    strip = ("module.", "model.", "net.", "trajectory_model.", "traj_model.")

    def clean(k):
        changed = True
        while changed:
            changed = False
            for p in strip:
                if k.startswith(p):
                    k, changed = k[len(p):], True
        return k

    sd = {(k[7:] if k.startswith("module.") else k): v.contiguous() for k, v in tsrnn.items()}
    sd.update({"traj.net." + clean(k): v.contiguous() for k, v in traj.items()})
    for ours, theirs in (("in_mean", "preprocess_mean"), ("in_std", "preprocess_std"), ("out_mean", "delta_mean"),
                         ("out_std", "delta_std")):
        sd["traj." + ours] = torch.as_tensor(stats[theirs], dtype=torch.float32).flatten()
    return {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}

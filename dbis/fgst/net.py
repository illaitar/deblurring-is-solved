"""The full network of FGST (mmedit/models/backbones/sr_backbones/FGST.py of VR-Baseline, dim=32, patch_test=False)
and fold() (the authors' mmedit checkpoint -> our state dict). See dbis/fgst/__init__.py for credits."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.attention import FGAB, FGABs
from .blocks.common import ResidualBlockNoBN, make_layer
from .encoder import FGSTEncoder


class FGST(Restorer, FGSTEncoder):
    """forward(x (B, T, 3, H, W) in [0, 1], T >= 2) -> (B, T, 3, H, W). Offline and bidirectional (reversed FGABs):
    the benchmark (eval/adapters/fgst.py) runs the whole video in one pass, so restore() with window=None does too;
    window=n runs non-overlapping n-frame clips (the last moved back to end at the last frame).

    dbisf (fast=True, registry dbisf-FGST): the network as a stream of per-frame steps (blocks/stream.py). restore()
    keeps the benchmark's quality protocol, the whole video in one pass (future=None): the forward-in-time blocks once
    per frame with their state carried, the backward-in-time blocks once per frame over the whole video at its end;
    float16 autocast with a float32 redo of any step that is not finite (guard), SPyNet in float16
    (flow_precision), the per-frame functions compiled by restore(compile=...). stream(live=True) is the benchmark's
    stream (stream_plan = (future, lookahead) = (6, 6), as the authors' 13-frame window: the backward blocks restarted
    6 frames ahead of every output). sdpa / triton: other attention kernels (tried, slower, off)."""
    kind = "video"
    min_frames = 2
    train_checkpoint = ("FGAB",)

    def __init__(self, dim=32, window=None, fast=False, future=None, lookahead=None, precision="fp32",
                 flow_precision="fp32", sdpa=False, triton=False, channels_last=False, guard=True, stream_plan=(6, 6)):
        super().__init__(dim)
        self.window = window
        self.fast, self.future, self.precision, self.flow_precision = fast, future, precision, flow_precision
        self.lookahead = lookahead       # frames after the output frame the stream waits for (None: future + 3, exact)
        self.guard = guard               # restore(): redo a float16 step that is not finite in float32
        self.stream_plan = tuple(stream_plan)   # (future, lookahead) of a live stream (the benchmark's stepper)
        self.sdpa, self.triton, self.channels_last = sdpa, triton, channels_last
        self.bottle_neck = FGABs(dim * 4, self.emb_dim * 4, self.window_size, heads=8, dim_head=32, num_resblocks=5,
                                 num_FGAB=2, reverse=[False, True], shift=[False, True])
        self.patchexpand_1 = nn.ConvTranspose2d(dim * 4, dim * 2, stride=2, kernel_size=2, padding=0, output_padding=0)
        self.fution_1 = nn.Conv2d(dim * 4, dim * 2, 3, 1, 1, bias=False)
        self.decoder_1 = FGABs(dim * 2, self.emb_dim * 2, self.window_size, heads=4, dim_head=32, num_resblocks=5,
                               num_FGAB=1, reverse=[True], shift=[True])
        self.patchexpand_2 = nn.ConvTranspose2d(dim * 2, dim, stride=2, kernel_size=2, padding=0, output_padding=0)
        self.fution_2 = nn.Conv2d(dim * 2, dim, 3, 1, 1, bias=False)
        self.decoder_2 = FGABs(dim, self.emb_dim, self.window_size, heads=2, dim_head=32, num_resblocks=5,
                               num_FGAB=1, reverse=[True], shift=[True])
        self.tail = nn.Sequential(make_layer(ResidualBlockNoBN, 5, mid_channels=dim),
                                  nn.Conv2d(dim, dim, 3, 1, 1, bias=True),
                                  nn.LeakyReLU(negative_slope=0.1, inplace=True),
                                  nn.Conv2d(dim, 3, 3, 1, 1, bias=True))
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        for m in self.modules():
            if hasattr(m, "sdpa"):
                m.sdpa, m.triton = sdpa, triton

    def forward(self, x):
        n, t, c, h_in, w_in = x.shape
        ph, pw = (12 - h_in % 12) % 12, (12 - w_in % 12) % 12        # the authors' spatial_padding (reflect, 12)
        lqs = x
        if ph or pw:
            lqs = F.pad(x.reshape(-1, c, h_in, w_in), [0, pw, 0, ph], mode="reflect").view(n, t, c, h_in + ph,
                                                                                            w_in + pw)
        flows, e1, e2, bott = self.encode(lqs)
        bott = self.bottle_neck(bott, flows["forward_ds4"], flows["backward_ds4"])
        d1 = [self.patchexpand_1(f) for f in bott]
        d1 = [self.lrelu(self.fution_1(torch.cat((a, b), dim=1))) for a, b in zip(e2, d1)]
        d1 = self.decoder_1(d1, flows["forward_ds2"], flows["backward_ds2"])
        d2 = [self.patchexpand_2(f) for f in d1]
        d2 = [self.lrelu(self.fution_2(torch.cat((a, b), dim=1))) for a, b in zip(e1, d2)]
        d2 = self.decoder_2(d2, flows["forward"], flows["backward"])
        out = torch.stack([self.tail(f) + lqs[:, i] for i, f in enumerate(d2)], dim=1)
        return out[:, :, :, :h_in, :w_in]

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("FGST runs on whole frames (tile=None)")
        if self.fast and o["window"] is not None:
            raise ValueError("FGST fast: one stream over the clip (window does not apply; see future)")

    def stream(self, live=False, fns=None, guard=None):
        """dbisf: a Stream (blocks/stream.py) over one clip: push(frame) / finish() -> [(index, output)]. live=True:
        the plan of a live stream (stream_plan: the backward blocks from 6 frames ahead, outputs 6 frames behind the
        input, as the authors' benchmark stream), else restore()'s plan (future, lookahead; None = the whole video)."""
        from .blocks.stream import Stream
        fut, look = self.stream_plan if live else (self.future, self.lookahead)
        return Stream(self, fns=fns, guard=self.guard if guard is None else guard, future=fut, lookahead=look)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fc", None) is None:
            from .blocks.stream import stream_functions
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            fns = stream_functions(self)
            object.__setattr__(self, "_fc", {k: torch.compile(f, mode=mode, dynamic=False) for k, f in fns.items()})

    def _restore_video(self, x, y, o, prep, put):
        if not self.fast:
            return super()._restore_video(x, y, o, prep, put)
        b, t, _, h, w = x.shape
        if t < self.min_frames:
            raise ValueError(f"FGST needs at least {self.min_frames} frames, got {t}")
        ph, pw = -h % 12, -w % 12
        mf = torch.channels_last if self.channels_last else torch.contiguous_format
        win = getattr(self, "bench_window", None)
        for i in range(b):
            if win:                                   # the authors' benchmark stream (a check, not a dbisf plan)
                self._restore_windows(x[i], y[i], o, prep, put, win, ph, pw)
                continue
            st = self.stream()
            with torch.autocast(x.device.type if x.is_cuda else "cuda", dtype=torch.float16,
                                enabled=o["precision"] == "fp16"):
                for j in range(t + 1):
                    if j < t:
                        f = prep(x[i, j])[None]
                        if ph or pw:
                            f = F.pad(f, (0, pw, 0, ph), mode="replicate")
                        ready = st.push(f.contiguous(memory_format=mf))
                    else:
                        ready = st.finish()
                    for c, out in ready:                  # 8-bit rounding on the GPU, then the copy
                        put(y[i, c], out[0, :, :h, :w].float())

    def _pad(self, x):
        return 12, 1                     # the benchmark: replicate to a multiple of 12, cropped back

    def _plan(self, t, n):
        if n is None or t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _window(self, x, o):
        fwd = getattr(self, "_compiled", None) or self.forward
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(x).float()

    def _restore_windows(self, x, y, o, prep, put, win, ph, pw):
        """bench_window=13: every output frame c from its own whole-window pass over frames c-6 .. c+6 (clamped to the
        clip: the first frame repeated at the start, the last at the end), the centre emitted, as eval/adapters/fgst.py's
        benchmark stepper; the fast engine (whole-video plan) runs each window."""
        t, _, h, w = x.shape
        pos = win // 2
        frames = []
        for j in range(t):
            f = prep(x[j])[None]
            frames.append(F.pad(f, (0, pw, 0, ph), mode="replicate") if ph or pw else f)
        with torch.autocast("cuda", dtype=torch.float16, enabled=o["precision"] == "fp16"):
            for c in range(t):
                st = self.stream(live=False)
                st.future, st.lookahead = None, None
                for i in range(win):
                    st.push(frames[min(max(c + i - pos, 0), t - 1)])
                out = dict(st.finish())[pos]
                put(y[c], out[0, :, :h, :w].float())


def fold(*state_dicts):
    """The authors' mmedit checkpoint ({'state_dict': {'generator.*': ...}} or the bare generator state dict) -> the
    state dict of FGST (same names)."""
    sd = state_dicts[0]
    sd = sd.get("state_dict", sd)
    if any(k.startswith("generator.") for k in sd):
        sd = {k[len("generator."):]: v for k, v in sd.items() if k.startswith("generator.")}
    return dict(sd)


__all__ = ["FGST", "FGAB", "fold"]

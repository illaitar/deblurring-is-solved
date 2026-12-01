"""The full network of VRNN: VRNN (forward and backward recurrent cells over a clip, merge, fusion of the 2 ff + 1
neighbouring states, reconstruction plus the input) and fold() (the authors' checkpoint -> our state dict).

dbisf-VRNN is the same class with fast=True (see fast_setup): float16 weights, channels_last, the BGR flips folded into
the first and last convs, FastRDB, every frame encoded once, and only the recurrent steps an output needs."""
import torch

from ..restore import Restorer
from .blocks.fusion import Fusion
from .blocks.rdb import conv1x1
from .blocks.reconstructor import Reconstructor
from .encoder import VRNNEncoder


class VRNN(Restorer, VRNNEncoder):
    """Model(ff, fb, n_blocks) of the authors. forward(x (b, t, 3, h, w) RGB in [0, 1], h and w multiples of 4) ->
    (b, t - fb - ff, 3, h, w): frames fb .. t-ff-1 of the clip, RGB in [0, 1], clamped (the authors' net works on BGR
    0..255 and test.py clamps to 0..255; both are done inside).
    restore(frames): window = 12 (the authors' test.py clips, the next one starting fb + ff = 4 frames before the
    previous end, the last one moved back to end at the last frame; a frame written by two clips keeps the later one).
    The first fb and the last ff frames of a sequence get no output from the authors' code: restore() returns the
    input there.
    fast=True (dbisf-VRNN): the same plan and outputs up to float16 rounding (fast_setup, _fast_clip); the stream
    step of the benchmark (one 12-frame window per new frame, window position fb emitted) is fast_step."""
    kind = "video"
    min_frames = 5
    train_checkpoint = ("RDB",)

    def __init__(self, ff=2, fb=2, n_blocks=18, n_feats=16, window=12, fast=False, fast_rdb=True, fast_in8=False):
        super().__init__(n_blocks, n_feats)
        self.n_feats, self.num_ff, self.num_fb, self.window = n_feats, ff, fb, window
        self.fast, self.fast_rdb, self.fast_in8 = fast, fast_rdb, fast_in8
        self.recons = Reconstructor(ff, fb, n_feats)
        self.fusion = Fusion(ff, fb, n_feats)
        self.y_Merge = conv1x1(10 * n_feats, 5 * n_feats)

    def forward(self, x):
        x = x.flip(2).mul(255.0) / 255.0                   # RGB [0, 1] -> BGR 0..255 (adapter) -> / 255 (prepare)
        b, t, _, h, w = x.shape
        s0 = x.new_zeros(b, self.n_feats, int(h / 4), int(w / 4))
        hs0, hs1, s = [], [], s0
        for i in range(t):
            hi, s = self.cell(x[:, i], s)
            hs0.append(hi)
        s = s0
        for i in range(t - 1, -1, -1):
            hi, s = self.cell1(x[:, i], s)
            hs1.append(hi)
        hs = [self.y_Merge(torch.cat([hs1[t - 1 - i], hs0[i]], dim=1)) for i in range(t)]
        outs = [self.recons(self.fusion(hs[i - self.num_fb:i + self.num_ff + 1])) + x[:, i]
                for i in range(self.num_fb, t - self.num_ff)]
        y = torch.stack(outs, dim=1) * 255.0
        return y.float().clamp(0, 255).flip(2).div(255.0)

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("VRNN runs on whole frames (tile=None)")
        if o["window"] < self.num_fb + self.num_ff + 1:
            raise ValueError(f"window: at least {self.num_fb + self.num_ff + 1} frames")

    def _pad(self, x):
        return 4, 4                                         # two stride-2 convs (the adapter's replicate pad to 4)

    def _plan(self, t, n):
        """The authors' test.py loop: (start, end) clips, start = end - fb - ff; each keeps its frames start+fb ..
        end-ff-1 (the first clip also its first fb frames, the last its last ff: those are the input there)."""
        n = min(n, t)
        s, e, se = 0, n, []
        while True:
            se.append((s, e))
            if e == t:
                break
            s = e - self.num_fb - self.num_ff
            e = s + n
            if e > t:
                e, s = t, max(0, t - n)
        last = len(se) - 1
        return [(s, e, 0 if k == 0 else s + self.num_fb, t if k == last else e - self.num_ff)
                for k, (s, e) in enumerate(se)]

    def _window(self, x, o):
        if self.fast:
            return self._fast_clip(x)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            y = self.forward(x).float()
        out = x.clone()                                     # the edge frames the authors do not restore: the input
        out[:, self.num_fb:x.shape[1] - self.num_ff] = y
        return out

    # ------------------------------------------------------------ dbisf (fast=True)
    @torch.no_grad()
    def fast_setup(self, dtype=torch.float16):
        """Once, after the weights are loaded: the RGB <-> BGR flips into the first convs of both cells (input
        channels) and the last conv of the decoder (output channels), FastRDB for every RDB, float16 weights,
        channels_last. The flips and FastRDB are exact; float16 is the only rounding. dtype=torch.float32 keeps
        float32 weights (the harness's fp32 reference mode)."""
        if getattr(self, "_fast_ready", False):
            return
        for c in (self.cell, self.cell1):
            c.F_B0.weight.copy_(c.F_B0.weight[:, [2, 1, 0]].clone())
        last = self.recons.model[4]
        last.weight.copy_(last.weight[[2, 1, 0]].clone())
        last.bias.copy_(last.bias[[2, 1, 0]].clone())
        if self.fast_rdb:
            from .blocks.fast import swap_rdbs
            swap_rdbs(self)
        if self.fast_in8:
            w = torch.cat([self.cell.F_B0.weight, self.cell1.F_B0.weight], 0)
            b0 = torch.nn.Conv2d(8, w.shape[0], 5, 1, 2, device=w.device)
            b0.weight.copy_(torch.cat([w, w.new_zeros(w.shape[0], 5, *w.shape[2:])], 1))
            b0.bias.copy_(torch.cat([self.cell.F_B0.bias, self.cell1.F_B0.bias]))
            self._b0 = b0
        self.to(dtype=dtype, memory_format=torch.channels_last)
        object.__setattr__(self, "_fdt", dtype)
        object.__setattr__(self, "_fast_ready", True)
        object.__setattr__(self, "_fns", {})

    def _cl(self, x):
        return x.to(dtype=self._fdt, memory_format=torch.channels_last)

    def fast_encode(self, x):
        """x (n, 3, h, w) RGB float in [0, 1] -> (e0, e1): the 1/4-scale features of the forward and backward cell
        (they do not depend on the recurrent state, so a frame is encoded once)."""
        if self.fast_in8:                                  # both first convs in one, on RGB + 5 zero channels
            x = self._cl(torch.cat([x, x.new_zeros(x.shape[0], 5, *x.shape[2:])], 1))
            f = self._b0(x)
            f0, f1 = f[:, :self.n_feats], f[:, self.n_feats:]
            return self.cell.F_B2(self.cell.F_B1(f0)), self.cell1.F_B2(self.cell1.F_B1(f1))
        x = self._cl(x)
        return self.cell.encode(x)[2], self.cell1.encode(x)[2]

    def fast_head(self, h0, h1, xc):
        """h0, h1: lists of the 2 ff + 1 forward / backward cell outputs around the centre frames (each (n, 80, h/4,
        w/4)), xc (n, 3, h, w) the centre frames float -> restored (n, 3, h, w) float32 in [0, 1]."""
        hs = [self.y_Merge(torch.cat([b, a], 1)) for a, b in zip(h0, h1)]
        return (self.recons(self.fusion(hs)).float() + xc.float()).clamp(0, 1)

    def _zero_state(self, e):
        return torch.zeros(e.shape[0], self.n_feats, e.shape[2], e.shape[3], dtype=e.dtype, device=e.device).to(
            memory_format=torch.channels_last)

    def _chain(self, cell, es, need_last_state=False):
        """The recurrence of one cell over es (list, in its order) from the zero state -> the cell outputs."""
        s, hs = self._zero_state(es[0]), []
        for k, e in enumerate(es):
            h = cell.F_R(torch.cat([e, s], 1))
            hs.append(h)
            if k < len(es) - 1 or need_last_state:
                s = cell.F_h(h)
        return hs

    def fast_step(self, x_new, xc, e0w, e1w):
        """One stream step (the benchmark's sliding window of `window` frames, window position fb emitted):
        x_new the newest frame (1, 3, h, w), xc the frame at window position fb, e0w the forward cell's features of
        window positions 0 .. fb + ff, e1w the backward cell's features of positions 0 .. window - 2 (the newest
        frame's are computed here). -> (output of position fb, e0 and e1 of the newest frame).
        The forward chain needs positions 0 .. fb + ff only, the backward chain runs over the whole window."""
        e0n, e1n = self.fast_encode(x_new)
        n = self.num_fb + self.num_ff + 1
        h0 = self._chain(self.cell, list(e0w))
        h1 = self._chain(self.cell1, (list(e1w) + [e1n])[::-1])[::-1][:n]
        return self.fast_head(h0, h1, xc), e0n, e1n

    def _fn(self, name):
        return self._fns.get(name) or getattr(self, name)

    def _compile(self, mode):
        """restore(compile=...) for fast=True: the encoder, one cell step of each cell and the head compiled."""
        if not self.fast:
            return super()._compile(mode)
        self.fast_setup()
        if not self._fns:
            c = lambda f: torch.compile(f, mode=mode, dynamic=False)  # noqa: E731
            self._fns.update(fast_encode=c(self.fast_encode), fast_head=c(self.fast_head),
                             _cell_step0=c(self._cell_step0), _cell_step1=c(self._cell_step1))

    def _cell_step0(self, e, s):
        h = self.cell.F_R(torch.cat([e, s], 1))
        return h, self.cell.F_h(h)

    def _cell_step1(self, e, s):
        h = self.cell1.F_R(torch.cat([e, s], 1))
        return h, self.cell1.F_h(h)

    def _fast_clip(self, x):
        """One clip (1, t, 3, h, w) as the authors' forward: every frame encoded once (batched), both recurrences,
        merge, fusion and decoder batched over the t - fb - ff centre frames."""
        self.fast_setup()
        b, t = x.shape[:2]
        out = x.clone()
        for bi in range(b):
            xs = x[bi]
            e0, e1 = self._fn("fast_encode")(xs)
            s0 = s1 = self._zero_state(e0[:1])
            h0, h1 = [None] * t, [None] * t
            st0, st1 = self._fn("_cell_step0"), self._fn("_cell_step1")
            for i in range(t):
                h0[i], s0 = st0(e0[i:i + 1], s0)
                j = t - 1 - i
                h1[j], s1 = st1(e1[j:j + 1], s1)
            H0, H1 = torch.cat(h0), torch.cat(h1)
            n, fb, ff = t - self.num_fb - self.num_ff, self.num_fb, self.num_ff
            y = self._fn("fast_head")([H0[k:k + n] for k in range(fb + ff + 1)],
                                      [H1[k:k + n] for k in range(fb + ff + 1)], xs[fb:t - ff])
            out[bi, fb:t - ff] = y
        return out


def fold(sd):
    """The authors' state dict (key "model" of VRNN_GOPRO.pth) -> ours: the same names (fusion_new is the class
    Fusion here; its weights are fusion.* in both)."""
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    return {k: v.float().contiguous() for k, v in sd.items()}

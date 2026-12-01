"""The full network of MMP-RNN: MMPRNN (the recurrent cell of encoder.py with its recurrence, CAT fusion of five cell
outputs, reconstructor, 9x9 skip conv; restore() of dbis/restore.py and step()) and fold() (the authors' checkpoint ->
the state dict). See dbis/mmprnn/__init__.py."""
import collections

import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.cell import CAT, RDBCell, Reconstructor
from .blocks.fast import FastMMPRNN
from .encoder import MMPRNNEncoder


class MMPRNN(Restorer, MMPRNNEncoder):
    """The authors' MMPRNN Model (n_features 18, n_blocks_a 9, n_blocks_b 10, past_frames = future_frames = 2, do_skip).

    forward(x (b, t, 3, h, w) RGB in [0, 1]) -> (b, t - 4, 3, h, w): the authors' Model.forward on one clip (state from
    zero at its first frame; output frame i is restored from the cell outputs of frames i-2 .. i+2), for i = 2 .. t-3.

    step(frame (1, 3, h, w) in [0, 1], state) -> (out or None, state): one streaming step (as the benchmark adapter
    rnnfam.py runs it): the cell on the new frame, and the restoration of the frame two pushes back once five cell
    outputs exist.

    restore(frames): one pass over each clip (window None, the benchmark: the whole sequence, state never reset; window
    n: the state starts again every n frames). Frames 0, 1, t-2, t-1 have no full 5-frame window, and the benchmark
    writes no output for them; here they are filled as the adapter's --pad variant does (the first / last frame
    repeated): frames 0, 1 from a short pass over [0, 0, 0, 1, 2, 3], frames t-2, t-1 by pushing frame t-1 twice more
    after the clip. Frames 2 .. t-3 are exactly the benchmark's.

    fast (dbisf): the same function rearranged (blocks/fast.py: FastRDB, BatchNorm folded into MMP-Net's convs, the
    frame read as 8 channels by its three convs, CAT's channel attention folded into the fusion conv's weights, with
    pad8 every feature map zero-padded to multiples of 8 channels), a copy of the weights per dtype (float16 under
    autocast / precision "fp16", no casts in a step), channels_last, each streamed frame one function (cell of frame
    t+2 + head of frame t) for torch.compile; batch 1 per call."""
    kind = "video"
    min_frames = 3
    train_checkpoint = ("RDB",)
    _cell = RDBCell

    def __init__(self, n_features=18, n_blocks_a=9, n_blocks_b=10, bgr=False, window=None, precision="fp32",
                 fast=False, channels_last=False, pad8=False):
        super().__init__(n_features, n_blocks_a, bgr)
        self.recons = Reconstructor(n_features, n_blocks_b)
        self.fusion = CAT(n_features, 5)
        self.skip = nn.Conv2d(3, 3, 9, stride=1, padding=4, bias=True)
        self.window, self.precision = window, precision
        self.fast, self.channels_last, self.pad8 = fast, channels_last, pad8

    # ------------------------------------------------------------ the network
    def _zero_state(self, x):
        b, _, h, w = x.shape
        return (x.new_zeros(b, self.n_feats, h // 4, w // 4), x.new_zeros(b, 2 * self.n_feats, h // 4, w // 4))

    def _out(self, hs, xc):
        return self.recons(self.fusion(list(hs))) + self.skip(xc)

    def forward(self, x):
        b, t, _, h, w = x.shape
        x = self.pad(self.norm(x.float()).flatten(0, 1)).unflatten(0, (b, t))
        s, mid = self._zero_state(x[:, 0])
        hs, outs = [], []
        for i in range(t):
            hh, s, mid = self.cell(x[:, i], s, mid)
            hs.append(hh)
        for i in range(2, t - 2):
            outs.append(self._out(hs[i - 2:i + 3], x[:, i]))
        y = torch.stack(outs, 1) + 0.5
        return (y.flip(-3) if self.bgr else y)[..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py): x (B, T, 3, H, W) -> (B, T - 4, 3, H, W), the outputs of frames 2 .. T-3."""
        return self(x)

    # ------------------------------------------------------------ dbisf: one function per streamed frame
    def fast_mods(self, dtype):
        """The FastMMPRNN copy of the weights in `dtype` (made once from the loaded weights)."""
        d = self.__dict__.setdefault("_fm", {})
        if dtype not in d:
            with torch.no_grad():
                d[dtype] = FastMMPRNN(self, dtype, self.channels_last, self.pad8)
        return d[dtype]

    def _fm_now(self, x):
        return self.fast_mods(torch.float16 if torch.is_autocast_enabled(x.device.type) else torch.float32)

    def fast_in(self, x):
        """x (1, 3, h, w) in [0, 1] RGB, h, w multiples of 4 -> the 8-channel input of the fast cell (frame - 0.5)."""
        m = self._fm_now(x)
        x = torch.cat([x - 0.5, x.new_zeros(x.shape[0], 5, *x.shape[2:])], 1).to(m.dtype)
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x

    def fast_zero_state(self, x):
        m = self._fm_now(x)
        mf = torch.channels_last if self.channels_last else torch.contiguous_format
        return tuple(t.to(m.dtype).contiguous(memory_format=mf) for t in m.zero_state(x))

    def fast_cell(self, x, s, mid):
        """x (1, 3, h, w) in [0, 1] RGB -> (h_t, mean of h_t, skip conv of frame t, new s, new mid)."""
        return self._fm_now(x).cell(self.fast_in(x), s, mid)

    def fast_step(self, x, s, mid, h0, h1, h2, h3, m0, m1, m2, m3, sk):
        """The cell on frame t+2 and the head of frame t (cell outputs h0..h3 of frames t-2..t+1, their means m0..m3,
        sk the skip conv of frame t) -> (out (1, 3, h, w) float32, h_{t+2}, its mean, its skip conv, s, mid)."""
        m = self._fm_now(x)
        h, mu, k, s, mid = m.cell(self.fast_in(x), s, mid)
        return m.head([h0, h1, h2, h3, h], [m0, m1, m2, m3, mu], sk), h, mu, k, s, mid

    def _step_fast(self, x, state, precision):
        cell, full, graphs = self.__dict__.get("_fc") or (self.fast_cell, self.fast_step, False)
        if graphs:                                          # CUDA graphs: outputs live in the graph's pool
            torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            if state is None:
                s, mid = self.fast_zero_state(x)
                state = {"s": s, "mid": mid, "hs": collections.deque(maxlen=4)}
            hs = state["hs"]
            if len(hs) < 4:
                r = cell(x, state["s"], state["mid"])
                out = None
            else:
                r = full(x, state["s"], state["mid"], *[a[0] for a in hs], *[a[1] for a in hs], hs[2][2])
                out, r = r[0], r[1:]
            if graphs:
                r = tuple(t.clone() for t in r)
                out = None if out is None else out.clone()
            h, mu, k, state["s"], state["mid"] = r
            hs.append((h, mu, k))
        return out, state

    def _compile(self, mode):
        """restore(compile=...): dbisf compiles its two per-frame functions (the cell alone for the first frames, cell
        + head after), dbis the whole forward."""
        if not self.fast:
            return super()._compile(mode)
        if self.__dict__.get("_fc") is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            graphs = mode in ("reduce-overhead", "max-autotune")
            self.__dict__["_fc"] = (torch.compile(self.fast_cell, mode=mode, dynamic=False),
                                    torch.compile(self.fast_step, mode=mode, dynamic=False), graphs)

    # ------------------------------------------------------------ streaming
    @torch.no_grad()
    def step(self, frame, state=None, precision=None):
        """frame (n, 3, h, w) in [0, 1] -> (out (n, 3, h, w) float32 in [0, 1] of the frame two pushes back, or None;
        state). state None starts a sequence."""
        precision = precision or self.precision
        h, w = frame.shape[-2:]
        if self.fast:
            if frame.shape[0] != 1:
                raise ValueError("MMP-RNN fast: one clip per step (batch 1)")
            out, state = self._step_fast(self.pad(frame.float()), state, precision)
            return (None if out is None else out[..., :h, :w]), state
        x = self.pad(self.norm(frame.float()))
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            if state is None:
                s, mid = self._zero_state(x)
                state = {"s": s, "mid": mid, "hs": collections.deque(maxlen=5), "xs": collections.deque(maxlen=5)}
            hh, state["s"], state["mid"] = self.cell(x, state["s"], state["mid"])
            state["hs"].append(hh)
            state["xs"].append(x)
            if len(state["hs"]) < 5:
                return None, state
            out = self._out(state["hs"], state["xs"][2])
        out = out.float() + 0.5
        if self.bgr:
            out = out.flip(-3)
        return out[..., :h, :w], state

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("MMP-RNN runs on whole frames (the benchmark): tile does not apply")
        if o["window"] is not None and o["window"] < self.min_frames:
            raise ValueError(f"MMP-RNN: window of at least {self.min_frames} frames, not {o['window']}")

    def _sequence(self, get, t, put, precision):
        """Frames get(0) .. get(t-1) of one sequence; put(j, out) for every j."""
        state = None
        order = list(range(t)) + [t - 1, t - 1]               # the main pass: interior frames as the benchmark
        for p, j in enumerate(order):
            out, state = self.step(get(j), state, precision)
            if out is not None:
                put(order[p - 2], out)
        state = None
        order = [min(j, t - 1) for j in (0, 0, 0, 1, 2, 3)]   # frames 0 and 1: the first frame repeated
        for p, j in enumerate(order):
            out, state = self.step(get(j), state, precision)
            if out is not None:
                put(p - 4, out)

    def _restore_video(self, x, y, o, prep, put):
        b, t = x.shape[:2]
        if t < self.min_frames:
            raise ValueError(f"MMP-RNN needs at least {self.min_frames} frames, got {t}")
        n = o["window"] or t
        for s in range(0, t, n):
            e = min(s + n, t)
            if e - s < self.min_frames:                       # a short tail: run it with the window before it
                s = max(0, e - n)
            for i in range(b):
                self._sequence(lambda j: prep(x[i, s + j][None]), e - s,
                               lambda j, out: put(y[i, s + j], out[0].to(y.device)), o["precision"])


def fold(sd):
    """The authors' checkpoint (key "state_dict", names "module.model.*", MMP-Net prior included as cell.prior.*) -> the
    state dict of MMPRNN (the same names without "module.model.")."""
    out = {}
    for k, v in sd.items():
        for p in ("module.", "model."):
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v.float().contiguous() if v.is_floating_point() else v
    return out

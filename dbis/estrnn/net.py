"""The full network of ESTRNN: the RNN cell (encoder.py + F_R, F_h), GSA fusion of five cell outputs, Reconstructor;
restore() runs it frame by frame over a clip as the benchmark does (eval/adapters/rnnfam.py). fold() maps the authors'
checkpoint to its state dict. dbisf (fast=True): the folded head of blocks/fasthead.py, one fused function per
streamed frame, float16, compiled. See dbis/estrnn/__init__.py."""
import collections
import copy

import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.fasthead import fast_head, head_consts
from .blocks.fusion import GSA, Reconstructor
from .blocks.rdb import RDB, RDNet, conv3x3, fast_rdbs
from .encoder import ESTRNNEncoder


class ESTRNN(Restorer, ESTRNNEncoder):
    """ESTRNN (model/ESTRNN.py Model) with the default configuration C80B15 (n_features 16, n_blocks 15, GELU,
    past_frames = future_frames = 2). The RNN cell runs over every frame (hidden state s at 1/4, zero at the clip's
    start); output frame t is reconstructed from the cell outputs of frames t-2 .. t+2.

    forward(x (b, T, 3, h, w) in [0, 1], RGB) -> (b, T-4, 3, h, w): the authors' Model.forward (frames 2 .. T-3).
    step(x (b, 3, h, w), state) -> (out or None, state): one streamed frame; out is the restoration of the frame two
    steps back.

    bgr: feed the network BGR (all released and our checkpoints were trained on cv2-read BGR frames).
    edges: frames 0, 1, T-2, T-1 have no full 5-frame window. "input" (the benchmark, which scores none of them): they
    are returned as the input frame; "pad": the first and last frames are replicated twice (rnnfam.py --pad).
    fast (dbisf): GSA + Reconstructor folded into one transposed conv with weights made per window from GSA's channel
    weights (blocks/fasthead.py, the same function), each streamed frame one function (cell + head) that
    torch.compile fuses; batch 1 per call (clips of a batch run one after the other).
    channels_last (dbisf): the convolutions in channels_last memory format."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("RDB",)

    def __init__(self, n_features=16, n_blocks=15, past_frames=2, future_frames=2, activation="gelu", bgr=True,
                 edges="input", precision="fp32", fast=False, channels_last=False, fast_rdb=False):
        super().__init__(n_features, activation, bgr)
        c = n_features
        self.past, self.future, self.ds_ratio = past_frames, future_frames, 4
        self.F_R = RDNet(5 * c, 2 * c, 3, n_blocks, activation)
        self.F_h = torch.nn.Sequential(conv3x3(5 * c, c), RDB(c, c, 3, activation), conv3x3(c, c))
        self.fusion = GSA(c, past_frames, future_frames, activation)
        self.recons = Reconstructor(c, past_frames + 1 + future_frames)
        self.edges, self.precision, self.fast, self.channels_last = edges, precision, fast, channels_last
        self.fast_rdb = fast_rdb

    # ------------------------------------------------------------ the network
    def cell(self, x, s):
        """x: the network's input (prep()), s: hidden state (n, c, h/4, w/4) -> (cell output (n, 5c, ...), new s)."""
        out = self.F_R(torch.cat([self.encode(x)[-1], s], 1))
        return out, self.F_h(out)

    def zero_state(self, x):
        b, _, h, w = x.shape
        return torch.zeros(b, self.n_feats, int(h / self.ds_ratio), int(w / self.ds_ratio), device=x.device)

    def head(self, hs):
        return self.recons(self.fusion(list(hs))).flip(-3) if self.bgr else self.recons(self.fusion(list(hs)))

    def forward(self, x):
        x = self.prep(x)
        s = self.zero_state(x[:, 0])
        hs = []
        for i in range(x.shape[1]):
            h, s = self.cell(x[:, i], s)
            hs.append(h)
        n = self.past + 1 + self.future
        return torch.stack([self.head(hs[i:i + n]) + 0.5 for i in range(len(hs) - n + 1)], 1)

    def train_forward(self, x):
        """Training (dbis/train.py): (B, T, 3, H, W) -> (B, T-4, 3, H, W), targets are frames 2 .. T-3."""
        return self(x)

    # ------------------------------------------------------------ dbisf: one function per streamed frame
    def head_consts(self):
        """The constant products of the folded head (blocks/fasthead.py), made once from the loaded weights."""
        k = getattr(self, "_hk", None)
        if k is None:
            with torch.no_grad():
                k = head_consts(self)
            object.__setattr__(self, "_hk", k)
        return k

    CELL = ("F_B0", "F_B1", "F_B2", "F_R", "F_h")

    def fast_setup(self):
        """Before the first fast step: the head's constants, a float16 copy of the cell's weights (used under
        autocast, so no weight is cast in a step), the conv weights in channels_last if asked."""
        self.head_consts()
        if getattr(self, "_half", None) is None:
            with torch.no_grad():
                half = torch.nn.ModuleDict({k: copy.deepcopy(getattr(self, k)) for k in self.CELL})
                if self.fast_rdb:
                    fast_rdbs(half)
                if self.channels_last:     # the input as 8 channels (RGB, 5 zeros): no padding kernel of cuDNN
                    c0 = half.F_B0
                    w = c0.weight.flip(1) if self.bgr else c0.weight
                    c8 = torch.nn.Conv2d(8, c0.out_channels, 5, 1, 2, device=w.device)
                    c8.weight.copy_(torch.cat([w, w.new_zeros(w.shape[0], 5, *w.shape[2:])], 1))
                    c8.bias.copy_(c0.bias)
                    half.F_B0 = c8
                    self.to(memory_format=torch.channels_last)
                    half.to(memory_format=torch.channels_last)
                half.half()
            object.__setattr__(self, "_half", half)

    def fast_cell(self, x, s):
        """x (1, 3, h, w) in [0, 1] RGB, h and w multiples of 4; s the state -> (h_t, mean of h_t (1, 5c) float32,
        new state). Under float16 autocast the cell runs on the float16 copy of its weights."""
        dev = x.device.type
        half = torch.is_autocast_enabled(dev)
        m = self._half if half else self
        dt = torch.float16 if half else torch.float32
        with torch.autocast(dev, enabled=False):
            if half and self.channels_last:          # RGB + 5 zero channels, the BGR order is in F_B0's weights
                x = torch.cat([x - 0.5, x.new_zeros(x.shape[0], 5, *x.shape[2:])], 1)
                x = x.to(dt).contiguous(memory_format=torch.channels_last)
            else:
                x = self.prep(x).to(dt)
                if self.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last)
            out = m.F_R(torch.cat([m.F_B2(m.F_B1(m.F_B0(x))), s.to(dt)], 1))
            s = m.F_h(out)
        return out, out.float().mean((2, 3)), s

    def fast_step(self, x, s, h0, h1, h2, h3, m0, m1, m2, m3):
        """The cell on frame t+2 and the folded head of frame t: -> (out (1, 3, h, w) float32 in [0, 1] not clamped,
        h_{t+2}, its mean, new state)."""
        h, m, s = self.fast_cell(x, s)
        y = fast_head(self, self.head_consts(), [h0, h1, h2, h3, h], [m0, m1, m2, m3, m])
        return y.float() + 0.5, h, m, s

    def fast_zero_state(self, x):
        dt = torch.float16 if torch.is_autocast_enabled(x.device.type) else torch.float32
        mf = torch.channels_last if self.channels_last else torch.contiguous_format
        return self.zero_state(x).to(dt).contiguous(memory_format=mf)

    def _step_fast(self, x, state, precision):
        cell, full, clone = getattr(self, "_fc", None) or (self.fast_cell, self.fast_step, False)
        if clone:                                          # CUDA graphs: outputs live in the graph's pool
            torch.compiler.cudagraph_mark_step_begin()
        n = self.past + self.future
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            if state is None:
                self.fast_setup()
                state = (self.fast_zero_state(x), collections.deque(maxlen=n))
            s, hs = state
            if len(hs) < n:
                h, m, s = cell(x, s)
                out = None
            else:
                out, h, m, s = full(x, s, *[a for a, _ in hs], *[b for _, b in hs])
            if clone:
                h, m, s, out = h.clone(), m.clone(), s.clone(), None if out is None else out.clone()
            hs.append((h, m))
        return out, (s, hs)

    @torch.no_grad()
    def step(self, x, state=None, precision=None):
        precision = precision or self.precision
        if self.fast:
            if x.shape[0] != 1:
                raise ValueError("ESTRNN fast: one clip per step (batch 1)")
            return self._step_fast(x, state, precision)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            x = self.prep(x)
            if state is None:
                state = (self.zero_state(x), collections.deque(maxlen=self.past + 1 + self.future))
            s, hs = state
            h, s = self.cell(x, s)
            hs.append(h)
            out = self.head(hs).float() + 0.5 if len(hs) == hs.maxlen else None
        return out, (s, hs)

    def _compile(self, mode):
        """restore(compile=...): dbisf compiles its two per-frame functions (cell alone for the first frames, cell +
        head after), dbis the whole forward."""
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fc", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            graphs = mode in ("reduce-overhead", "max-autotune")
            object.__setattr__(self, "_fc", (torch.compile(self.fast_cell, mode=mode, dynamic=False),
                                             torch.compile(self.fast_step, mode=mode, dynamic=False), graphs))

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None or o["window"] is not None:
            raise ValueError("ESTRNN: whole frames, one pass over the clip (tile and window do not apply)")

    def _restore_video(self, x, y, o, prep, put):
        b, t, _, h, w = x.shape
        ph, pw = -h % 4, -w % 4                            # the cell works at 1/4 (the authors need multiples of 4)
        d = self.past
        order = list(range(t))
        if self.edges == "pad":
            order = [0] * d + order + [t - 1] * self.future
        for i in range(b):
            state = None
            if self.edges != "pad":
                for j in list(range(min(d, t))) + list(range(max(d, t - self.future), t)):
                    put(y[i, j], prep(x[i, j]))
            for pos, j in enumerate(order):
                f = prep(x[i, j])[None]
                if ph or pw:
                    f = F.pad(f, (0, pw, 0, ph), mode="replicate")
                out, state = self.step(f, state, o["precision"])
                if out is not None:
                    put(y[i, order[pos - self.future]], out[0, :, :h, :w].to(y.device))


def fold(sd):
    """The authors' checkpoint (key "state_dict": Model wrapper, "module.model.cell.F_B0..." etc.) -> the state dict of
    ESTRNN (the cell flattened: F_B0, F_B1, F_B2, F_R, F_h; fusion, recons unchanged)."""
    out = {}
    for k, v in sd.items():
        for p in ("module.", "model.", "cell."):
            if k.startswith(p):
                k = k[len(p):]
        out[k] = v.float().contiguous()
    return out

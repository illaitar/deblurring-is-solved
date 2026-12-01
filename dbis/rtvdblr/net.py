"""The full network of RT-VDBLR: RTVDBLR (the authors' MTU Network in its inference form, is_distill=None; restore()
and step() as the benchmark runs it) and fold(). dbisf (fast=True): the same network as one function per streamed
frame (blocks/fast.py: fused input convs, channels padded to multiples of 8, float16 channels_last weights, Triton
correlation + pooled argmax in float32, integer block warp), compiled. See dbis/rtvdblr/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FA
from .blocks.motion import match_flow, warp
from .encoder import RTVDBLREncoder


class RTVDBLR(Restorer, RTVDBLREncoder):
    """MTU2 of Son et al. (2 multi-task units; the second reuses the first unit's flow, skip_corr_index [1]).

    forward(i_pp, i_p, i_c, i_n, i_nn, r_prev, state) -> (out, state): one frame; inputs (b, 3, h, w) in [0, 1], h and
    w multiples of 4; r_prev the previous output clamped to [0, 1] (frame 0 at the first frame); state None at the
    first frame, else (motion features of the previous frame, last unit's features of the previous frame).

    restore(): as the benchmark adapter (eval.py of the authors): frame j from blurry frames j-2 .. j+2 (clamped at
    the ends of the clip: two future frames) and the previous output; the state restarts at the clip's first frame
    (and every `window` frames if window is set). Frames are replicate-padded to a multiple of 4 and cropped back (the
    authors crop the frame instead; GoPro, DVD, REDS sizes need no padding).

    fast=True (dbisf): step() runs blocks/fast.py's fast_frame with weights made once from the loaded ones (float16
    for precision "fp16", else float32; channels padded to `pad`); the state is (motion features, last unit's
    features) of that function; restore(compile=mode) compiles the steady-state frame (the first frame of a clip
    runs eager)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("HG",)

    def __init__(self, ch=26, RB_num=8, HG_num=2, max_displacement=10, skip_corr_index=(1,), precision="fp32",
                 fast=False, pad=32):
        super().__init__(ch, RB_num, HG_num)
        self.HG_num, self.D, self.skip = HG_num, max_displacement, tuple(skip_corr_index)
        self.pool = nn.AvgPool2d(5, stride=1, padding=2)
        self.motion_layer = nn.ModuleList([nn.Sequential(nn.Conv2d(ch, ch * 2, 5, stride=4, padding=1), nn.ReLU())
                                           for _ in range(HG_num - len(self.skip))])
        self.out = nn.Conv2d(ch, 3, 3, 1, 1)
        self.precision = precision
        self.fast, self.pad = fast, pad

    def forward(self, i_pp, i_p, i_c, i_n, i_nn, r_prev, state=None):
        base, n = self.stem(i_pp, i_p, i_c, i_n, i_nn, r_prev)
        m = 0
        pre_l, flow = [], None
        for i in range(self.HG_num):
            n_ = self.HGs[i](n)
            post_prev = n_ if state is None else state[1]
            if i not in self.skip:
                pre_f = self.motion_layer[m](base + n_)
                m += 1
                pre_prev = pre_f if state is None else state[0][i]
                flow = match_flow(pre_f, pre_prev, self.pool, self.D, 4)
            else:
                pre_f = None
            pre_l.append(pre_f)
            if i < self.HG_num - 1:                  # the last unit's warped features are not used
                n = torch.cat((n_, warp(post_prev, flow)), 1)
        return i_c + self.out(n_), (pre_l, n_)

    def fast_weights(self, precision):
        """dbisf: the padded weights of fast_frame for this precision, made once from the loaded weights."""
        cache = self.__dict__.setdefault("_fw", {})
        if precision not in cache:
            dt = torch.float16 if precision == "fp16" else torch.float32
            cache[precision] = FA.fast_weights(self, pad=self.pad, cin=24 if self.pad else 18, dtype=dt)
        return cache[precision]

    def fast_frame(self, w, i_pp, i_p, i_c, i_n, i_nn, r_prev, pre_prev, post_prev, first=False):
        """dbisf: one frame -> (out clamped to [0, 1] float32, motion features, last unit's features)."""
        fw, P, ni = w
        return FA.fast_frame(fw, P, ni, len(self.HGs[0].RBs), self.D, i_pp, i_p, i_c, i_n, i_nn, r_prev, pre_prev,
                             post_prev, first)

    @torch.no_grad()
    def step(self, win, r_prev, state, precision=None):
        """win: the five frames (1, 3, h, w); r_prev None at the first frame -> (out clamped to [0, 1], state)."""
        precision = precision or self.precision
        if self.fast:
            first = state is None
            r_prev = win[0] if r_prev is None else r_prev
            w = self.fast_weights(precision)
            fn = self.fast_frame if first else (getattr(self, "_fcompiled", None) or self.fast_frame)
            with torch.autocast(win[0].device.type, enabled=False):
                out, pre, post = fn(w, *win, r_prev, *(state or (None, None)), first=first)
            return out, (pre, post)
        if r_prev is None:
            r_prev = win[0]
        fwd = getattr(self, "_compiled", None) or self.forward
        with torch.autocast(win[0].device.type, dtype=torch.float16, enabled=precision == "fp16"):
            out, state = fwd(*win, r_prev, state)
        return out.float().clamp(0, 1), state

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fcompiled", None) is None:
            object.__setattr__(self, "_fcompiled", torch.compile(self.fast_frame, mode=mode, dynamic=False))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("RT-VDBLR runs on whole frames (tile=None), as the benchmark")

    def _restore_video(self, x, y, o, prep, put):
        b, t, _, h, w = x.shape
        ph, pw = -h % 4, -w % 4
        n = o["window"] or t
        for bi in range(b):
            for s in range(0, t, n):
                e = min(s + n, t)
                cache = {}

                def frame(k):
                    if k not in cache:
                        f = prep(x[bi, k])[None]
                        cache[k] = F.pad(f, (0, pw, 0, ph), mode="replicate") if ph or pw else f
                    return cache[k]

                r_prev, state = None, None
                for j in range(s, e):
                    win = [frame(min(max(k, s), e - 1)) for k in range(j - 2, j + 3)]
                    r_prev, state = self.step(win, r_prev, state, o["precision"])
                    put(y[bi, j], r_prev[0, :, :h, :w].to(y.device))
                    cache.pop(j - 3, None)

    def train_forward(self, x):
        """x (B, T, 3, H, W) -> (B, T, 3, H, W): the inference recursion over the clip (gradients through it)."""
        t = x.shape[1]
        r_prev, state, outs = x[:, 0], None, []
        for j in range(t):
            win = [x[:, min(max(k, 0), t - 1)] for k in range(j - 2, j + 3)]
            out, state = self(*win, r_prev, state)
            outs.append(out)
            r_prev = out.clamp(0, 1)
        return torch.stack(outs, 1)


def fold(sd):
    """The authors' checkpoint (MTU2_*.pytorch, keys "module.Network.*") -> the state dict of RTVDBLR."""
    pre = "module.Network."
    return {(k[len(pre):] if k.startswith(pre) else k): v.float().contiguous() for k, v in sd.items()}

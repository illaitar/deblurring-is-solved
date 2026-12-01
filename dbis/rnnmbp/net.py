"""The full network of RNN-MBP: RNNMBP (shallow cell of encoder.py, forward and backward recurrent U-Net cells, TFR,
reconstruction; restore() over the authors' 20-frame test chunks) and fold() (the authors' checkpoint -> our state
dict). dbisf (fast=True): the float16 folded copy of blocks/fast.py, only the steps the kept frames need, compiled.
See dbis/rnnmbp/__init__.py."""
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.common import conv3x3, conv5x5
from .blocks.mbp import TFR, MBPDecoder, MBPEncoder
from .encoder import RNNMBPEncoder


def chunks(t, n=20, past=2, future=2):
    """The authors' test chunks (test.py, _test_lmdb): n frames, the next starts past + future frames before the end of
    the previous, the last one moved to end at the clip end. [(start, end)]."""
    start, end = 0, min(n, t)
    out = []
    while True:
        out.append((start, end))
        if end == t:
            return out
        start = end - future - past
        end = start + n
        if end > t:
            end = t
            start = max(0, end - n)


class RNNMBP(Restorer, RNNMBPEncoder):
    """The authors' Model (model/RNN-MBP.py) with their GoPro configuration (n_features 96, past_frames = future_frames
    = 2). Bidirectional inside a clip.

    forward(x (b, t, 3, h, w) in [0, 1], RGB) -> (b, t - 4, 3, h, w): frames 2 .. t-3 of the clip, not clamped. The
    authors' convention is applied inside (BGR, x - 0.5, output + 0.5), h and w replicate-padded to a multiple of 4.

    restore(): the authors' test protocol, as the benchmark runs it: chunks of `window` = 20 frames overlapping by 4,
    the last chunk end-aligned, each chunk emits its frames 2 .. 17, a frame computed by two chunks is taken from the
    first. Frames 0, 1, t-2, t-1 of a clip get no output from the authors; restore() returns the input frame there.
    Default precision fp16 (autocast), as the benchmark run.

    fast (dbisf): the same chunks and the same function, computed by the float16 folded copy of blocks/fast.py (made
    from the loaded weights at the first call). Of a chunk only what its kept frames lo .. hi-1 need runs: the backward
    recursion from the chunk end down to lo, the forward one up to hi-1, TFR for the kept frames; the shallow features
    and the state-free first encoder levels of a frame are computed once per frame (the 4 frames two chunks share
    included). restore(compile=...) compiles the four parts (shallow, the two
    direction cells, TFR + reconstruction)."""
    kind = "video"
    min_frames = 5
    train_checkpoint = ("CAB",)

    def __init__(self, n_features=96, past_frames=2, future_frames=2, window=20, precision="fp16", fast=False,
                 channels_last=False):
        super().__init__(n_features)
        self.n_feats, self.num_fb, self.num_ff = n_features, past_frames, future_frames
        self.forward_encoder = MBPEncoder(n_features)
        self.forward_decoder = MBPDecoder(n_features)
        self.backward_encoder = MBPEncoder(n_features)
        self.backward_decoder = MBPDecoder(n_features)
        self.TFR = TFR(n_feat=n_features, kernel_size=3, reduction=4, act=nn.PReLU(), bias=False,
                       scale_unetfeats=int(n_features / 2), num_cab=8)
        self.fusion = conv3x3(3 * n_features, n_features)        # in the checkpoint, unused by the authors' forward
        self.recons = conv5x5(n_features, 3)
        self.window, self.precision = window, precision
        self.fast, self.channels_last = fast, channels_last

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = self.to_authors(x)
        ph, pw = -h % 4, -w % 4
        if ph or pw:
            x = F.pad(x.reshape(b * t, c, h, w), (0, pw, 0, ph), mode="replicate").view(b, t, c, h + ph, w + pw)
        feats = [self.shallow_cell(x[:, i]) for i in range(t)]
        enc_f, dec_f, e, d = [], [], None, None
        for i in range(t):
            e = self.forward_encoder(feats[i], e, d)
            d = self.forward_decoder(e)
            enc_f.append(e)
            dec_f.append(d)
        enc_b, dec_b, e, d = [None] * t, [None] * t, None, None
        for i in reversed(range(t)):
            e = self.backward_encoder(feats[i], e, d)
            d = self.backward_decoder(e)
            enc_b[i], dec_b[i] = e, d
        outs = []
        for i in range(self.num_fb, t - self.num_ff):
            enc = [enc_f[i][j] + enc_b[i][j] for j in range(3)]
            dec = [dec_f[i][j] + dec_b[i][j] for j in range(3)]
            y = x[:, i] + self.recons(self.TFR(feats[i], enc, dec))
            outs.append(y[..., :h, :w].flip(-3) + 0.5)
        return torch.stack(outs, 1)

    def train_forward(self, x):
        """Training (dbis/train.py): x (B, T, 3, H, W) -> (B, T - 4, 3, H, W), the frames 2 .. T-3."""
        return self(x)

    # ------------------------------------------------------------ dbisf (fast=True)
    def fast_setup(self):
        """The float16 folded copy of the loaded network (blocks/fast.py), made once; kept outside the state dict."""
        if getattr(self, "_fast", None) is None:
            from .blocks.fast import Fast
            with torch.no_grad():
                object.__setattr__(self, "_fast", Fast(self, self.channels_last).eval())
        return self._fast

    def fast_parts(self):
        """(frame, fwd, bwd, head): compiled if restore(compile=...) asked for it."""
        f = self.fast_setup()
        return getattr(self, "_ff", None) or (f.frame, f.fwd, f.bwd, f.head)

    def fast_prep(self, x):
        """A frame (1, 3, h, w) float32 RGB -> padded to multiples of 4 (replicate, as the authors), channels_last."""
        h, w = x.shape[-2:]
        if -h % 4 or -w % 4:
            x = F.pad(x, (0, -w % 4, 0, -h % 4), mode="replicate")
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x.contiguous()

    def fast_window(self, xs, fr, lo, hi, parts=None):
        """One chunk: xs (padded float32 frames) and fr (their parts[0] outputs: shallow features, first levels of
        the two encoders), t of each -> the outputs of the chunk positions lo .. hi-1 (float32, padded). Only the
        recursion steps these frames need run."""
        _, fw, bw, hd = parts or self.fast_parts()
        t = len(fr)
        back, e, d = {}, None, None
        for i in range(t - 1, lo - 1, -1):
            e, d = bw(fr[i][2], e, d)
            if i < hi:
                back[i] = (e, d)
        outs, e, d = [], None, None
        for i in range(hi):
            e, d = fw(fr[i][1], e, d)
            if i >= lo:
                eb, db = back.pop(i)
                outs.append(hd(fr[i][0], xs[i], e, eb, d, db))
        return outs

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_ff", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            f = self.fast_setup()
            object.__setattr__(self, "_ff", tuple(torch.compile(m, mode=mode, dynamic=False)
                                                  for m in (f.frame, f.fwd, f.bwd, f.head)))

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("RNN-MBP: whole frames only (tile=None), as the authors")
        if o["window"] < self.num_fb + self.num_ff + 1:
            raise ValueError(f"RNN-MBP: window of at least 5 frames, not {o['window']}")
        if self.fast and o["precision"] != "fp16":
            raise ValueError("RNN-MBP fast: float16 only")

    def _window(self, x, o):
        fwd = getattr(self, "_compiled", None) or self.forward
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(x).float()

    def _restore_video(self, x, y, o, prep, put):
        b, t = x.shape[:2]
        if t < self.min_frames:
            raise ValueError(f"RNN-MBP needs at least {self.min_frames} frames, got {t}")
        put(y[:, :self.num_fb], prep(x[:, :self.num_fb]))              # no output from the authors: the input
        put(y[:, t - self.num_ff:], prep(x[:, t - self.num_ff:]))
        if self.fast:
            return self._restore_fast(x, y, o, prep, put)
        covered = self.num_fb
        for s, e in chunks(t, o["window"], self.num_fb, self.num_ff):
            lo, hi = max(s + self.num_fb, covered), e - self.num_ff
            if hi > lo:
                out = self._window(prep(x[:, s:e]), o)
                put(y[:, lo:hi], out[:, lo - s - self.num_fb:hi - s - self.num_fb].to(y.device))
            covered = max(covered, hi)

    def _restore_fast(self, x, y, o, prep, put):
        h, w = x.shape[-2:]
        parts = self.fast_parts()
        for bi in range(x.shape[0]):
            xs, feats, covered = {}, {}, self.num_fb
            for s, e in chunks(x.shape[1], o["window"], self.num_fb, self.num_ff):
                lo, hi = max(s + self.num_fb, covered), e - self.num_ff
                if hi > lo:
                    for j in range(s, e):
                        if j not in feats:
                            xs[j] = self.fast_prep(prep(x[bi:bi + 1, j]))
                            feats[j] = parts[0](xs[j])
                    outs = self.fast_window([xs[j] for j in range(s, e)], [feats[j] for j in range(s, e)],
                                            lo - s, hi - s, parts)
                    for k, out in enumerate(outs):
                        put(y[bi, lo + k], out[0, :, :h, :w].to(y.device))
                covered = max(covered, hi)
                for j in [j for j in feats if j < e - self.num_fb - self.num_ff]:
                    del xs[j], feats[j]


class FastStepper:
    """The benchmark's stream for dbisf (nb_rnnmbp Stream: a sliding window of `window` frames, stride 1, the frame at
    window position past emitted): rings of the frames and their parts[0] outputs (shallow features, first encoder
    levels), so a step computes these for the new frame only, the backward recursion over the window down to position past, the forward one up to it, and TFR for
    that one frame; the output is that of the authors' whole-window call at that position."""

    def __init__(self, net, compiler=None):
        self.net = net
        f = net.fast_setup()
        c = compiler or (lambda m: m)
        self.parts = tuple(c(m) for m in (f.frame, f.fwd, f.bwd, f.head))
        self.window, self.emit = net.window, net.num_fb
        self.prefill, self.first_output, self.lookahead = self.window - 1, self.emit, self.window - 1 - self.emit

    def push(self, x):
        x = self.net.fast_prep(x.float())
        self.xs.append(x)
        self.feats.append(self.parts[0](x))
        if len(self.xs) < self.window:
            return None
        h, w = self.hw
        return self.net.fast_window(list(self.xs), list(self.feats), self.emit, self.emit + 1, self.parts)[0][..., :h, :w]

    def start(self, x):
        self.hw = x.shape[-2:]
        self.xs = collections.deque(maxlen=self.window)
        self.feats = collections.deque(maxlen=self.window)


def fold(sd):
    """The authors' checkpoint (ck["state_dict"] of model_best(GOPRO).pth.tar, keys "module.model.*", saved with the
    MPRNet names ORSNet / csff_enc / csff_dec) -> the state dict of RNNMBP (TFR / skip_enc / skip_dec: a pure rename)."""
    sd = sd.get("state_dict", sd)
    out = {}
    for k, v in sd.items():
        for p in ("module.model.", "module.", "model."):
            if k.startswith(p):
                k = k[len(p):]
                break
        k = k.replace("ORSNet.", "TFR.").replace(".csff_enc", ".skip_enc").replace(".csff_dec", ".skip_dec")
        out[k] = v.float().contiguous()
    return out

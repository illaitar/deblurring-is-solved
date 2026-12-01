"""The full network of Shift-Net+: ShiftNetPlus (the authors' GShiftNet: per-frame stage 0 of encoder.py, the
temporal U-Net of grouped shift blocks, the per-frame stage 2; restore() of dbis/restore.py) and fold(). See
dbis/shiftnet/__init__.py. dbisf (fast=True): blocks/fast.py."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.fast import fold_gated, temporal
from .blocks.layers import conv
from .blocks.unet import TFR_UNet, Encoder2
from .encoder import ShiftNetPlusEncoder


class ShiftNetPlus(Restorer, ShiftNetPlusEncoder):
    """GShiftNet(future_frames=2, past_frames=2) of the authors. forward(x (b, t, 3, h, w) in [0, 1]) ->
    (b, t - 4, 3, h, w): the outputs of frames 2 .. t-3 (the first and last `past`/`future` frames are context only);
    each clip of the batch runs alone (the authors' network takes x[0]). h and w must be multiples of 8; restore()
    pads them by replicating the last row / column (the authors' code has no padding, GoPro 1280x720 needs none).
    restore(frames): the benchmark's procedure (runs/baselines/shiftnet/run_shift.py): the clip padded in time by the
    edge frame repeated 2x at both ends; windows of `window` = 52 input frames give 48 outputs, consecutive and not
    overlapping, a last window moved back to end at the last frame; precision "fp16" = the authors' net.half() (a
    float16 copy of the weights, not autocast), the benchmark's preset; "fp32" = float32.

    fast (dbisf): a folded copy of the network (blocks/fast.py: layer norm, RepConv, beta folded into convs) in the
    window's precision (float16 weights for "fp16"), channels_last if asked; a window runs as per-frame parts
    (fast_frame: stage 0 and the encoder side of the temporal U-Net, in chunks of frame_chunk frames), the temporal
    decoder on the dependency cone of the wanted frames (blocks/fast.py temporal) and the per-frame tail (fast_post);
    The same outputs as forward() up to float rounding; per-frame parts can be cached by a streaming caller."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("Encoder_shift_block", "TFR_UNet")

    def __init__(self, n_features=48, future_frames=2, past_frames=2, window=52, precision="fp16", fast=False,
                 channels_last=False, frame_chunk=8):
        super().__init__(n_feats0=24)
        self.n_feats, self.n_feats2 = n_features, 80
        self.num_ff, self.num_fb = future_frames, past_frames
        self.conv_last = conv(self.n_feats0, 3, 5, bias=False)
        self.lrelu = nn.PReLU()                                  # unused, kept: it is in the authors' weights
        self.stage1 = Encoder2(self.n_feats2)
        for name in ("rorb1", "rorb2", "rorb3", "rorb4", "rorb5"):
            setattr(self, name, TFR_UNet(self.n_feats0, act=nn.PReLU()))
        self.rconcat = nn.Conv2d(self.n_feats0 * 3, self.n_feats0, 3, 1, 1, bias=True)
        self.window, self.precision = window, precision
        self.fast, self.channels_last, self.frame_chunk = fast, channels_last, frame_chunk

    def stage2(self, x0, sam1_feats, decoder_out0):
        x = self.rconcat(torch.cat((x0, sam1_feats, decoder_out0), dim=1))
        y = x
        for name in ("rorb1", "rorb2", "rorb3", "rorb4", "rorb5"):
            y = getattr(self, name)(y)
        return self.conv_last(y + x)

    def _clip(self, x):
        """One clip (t, 3, h, w) -> (t - past - future, 3, h, w), the authors' GShiftNet.forward."""
        t = x.shape[0]
        a, b = self.num_fb, t - self.num_ff
        x0, sam0, sam = self.encode(x)
        dec = self.stage1(sam)
        return self.stage2(x0[a:b], sam0[a:b], dec[a:b]) + x[a:b]

    def forward(self, x):
        return torch.stack([self._clip(c) for c in x])

    # ------------------------------------------------------------ dbisf (fast=True)
    def fast_frame(self, x):
        """Per-frame parts of a window, frames (n, 3, h, w) -> (x0, res0, skip_conv, skip_attn1, skip_attn2, enc33):
        stage 0 and the encoder side of the temporal U-Net, none of which mixes frames."""
        x0 = self.feat_extract(x)
        res0, sam = self.stage0(x0)
        s1 = self.stage1
        sc = s1.concat(sam)
        enc11 = s1.encoder_level1_1(s1.encoder_level1(s1.down01(sc)))
        enc22 = s1.encoder_level2_1(s1.encoder_level2(s1.down12(enc11)))
        enc33 = s1.encoder_level3_1(s1.encoder_level3(s1.down23(enc22)))
        return x0, res0, s1.skip_conv(sc), s1.skip_attn1(enc11), s1.skip_attn2(enc22), enc33

    def fast_post(self, x, x0, res0, skc, dec11):
        """Per-frame tail: the last layers of the temporal U-Net, stage 2 and the input residual."""
        s1 = self.stage1
        out = s1.out_conv(s1.conv_hr0(torch.cat((s1.upsample0(dec11), skc), dim=1)))
        return self.stage2(x0, res0, out) + x

    def fast_rest(self, x, x0, res0, skc, sk1, sk2, enc33, lo, hi):
        """Outputs of window frames lo..hi from the per-frame parts of all window frames (sk1, sk2, enc33) and of
        frames lo..hi (x, x0, res0, skc)."""
        return self.fast_post(x, x0, res0, skc, temporal(self.stage1, enc33, sk2, sk1, lo, hi))

    def fast_net(self, dtype):
        """The folded copy of the network in dtype (float16 or float32), rebuilt when the weights change."""
        key = (dtype, tuple((p.data_ptr(), p._version) for p in self.parameters()))
        nets = self.__dict__.setdefault("_fast_nets", {})
        if dtype not in nets or nets[dtype][0] != key:
            net = _copy(self)
            with torch.no_grad():
                fold_gated(net)
            net = net.to(dtype).eval().requires_grad_(False)
            if self.channels_last:
                net = net.to(memory_format=torch.channels_last)
            mode = getattr(self, "_fast_compile", None)
            fns = (net.fast_frame, net.fast_rest)
            if mode:
                fns = tuple(torch.compile(f, mode=mode, dynamic=False) for f in fns)
            nets[dtype] = (key, net, fns)
        return nets[dtype][1], nets[dtype][2]

    def _fast_window(self, x, o):
        dt = torch.float16 if o["precision"] == "fp16" else torch.float32
        net, (frame_fn, rest_fn) = self.fast_net(dt)
        a, k = self.num_fb, self.frame_chunk
        outs = []
        for c in x:
            t = c.shape[0]
            c = c.to(dt)
            if self.channels_last:
                c = c.contiguous(memory_format=torch.channels_last)
            parts = [frame_fn(c[i:i + k]) for i in range(0, t, k)]
            x0, res0, skc, sk1, sk2, enc33 = (torch.cat(p) for p in zip(*parts))
            b = t - self.num_ff
            outs.append(rest_fn(c[a:b], x0[a:b], res0[a:b], skc[a:b], sk1, sk2, enc33, a, b - 1).float())
        return torch.stack(outs)

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("Shift-Net+ runs on whole frames (tile=None)")
        if o["window"] < self.num_fb + self.num_ff + 1:
            raise ValueError(f"window: at least {self.num_fb + self.num_ff + 1} frames")

    def _pad(self, x):
        return 8, 8

    def _half(self):
        """The float16 copy of the network (the authors' net.half()), rebuilt when the weights change."""
        key = tuple((p.data_ptr(), p._version) for p in self.parameters())
        if getattr(self, "_half_key", None) != key:
            net = copy.deepcopy(self)
            net.__dict__.pop("_half_net", None)
            object.__setattr__(self, "_half_net", net.half().eval())
            object.__setattr__(self, "_half_key", key)
        return self._half_net

    @torch.no_grad()
    def _window(self, x, o):
        if self.fast:
            return self._fast_window(x, o)
        if o["precision"] == "fp16":
            return self._half().forward(x.half()).float()
        return self.forward(x).float()

    def _plan(self, t, n):
        """run_shift.py chunk_plan on the time-padded clip: [(start, end, keep_from, keep_to)] in output frames; the
        window over padded frames start .. end + past + future."""
        one = n - self.num_fb - self.num_ff
        if t <= one:
            return [(0, t, 0, t)]
        plan, covered = [], 0
        for s in range(0, t - one + 1, one):
            plan.append((s, s + one, covered, s + one))
            covered = s + one
        if covered < t:
            plan.append((t - one, t, covered, t))
        return plan

    def _restore_video(self, x, y, o, prep, put):
        b, t, _, h, w = x.shape
        mult, least = self._pad(x)
        ph, pw = max(least, -(-h // mult) * mult) - h, max(least, -(-w // mult) * mult) - w
        idx = [min(max(i, 0), t - 1) for i in range(-self.num_fb, t + self.num_ff)]   # edge frames repeated
        for s, e, lo, hi in self._plan(t, o["window"]):
            xw = prep(x[:, idx[s:e + self.num_fb + self.num_ff]])
            n = xw.shape[1]
            if ph or pw:
                xw = F.pad(xw.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(b, n, 3, h + ph, w + pw)
            out = self._window(xw, o)[..., :h, :w]
            put(y[:, lo:hi], out[:, lo - s:hi - s].to(y.device))

    def _compile(self, mode):
        if self.fast:
            if getattr(self, "_fast_compile", None) != mode:
                cfg = torch._dynamo.config
                key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
                setattr(cfg, key, max(getattr(cfg, key), 64))
                object.__setattr__(self, "_fast_compile", mode)
                self.__dict__.pop("_fast_nets", None)
            return
        if getattr(self, "_compiled", None) is None:
            object.__setattr__(self, "_compiled", True)
            self.stage1 = torch.compile(self.stage1, mode=mode, dynamic=False)


def _copy(net):
    """A deep copy of net without its cached copies (float16 / fast nets, compile settings)."""
    keep = {k: net.__dict__.pop(k) for k in ("_half_net", "_half_key", "_fast_nets", "_fast_compile") if k in net.__dict__}
    try:
        return copy.deepcopy(net)
    finally:
        net.__dict__.update(keep)


def fold(sd):
    """The authors' checkpoint (key "params" of net_*_deblur.pth) -> the state dict of ShiftNetPlus: the same names,
    float32 (strip a "module." prefix if present)."""
    if "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

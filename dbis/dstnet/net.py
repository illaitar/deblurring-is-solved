"""The full network of DSTNet: DSTNet (the encoder of encoder.py, five temporal blocks on the low band at 1/4, inverse
Haar to 1/2, backward and forward propagation at 1/2, inverse Haar, reconstruction; restore() of dbis/restore.py) and
fold() (the authors' checkpoint -> the state dict of DSTNet). See dbis/dstnet/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from ..dstnetplus.blocks.haar import haar_weights
from .blocks.propagation import Propagation
from .blocks.dynconv import DynamicDWConv
from .blocks.transformer import CWGDN, LayerNorm
from .encoder import DSTNetEncoder


class DSTNet(Restorer, DSTNetEncoder):
    """Deblur of the authors (basicsr/archs/deblur_arch.py). forward(lrs (b, t, 3, h, w) in [0, 1]) -> (b, t, 3, h, w),
    one clip of t frames in one pass. The authors' code needs h and w divisible by 16 (all benchmark frame sizes are);
    other sizes are reflect-padded here to a multiple of 16 and cropped back (an addition of ours).
    restore(frames): window = frames per clip (the authors' tests: 30 on GoPro and BSD, 25 on DVD), clips that do not
    overlap, the last one moved back to end at the last frame (runs/baselines/common.py clip_plan); float32.
    The dbisf options below (all off by default: dbis) change only the order of roundings; the maths is the same.
      exact_dynconv: the pixel-wise dynamic conv rounded as the authors' CuPy kernel (False: plain addcmul).
      fold_encoder: feat_extractor (3x3 conv), the two Haar splits and the first 1x1 conv of each high branch are
        linear with no activation between them, so the low band at 1/4, the high bands at 1/4 and the high bands at 1/2
        (before their LeakyReLU) are each one strided conv of the frame (6x6 stride 4, 6x6 stride 4, 4x4 stride 2;
        _folded). The 64-channel full-resolution map is never formed, and with keep the 1/2 high bands are made only for
        the kept frames.
      fold_decoder: the last inverse Haar (2x2 transposed conv) and recons (3x3 conv) are linear, so they are one 3x3
        conv at 1/2 resolution to 4 x 3 channels and a pixel shuffle: again no 64-channel full-resolution map.
      fast_norm: the LayerNorm of the temporal blocks as one F.layer_norm (float32 under autocast), and their channel
        dynamic conv applied as nine shifted multiply-adds instead of a grouped conv (fusable when compiled).
      prop_channels_last: the propagation (its weights and features) in channels_last.
      frame_chunk: frames at a time through the full-resolution part (None: the whole clip, as the authors).
      fast_dynconv: the pixel-wise dynamic conv upsamples each of its nine kernel taps where it is applied (the same
        bilinear values; compiled, the 576-channel full-size kernel map is never written).
      half_weights: under fp16, the temporal blocks and the propagation keep float16 copies of their weights (no
        weight casts in every call; the weights rounded to float16).
    forward(lrs, keep=(lo, hi)): only frames lo .. hi-1 are returned; the forward propagation is causal, so it runs on
    frames 0 .. hi-1 only, and the decoder on the kept frames: the same values for those frames (the benchmark's
    sliding window emits its oldest frame and needs one forward step)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("ResidualBlocks2D", "CWGDN")

    def __init__(self, num_feat=64, num_block=15, window=30, precision="fp32", exact_dynconv=True, fold_encoder=False,
                 fold_decoder=False, fast_norm=False, prop_channels_last=False, frame_chunk=None, fast_dynconv=False,
                 half_weights=False):
        super().__init__(num_feat)
        self.num_feat = num_feat
        self.recons = nn.Conv3d(num_feat, 3, (1, 3, 3), 1, (0, 1, 1), bias=True)
        self.transformer_scale4 = nn.Sequential(*[nn.Sequential(CWGDN(num_feat, 4, False)) for _ in range(5)])
        self.forward_propagation = Propagation(num_feat, num_block, backward=False)
        self.backward_propagation = Propagation(num_feat, num_block, backward=True)
        self.window, self.precision, self.frame_chunk = window, precision, frame_chunk
        self.fold_encoder, self.fold_decoder, self.prop_channels_last = fold_encoder, fold_decoder, prop_channels_last
        self.half_weights = half_weights
        for p in (self.forward_propagation, self.backward_propagation):
            p.kernel_conv_pixel.exact = exact_dynconv
            p.kernel_conv_pixel.fast = fast_dynconv
        if fast_norm:                             # also the dynamic channel conv as nine fusable multiply-adds
            for m in self.transformer_scale4.modules():
                if isinstance(m, (LayerNorm, DynamicDWConv)):
                    m.fast = True

    # ------------------------------------------------------------ folded encoder / decoder (dbisf)
    @staticmethod
    def _key(ws):
        def ver(w):
            try:
                return w._version
            except RuntimeError:                   # inference tensors (weights loaded under inference_mode)
                return -1
        return tuple((w.data_ptr(), ver(w)) for w in ws)

    def _folded(self):
        """(low 1/4 kernel, bias, high 1/4 kernel, bias, high 1/2 kernel, bias), made in float64 from the current
        weights and cached until they change. With f = feat_extractor(x) (3x3, padding 1) and h_k the four 2x2 Haar
        filters (low first), band k of a split is (h_k * f) / 4 at stride 2. Band k1 of the first split is a 4x4
        stride-2 conv of x (h_k1 convolved with the 3x3 kernel, / 4); band k2 of the split of band 0 is a 6x6 stride-4
        conv (the 4x4 filter h_k2 (x) h_0 / 16 at stride 2 of stride 2, convolved with the 3x3 kernel); padding 1 is
        the 3x3 conv's zero padding. The bias reaches the low bands only (the high filters sum to 0). The high kernels
        are then multiplied by the grouped 1x1 x_wave_*_conv1 (one group per high band) and take its bias."""
        ws = (self.feat_extractor.weight, self.feat_extractor.bias, self.x_wave_1_conv1.weight, self.x_wave_1_conv1.bias,
              self.x_wave_2_conv1.weight, self.x_wave_2_conv1.bias)
        key = self._key(ws)
        if getattr(self, "_fold_key", None) != key:
            W, b, W11, b11, W21, b21 = (w.detach().double() for w in ws)
            W = W[:, :, 0]                                                   # Conv3d (1, 3, 3) -> 3x3
            c, ci = W.shape[:2]
            hk = haar_weights(1, W.device)[:, 0].double()                   # (4, 2, 2)
            K1 = W.new_zeros(4, c, ci, 4, 4)
            for u in range(2):
                for v in range(2):
                    K1[:, :, :, u:u + 3, v:v + 3] += hk[:, u, v].view(4, 1, 1, 1, 1) * W
            K1 /= 4
            G = torch.einsum("kab,uv->kaubv", hk, hk[0]).reshape(4, 4, 4) / 16  # (k2, 2 u2 + u1, 2 v2 + v1)
            K2 = W.new_zeros(4, c, ci, 6, 6)
            for p in range(4):
                for q in range(4):
                    K2[:, :, :, p:p + 3, q:q + 3] += G[:, p, q].view(4, 1, 1, 1, 1) * W
            kh1 = torch.einsum("gom,gmipq->goipq", W11.view(3, c, c), K1[1:]).reshape(3 * c, ci, 4, 4)
            kh2 = torch.einsum("gom,gmipq->goipq", W21.view(3, c, c), K2[1:]).reshape(3 * c, ci, 6, 6)
            f = (K2[0], b, kh2, b21, kh1, b11)
            object.__setattr__(self, "_fold", tuple(t.float().contiguous() for t in f))
            object.__setattr__(self, "_fold_key", key)
        return self._fold

    def _decoder(self):
        """(kernel (12, 4 c, 3, 3), bias (12,)) of fold_decoder, float64 -> float32, cached. The inverse Haar puts
        F[g, 2i + u, 2j + v] = sum_k h_k[u, v] z[k c + g, i, j]; recons R (3x3, padding 1) at full-resolution pixel
        (2i + u, 2j + v) reads F at rows 2i + u + dy - 1, which is half-resolution row i + (u + dy - 1) // 2, phase
        (u + dy - 1) % 2. Output channel o * 4 + u * 2 + v (the pixel-shuffle order) at (i, j)."""
        ws = (self.recons.weight, self.recons.bias)
        key = self._key(ws)
        if getattr(self, "_dec_key", None) != key:
            R, rb = (w.detach().double() for w in ws)
            R = R[:, :, 0]                                                   # (3, c, 3, 3)
            o, c = R.shape[:2]
            hk = haar_weights(1, R.device)[:, 0].double()
            K = R.new_zeros(o, 2, 2, 4, c, 3, 3)
            for u in range(2):
                for v in range(2):
                    for dy in range(3):
                        for dx in range(3):
                            a, bb = u + dy - 1, v + dx - 1
                            di, dj, uu, vv = a // 2, bb // 2, a % 2, bb % 2
                            K[:, u, v, :, :, di + 1, dj + 1] += R[:, None, :, dy, dx] * hk[None, :, uu, vv, None]
            K = K.reshape(o * 4, 4 * c, 3, 3)
            object.__setattr__(self, "_dec", (K.float().contiguous(), rb.repeat_interleave(4).float()))
            object.__setattr__(self, "_dec_key", key)
        return self._dec

    def _encode_folded(self, x):
        """x (n, 3, H, W) -> (low band at 1/4, processed high bands at 1/4)."""
        kl, bl, kh2, bh2, _, _ = self._folded()
        l2 = F.conv2d(x, kl, bl, stride=4, padding=1)
        h2 = self.x_wave_2_conv2(self.lrelu(F.conv2d(x, kh2, bh2, stride=4, padding=1)))
        return l2, h2

    def _high1_folded(self, x):
        kh1, bh1 = self._folded()[4:]
        return self.x_wave_1_conv2(self.lrelu(F.conv2d(x, kh1, bh1, stride=2, padding=1)))

    def _decode(self, l1, h1):
        z = torch.cat([l1, h1], dim=1)
        if self.fold_decoder:
            k, bias = self._decoder()
            return F.pixel_shuffle(F.conv2d(z, k, bias, padding=1), 2)
        return F.conv2d(self.wave.inverse(z), self.recons.weight[:, :, 0], self.recons.bias, padding=1)

    def _set_prop_layout(self):
        cl = bool(self.prop_channels_last)
        if getattr(self, "_prop_cl", False) != cl:
            for p in (self.forward_propagation, self.backward_propagation):
                p.to(memory_format=torch.channels_last if cl else torch.contiguous_format)
                p.channels_last = cl
            object.__setattr__(self, "_prop_cl", cl)

    def _set_weights_dtype(self, dt):
        """half_weights: the temporal blocks and the propagation in float16 when the features are (fp16 autocast)."""
        want = torch.float16 if self.half_weights and dt == torch.float16 else torch.float32
        if getattr(self, "_wdt", torch.float32) != want:
            for mod in (self.transformer_scale4, self.forward_propagation, self.backward_propagation):
                mod.to(want)
            object.__setattr__(self, "_wdt", want)

    def _fast(self):
        return self.fold_encoder or self.fold_decoder or self.frame_chunk or self.prop_channels_last

    # ------------------------------------------------------------ forward
    def train_forward(self, lrs):
        return self._forward(lrs)

    @torch.no_grad()
    def forward(self, lrs, precision=None, keep=None):
        with torch.autocast(lrs.device.type, dtype=torch.float16, enabled=(precision or self.precision) == "fp16"):
            if keep is None and not self._fast():
                return self._forward(lrs)
            return self._forward_fast(lrs, keep)

    def _forward(self, lrs):
        b, t, c, h, w = lrs.size()
        ph, pw = (-h) % 16, (-w) % 16
        if ph or pw:
            lrs = F.pad(lrs.view(-1, c, h, w), [0, pw, 0, ph], mode="reflect").view(b, t, c, h + ph, w + pw)
        H, W = h + ph, w + pw
        _, h1, l2, h2 = self.encode_clip(lrs)
        l2 = self.transformer_scale4(l2.reshape(b, t, *l2.shape[1:])).reshape(b * t, *l2.shape[1:])
        l1 = self.wave.inverse(torch.cat([l2, h2], dim=1))
        l1 = self.forward_propagation(self.backward_propagation(l1.view(b, t, *l1.shape[1:])))
        feat = self.wave.inverse(torch.cat([l1.reshape(b * t, *l1.shape[2:]), h1], dim=1))
        out = self.recons(feat.view(b, t, -1, H, W).permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4)
        out = out.contiguous() + lrs
        return out[:, :, :, :h, :w]

    def _forward_fast(self, lrs, keep):
        """The same network with the dbisf options and keep (see the class docstring)."""
        b, t, c, h, w = lrs.size()
        ph, pw = (-h) % 16, (-w) % 16
        if ph or pw:
            lrs = F.pad(lrs.view(-1, c, h, w), [0, pw, 0, ph], mode="reflect").view(b, t, c, h + ph, w + pw)
        k0, k1 = keep or (0, t)
        cs = self.frame_chunk or b * t
        flat = lrs.flatten(0, 1)
        kept = lrs[:, k0:k1].flatten(0, 1)
        if self.fold_encoder:
            enc = [self._encode_folded(x) for x in flat.split(cs, dim=0)]
            l2, h2 = (torch.cat(z, dim=0) if len(z) > 1 else z[0] for z in zip(*enc))
            h1 = None
        else:
            _, h1, l2, h2 = self.encode_clip(lrs)
            h1 = h1.view(b, t, *h1.shape[1:])[:, k0:k1].flatten(0, 1)
        return self.forward_encoded(l2, h2, kept, h1, b, t, keep)[:, :, :, :h, :w]

    def forward_encoded(self, l2, h2, kept, h1, b, t, keep=None):
        """The network after the encoder: l2, h2 (b t, ...) the low and processed high bands at 1/4 of every frame (as
        _encode_folded makes them, frame by frame), kept (n, 3, H, W) the padded input frames lo .. hi-1 of keep, h1 their
        processed 1/2 high bands or None (made here from kept) -> (b, n, 3, H, W). The sliding-window stepper of the
        benchmark calls this with the bands of earlier frames cached (the encoder is per frame)."""
        k0, k1 = keep or (0, t)
        cs = self.frame_chunk or b * t
        self._set_prop_layout()
        self._set_weights_dtype(l2.dtype)
        mid = getattr(self, "_mid_c", None) or self._mid
        l1 = mid(l2, h2, b, t)
        del l2, h2
        l1 = self.backward_propagation(l1.view(b, t, *l1.shape[1:]), upto=k1)
        l1 = self.forward_propagation(l1[:, :k1])[:, k0:].flatten(0, 1)
        outs = []
        for i in range(0, l1.shape[0], cs):
            hi = self._high1_folded(kept[i:i + cs]) if h1 is None else h1[i:i + cs]
            outs.append(self._decode(l1[i:i + cs].contiguous(), hi.contiguous()))
        out = (outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)).float() + kept
        return out.view(b, k1 - k0, *out.shape[1:])

    def _mid(self, l2, h2, b, t):
        """The temporal blocks on the 1/4 low band, then the inverse Haar to 1/2 (as one pixel-shuffle expression in
        dbisf: the same signed sums as the transposed conv), in channels_last for the propagation if set."""
        l2 = self.transformer_scale4(l2.reshape(b, t, *l2.shape[1:])).reshape(b * t, *l2.shape[1:])
        l1 = _haar_inverse(torch.cat([l2, h2], dim=1))
        if self.prop_channels_last:
            l1 = l1.contiguous(memory_format=torch.channels_last)
        return l1

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("DSTNet runs on whole frames (tile=None)")

    def _plan(self, t, n):
        """The authors' non-overlapping n-frame clips; the last one moved back to end at the last frame, only its frames
        not covered before are kept (runs/baselines/common.py clip_plan)."""
        if t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _window(self, x, o):
        return self.forward(x, precision=o["precision"]).float()

    def _compile(self, mode, compiler=None):
        """compile=...: one recurrence step of each propagation direction compiled as a whole (fusion, gates, dynamic
        conv, residual blocks); compiler(f) replaces torch.compile(f, mode=mode) (the benchmark harness's)."""
        if getattr(self, "_compiled", None) is None:
            object.__setattr__(self, "_compiled", True)
            comp = compiler or (lambda f: torch.compile(f, mode=mode, dynamic=False))
            for p in (self.forward_propagation, self.backward_propagation):
                p.step = comp(p.step)
            object.__setattr__(self, "_mid_c", comp(self._mid))


_SIGNS = haar_weights(1)[:, 0].reshape(4, 4).tolist()                  # [k][u * 2 + v], +-1


def _haar_inverse(z):
    """Haar.inverse (the grouped 2x2 transposed conv of the fixed filters) as signed sums and a pixel shuffle:
    F[g, 2i + u, 2j + v] = sum_k h_k[u, v] z[k c + g, i, j], with h_k[u, v] = +-1."""
    n, c4, h, w = z.shape
    zk = z.reshape(n, 4, c4 // 4, h, w).unbind(1)
    ph = []
    for p in range(4):
        y = None
        for k in range(4):
            s = _SIGNS[k][p]
            y = (zk[k] if s > 0 else -zk[k]) if y is None else (y + zk[k] if s > 0 else y - zk[k])
        ph.append(y)
    return F.pixel_shuffle(torch.stack(ph, dim=2).reshape(n, c4, h, w), 2)


def fold(sd):
    """The authors' state dict (key "params" of GOPRO.pth / BSD.pth / DVD.pth) -> the state dict of DSTNet: without
    "module." and without wave.haar_weights (the fixed Haar weights, checked and rebuilt at run time)."""
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    hw = sd.pop("wave.haar_weights")
    assert torch.equal(hw, haar_weights(hw.shape[0] // 4)), "wave.haar_weights differ from the Haar filters"
    return {k: v.float().contiguous() for k, v in sd.items()}

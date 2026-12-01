"""The full network of AdaRevD / RevD: AdaRevD (encoder of encoder.py, the reversible sub-decoders, their output convs
and, for the adaptive variants, the exit classifier ape) and fold(). See dbis/adarevd/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.decoder import Classifier, UniDecoder
from .blocks.nafblock import NAFBlock
from .encoder import AdaRevDEncoder


def _grids(x, level, size, overlap):
    """Authors' AdaRevIDSlide.grids: patches of the level-`level` feature map (size and overlap divided by 2**level)."""
    b, c, h, w = x.shape
    n = 2 ** level
    k1, k2 = min(h, size[0] // n), min(w, size[1] // n)
    ov = [overlap[0] // n, overlap[1] // n]
    stride = (k1 - ov[0], k2 - ov[1])
    num_row = (h - ov[0] - 1) // stride[0] + 1
    num_col = (w - ov[1] - 1) // stride[1] + 1
    step_j = k2 if num_col == 1 else stride[1]
    step_i = k1 if num_row == 1 else stride[0]
    parts, idxes = [], []
    i, last_i = 0, False
    while i < h and not last_i:
        j = 0
        if i + k1 >= h:
            i, last_i = h - k1, True
        last_j = False
        while j < w and not last_j:
            if j + k2 >= w:
                j, last_j = w - k2, True
            parts.append(x[:, :, i:i + k1, j:j + k2])
            idxes.append((i, j))
            j += step_j
        i += step_i
    return torch.cat(parts, dim=0), dict(size=(b, 3, h, w), stride=stride, nr=num_row, nc=num_col, idxes=idxes)


def _grids_inverse(outs, g, size, overlap):
    """Authors' AdaRevIDSlide.grids_inverse: linear ramps over the overlaps (and over the extra overlap of the last
    row / column), patches added up."""
    preds = torch.zeros(g["size"], device=outs.device, dtype=torch.float32)
    _, _, h, w = g["size"]
    k1, k2 = min(h, size[0]), min(w, size[1])
    o0, o1 = overlap
    ek1 = g["nr"] * g["stride"][0] + o0 * 2 - h
    ek2 = g["nc"] * g["stride"][1] + o1 * 2 - w
    dev = outs.device
    w1 = torch.linspace(1., 0., o1).view(1, 1, o1).to(dev)
    w2 = torch.linspace(0., 1., o1).view(1, 1, o1).to(dev)
    h1 = torch.linspace(1., 0., o0).view(1, o0, 1).to(dev)
    h2 = torch.linspace(0., 1., o0).view(1, o0, 1).to(dev)
    ew1 = torch.linspace(1., 0., ek2).view(1, 1, ek2).to(dev)
    ew2 = torch.linspace(0., 1., ek2).view(1, 1, ek2).to(dev)
    eh1 = torch.linspace(1., 0., ek1).view(1, ek1, 1).to(dev)
    eh2 = torch.linspace(0., 1., ek1).view(1, ek1, 1).to(dev)
    for cnt, (i, j) in enumerate(g["idxes"]):
        if i != 0 and i + k1 != h:
            outs[cnt, :, :o0, :] = outs[cnt, :, :o0, :] * h2
        if i + k1 * 2 - ek1 < h:
            outs[cnt, :, -o0:, :] = outs[cnt, :, -o0:, :] * h1
        if i + k1 == h:
            outs[cnt, :, :ek1, :] = outs[cnt, :, :ek1, :] * eh2
        if i + k1 * 2 - ek1 == h:
            outs[cnt, :, -ek1:, :] = outs[cnt, :, -ek1:, :] * eh1
        if j != 0 and j + k2 != w:
            outs[cnt, :, :, :o1] = outs[cnt, :, :, :o1] * w2
        if j + k2 * 2 - ek2 < w:
            outs[cnt, :, :, -o1:] = outs[cnt, :, :, -o1:] * w1
        if j + k2 == w:
            outs[cnt, :, :, :ek2] = outs[cnt, :, :, :ek2] * ew2
        if j + k2 * 2 - ek2 == w:
            outs[cnt, :, :, -ek2:] = outs[cnt, :, :, -ek2:] * ew1
        preds[0, :, i:i + k1, j:j + k2] += outs[cnt].float()
    return preds


class AdaRevD(Restorer, AdaRevDEncoder):
    """UFPNet encoder + n_decoders reversible sub-decoders (FCNAFBlocks) with one output conv each (RevD).
    adaptive=True (AdaRevD): a classifier on the 1/8 feature picks for every patch after how many sub-decoders to exit
    (exit_idx per class; authors' classifier_type 'hard_simple', dx 'e3'); adaptive=False (RevD, 'pretrain'): every
    sub-decoder runs, the output of decoder decoder_idx is returned.
    patch=None: the whole frame (replicate pad to 16); patch=(size, overlap): authors' AdaRevIDSlide test, the
    decoders run on size x size feature patches (overlap px, both divided by 2 per level) blended back (reflect pad to
    16). tlc: UFPNetLocal (TLC channel attention in the encoder). forward(x [B, 3, H, W] in [0, 1]) -> restored.
    The encoder adds Gaussian noise to the kernel code (as the authors' test): outputs depend on torch's RNG.
    fast=True (dbisf): the same modules and weights, the inference path of fast.py (float16 with float32 FFT branches,
    flow and statistics; fast TLC; exits without index_put), restore() defaults to precision fp16."""
    kind = "image"
    train_checkpoint = ("FCNAFBlock", "NAFBlock", "NAFBlockKernel")

    def __init__(self, width=64, n_decoders=4, adaptive=True, decoder_idx=None, exit_idx=(4, 4, 3, 3, 2, 1),
                 num_classes=6, tlc=False, patch=None, fast=False):
        super().__init__(width=width, tlc=tlc)
        chs = [width * 8, width * 4, width * 2, width]
        self.fast = fast
        self.adaptive = adaptive
        self.n_decoders = n_decoders
        self.decoder_idx = decoder_idx or n_decoders
        self.exit_idx = list(exit_idx)
        self.patch = patch
        if adaptive:
            c = width * 16
            self.ape = nn.Sequential(nn.Conv2d(width * 8, c, 2, 2), NAFBlock(c), Classifier(c, num_classes))
        self.subdenets = nn.ModuleList([UniDecoder(chs) for _ in range(n_decoders)])
        self.outputs = nn.ModuleList([nn.Sequential(nn.Conv2d(width, 3, 3, padding=1)) for _ in range(n_decoders)])

    # ---------------------------------------------------------------- decoders on (batches of) feature maps
    def _level(self, i, e4, e3, e2, e1, e0, idx):
        d = self.subdenets[i]
        e3[idx] = d.alpha0 * e3[idx] + d.level0(e4[idx], e2[idx])
        e2[idx] = d.alpha1 * e2[idx] + d.level1(e3[idx], e1[idx])
        e1[idx] = d.alpha2 * e1[idx] + d.level2(e2[idx], e0[idx])
        e0[idx] = d.alpha3 * e0[idx] + d.level3(e1[idx], None)

    def decode(self, feats):
        e0, e1, e2, e3, e4 = feats
        if not self.adaptive:
            for i in range(self.decoder_idx):
                e3, e2, e1, e0 = self.subdenets[i](e4, e3, e2, e1, e0)
            return self.outputs[self.decoder_idx - 1](e0)
        b, _, h, w = e0.shape          # authors' AdaRevIDSlide._forward, classifier_type 'hard_simple'
        cls = torch.argmax(self.ape(e3), dim=-1).tolist()
        exit_at = torch.tensor([self.exit_idx[c] for c in cls], device=e0.device)
        done = torch.ones(b, device=e0.device) * -1.
        out = torch.zeros((b, 3, h, w), device=e0.device)
        for i in range(self.n_decoders):
            exit_id = torch.where(exit_at == i)[0]
            done[exit_id] = torch.where(done[exit_id] < 0, torch.full_like(done[exit_id], float(i)), done[exit_id])
            pass_index = torch.where(done < 0.0)[0]
            if len(exit_id) > 0 and i >= 1:
                out[exit_id] += self.outputs[i - 1](e0[exit_id])
            if len(pass_index) == 0:
                break
            self._level(i, e4, e3, e2, e1, e0, pass_index)
            if i == self.n_decoders - 1:
                out[pass_index] += self.outputs[i](e0[pass_index])
        return out

    # ---------------------------------------------------------------- dbisf (fast=True)
    def _defaults(self):
        d = super()._defaults()
        if self.fast:
            d["precision"] = "fp16"
        return d

    def fast_setup(self):
        """Tables of the fast path, made once from the loaded weights (called by forward on first use)."""
        from . import fast as FA
        object.__setattr__(self, "_ftab", FA.flow_tables(self.encoder.flow))
        object.__setattr__(self, "_fpad", FA.pad_tables(self.encoder, -(-self.encoder.kernel_size ** 2 // 8) * 8))
        object.__setattr__(self, "_fblend", {})

    def _restore_images(self, x, y, o, prep, put):
        """dbisf: as Restorer's, but the output is rounded to uint8 on the model's device before it is copied to the
        device of `frames` (the same values; rounding a 720p frame on the CPU costs ~0.2 s)."""
        if not self.fast or o["tile"] is not None:
            return super()._restore_images(x, y, o, prep, put)
        b, t = x.shape[:2]
        fx, fy = x.reshape(b * t, *x.shape[2:]), y.view(b * t, *y.shape[2:])
        for s in range(0, b * t, o["batch"]):
            put(fy[s:s + o["batch"]], self._run_images(prep(fx[s:s + o["batch"]]), o))

    def _compile(self, mode):
        """dbisf: the encoder and the decoders compiled apart (automatic dynamic shapes: the test sets' frame sizes and
        the tiled preset's patch batches do not recompile every time); the glue (padding, patches, exits) eager."""
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_cenc", None) is None:
            object.__setattr__(self, "_cenc", torch.compile(self._fast_encode, mode=mode, dynamic=None))
            # tiled preset: the decoders stay eager (per-patch exits make data-dependent batch prefixes; compiling
            # them recompiles per exit pattern and trips a sympy bug of torch 2.10 under dynamic shapes)
            object.__setattr__(self, "_cdec", torch.compile(self._fast_decode, mode=mode, dynamic=None)
                               if self.patch is None else None)

    def _fast_encode(self, xp):
        from . import fast as FA
        if getattr(self, "_ftab", None) is None:
            self.fast_setup()
        feats = FA.ufpnet(self.encoder, self._ftab, self._fpad, xp)
        return [e * s.to(e.dtype) for s, e in zip(self.conv_features, feats)]

    def _fast_exits(self, e3):
        """Number of sub-decoders for every patch (classifier in float32)."""
        from . import fast as FA
        with torch.autocast("cuda", enabled=False):
            a = self.ape
            z = a[0](e3.float())
            z = FA.naf(a[1], z, z)
            cls = torch.argmax(a[2](z), dim=-1).tolist()
        return [min(self.exit_idx[c], self.n_decoders) for c in cls]

    def _fast_decode(self, feats):
        from . import fast as FA
        e0, e1, e2, e3, e4 = feats
        if not self.adaptive:
            for i in range(self.decoder_idx):
                e3, e2, e1, e0 = FA.subdecoder(self.subdenets[i], e4, e3, e2, e1, e0, True)
            return self.outputs[self.decoder_idx - 1](e0)
        n = self._fast_exits(e3)
        b = len(n)
        if b == 1:
            for i in range(n[0]):
                e3, e2, e1, e0 = FA.subdecoder(self.subdenets[i], e4, e3, e2, e1, e0, False)
            return self.outputs[n[0] - 1](e0)
        order = sorted(range(b), key=lambda j: -n[j])
        ns = [n[j] for j in order]
        idx = torch.tensor(order, device=e0.device)
        e0, e1, e2, e3, e4 = [t.index_select(0, idx) for t in (e0, e1, e2, e3, e4)]
        out = [None] * b
        for i in range(ns[0]):
            m = sum(v > i for v in ns)
            e3, e2, e1, e0 = FA.subdecoder(self.subdenets[i], e4[:m], e3[:m], e2[:m], e1[:m], e0[:m], False)
            lo = sum(v > i + 1 for v in ns)
            if lo < m:
                y = self.outputs[i](e0[lo:m])
                for r in range(lo, m):
                    out[order[r]] = y[r - lo:r - lo + 1]
        return torch.cat(out)

    def _fast_forward(self, x):
        enc = getattr(self, "_cenc", None) or self._fast_encode
        dec = getattr(self, "_cdec", None) or self._fast_decode
        h, w = x.shape[-2:]
        if self.patch is None:
            xp = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate")
            return dec(enc(xp))[..., :h, :w] + x
        assert x.shape[0] == 1, "patch mode runs one frame per call (as the authors' grids)"
        from . import fast as FA
        size, ov = self.patch
        size, ov = (size, size), (ov, ov)
        xp = F.pad(x, (0, -w % 16, 0, -h % 16), mode="reflect")
        feats, g = [], None
        for lvl, f in enumerate(enc(xp)):
            p, gi = _grids(f, lvl, size, ov)
            feats.append(p)
            g = g or gi
        y = dec(feats)
        key = (tuple(g["size"]), str(x.device))
        if key not in self._fblend:
            self._fblend[key] = FA.blend_weights(g, size, ov, x.device)
        wts = self._fblend[key]
        _, _, hp, wp = g["size"]
        k1, k2 = y.shape[-2:]
        preds = torch.zeros((1, 3, hp, wp), device=x.device, dtype=torch.float32)
        for cnt, (i, j) in enumerate(g["idxes"]):
            preds[0, :, i:i + k1, j:j + k2] += y[cnt].float() * wts[cnt]
        return preds[:, :, :h, :w] + x

    def forward(self, x):
        if self.fast:
            return self._fast_forward(x)
        h, w = x.shape[-2:]
        if self.patch is None:
            xp = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate")
            return self.decode(self.encode(xp))[..., :h, :w] + x
        assert x.shape[0] == 1, "patch mode runs one frame per call (as the authors' grids)"
        size, ov = self.patch
        size, ov = (size, size), (ov, ov)
        xp = F.pad(x, (0, -w % 16, 0, -h % 16), mode="reflect")
        feats, g = [], None
        for lvl, f in enumerate(self.encode(xp)):
            p, gi = _grids(f, lvl, size, ov)
            feats.append(p)
            g = g or gi
        return _grids_inverse(self.decode(feats), g, size, ov)[:, :, :h, :w] + x


def fold(sd, classifier=None):
    """The authors' checkpoint ('params' of RevD-*_GoPro.pth) and, for AdaRevD, the classifier state dict
    (classifier.zip GoPro.pth = AdaRevIDSlide.ape) -> the state dict of AdaRevD. Same names, no arithmetic."""
    out = {k: v.float().contiguous() for k, v in sd.items()}
    if classifier is not None:
        out.update({"ape." + k: v.float().contiguous() for k, v in classifier.items()})
    return out

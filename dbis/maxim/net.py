"""The full network of MAXIM: MAXIM (multi-stage, multi-scale U-Net of multi-axis gMLP blocks; restore() of
dbis/restore.py) and fold() (the authors' flax checkpoint.npz -> the state dict of MAXIM). See dbis/maxim/__init__.py."""
import numpy as np
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as _fast
from .blocks.cross_gating import CrossGatingBlock
from .blocks.ops import Conv
from .blocks.unet import SAM, UNetDecoderBlock, UpSampleRatio
from .encoder import MAXIMEncoder


class MAXIM(Restorer, MAXIMEncoder):
    """MAXIM (Tu et al., CVPR 2022). Defaults: MAXIM-3S (variant "S-3", the released deblurring configuration).
    forward(x) takes [B, 3, H, W] in [0, 1], any H, W: as the authors' run_eval.py, the frame is reflect-padded to
    even size, then symmetrically reflect-padded to a multiple of 64, and the centre is cropped back from the output
    of the last stage at full scale. Defaults of restore: whole frame, one frame per call, float32.
    fast=True (dbisf): the same state dict, inference through blocks/fast.py (merged linear layers, F.interpolate
    resizes, only the final output); call prepare_fast() after load_state_dict (dbis.load does). Defaults of restore
    for dbisf: float16 autocast, compiled with torch.compile max-autotune-no-cudagraphs on the first call."""
    kind = "image"
    train_checkpoint = ("UNetEncoderBlock", "BottleneckBlock", "CrossGatingBlock")

    def __init__(self, fast=False, **kw):
        super().__init__(**kw)
        self.fast = fast
        c = self.cfg
        F_, D, S = c["features"], c["depth"], c["S"]
        k = 0
        for st in range(c["num_stages"]):
            if st > 0:
                for i in range(S):
                    bs, gs = self._sizes(i)
                    self.add_module(f"stage_{st}_input_fuse_sam_{i}", CrossGatingBlock(
                        (2 ** i) * F_, (2 ** i) * F_, (2 ** i) * F_, bs, gs, c["ipf"], upsample_y=False,
                        bias=c["bias"]))
                self._build_stage_front(st)
            for i in reversed(range(D)):                     # cross-gating of the skips
                for j in range(D):
                    self.add_module(f"UpSampleRatio_{k}", UpSampleRatio((2 ** j) * F_, (2 ** i) * F_, 2 ** (j - i),
                                                                        c["bias"]))
                    k += 1
                bs, gs = self._sizes(i)
                self.add_module(f"stage_{st}_cross_gating_block_{i}", CrossGatingBlock(
                    (2 ** i) * F_, D * (2 ** i) * F_, (2 ** min(i + 1, D - 1)) * F_, bs, gs, c["ipf"],
                    upsample_y=True, bias=c["bias"]))
            for i in reversed(range(D)):                     # decoder
                for j in range(D):
                    self.add_module(f"UpSampleRatio_{k}", UpSampleRatio((2 ** (D - 1 - j)) * F_, (2 ** i) * F_,
                                                                        2 ** (D - j - 1 - i), c["bias"]))
                    k += 1
                bs, gs = self._sizes(i)
                self.add_module(f"stage_{st}_decoder_block_{i}", UNetDecoderBlock(
                    (2 ** min(i + 1, D - 1)) * F_, D * (2 ** i) * F_, (2 ** i) * F_, bs, gs, c["num_groups"],
                    c["slope"], c["bgf"], c["ggf"], c["red"], bias=c["bias"]))
                if i < S:
                    if st < c["num_stages"] - 1:
                        self.add_module(f"stage_{st}_supervised_attention_module_{i}",
                                        SAM((2 ** i) * F_, c["out"], c["bias"]))
                    else:
                        self.add_module(f"stage_{st}_output_conv_{i}", Conv((2 ** i) * F_, c["out"], 3,
                                                                            bias=c["bias"]))

    def forward_all(self, x):
        """x [N, H, W, 3] (H, W multiples of 2**depth * the block sizes) -> outputs_all[stage][scale], NHWC,
        exactly the list the authors' MAXIM.__call__ returns."""
        c = self.cfg
        D, S = c["depth"], c["S"]
        shortcuts = self._shortcuts(x)
        outputs_all, sam_features, encs_prev, decs_prev = [], [], [], []
        k = 0
        for st in range(c["num_stages"]):
            x_scales = []
            for i in range(S):
                xs = getattr(self, f"stage_{st}_input_conv_{i}")(shortcuts[i])
                if st > 0:
                    xs, _ = getattr(self, f"stage_{st}_input_fuse_sam_{i}")(xs, sam_features.pop())
                x_scales.append(xs)
            encs, x = self._encode(st, x_scales, encs_prev, decs_prev)
            g = x
            skip_features = []
            for i in reversed(range(D)):
                sig = []
                for enc in encs:
                    sig.append(getattr(self, f"UpSampleRatio_{k}")(enc))
                    k += 1
                skips, g = getattr(self, f"stage_{st}_cross_gating_block_{i}")(torch.cat(sig, dim=-1), g)
                skip_features.append(skips)
            outputs, decs, sam_features = [], [], []
            for i in reversed(range(D)):
                sig = []
                for skip in skip_features:
                    sig.append(getattr(self, f"UpSampleRatio_{k}")(skip))
                    k += 1
                x = getattr(self, f"stage_{st}_decoder_block_{i}")(x, bridge=torch.cat(sig, dim=-1))
                decs.append(x)
                if i < S:
                    if st < c["num_stages"] - 1:
                        sam, out = getattr(self, f"stage_{st}_supervised_attention_module_{i}")(x, shortcuts[i])
                        outputs.append(out)
                        sam_features.append(sam)
                    else:
                        outputs.append(getattr(self, f"stage_{st}_output_conv_{i}")(x) + shortcuts[i])
            encs_prev, decs_prev = encs[::-1], decs
            outputs_all.append(outputs)
        return outputs_all

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x = F.pad(inp, (0, w % 2, 0, h % 2), mode="reflect") if (h % 2 or w % 2) else inp
        he, we = x.shape[-2:]
        ph = -he % self.mult
        pw = -we % self.mult
        if ph or pw:   # run_eval.py: ph // 2 on both sides (ph is even since he is even)
            x = F.pad(x, (pw // 2, pw // 2, ph // 2, ph // 2), mode="reflect")
        if self.fast:
            y = _fast.forward_all(self, x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2)
        else:
            y = self.forward_all(x.permute(0, 2, 3, 1))[-1][-1].permute(0, 3, 1, 2)
        hs, ws = y.shape[-2] // 2 - he // 2, y.shape[-1] // 2 - we // 2
        return y[..., hs:hs + h, ws:ws + w]

    def _defaults(self):
        d = super()._defaults()
        if self.fast:
            d["precision"] = "fp16"
        return d

    def prepare_fast(self):
        """dbisf: derive the merged weights (non-persistent buffers) from the loaded state dict."""
        _fast.prepare(self)
        object.__setattr__(self, "fast_ready", True)
        return self

    def restore(self, frames, **kw):
        if self.fast and kw.get("compile", None) is None:
            kw["compile"] = "max-autotune-no-cudagraphs"
        if self.fast and not getattr(self, "fast_ready", False):
            self.prepare_fast()
        if kw.get("compile") is False and getattr(self, "_compiled", None) is not None:
            # compile=False after a compiled call: run eager now (frames of new sizes would recompile every time)
            comp = self.__dict__.pop("_compiled")
            try:
                return super().restore(frames, **kw)
            finally:
                object.__setattr__(self, "_compiled", comp)
        return super().restore(frames, **kw)

    def train_forward(self, x):
        """Training: x [B, 3, H, W] -> the full-scale output of the last stage (the authors also supervise every
        stage and scale)."""
        return self(x)


def fold(sd):
    """The authors' checkpoint (np.load of checkpoint.npz: keys "opt/target/<flax path>", or the params tree already
    flattened with "/") -> the state dict of MAXIM. Only re-layouts: conv kernels HWIO -> OIHW, transposed-conv kernels
    HWIO -> IOHW flipped, dense kernels transposed, LayerNorm scale -> weight. Optimizer state is dropped."""
    out = {}
    for k in sd:
        if k.startswith(("opt/state/", "extra/")):        # optimizer state, training-time counters
            continue
        p = k[len("opt/target/"):] if k.startswith("opt/target/") else k
        if "/" not in p:
            continue
        v = torch.as_tensor(np.asarray(sd[k], dtype=np.float32))
        mod, leaf = p.rsplit("/", 1)
        name = mod.replace("/", ".")
        if leaf == "kernel":
            if v.dim() == 4 and mod.rsplit("/", 1)[-1].startswith("ConvTranspose"):
                v = v.permute(2, 3, 0, 1).flip(-1, -2)
            elif v.dim() == 4:
                v = v.permute(3, 2, 0, 1)
            else:
                v = v.t()
            out[f"{name}.weight"] = v.contiguous()
        elif leaf == "scale":
            out[f"{name}.weight"] = v.contiguous()
        else:
            out[f"{name}.{leaf}"] = v.contiguous()
    return out

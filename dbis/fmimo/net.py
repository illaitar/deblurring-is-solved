"""The full network of FMIMO-UNet: FMIMOUNet (the encoder of encoder.py, then the AFF fusion and the decoder;
restore() of dbis/restore.py) and fold() (the authors' checkpoint -> the state dict). See dbis/fmimo/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.grids import grids, grids_inverse
from .blocks.layers import AFF, BasicConv, ResStack
from .encoder import FMIMOUNetEncoder


class FMIMOUNet(Restorer, FMIMOUNetEncoder):
    """MIMO-UNet with Res-FFT-ReLU blocks (DeepRFT-AAAI2023). num_res 4 / 8 / 20 = FMIMO-UNet-small / FMIMO-UNet /
    FMIMO-UNet+. tiled=False: the whole frame, replicate-padded to a multiple of 4 and cropped back (the benchmark's
    "F-MIMO*" rows). tiled=True: the authors' test configuration (Options/FMIMOUNet*-test.yml: train_size 256,
    overlap_size 32), the frame cut into 256 x 256 tiles that are blended back with their linear ramps inside forward
    (blocks/grids.py), one frame per call (the "F-MIMO*_tiled" rows). forward(x [B, 3, H, W] in [0, 1]) -> the
    full-resolution output (the two auxiliary outputs at 1/4 and 1/2 are only for the training loss, forward_all).
    fast=True (dbisf): the same weights through blocks/fast.py (weights prepared once per precision, the FFT branch
    as one custom op with both complex matmuls and the ReLU in a Triton tensor-core kernel (blocks/fftmix.py), AFF 1x1
    convs at the scale of each input, no coarse outputs, tiles of a frame in one batch); inference only, fp16 by
    default."""
    kind = "image"
    train_checkpoint = ("ResFourier",)

    def __init__(self, width=32, num_res=8, tiled=False, train_size=256, overlap=32, fast=False):
        super().__init__(width, num_res)
        c = width
        self.Decoder = nn.ModuleList([ResStack(c * 4, num_res), ResStack(c * 2, num_res), ResStack(c, num_res)])
        self.Convs = nn.ModuleList([BasicConv(c * 4, c * 2, 1, 1, relu=True), BasicConv(c * 2, c, 1, 1, relu=True)])
        self.ConvsOut = nn.ModuleList([BasicConv(c * 4, 3, 3, 1, relu=False), BasicConv(c * 2, 3, 3, 1, relu=False)])
        self.AFFs = nn.ModuleList([AFF(c * 7, c), AFF(c * 7, c * 2)])
        self.tiled, self.train_size, self.overlap = tiled, train_size, overlap
        self.fast = fast

    def _defaults(self):
        d = super()._defaults()
        return dict(d, precision="fp16") if self.fast else d

    def _net(self, x, aux=False):
        res1, res2, z = self.encode(x)
        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)
        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)
        outs = []
        z = self.Decoder[0](z)
        if aux:
            outs.append(self.ConvsOut[0](z) + F.interpolate(F.interpolate(x, scale_factor=0.5), scale_factor=0.5))
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], dim=1)))
        if aux:
            outs.append(self.ConvsOut[1](z) + F.interpolate(x, scale_factor=0.5))
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], dim=1)))
        out = self.feat_extract[5](z) + x
        return outs + [out] if aux else out

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype))
        return getattr(self, name)

    def _fast_weights(self, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1], None)
        return fw if fw is not None else self.prepare_fast(dt)

    def _compile(self, mode):
        """dbisf: restore(compile=...) compiles the network on its padded input or its batch of tiles (dynamic shapes
        after the first change of size: few recompiles over test sets of many frame sizes); padding and tiling stay
        eager. dbis: the whole forward, as every dbis model."""
        if not self.fast:
            return super()._compile(mode)
        self.prepare_fast(torch.float16)            # the weights first: no graph break in the compiled function
        self.prepare_fast(torch.float32)
        if getattr(self, "_fast_net", None) is None:
            object.__setattr__(self, "_fast_net", torch.compile(fastpath.net_forward, mode=mode, dynamic=None))

    def _fast_forward(self, x):
        fw = self._fast_weights(x)
        x = x.float()
        net = getattr(self, "_fast_net", None) or fastpath.net_forward
        with torch.autocast(x.device.type, enabled=False):     # dtypes are set by FastWeights
            if self.tiled:
                return torch.cat([fastpath.tiled_forward(fw, t[None], self.train_size, self.overlap, net) for t in x])
            h, w = x.shape[-2:]
            xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
            return net(fw, xp)[..., :h, :w]

    def forward(self, x):
        if self.fast:
            return self._fast_forward(x)
        if self.tiled:
            if x.shape[0] != 1:
                return torch.cat([self(t[None]) for t in x])
            parts, plan = grids(x, self.train_size, self.overlap)
            return grids_inverse(self._net(parts), plan)
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return self._net(xp)[..., :h, :w]

    def forward_all(self, x):
        """The authors' training forward: outputs at 1/4, 1/2 and 1/1 (x: H, W multiples of 4)."""
        return self._net(x, aux=True)

    def train_forward(self, x):
        return self._net(x)

    def _check(self, o):
        if self.tiled and o["tile"] is not None:
            raise ValueError("FMIMOUNet(tiled=True) tiles inside forward (the authors' grids); pass no tile")


def fold(sd):
    """The authors' state dict (key "state_dict" of model_*.pth, "module." prefixes stripped) -> ours: the same."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

"""The full network of EAMamba (models/eamamba.py, class EAMamba, deblurring configuration) and fold()."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.block import Upsample, create_blocks
from .encoder import EAMambaEncoder


class EAMamba(Restorer, EAMambaEncoder):
    """Restormer-like U-Net of MambaFormerBlocks with the 8-direction diagonal scan (its first half: EAMambaEncoder).
    forward(x) takes [B, 3, H, W] in [0, 1], replicate-pads to a multiple of 8 (as the benchmark adapter; the authors'
    dataset reflect-pads; GoPro 1280x720 needs none) and crops back. restore() defaults: whole frame, float32.

    fast=True is dbisf-EAMamba (fast.py): the same weights, token-major layout, folded norms and projections, the
    selective scan as chunked Triton kernels (blocks/fastscan.py); restore() defaults: whole frame, float16 autocast."""
    kind = "image"
    train_checkpoint = ("MambaFormerBlock",)

    def __init__(self, dim=64, num_blocks=(4, 6, 6, 7), num_refinement_blocks=2, fast=False, **kw):
        super().__init__(dim, num_blocks, **kw)
        s = self.shared
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=s["bias"])
        self.decoder_level3 = create_blocks(num_blocks[2], dim * 4, **s)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=s["bias"])
        self.decoder_level2 = create_blocks(num_blocks[1], dim * 2, **s)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = create_blocks(num_blocks[0], dim * 2, **s)
        self.refinement = create_blocks(num_refinement_blocks, dim * 2, **s)
        self.output = nn.Conv2d(dim * 2, 3, 3, padding=1, bias=s["bias"])
        self.fast = bool(fast)
        self._ptab = {}
        if self.fast:
            self.register_load_state_dict_post_hook(lambda mod, _keys: mod.fast_setup())

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def fast_setup(self):
        """Folded weights of every block (non-persistent buffers) from the current parameters."""
        from .fast import setup_block
        for m in self.modules():
            if type(m).__name__ == "MambaFormerBlock":
                setup_block(m)
        self._ptab = {}

    def perm(self, h, w, device):
        key = (h, w, str(device))
        if key not in self._ptab:
            from .fast import tables
            self._ptab[key] = tables(self, h, w, device)
        return self._ptab[key]

    def fast_prepare(self, h, w):
        """Scan tables of an input size (h, w) made ahead (before compiling / CUDA-graph capture)."""
        dev = next(self.parameters()).device
        h, w = -(-h // self.mult) * self.mult, -(-w // self.mult) * self.mult
        for i in range(4):
            self.perm(h >> i, w >> i, dev)

    def forward(self, inp):
        if self.fast:
            from .fast import forward_fast
            return forward_fast(self, inp)
        h, w = inp.shape[-2:]
        x = self.pad(inp)
        e1, e2, e3, lat = self.encode(x)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.refinement(self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1)))
        return (self.output(d1) + x)[..., :h, :w]

    def train_forward(self, x):
        return self(x)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}

    def _run_images(self, t, o):
        if self.fast:
            self.fast_prepare(*t.shape[-2:])
        return super()._run_images(t, o)

    def _restore_images(self, x, y, o, prep, put):
        """dbisf, whole frames: the output is made 8-bit on the GPU and only then copied to the device of the frames
        (the same values as put(), which converts on that device: on the CPU that took longer than the network)."""
        if not self.fast or o["tile"] is not None:
            return super()._restore_images(x, y, o, prep, put)
        from ..restore import to_uint8
        b, t = x.shape[:2]
        fx, fy = x.reshape(b * t, *x.shape[2:]), y.view(b * t, *y.shape[2:])
        for s in range(0, b * t, o["batch"]):
            out = self._run_images(prep(fx[s:s + o["batch"]]), o)
            fy[s:s + o["batch"]].copy_(to_uint8(out) if y.dtype == torch.uint8 else out)


def fold(sd):
    """The authors' checkpoint (gopro.pth: ["model"]["sd_e"], the EMA weights test.py uses) -> our state dict
    (same names, float32). Accepts the whole file dict, its "model" entry or the state dict itself."""
    if "model" in sd:
        sd = sd["model"]
    if "sd_e" in sd:
        sd = sd["sd_e"]
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

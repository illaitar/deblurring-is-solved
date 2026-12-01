"""The full network of HINet: two U-Net stages joined by SAM and cross-stage feature fusion. See __init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.sam import SAM
from .blocks.unet import UNetConvBlock, UNetUpBlock
from .encoder import HINetEncoder


class HINet(Restorer, HINetEncoder):
    """HINet (wf=64, HIN at depths 3-4: the GoPro / REDS release). forward(x [B, 3, H, W] in [0, 1]) -> the stage-2
    output; H, W are replicate-padded to a multiple of 16 inside (as the benchmark adapter) and cropped back.
    restore() defaults: whole frame, fp32 (the leaderboard preset).
    fast=True (dbisf): the same weights and state dict; in float16 (autocast on) the forward runs the folded float16
    channels-last graph of blocks/fast.py (weights derived once after load_state_dict), and restore() compiles it by
    default (torch.compile mode "max-autotune": CUDA graphs) with precision fp16. In float32 it runs the dbis graph."""
    kind = "image"
    train_checkpoint = ("UNetConvBlock",)

    def __init__(self, in_chn=3, wf=64, depth=5, relu_slope=0.2, hin_position_left=3, hin_position_right=4,
                 fast=False, compile_mode="max-autotune"):
        super().__init__(in_chn, wf, depth, relu_slope, hin_position_left, hin_position_right)
        self.fast, self.compile_mode = fast, compile_mode
        self.tri_levels = (0, 1)          # dbisf: levels whose blocks run as Triton kernels (blocks/fast.py)
        self.conv_02 = nn.Conv2d(in_chn, wf, 3, 1, 1)
        self.down_path_2 = nn.ModuleList()
        prev = wf
        for i in range(depth):
            hin = hin_position_left <= i <= hin_position_right
            ds = i + 1 < depth
            self.down_path_2.append(UNetConvBlock(prev, 2 ** i * wf, ds, relu_slope, use_csff=ds, use_HIN=hin))
            prev = 2 ** i * wf
        self.up_path_1, self.up_path_2 = nn.ModuleList(), nn.ModuleList()
        self.skip_conv_1, self.skip_conv_2 = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(depth - 1)):
            c = 2 ** i * wf
            self.up_path_1.append(UNetUpBlock(prev, c, relu_slope))
            self.up_path_2.append(UNetUpBlock(prev, c, relu_slope))
            self.skip_conv_1.append(nn.Conv2d(c, c, 3, 1, 1))
            self.skip_conv_2.append(nn.Conv2d(c, c, 3, 1, 1))
            prev = c
        self.sam12 = SAM(prev)
        self.cat12 = nn.Conv2d(prev * 2, prev, 1, 1, 0)
        self.last = nn.Conv2d(prev, in_chn, 3, 1, 1, bias=True)
        if fast:
            if relu_slope != FB.SLOPE or in_chn != 3:
                raise ValueError("fast=True: relu_slope 0.2 and 3 input channels only")
            self.register_load_state_dict_post_hook(lambda m, _: FB.prepare(m))

    # ---------------------------------------------------------------- dbisf
    def _defaults(self):
        return dict(super()._defaults(), precision="fp16" if self.fast else "fp32")

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        if not self.fast:
            return super()._run_images(t, o)
        fwd = getattr(self, "_compiled", None)
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            if fwd is None or not getattr(self, "_use_compiled", True):
                return self.forward(t).float()
            h, w = t.shape[-2:]
            t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")    # outside the graph
            torch.compiler.cudagraph_mark_step_begin()
            return fwd(t)[..., :h, :w].float().clone()

    # ---------------------------------------------------------------- the network
    def stages(self, image):
        """image padded to a multiple of 16 -> [stage-1 output, stage-2 output] (the authors' forward)."""
        *encs, x1 = self.encode(image)
        decs = []
        for i, up in enumerate(self.up_path_1):
            x1 = up(x1, self.skip_conv_1[i](encs[-i - 1]))
            decs.append(x1)
        sam_feature, out_1 = self.sam12(x1, image)
        x2 = self.cat12(torch.cat([self.conv_02(image), sam_feature], dim=1))
        blocks = []
        for i, down in enumerate(self.down_path_2):
            if i + 1 < self.depth:
                x2, skip = down(x2, encs[i], decs[-i - 1])
                blocks.append(skip)
            else:
                x2 = down(x2)
        for i, up in enumerate(self.up_path_2):
            x2 = up(x2, self.skip_conv_2[i](blocks[-i - 1]))
        return [out_1, self.last(x2) + image]

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        if self.fast and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                return FB.forward(self, xp)[..., :h, :w]
        return self.stages(xp)[-1][..., :h, :w]

    def train_forward(self, x):
        """Training: both stage outputs (the authors supervise both), x a multiple of 16."""
        return self.stages(x)


def fold(sd):
    """The authors' state dict (key "params" of HINet-GoPro.pth / HINet-REDS.pth) -> ours: same names, unchanged."""
    return {k: v.float().contiguous() for k, v in sd.items()}

"""The encoder of MAXIM: the first stage's input convolutions, its three U-Net encoder blocks and its bottleneck
(global) blocks. The full network (net.py, MAXIM) subclasses it, so the weights keep the authors' flax names
(stage_0_input_conv_i, stage_0_encoder_block_i, stage_0_global_block_i)."""
import torch.nn as nn

from .blocks.ops import Conv, resize_nearest
from .blocks.unet import BottleneckBlock, UNetEncoderBlock


class MAXIMEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1], H and W multiples of 64) -> [1/1 (F ch), 1/2 (2F), 1/4 (4F), 1/8 (4F,
    after the bottleneck)] of stage 1, channels first. The defaults are MAXIM-3S (variant S-3 of the authors)."""

    def __init__(self, features=32, depth=3, num_stages=3, num_groups=2, num_supervision_scales=3,
                 num_bottleneck_blocks=2, high_res_stages=2, block_size_hr=(16, 16), block_size_lr=(8, 8),
                 grid_size_hr=(16, 16), grid_size_lr=(8, 8), block_gmlp_factor=2, grid_gmlp_factor=2,
                 input_proj_factor=2, channels_reduction=4, num_outputs=3, lrelu_slope=0.2, use_bias=True):
        super().__init__()
        self.cfg = dict(features=features, depth=depth, num_stages=num_stages, num_groups=num_groups,
                        S=num_supervision_scales, nb=num_bottleneck_blocks, hr=high_res_stages,
                        bhr=tuple(block_size_hr), blr=tuple(block_size_lr), ghr=tuple(grid_size_hr),
                        bgf=block_gmlp_factor, ggf=grid_gmlp_factor, ipf=input_proj_factor,
                        red=channels_reduction, out=num_outputs, slope=lrelu_slope, bias=use_bias)
        self.mult = 64                                       # run_eval.py pads to a multiple of 64
        self.feature_info = [{"num_chs": (2 ** i) * features, "reduction": 2 ** i,
                              "module": f"stage_0_encoder_block_{i}"} for i in range(depth)]
        self.feature_info.append({"num_chs": (2 ** (depth - 1)) * features, "reduction": 2 ** depth,
                                  "module": f"stage_0_global_block_{num_bottleneck_blocks - 1}"})
        for st in range(num_stages):
            self._build_stage_front(st)

    def _sizes(self, i):
        c = self.cfg
        hr = i < c["hr"]
        return (c["bhr"] if hr else c["blr"]), (c["ghr"] if hr else c["blr"])   # grid of low-res = block_size_lr

    def _build_stage_front(self, st):
        """Input convs, encoder blocks and bottleneck of stage st (stage 0 here; the others in net.py too)."""
        c = self.cfg
        F_ = c["features"]
        for i in range(c["S"]):
            self.add_module(f"stage_{st}_input_conv_{i}", Conv(3, (2 ** i) * F_, 3, bias=c["bias"]))
        for i in range(c["depth"]):
            bs, gs = self._sizes(i)
            cin = (2 ** max(i - 1, 0)) * F_ + ((2 ** i) * F_ if i < c["S"] else 0)
            self.add_module(f"stage_{st}_encoder_block_{i}", UNetEncoderBlock(
                cin, (2 ** i) * F_, bs, gs, c["num_groups"], c["slope"], c["bgf"], c["ggf"], c["ipf"], c["red"],
                downsample=True, bias=c["bias"], use_cross_gating=st > 0))
        fb = (2 ** (c["depth"] - 1)) * F_
        for i in range(c["nb"]):
            self.add_module(f"stage_{st}_global_block_{i}", BottleneckBlock(
                fb, c["blr"], c["blr"], c["num_groups"], c["bgf"], c["ggf"], c["ipf"], c["red"], c["bias"]))

    def _shortcuts(self, x):
        n, h, w, _ = x.shape
        return [x] + [resize_nearest(x, h // 2 ** i, w // 2 ** i) for i in range(1, self.cfg["S"])]

    def _encode(self, st, x_scales, encs_prev, decs_prev):
        c = self.cfg
        encs, x = [], x_scales[0]
        for i in range(c["depth"]):
            xs = x_scales[i] if i < c["S"] else None
            ep = encs_prev.pop() if st > 0 else None
            dp = decs_prev.pop() if st > 0 else None
            x, bridge = getattr(self, f"stage_{st}_encoder_block_{i}")(x, skip=xs, enc=ep, dec=dp)
            encs.append(bridge)
        for i in range(c["nb"]):
            x = getattr(self, f"stage_{st}_global_block_{i}")(x)
        return encs, x

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        sc = self._shortcuts(x)
        xs = [getattr(self, f"stage_0_input_conv_{i}")(sc[i]) for i in range(self.cfg["S"])]
        encs, g = self._encode(0, xs, [], [])
        return [t.permute(0, 3, 1, 2) for t in encs + [g]]

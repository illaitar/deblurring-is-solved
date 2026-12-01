"""The encoder of VRT (its first half): SpyNet flows, the input warping and conv_first, and stages 1 to 4 (features at
1, 1/2, 1/4 and 1/8 of the frame size). The full network (net.py, VRT) subclasses it, so the weights keep the authors'
names (spynet.*, conv_first.*, stage1.* ... stage4.*)."""
import torch
import torch.nn as nn

from .blocks.flow import flow_warp
from .blocks.spynet import SpyNet
from .blocks.stage import Stage

RESHAPES = ['none', 'down', 'down', 'down', 'up', 'up', 'up']
SCALES = [1, 2, 4, 8, 4, 2, 1]


def make_stage(i, img_size, window_size, depths, embed_dims, num_heads, mul_attn_ratio, mlp_ratio, qkv_bias, qk_scale,
               norm_layer, pa_frames, deformable_groups):
    """Stage i (0-based) of stages 1 to 7, as the authors' VRT.__init__ builds it (drop_path 0: inference)."""
    return Stage(in_dim=embed_dims[i - 1], dim=embed_dims[i],
                 input_resolution=(img_size[0], img_size[1] // SCALES[i], img_size[2] // SCALES[i]),
                 depth=depths[i], num_heads=num_heads[i], mul_attn_ratio=mul_attn_ratio, window_size=window_size,
                 mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop_path=0., norm_layer=norm_layer,
                 pa_frames=pa_frames, deformable_groups=deformable_groups, reshape=RESHAPES[i],
                 max_residue_magnitude=10 / SCALES[i])


class VRTEncoder(nn.Module):
    """forward(x (b, t, 3, h, w) in [0, 1], h and w multiples of 8) -> [x1, x2, x3, x4], (b, 96, t, h / s, w / s) for
    s = 1, 2, 4, 8: the outputs of stages 1 to 4. Defaults: the video deblurring configuration of the authors
    (main_test_vrt.py, tasks 005/006/007)."""

    def __init__(self, in_chans=3, img_size=(6, 192, 192), window_size=(6, 8, 8),
                 depths=(8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4), embed_dims=(96, 96, 96, 96, 96, 96, 96, 120, 120, 120, 120),
                 num_heads=(6,) * 11, mul_attn_ratio=0.75, mlp_ratio=2., qkv_bias=True, qk_scale=None,
                 pa_frames=2, deformable_groups=16, **_):
        super().__init__()
        if pa_frames != 2:
            raise ValueError("dbis VRT: only pa_frames = 2 (the deblurring checkpoints)")
        self.in_chans, self.pa_frames = in_chans, pa_frames
        img_size, window_size = list(img_size), list(window_size)
        depths, embed_dims, num_heads = list(depths), list(embed_dims), list(num_heads)
        self.conv_first = nn.Conv3d(in_chans * (1 + 2 * 4), embed_dims[0], kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.spynet = SpyNet(None, [2, 3, 4, 5])
        self._stage_args = (img_size, window_size, depths, embed_dims, num_heads, mul_attn_ratio, mlp_ratio, qkv_bias,
                            qk_scale, nn.LayerNorm, pa_frames, deformable_groups)
        for i in range(4):
            setattr(self, f'stage{i + 1}', make_stage(i, *self._stage_args))
        self.feature_info = [{"num_chs": embed_dims[i], "reduction": SCALES[i], "module": f"stage{i + 1}"}
                             for i in range(4)]

    # ---- the authors' VRT methods (pa_frames = 2)
    def get_flows(self, x):
        return self.get_flow_2frames(x)

    def get_flow_2frames(self, x):
        '''Get flow between frames t and t+1 from x.'''
        b, n, c, h, w = x.size()
        x_1 = x[:, :-1, :, :, :].reshape(-1, c, h, w)
        x_2 = x[:, 1:, :, :, :].reshape(-1, c, h, w)
        flows_backward = self.spynet(x_1, x_2)
        flows_backward = [flow.view(b, n-1, 2, h // (2 ** i), w // (2 ** i)) for flow, i in
                          zip(flows_backward, range(4))]
        flows_forward = self.spynet(x_2, x_1)
        flows_forward = [flow.view(b, n-1, 2, h // (2 ** i), w // (2 ** i)) for flow, i in
                         zip(flows_forward, range(4))]
        return flows_backward, flows_forward

    def get_aligned_image_2frames(self, x, flows_backward, flows_forward):
        '''Parallel feature warping for 2 frames.'''
        n = x.size(1)
        x_backward = [torch.zeros_like(x[:, -1, ...]).repeat(1, 4, 1, 1)]
        for i in range(n - 1, 0, -1):
            x_i = x[:, i, ...]
            flow = flows_backward[:, i - 1, ...]
            x_backward.insert(0, flow_warp(x_i, flow.permute(0, 2, 3, 1), 'nearest4'))
        x_forward = [torch.zeros_like(x[:, 0, ...]).repeat(1, 4, 1, 1)]
        for i in range(0, n - 1):
            x_i = x[:, i, ...]
            flow = flows_forward[:, i, ...]
            x_forward.append(flow_warp(x_i, flow.permute(0, 2, 3, 1), 'nearest4'))
        return [torch.stack(x_backward, 1), torch.stack(x_forward, 1)]

    def embed(self, x):
        """x (b, t, 3, h, w) -> conv_first features (b, 96, t, h, w) and the flows."""
        flows_backward, flows_forward = self.get_flows(x)
        x_backward, x_forward = self.get_aligned_image_2frames(x, flows_backward[0], flows_forward[0])
        x = torch.cat([x, x_backward, x_forward], 2)
        return self.conv_first(x.transpose(1, 2)), flows_backward, flows_forward

    def encode(self, x, flows_backward, flows_forward):
        x1 = self.stage1(x, flows_backward[0::4], flows_forward[0::4])
        x2 = self.stage2(x1, flows_backward[1::4], flows_forward[1::4])
        x3 = self.stage3(x2, flows_backward[2::4], flows_forward[2::4])
        x4 = self.stage4(x3, flows_backward[3::4], flows_forward[3::4])
        return [x1, x2, x3, x4]

    def forward(self, x):
        return self.encode(*self.embed(x))

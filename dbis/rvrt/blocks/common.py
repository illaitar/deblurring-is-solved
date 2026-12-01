"""Small parts shared by the RVRT blocks: a parameter-free Permute (stands where the authors use einops Rearrange, so
the indices of every nn.Sequential and hence the weight names stay theirs), flow_warp, make_layer and Mlp."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Permute(nn.Module):
    """einops Rearrange of a 5-D tensor by a fixed permutation, e.g. 'n d c h w -> n c d h w' = Permute(0, 2, 1, 3, 4)."""

    def __init__(self, *dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


ND_C = (0, 2, 1, 3, 4)       # 'n d c h w <-> n c d h w'
TO_LAST = (0, 1, 3, 4, 2)    # 'n d c h w -> n d h w c' (also 'n c d h w -> n d h w c' is (0, 2, 3, 4, 1))
FROM_LAST = (0, 1, 4, 2, 3)  # 'n d h w c -> n d c h w'


def flow_warp(x, flow, interp_mode="bilinear", padding_mode="zeros", align_corners=True):
    """x (n, c, h, w) warped by flow (n, h, w, 2), as the authors' flow_warp (network_rvrt.py)."""
    n, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h, dtype=x.dtype, device=x.device),
                                    torch.arange(0, w, dtype=x.dtype, device=x.device), indexing="ij")
    grid = torch.stack((grid_x, grid_y), 2).float()
    vgrid = grid + flow
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    vgrid_scaled = torch.stack((vgrid_x, vgrid_y), dim=3)
    return F.grid_sample(x, vgrid_scaled, mode=interp_mode, padding_mode=padding_mode, align_corners=align_corners)


def make_layer(block, num_blocks, **kwarg):
    return nn.Sequential(*[block(**kwarg) for _ in range(num_blocks)])


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

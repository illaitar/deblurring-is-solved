"""flow_warp: warp a feature map with an optical flow (mmedit.models.common.flow_warp)."""
import torch
import torch.nn.functional as F


def flow_warp(x, flow, interpolation="bilinear", padding_mode="zeros", align_corners=True):
    """x (n, c, h, w), flow (n, h, w, 2) in pixels (x, y) -> x sampled at grid + flow."""
    if x.size()[-2:] != flow.size()[1:3]:
        raise ValueError(f"The spatial sizes of input ({x.size()[-2:]}) and flow ({flow.size()[1:3]}) are not the same.")
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h, device=x.device), torch.arange(0, w, device=x.device),
                                    indexing="ij")
    grid = torch.stack((grid_x, grid_y), 2).type_as(x)
    grid_flow = grid + flow
    grid_flow_x = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    grid_flow_y = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    grid_flow = torch.stack((grid_flow_x, grid_flow_y), dim=3)
    return F.grid_sample(x, grid_flow, mode=interpolation, padding_mode=padding_mode, align_corners=align_corners)

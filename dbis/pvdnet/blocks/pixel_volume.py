"""The pixel volume of PVDNet (the authors' models/pixel_volume.py get_pixel_volume): for every pixel, the 5x5 gray
values of the previous restored frame around the position the flow points to (integer part of the flow, truncated
toward zero), shifted and masked at the borders exactly as the authors do. The nearest-neighbour grid_sample at integer
positions of the authors is an index gather here (the same values)."""
import torch
import torch.nn.functional as F


def _gray(x):
    return (0.2989 * x[:, 0] + 0.5870 * x[:, 1] + 0.1140 * x[:, 2])[:, :, :, None]     # (b, h, w, 1)


def pixel_volume(img, flow, pad, ksize=5):
    """img (previous restored), flow (b, 2, h, w), pad (current blurry frame) -> (b, ksize^2, h, w)."""
    b, _, H, W = img.shape
    hk = ksize // 2
    gy, gx = torch.meshgrid(torch.arange(H, device=flow.device, dtype=torch.float32),
                            torch.arange(W, device=flow.device, dtype=torch.float32), indexing="ij")
    x = gx[None] + flow[:, 0]
    y = gy[None] + flow[:, 1]
    xi, yi = x.to(torch.int32), y.to(torch.int32)
    img_gray, pad_gray = _gray(img), _gray(pad)
    flat = img_gray.reshape(b, H * W)
    out = []
    for i in range(-hk, hk + 1):
        for j in range(-hk, hk + 1):
            x0_, y0_ = xi + i, yi + j
            x0, y0 = x0_.clamp(0, W - 1), y0_.clamp(0, H - 1)
            Ia = torch.gather(flat, 1, (y0.long() * W + x0.long()).reshape(b, -1)).view(b, H, W, 1)
            mask_x = torch.lt(x0_, 1.0).float() + torch.gt(x0_, W - 2).float()
            mask_y = torch.lt(y0_, 1.0).float() + torch.gt(y0_, H - 2).float()
            mask = torch.gt(mask_x + mask_y, 0).float()
            mask = F.pad(mask, (hk, hk, hk, hk, 0, 0))[:, hk - j:hk - j + H, hk - i:hk - i + W]
            Ia = F.pad(Ia, (0, 0, hk, hk, hk, hk, 0, 0))[:, hk - j:hk - j + H, hk - i:hk - i + W, :]
            Ia = Ia * (1 - mask[..., None]) + pad_gray * mask[..., None]
            out.append(Ia)
    return torch.cat(out, 3).permute(0, 3, 1, 2)

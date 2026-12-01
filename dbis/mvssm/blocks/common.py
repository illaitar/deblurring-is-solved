"""Small parts of MVSSM (basicsr/archs/components.py of the authors): flow warping, the Haar transform HWT, the
channel LayerNorm, residual blocks, pixel-(un)shuffle resampling."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def flow_warp(x, flow, padding_mode="zeros"):
    """x (n, c, h, w), flow (n, h, w, 2) in pixels -> x sampled at grid + flow (bilinear, align_corners=True)."""
    _, _, h, w = x.shape
    gy, gx = torch.meshgrid(torch.arange(0, h, device=flow.device), torch.arange(0, w, device=flow.device),
                            indexing="ij")
    grid = torch.stack((gx, gy), 2).type_as(x)
    g = grid + flow
    gfx = 2.0 * g[:, :, :, 0] / max(w - 1, 1) - 1.0
    gfy = 2.0 * g[:, :, :, 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(x, torch.stack((gfx, gfy), dim=3), mode="bilinear", padding_mode=padding_mode,
                         align_corners=True)


class HWT(nn.Module):
    """Haar wavelet split (stride-2 grouped conv / 4) and its inverse (transposed conv). haar_weights is the authors'
    fixed parameter (kept, as stored in the checkpoint)."""

    def __init__(self, channel_in):
        super().__init__()
        self.channel_in = channel_in
        self.haar_weights = nn.Parameter(self.fixed_weights(channel_in), requires_grad=False)

    @staticmethod
    def fixed_weights(channel_in):
        w = torch.ones(4, 1, 2, 2)
        w[1, 0, 0, 1] = -1
        w[1, 0, 1, 1] = -1
        w[2, 0, 1, 0] = -1
        w[2, 0, 1, 1] = -1
        w[3, 0, 1, 0] = -1
        w[3, 0, 0, 1] = -1
        return torch.cat([w] * channel_in, 0)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """dbisf weight files leave the fixed Haar filters out (rounding would change them): rebuilt here if absent."""
        if prefix + "haar_weights" not in state_dict:
            ref = next((t for t in state_dict.values() if isinstance(t, torch.Tensor)), None)
            w = self.fixed_weights(self.channel_in)
            state_dict[prefix + "haar_weights"] = w if ref is None else w.to(device=ref.device, dtype=ref.dtype)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, x, rev=False):
        c = self.channel_in
        n, _, h, w = x.shape
        if not rev:
            out = F.conv2d(x, self.haar_weights, bias=None, stride=2, groups=c) / 4.0
            out = out.reshape(n, c, 4, h // 2, w // 2).transpose(1, 2).reshape(n, c * 4, h // 2, w // 2)
            return out[:, :c], out[:, c:c * 4]
        out = x.reshape(n, 4, c, h, w).transpose(1, 2).reshape(n, c * 4, h, w)
        return F.conv_transpose2d(out, self.haar_weights, bias=None, stride=2, groups=c)


class WithBiasLayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    """Over channels of (n, c, h, w) (the authors' to_3d / to_4d around WithBias_LayerNorm)."""

    def __init__(self, dim):
        super().__init__()
        self.body = WithBiasLayerNorm(dim)

    def forward(self, x):
        n, c, h, w = x.shape
        y = self.body(x.reshape(n, c, h * w).transpose(1, 2))
        return y.transpose(1, 2).reshape(n, c, h, w)


class ResBlock(nn.Module):
    """conv3 - LeakyReLU(0.1) - conv3 + x (components.ResBlock)."""

    def __init__(self, channels):
        super().__init__()
        self.conv_in = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv_out = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.LeakyReLU(inplace=True, negative_slope=0.1)

    def forward(self, x):
        return self.conv_out(self.act(self.conv_in(x))) + x


class DownSampling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels * 4, out_channels, 1)
        self.down = nn.PixelUnshuffle(2)

    def forward(self, x):
        return self.conv(self.down(x))


class UpSampling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 4, 1)
        self.down = nn.PixelShuffle(2)

    def forward(self, x):
        return self.down(self.conv(x))


def conv_tframes(conv3d, x):
    """A Conv3d applied to (B, T, C, H, W) as the authors' rearrange 'B T C H W -> B C T H W' -> conv -> back.
    Conv3d with a temporal kernel of 1 runs `chunk` frames at a time (the same 2-D conv on every frame; the benchmark
    adapter does the same, NB_MVSSM_TCHUNK=4, to stay below cuDNN's 32-bit index limit at 720p)."""
    y = x.permute(0, 2, 1, 3, 4)
    if conv3d.kernel_size[0] == 1 and y.shape[2] > 4:
        outs = [conv3d(y[:, :, a:a + 4].contiguous()) for a in range(0, y.shape[2], 4)]
        y = torch.cat(outs, 2)
    else:
        y = conv3d(y)
    return y.permute(0, 2, 1, 3, 4)

"""The motion-aware Mamba U-Net of MVSSM (components.py: GDFN, MSS2D, MMamba, MambaBlock, MambaLayer). The scan
direction of every frame follows the angle of its mean flow (four sectors of [0, 180]; angles in (180, 360) match no
sector and give zero scans, as in the released code)."""
import torch
import torch.nn as nn

from .common import DownSampling, LayerNorm, ResBlock, UpSampling, conv_tframes, flow_warp
from .ss2d import SS2D, diagonal_index


class GDFN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = int(channels * 2.66)
        self.conv_in = nn.Conv3d(channels, hidden * 2, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.conv_out = nn.Conv3d(hidden, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.dconv1 = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.dconv2 = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.flow_conv = nn.Conv2d(4, hidden, 1)

    def forward(self, x, forward_flow, backward_flow):
        B, T = x.shape[:2]
        x = conv_tframes(self.conv_in, x).flatten(0, 1)
        x1, x2 = torch.chunk(x, 2, dim=1)
        x1 = x1 * torch.sigmoid(self.flow_conv(torch.cat((forward_flow, backward_flow), dim=1)))
        x = self.act(self.dconv1(x1)) * self.dconv2(x2)
        return conv_tframes(self.conv_out, x.view(B, T, *x.shape[1:]))


def _masks(angles):
    return ((0 <= angles) & (angles < 22.5) | (157.5 < angles) & (angles <= 180),
            (22.5 <= angles) & (angles < 67.5), (67.5 <= angles) & (angles < 112.5),
            (112.5 <= angles) & (angles <= 157.5))


class MSS2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv_in = nn.Conv3d(channels, channels * 2, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.conv_out = nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0))
        self.dconv = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2)
        self.fusion_conv = nn.Conv2d(channels * 2, channels, 3, padding=1)
        self.act = nn.GELU()
        self.MSS2D1 = SS2D(channels)
        self.MSS2D2 = SS2D(channels)
        self.out_norm = nn.LayerNorm(channels)

    @staticmethod
    def scan(x, angles):
        B, C, H, W = x.shape
        m0, m22, m67, m112 = _masks(angles)
        order, _ = diagonal_index(H, W, x.device)
        f1 = torch.zeros(B, C, H * W, device=x.device, dtype=x.dtype)
        f2 = torch.zeros(B, C, H * W, device=x.device, dtype=x.dtype)
        if m0.any():
            i = m0.nonzero().squeeze(1)
            f1[i] = x[i].reshape(-1, C, H * W)
            f2[i] = torch.flip(x[i], [-2, -1]).reshape(-1, C, H * W)
        if m22.any():
            i = m22.nonzero().squeeze(1)
            f1[i] = x[i].reshape(-1, C, H * W)[:, :, order]
            f2[i] = torch.flip(x[i], [-2, -1]).reshape(-1, C, H * W)[:, :, order]
        if m67.any():
            i = m67.nonzero().squeeze(1)
            t = x[i].transpose(-2, -1).reshape(-1, C, H * W)
            f1[i] = t
            f2[i] = torch.flip(t, dims=[-1])
        if m112.any():
            i = m112.nonzero().squeeze(1)
            f1[i] = torch.flip(x[i], dims=[-1]).reshape(-1, C, H * W)[:, :, order]
            f2[i] = torch.flip(torch.flip(x[i], [-2, -1]), [-1]).reshape(-1, C, H * W)[:, :, order]
        return f1, f2

    @staticmethod
    def scan_reverse(x1, x2, angles, size):
        B, C, L = x1.shape
        H, W = size
        m0, m22, m67, m112 = _masks(angles)
        _, inv = diagonal_index(H, W, x1.device)
        r1 = torch.zeros(B, C, H, W, device=x1.device, dtype=x1.dtype)
        r2 = torch.zeros(B, C, H, W, device=x1.device, dtype=x1.dtype)
        if m0.any():
            i = m0.nonzero().squeeze(1)
            r1[i] = x1[i].reshape(-1, C, H, W)
            r2[i] = torch.flip(x2[i].reshape(-1, C, H, W), dims=[-2, -1])
        if m22.any():
            i = m22.nonzero().squeeze(1)
            # the released code flips the last two dims of the (1, n, C, L) sequence, i.e. channels and positions
            # (not H and W); kept, the weights were trained with it
            r1[i] = x1[i][:, :, inv].reshape(-1, C, H, W)
            r2[i] = torch.flip(x2[i][:, :, inv], [-2, -1]).reshape(-1, C, H, W)
        if m67.any():
            i = m67.nonzero().squeeze(1)
            r1[i] = x1[i].reshape(-1, C, W, H).transpose(-2, -1)
            r2[i] = torch.flip(x2[i], dims=[-1]).reshape(-1, C, W, H).transpose(-2, -1)
        if m112.any():
            i = m112.nonzero().squeeze(1)
            # as released: flips of the (1, n, C, L) sequence (positions for r1, channels for r2)
            r1[i] = torch.flip(x1[i][:, :, inv], dims=[-1]).reshape(-1, C, H, W)
            r2[i] = torch.flip(x2[i][:, :, inv], [-2]).reshape(-1, C, H, W)
        return r1, r2

    def forward(self, x, angles):
        B, T, C, H, W = x.shape
        x = self.dconv(conv_tframes(self.conv_in, x).flatten(0, 1))
        x1, x2 = x.chunk(2, dim=1)
        x11, x12 = self.scan(x, angles)
        x11, x12 = self.scan_reverse(self.MSS2D1(x11), self.MSS2D2(x12), angles, (H, W))
        x1 = self.fusion_conv(x11 + x12)
        n = x1.shape[0]
        x1 = self.out_norm(x1.reshape(n, C, H * W).transpose(1, 2)).transpose(1, 2).reshape(n, C, H, W)
        x = x1 * self.act(x2)
        return conv_tframes(self.conv_out, x.view(B, T, C, H, W))


class MMamba(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 1)
        self.conv2 = nn.Conv2d(channels, channels, 1)
        self.conv3 = nn.Conv2d(channels * 3, channels, 1)
        self.resconv = ResBlock(channels)
        self.MSS2D = MSS2D(channels)

    def forward(self, x, forward_flow, backward_flow, angles):
        B, T = x.shape[:2]
        xf = torch.roll(x, shifts=[1], dims=[1])
        xb = torch.roll(x, shifts=[-1], dims=[1])
        xf[:, 0] = 0.0
        xb[:, -1] = 0.0
        wf = self.conv1(flow_warp(xf.flatten(0, 1), backward_flow.permute(0, 2, 3, 1)))
        wb = self.conv2(flow_warp(xb.flatten(0, 1), forward_flow.permute(0, 2, 3, 1)))
        y = self.resconv(self.conv3(torch.cat((wf, x.flatten(0, 1), wb), dim=1)))
        return self.MSS2D(y.view(B, T, *y.shape[1:]), angles)


class MambaBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = LayerNorm(channels)
        self.mamba = MMamba(channels)
        self.ffn = GDFN(channels)

    def forward(self, x, forward_flow, backward_flow, angles):
        B, T = x.shape[:2]
        res = x.flatten(0, 1)
        x = self.norm(res)
        x = self.mamba(x.view(B, T, *x.shape[1:]), forward_flow, backward_flow, angles)
        x = x + res.view(x.shape)        # (the authors add a (B T) tensor to a B T one: equal for B = 1)
        res = x
        y = self.norm(x.flatten(0, 1))
        return self.ffn(y.view(x.shape), forward_flow, backward_flow) + res


class MambaLayer(nn.Module):
    """Encoder (mamba_blocks[0] blocks at 1/4), down to 1/8, latent (mamba_blocks[1] blocks, 2x channels), up,
    decoder; flows 1 at 1/4, flows 2 at 1/8 (shift=False, ffn GDFN as built by MVSSM)."""

    def __init__(self, channels, mamba_blocks):
        super().__init__()
        self.Encoder = nn.Sequential(*[MambaBlock(channels) for _ in range(mamba_blocks[0])])
        self.latent = nn.Sequential(*[MambaBlock(channels * 2) for _ in range(mamba_blocks[1])])
        self.Decoder = nn.Sequential(*[MambaBlock(channels) for _ in range(mamba_blocks[0])])
        self.down = DownSampling(channels, channels * 2)
        self.up = UpSampling(channels * 2, channels)
        self.resconv = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, x, ff1, bf1, ff2, bf2, angles):
        B, T = x.shape[:2]
        res = x
        for blk in self.Encoder:
            x = blk(x, ff1, bf1, angles)
        res1 = x
        x = self.down(x.flatten(0, 1))
        x = x.view(B, T, *x.shape[1:])
        for blk in self.latent:
            x = blk(x, ff2, bf2, angles)
        x = self.resconv(torch.cat((self.up(x.flatten(0, 1)), res1.flatten(0, 1)), dim=1))
        x = x.view(B, T, *x.shape[1:])
        for blk in self.Decoder:
            x = blk(x, ff1, bf1, angles)
        return x + res

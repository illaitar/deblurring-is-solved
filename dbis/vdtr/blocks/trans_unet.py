"""The per-frame transformer U-Net of VDTR (the authors' model/trans_unet.py): encoder / decoder stages of windowed
attention layers (every second one shifted), additive skips and multi-scale fusion."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .local_transformer import Downsample, LocalAttnLayer, Upsample


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, inner_channels, down_times=4, patch_size=4, num_layers=12, num_heads=3, dropout=0.0,
                 **_):
        super().__init__()
        self.down_times = down_times
        if down_times > 1:
            self.downsample = Downsample(in_channels, inner_channels, down_times)
        self.attn_layers = nn.Sequential(*[LocalAttnLayer(inner_channels, patch_size, num_heads, dropout,
                                                          shift_size=0 if i % 2 == 0 else patch_size // 2)
                                           for i in range(num_layers)])

    def forward(self, x):
        if self.down_times > 1:
            x = self.downsample(x)
        return self.attn_layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, inner_channels, up_times=4, patch_size=4, num_layers=12, num_heads=3, dropout=0.0,
                 **_):
        super().__init__()
        self.upsample = Upsample(in_channels, inner_channels, up_times)
        self.attn_layers = nn.Sequential(*[LocalAttnLayer(inner_channels, patch_size, num_heads, dropout,
                                                          shift_size=0 if i % 2 == 0 else patch_size // 2)
                                           for i in range(num_layers)])

    def forward(self, x, encoded_feats=None):
        f = self.upsample(x)
        if encoded_feats is not None:
            f = f + encoded_feats                       # fusion "add"
        return self.attn_layers(f)


class TransUnet(nn.Module):
    def __init__(self, in_channels, patch_size=4, num_encoder_layers=(1, 1, 1), num_decoder_layers=(1, 1), num_heads=3,
                 dropout=0.0, ms_fuse=False):
        super().__init__()
        self.ms_fuse = ms_fuse
        if ms_fuse:
            self.ms_fusion_linear = nn.Conv2d(3 * in_channels, in_channels, 1)
        self.num_stages = len(num_encoder_layers)
        self.encoder_stages = nn.ModuleList([EncoderBlock(in_channels, in_channels, 1 if i == 0 else 2, patch_size,
                                                          num_encoder_layers[i], num_heads, dropout)
                                             for i in range(self.num_stages)])
        self.decoder_stages = nn.ModuleList([DecoderBlock(in_channels, in_channels, 2, 4, num_decoder_layers[i],
                                                          num_heads, dropout) for i in range(self.num_stages - 1)])

    def forward(self, x):
        enc = []
        for i in range(self.num_stages):
            enc.append(self.encoder_stages[i](x if i == 0 else enc[-1]))
        dec = [enc[-1]]
        for i in range(self.num_stages - 1):
            dec.append(self.decoder_stages[i](dec[-1], enc[-i - 2]))
        if self.ms_fuse:
            dec = [F.interpolate(d, x.shape[-2:], mode="bilinear") for d in dec]
            return self.ms_fusion_linear(torch.cat(dec, dim=1))
        return dec[-1]

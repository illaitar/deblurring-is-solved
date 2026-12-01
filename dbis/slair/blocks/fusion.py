"""High-frequency fusion of encoder features into the decoder (vavae/SFT_RRDB.py: Fuse_sft_block_RRDB, ResBlock)."""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, cin, cout=None):
        super().__init__()
        cout = cin if cout is None else cout
        self.norm1 = nn.GroupNorm(32, cin, eps=1e-6, affine=True)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.conv_out = nn.Conv2d(cin, cout, 1, 1, 0) if cin != cout else None

    def forward(self, x_in):
        x = self.norm1(x_in)
        x = self.conv1(x * torch.sigmoid(x))
        if self.conv_out is not None:
            x_in = self.conv_out(x_in)
        return x + x_in


class Fuse_sft_block_RRDB(nn.Module):
    def __init__(self, in_ch, out_ch, layer, num_block=1):
        super().__init__()
        ratio = 1 if layer == 0 else (2 if layer <= 1 else 4)
        self.enc_denoise = nn.Sequential(nn.Conv2d(in_ch, in_ch, 3, 1, 1), nn.GroupNorm(32, in_ch, eps=1e-6), nn.SiLU(),
                                         nn.Conv2d(in_ch, in_ch, 3, 1, 1))
        self.conv = nn.Sequential(nn.Conv2d(in_ch, in_ch // ratio, 5, 1, 2), nn.LeakyReLU(0.2),
                                  nn.Conv2d(in_ch // ratio, in_ch, 3, 1, 1))
        self.norm = nn.GroupNorm(32, in_ch, eps=1e-6, affine=False)
        self.enc_gate = nn.Sequential(nn.Conv2d(in_ch * 2, in_ch, 1), nn.SiLU(), nn.Conv2d(in_ch, in_ch, 1), nn.Sigmoid())
        self.cross_attention = nn.Sequential(nn.Conv2d(in_ch * 2, in_ch, 1), nn.GroupNorm(32, in_ch, eps=1e-6), nn.SiLU(),
                                             nn.Conv2d(in_ch, in_ch, 3, 1, 1), nn.GroupNorm(32, in_ch, eps=1e-6),
                                             nn.Sigmoid())
        self.adaln_proj = nn.Sequential(nn.Conv2d(in_ch * 2, in_ch, 1), nn.SiLU(), nn.Conv2d(in_ch, in_ch * 2, 1))
        self.encode_enc_1 = ResBlock(2 * in_ch, in_ch)
        self.encode_enc_3 = ResBlock(in_ch, out_ch)

    def forward(self, enc_feat, dec_feat, w=1.0):
        t = self.conv(self.enc_denoise(enc_feat))
        gated = t * self.enc_gate(torch.cat([t, dec_feat], dim=1))
        amap = self.cross_attention(torch.cat([gated, dec_feat], dim=1))
        attended = gated * amap
        dec_enh = dec_feat * (1.0 + (1.0 - amap) * 0.3)
        gamma, beta = self.adaln_proj(torch.cat([attended, dec_enh], dim=1)).chunk(2, dim=1)
        mod = self.norm(attended) * (1 + gamma) + beta
        out = self.encode_enc_3(self.encode_enc_1(torch.cat([mod, dec_enh], dim=1)))
        return w * out + dec_feat

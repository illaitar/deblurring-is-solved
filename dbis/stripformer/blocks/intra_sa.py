"""Intra-strip attention (Intra_SA): half of the channels attend along each row, the other half along each column."""
import torch
import torch.nn as nn

from .attention import PEG, Attention, Mlp, channel_norm, ffn_peg


class Intra_SA(nn.Module):  # noqa: N801  (the class and weight names of the authors)
    def __init__(self, dim, head_num):
        super().__init__()
        self.hidden_size = dim // 2
        self.head_num = head_num
        self.attention_norm = nn.LayerNorm(dim)
        self.conv_input = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.qkv_local_h = nn.Linear(self.hidden_size, self.hidden_size * 3)
        self.qkv_local_v = nn.Linear(self.hidden_size, self.hidden_size * 3)
        self.fuse_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = Mlp(dim)
        self.attn = Attention(head_num=head_num)
        self.PEG = PEG(dim)

    def forward(self, x):
        h = x
        b, c, hh, ww = x.size()
        xh, xv = torch.chunk(self.conv_input(channel_norm(self.attention_norm, x)), 2, dim=1)
        fh = xh.permute(0, 2, 3, 1).contiguous().view(b * hh, ww, c // 2)      # rows: B*H sequences of W tokens
        fv = xv.permute(0, 3, 2, 1).contiguous().view(b * ww, hh, c // 2)      # columns: B*W sequences of H tokens
        qh, kh, vh = torch.chunk(self.qkv_local_h(fh), 3, dim=2)
        qv, kv, vv = torch.chunk(self.qkv_local_v(fv), 3, dim=2)
        if hh == ww:                                   # the authors batch both directions when they have equal length
            o = torch.chunk(self.attn(torch.cat((qh, qv)), torch.cat((kh, kv)), torch.cat((vh, vv))), 2, dim=0)
            oh, ov = o[0], o[1]
        else:
            oh, ov = self.attn(qh, kh, vh), self.attn(qv, kv, vv)
        oh = oh.view(b, hh, ww, c // 2).permute(0, 3, 1, 2).contiguous()
        ov = ov.view(b, ww, hh, c // 2).permute(0, 3, 2, 1).contiguous()
        return ffn_peg(self, self.fuse_out(torch.cat((oh, ov), dim=1)), h)

"""Inter-strip attention (Inter_SA): each row (half of the channels) and each column (the other half) is one token."""
import torch
import torch.nn as nn

from .attention import PEG, Attention, Mlp, channel_norm, ffn_peg


class Inter_SA(nn.Module):  # noqa: N801  (the class and weight names of the authors)
    def __init__(self, dim, head_num):
        super().__init__()
        self.hidden_size = dim
        self.head_num = head_num
        self.attention_norm = nn.LayerNorm(dim)
        self.conv_input = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.conv_h = nn.Conv2d(dim // 2, 3 * (dim // 2), kernel_size=1, padding=0)
        self.conv_v = nn.Conv2d(dim // 2, 3 * (dim // 2), kernel_size=1, padding=0)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = Mlp(dim)
        self.fuse_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.attn = Attention(head_num=head_num)
        self.PEG = PEG(dim)

    def forward(self, x):
        h = x
        b, c, hh, ww = x.size()
        xh, xv = torch.chunk(self.conv_input(channel_norm(self.attention_norm, x)), 2, dim=1)
        gh = torch.cat(torch.chunk(self.conv_h(xh), 3, dim=1), dim=0)
        gv = torch.cat(torch.chunk(self.conv_v(xv), 3, dim=1), dim=0)
        qh, kh, vh = torch.chunk(gh.permute(0, 2, 1, 3).contiguous().view(3 * b, hh, -1), 3, dim=0)
        qv, kv, vv = torch.chunk(gv.permute(0, 3, 1, 2).contiguous().view(3 * b, ww, -1), 3, dim=0)
        if hh == ww:
            o = torch.chunk(self.attn(torch.cat((qh, qv)), torch.cat((kh, kv)), torch.cat((vh, vv))), 2, dim=0)
            oh, ov = o[0], o[1]
        else:
            oh, ov = self.attn(qh, kh, vh), self.attn(qv, kv, vv)
        oh = oh.view(b, hh, c // 2, ww).permute(0, 2, 1, 3).contiguous()
        ov = ov.view(b, ww, c // 2, hh).permute(0, 2, 3, 1).contiguous()
        return ffn_peg(self, self.fuse_out(torch.cat((oh, ov), dim=1)), h)

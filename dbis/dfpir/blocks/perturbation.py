"""The Degradation-Guided Perturbation Block of DFPIR (Tian et al., CVPR 2025): text-guided channel shuffle
(ch_shuffle_high_text) and top-90 % masked cross attention (Topm_CrossAttention_Restormer). Names as the authors'."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .restormer import FeedForward, LayerNorm, heads_split


class Topm_CrossAttention_Restormer(nn.Module):
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.kv = nn.Conv2d(dim, dim * 2, 1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, 3, 1, 1, groups=dim * 2, bias=bias)
        self.q = nn.Conv2d(dim, dim, 1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        self.attn4 = nn.Parameter(torch.empty(1))

    def forward(self, x_q, x_kv):
        b, c, h, w = x_q.shape
        q = heads_split(self.q_dwconv(self.q(x_q)), self.num_heads)
        k, v = (heads_split(t, self.num_heads) for t in self.kv_dwconv(self.kv(x_kv)).chunk(2, dim=1))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        cc = q.shape[2]
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        index = torch.topk(attn, k=int(cc * 9 / 10), dim=-1, largest=True)[1]
        mask = torch.zeros_like(attn).scatter_(-1, index, 1.)
        attn = torch.where(mask > 0, attn, torch.full_like(attn, float("-inf"))).softmax(dim=-1)
        out = (attn @ v) * self.attn4
        return self.project_out(out.reshape(b, c, h, w))


class ch_shuffle_high_text(nn.Module):
    """Channels of a 1x1 expansion picked and ordered by the top-k of the projected text code, then cross attention
    with the unshuffled features as keys / values and a GDFN."""

    def __init__(self, ch_dim, num_heads, ffn_expansion_factor=2.66, bias=False, lin_ch=512):
        super().__init__()
        self.dim = ch_dim
        self.linear_layer1 = nn.Linear(lin_ch, lin_ch)
        self.linear_layer3 = nn.Linear(lin_ch, 2 * ch_dim)
        self.conv1x1 = nn.Conv2d(ch_dim, 2 * ch_dim, 1)
        self.conv_out = nn.Conv2d(2 * ch_dim, ch_dim, 1)
        self.norm1 = LayerNorm(ch_dim)
        self.norm2 = LayerNorm(ch_dim)
        self.norm3 = LayerNorm(ch_dim)
        self.select_attn = Topm_CrossAttention_Restormer(ch_dim, num_heads, bias=False)
        self.ffn = FeedForward(ch_dim, ffn_expansion_factor, bias)

    def forward(self, x, text_code):
        b = x.shape[0]
        t = self.linear_layer3(self.linear_layer1(text_code))
        idx = torch.topk(t, k=2 * self.dim)[1]
        if idx.shape[0] != b:
            idx = idx.expand(b, -1)
        shuffled = self.conv1x1(x)[torch.arange(b, device=x.device).unsqueeze(1), idx]
        att = self.select_attn(self.norm1(self.conv_out(shuffled)), self.norm2(x))
        return att + self.ffn(self.norm3(att))

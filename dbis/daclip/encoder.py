"""The encoder of DA-CLIP's ConditionalUNet: input conv, time and degradation-prompt embeddings and the four down
stages. The full network (net.py, DACLIP) subclasses it, so the weights keep the authors' names (init_conv, time_mlp,
prompt, text_mlp, prompt_mlp, downs)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.spatial_transformer import SpatialTransformer
from .blocks.unet_parts import (Downsample, LinearAttention, PreNorm, ResBlock, Residual, SinusoidalPosEmb,
                                default_conv)


class DACLIPEncoder(nn.Module):
    """encode(xt, cond, t, text_context, image_context) -> (skips, bottom, t_emb, x_init, (H, W)).
    forward(x [B, 3, H, W] in [0, 1]) runs it as a plain feature extractor: xt = cond = x, t = 1, no CLIP context, and
    returns the eight skip features plus the input of the middle block (reductions 1, 1, 2, 2, 4, 4, 8, 8, 8)."""

    def __init__(self, in_nc=3, nf=64, ch_mult=(1, 2, 4, 8), context_dim=512, **_):
        super().__init__()
        self.depth = len(ch_mult)
        time_dim = nf * 4
        self.init_conv = default_conv(in_nc * 2, nf, 7)
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(nf), nn.Linear(nf, time_dim), nn.GELU(),
                                      nn.Linear(time_dim, time_dim))
        self.prompt = nn.Parameter(torch.empty(1, time_dim))
        self.text_mlp = nn.Sequential(nn.Linear(context_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.prompt_mlp = nn.Linear(time_dim, time_dim)
        self.downs = nn.ModuleList()
        m = [1] + list(ch_mult)
        info = []
        for i in range(self.depth):
            di, do = nf * m[i], nf * m[i + 1]
            att = LinearAttention(di) if i < 3 else SpatialTransformer(di, di // 32, 32, depth=1,
                                                                        context_dim=context_dim)
            self.downs.append(nn.ModuleList([
                ResBlock(di, di, time_dim), ResBlock(di, di, time_dim), Residual(PreNorm(di, att)),
                Downsample(di, do) if i != self.depth - 1 else default_conv(di, do)]))
            info += [{"num_chs": di, "reduction": 2 ** i, "module": f"downs.{i}.0"},
                     {"num_chs": di, "reduction": 2 ** i, "module": f"downs.{i}.2"}]
        info.append({"num_chs": nf * m[-1], "reduction": 2 ** (self.depth - 1), "module": f"downs.{self.depth - 1}.3"})
        self.feature_info = info
        self.mult = 2 ** self.depth

    def encode(self, xt, cond, time, text_context=None, image_context=None):
        if isinstance(time, (int, float)):
            time = torch.tensor([time]).to(xt.device)
        x = torch.cat([xt - cond, cond], dim=1)
        H, W = x.shape[2:]
        x = F.pad(x, (0, (self.mult - W % self.mult) % self.mult, 0, (self.mult - H % self.mult) % self.mult),
                  "reflect")
        x = self.init_conv(x)
        x_ = x.clone()
        t = self.time_mlp(time)
        if text_context is not None:
            p = torch.softmax(self.text_mlp(text_context), dim=1) * self.prompt
            t = t + self.prompt_mlp(p)
        if image_context is not None:
            image_context = image_context.unsqueeze(1)
        h = []
        for b1, b2, attn, down in self.downs:
            x = b1(x, t)
            h.append(x)
            x = b2(x, t)
            x = attn(x, context=image_context)
            h.append(x)
            x = down(x)
        return h, x, t, x_, image_context, (H, W)

    def forward(self, x):
        h, bottom, *_ = self.encode(x, x, 1.0)
        return h + [bottom]

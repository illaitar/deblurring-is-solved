"""The image side of DA-CLIP (open_clip fork of the authors, open_clip/transformer.py and daclip_model.py): the CLIP
ViT-B/32 visual tower and its controller copy (ControlTransformer), whose zero-initialised linear outputs are added to
the frozen tower's layers in reverse order. Module and weight names follow the authors."""
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.LayerNorm):
    """open_clip LayerNorm: casts back to the input dtype (matters under autocast)."""

    def forward(self, x):
        t = x.dtype
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps).to(t)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4.0):
        super().__init__()
        self.ln_1 = LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads)
        self.ln_2 = LayerNorm(d)
        w = int(d * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d, w)), ("gelu", nn.GELU()),
                                              ("c_proj", nn.Linear(w, d))]))

    def forward(self, x):
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False, attn_mask=None)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.width, self.layers = width, layers
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x, control=None):
        for r in self.resblocks:
            x = r(x)
            if control is not None:
                x += control.pop()
        return x


class ControlTransformer(nn.Module):
    """Wraps a Transformer (weights under .transformer) and returns the outputs of its zero modules per layer."""

    def __init__(self, width, layers, heads):
        super().__init__()
        self.transformer = Transformer(width, layers, heads)
        self.zero_modules = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])

    def forward(self, x):
        hiddens = []
        for z, r in zip(self.zero_modules, self.transformer.resblocks):
            x = r(x)
            hiddens.append(z(x))
        return x, hiddens


class VisionTransformer(nn.Module):
    """ViT-B/32 visual tower: 224 input, patch 32, width 768, 12 layers, 12 heads, output 512."""

    def __init__(self, image_size=224, patch_size=32, width=768, layers=12, heads=12, output_dim=512, control=False):
        super().__init__()
        g = image_size // patch_size
        self.conv1 = nn.Conv2d(3, width, patch_size, patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.positional_embedding = nn.Parameter(torch.empty(g * g + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = (ControlTransformer if control else Transformer)(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(torch.empty(width, output_dim))
        self.control = control

    def forward(self, x, control=None):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype,
                                                                      device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        if self.control:
            x, hiddens = self.transformer(x)
        else:
            x = self.transformer(x, control=control)
        x = x.permute(1, 0, 2)
        pooled = self.ln_post(x[:, 0]) @ self.proj
        return (pooled, hiddens) if self.control else pooled

"""The encoder of ProRes: patch embedding (16x16), segment token, absolute position embedding (224-pretrain, bicubic
to the token grid), 24 ViT-L blocks; the outputs of blocks 6, 12, 18 and 24 after the shared final LayerNorm. The full
network (net.py) subclasses it, so its weights keep the authors' names (patch_embed.proj, segment_token_x, pos_embed,
blocks.N, norm)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.vit_block import Block


class PatchEmbed(nn.Module):
    def __init__(self, patch, in_chans, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, dim, patch, patch)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


def get_abs_pos(abs_pos, hw):
    """Position embedding without its cls entry, bicubic to the token grid: [1, h, w, C]."""
    h, w = hw
    abs_pos = abs_pos[:, 1:]
    size = int(math.sqrt(abs_pos.shape[1]))
    if size != h or size != w:
        return F.interpolate(abs_pos.reshape(1, size, size, -1).permute(0, 3, 1, 2), size=(h, w), mode="bicubic",
                             align_corners=False).permute(0, 2, 3, 1)
    return abs_pos.reshape(1, h, w, -1)


class ProResEncoder(nn.Module):
    """forward(x [B, 3, 448, 448], already normalised and prompted) -> four [B, 28, 28, 1024] token maps (1/16)."""
    out_indices = (5, 11, 17, 23)

    def __init__(self, img_size=448, patch_size=16, embed_dim=1024, depth=24, num_heads=16, pretrain_img_size=224,
                 **_):
        super().__init__()
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(patch_size, 3, embed_dim)
        self.segment_token_x = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (pretrain_img_size // patch_size) ** 2 + 1, embed_dim))
        g = img_size // patch_size
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, 4.0, (g, g)) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.feature_info = [{"num_chs": embed_dim, "reduction": patch_size, "module": f"blocks.{i}"}
                             for i in self.out_indices]

    def encode(self, x):
        x = self.patch_embed(x)
        x = x + self.segment_token_x
        x = x + get_abs_pos(self.pos_embed, (x.shape[1], x.shape[2]))
        out = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.out_indices:
                out.append(self.norm(x))
        return out

    def forward(self, x):
        return self.encode(x)

"""DINOv2 ViT-g/14 with SwiGLU (facebook/dinov2-giant) as Hugging Face transformers 4.48 runs it (Dinov2Model,
sdpa attention), in plain PyTorch, with the weight names of the HF checkpoint (embeddings.*, encoder.layer.N.*,
layernorm.*). The authors load it in float16; the module is built in float16 here too.
forward(pixel_values, upto) returns the hidden states 0..upto (0: the embeddings, i: the output of layer i - 1), the
`hidden_states` tuple of HF without the layers that are not needed."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbeddings(nn.Module):
    def __init__(self, dim, patch):
        super().__init__()
        self.projection = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x):
        return self.projection(x).flatten(2).transpose(1, 2)


class Embeddings(nn.Module):
    def __init__(self, dim, patch, image_size):
        super().__init__()
        n = (image_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))          # unused at inference, kept for strict loading
        self.patch_embeddings = PatchEmbeddings(dim, patch)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.patch_size = patch

    def interpolate_pos_encoding(self, emb, height, width):
        num_patches, num_pos = emb.shape[1] - 1, self.position_embeddings.shape[1] - 1
        if num_patches == num_pos and height == width:
            return self.position_embeddings
        cls_pos, patch_pos = self.position_embeddings[:, :1], self.position_embeddings[:, 1:]
        dim = emb.shape[-1]
        s = int(num_pos ** 0.5)
        patch_pos = patch_pos.reshape(1, s, s, dim).permute(0, 3, 1, 2)
        dt = patch_pos.dtype
        patch_pos = F.interpolate(patch_pos.to(torch.float32), size=(height // self.patch_size, width // self.patch_size),
                                  mode="bicubic", align_corners=False).to(dtype=dt)
        return torch.cat((cls_pos, patch_pos.permute(0, 2, 3, 1).view(1, -1, dim)), dim=1)

    def forward(self, pixel_values):
        b, _, h, w = pixel_values.shape
        emb = self.patch_embeddings(pixel_values.to(dtype=self.patch_embeddings.projection.weight.dtype))
        emb = torch.cat((self.cls_token.expand(b, -1, -1), emb), dim=1)
        return emb + self.interpolate_pos_encoding(emb, h, w)


class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def _split(self, x):
        return x.view(x.size()[:-1] + (self.heads, self.head_dim)).permute(0, 2, 1, 3)

    def forward(self, x):
        q = self.query(x)
        k, v = self._split(self.key(x)), self._split(self.value(x))
        q = self._split(q)
        ctx = F.scaled_dot_product_attention(q, k, v, None, 0.0, is_causal=False, scale=None)
        ctx = ctx.permute(0, 2, 1, 3).contiguous()
        return ctx.view(ctx.size()[:-2] + (self.heads * self.head_dim,))


class SelfOutput(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dense = nn.Linear(dim, dim)

    def forward(self, x):
        return self.dense(x)


class AttentionBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attention = SelfAttention(dim, heads)
        self.output = SelfOutput(dim)

    def forward(self, x):
        return self.output(self.attention(x))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.lambda1


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, mlp_ratio):
        super().__init__()
        hidden = (int(int(dim * mlp_ratio) * 2 / 3) + 7) // 8 * 8
        self.weights_in = nn.Linear(dim, 2 * hidden)
        self.weights_out = nn.Linear(hidden, dim)

    def forward(self, x):
        x1, x2 = self.weights_in(x).chunk(2, dim=-1)
        return self.weights_out(F.silu(x1) * x2)


class Dinov2Layer(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attention = AttentionBlock(dim, heads)
        self.layer_scale1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = SwiGLUFFN(dim, mlp_ratio)
        self.layer_scale2 = LayerScale(dim)

    def forward(self, x):
        x = self.layer_scale1(self.attention(self.norm1(x))) + x
        return self.layer_scale2(self.mlp(self.norm2(x))) + x


class Encoder(nn.Module):
    def __init__(self, n, dim, heads, mlp_ratio, eps):
        super().__init__()
        self.layer = nn.ModuleList([Dinov2Layer(dim, heads, mlp_ratio, eps) for _ in range(n)])


class Dinov2(nn.Module):
    """ViT-g/14: 40 layers of width 1536, 24 heads, SwiGLU MLP, LayerScale, eps 1e-6, 518 px pretraining grid."""

    def __init__(self, dim=1536, depth=40, heads=24, mlp_ratio=4, patch=14, image_size=518, eps=1e-6):
        super().__init__()
        self.patch_size = patch
        self.embeddings = Embeddings(dim, patch, image_size)
        self.encoder = Encoder(depth, dim, heads, mlp_ratio, eps)
        self.layernorm = nn.LayerNorm(dim, eps=eps)                 # unused (the authors take hidden states)

    def forward(self, pixel_values, upto):
        hs = [self.embeddings(pixel_values)]
        for layer in self.encoder.layer[:upto]:
            hs.append(layer(hs[-1]))
        return hs


def grid_shape(n, h, w):
    """The authors' reshape_features (ram/utils/dino_feature_extractor.py): token count n of an h x w input -> (gh, gw)."""
    ar = w / h
    gh = int(math.sqrt(n / ar))
    gw = int(n / gh)
    if ar > 1:
        if gh * gw > n:
            gh -= 1
            gw = n // gh
        if gh * gw < n:
            gh += 1
            gw = n // gh
    else:
        if gh * gw > n:
            gw -= 1
            gh = n // gw
        if gh * gw < n:
            gw += 1
            gh = n // gw
    assert gh * gw == n, f"Dimensions mismatch: {gh}*{gw} != {n}"
    return gh, gw

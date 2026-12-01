"""The degradation extractor of VLU-Net: the image tower of open_clip ViT-B-32 (the authors' fork, nn.GELU, no layer
scale) and the 3-layer adapter of net/clip.py (CLIP_Adapted_ImageEncoder), with the 224 CLIP view the benchmark uses
(Resize 224 bicubic with antialias, CenterCrop 224, OpenAI normalisation of the [0, 1] tensor). Weight names as in the
checkpoint under model_degradation.ad_imageEncoder (the text tower is not needed at test time and is dropped)."""
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def clip_view(x, size=224):
    """x [B, 3, H, W] in [0, 1] -> the normalised 224 x 224 view (torchvision Resize(224, bicubic) + CenterCrop)."""
    h, w = x.shape[-2:]
    if h <= w:
        nh, nw = size, int(size * w / h)
    else:
        nh, nw = int(size * h / w), size
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    top, left = int(round((nh - size) / 2.0)), int(round((nw - size) / 2.0))
    x = x[..., top:top + size, left:left + size]
    mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


class LayerNorm(nn.LayerNorm):
    """open_clip's LayerNorm: the result cast back to the input dtype."""

    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps).to(x.dtype)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, mlp_ratio=4.0):
        super().__init__()
        self.ln_1 = LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_2 = LayerNorm(d_model)
        w = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d_model, w)), ("gelu", nn.GELU()),
                                              ("c_proj", nn.Linear(w, d_model))]))

    def forward(self, x):                      # x [L, N, D]
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.resblocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x):
        for r in self.resblocks:
            x = r(x)
        return x


class VisionTransformer(nn.Module):
    def __init__(self, image_size=224, patch_size=32, width=768, layers=12, heads=12, output_dim=512):
        super().__init__()
        grid = image_size // patch_size
        self.conv1 = nn.Conv2d(3, width, patch_size, patch_size, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.positional_embedding = nn.Parameter(torch.empty(grid * grid + 1, width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(torch.empty(width, output_dim))

    def forward(self, x):
        x = self.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype,
                                                                     device=x.device), x], dim=1)
        x = self.ln_pre(x + self.positional_embedding.to(x.dtype))
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        return self.ln_post(x[:, 0]) @ self.proj


class CLIPImage(nn.Module):
    """Holds the image tower under the name the checkpoint uses (clip_model.visual)."""

    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer()

    def encode_image(self, x):
        return self.visual(x)


class AdaptedImageEncoder(nn.Module):
    """CLIP_Adapted_ImageEncoder: CLIP image features -> Linear/LayerNorm/GELU adapter (512-d degradation vector)."""

    def __init__(self):
        super().__init__()
        self.clip_model = CLIPImage()
        self.adapter = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(),
                                     nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(),
                                     nn.Linear(512, 512), nn.LayerNorm(512))

    def forward(self, image):
        return self.adapter(self.clip_model.encode_image(image))


class DegradationExtractor(nn.Module):
    """DA_adapter at test time: get_image_features of the CLIP view of each frame."""

    def __init__(self):
        super().__init__()
        self.ad_imageEncoder = AdaptedImageEncoder()

    def forward(self, x):                      # x [B, 3, H, W] in [0, 1] (the padded frame, as the benchmark)
        return self.ad_imageEncoder(clip_view(x))

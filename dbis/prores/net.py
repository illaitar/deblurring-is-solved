"""The full network of ProRes: ProRes (the ViT-L encoder of encoder.py, then the pixel decoder; restore() of
dbis/restore.py) and fold() (the authors' checkpoint + task prompt -> the state dict of ProRes). See __init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.layernorm2d import LayerNorm2D
from .blocks.pil_resize import pil_bicubic_resize
from .encoder import ProResEncoder


class ProRes(Restorer, ProResEncoder):
    """uip_vit_large_patch16_input448x448_win_dec64_8glb_sl1 of the authors (ViT-L/16 at 448x448, decoder dim 64).
    The authors' window_block_indexes is a tuple of lists, so `i in window_block_indexes` is never true and all 24
    blocks use global attention with 55-entry relative position tables; this port builds exactly that.

    forward(x [B, 3, H, W] in [0, 1]) runs the authors' test (demo/ours_inference_deblur_v2.py, as the benchmark
    adapter): 8-bit rounding, Pillow bicubic resize to 448x448 (bit exact, blocks/pil_resize.py), ImageNet
    normalisation in float64, + the learned task prompt (buffer `prompt`, deblur.npy), the network, de-normalisation,
    bicubic interpolation back to H x W, clip to [0, 1]."""
    kind = "image"
    train_checkpoint = ("Block",)

    def __init__(self, img_size=448, patch_size=16, embed_dim=1024, depth=24, num_heads=16, decoder_embed_dim=64,
                 **kw):
        super().__init__(img_size, patch_size, embed_dim, depth, num_heads, **kw)
        self.img_size = img_size
        self.decoder_embed_dim = decoder_embed_dim
        self.decoder_embed = nn.Linear(embed_dim * 4, patch_size ** 2 * decoder_embed_dim)
        self.decoder_pred = nn.Sequential(
            nn.Conv2d(decoder_embed_dim, decoder_embed_dim, 3, padding=1),
            LayerNorm2D(decoder_embed_dim),
            nn.GELU(),
            nn.Conv2d(decoder_embed_dim, 3, 1),
        )
        self.register_buffer("prompt", torch.zeros(img_size, img_size, 3))          # HWC, float32 as the authors cast it
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]), persistent=False)

    def decode(self, feats):
        x = self.decoder_embed(torch.cat(feats, dim=-1))
        p = self.patch_size
        b, h, w = x.shape[:3]
        x = x.reshape(b, h, w, p, p, self.decoder_embed_dim).permute(0, 5, 1, 3, 2, 4).reshape(b, -1, h * p, w * p)
        return self.decoder_pred(x)

    def net(self, xin):
        """xin [B, 3, 448, 448] normalised + prompted -> [B, 3, 448, 448] normalised prediction."""
        return self.decode(self.encode(xin))

    def forward(self, x):
        h0, w0 = x.shape[-2:]
        with torch.autocast(x.device.type, enabled=False):
            a = torch.floor(x.float().clamp(0, 1) * 255.0 + 0.5)                  # astype(uint8) of the adapter
            a = pil_bicubic_resize(a, self.img_size) / 255.0
            m, s = self.mean.double().view(1, 3, 1, 1), self.std.double().view(1, 3, 1, 1)
            xin = ((a - m) / s + self.prompt.double().permute(2, 0, 1)[None]).float()
        y = self.net(xin)
        y = y * self.std.view(1, 3, 1, 1) + self.mean.view(1, 3, 1, 1)
        y = F.interpolate(y, size=[h0, w0], mode="bicubic")
        return y.clamp(0, 1)


def fold(sd, prompt):
    """The authors' state dict (key "model" of checkpoint-49.pth) and the task prompt (np.load of
    datasets/low_level/deblur.npy, [448, 448, 3]) -> the state dict of ProRes. No arithmetic: the names are the same."""
    out = {k: v.float().contiguous() for k, v in sd.items()}
    out["prompt"] = torch.as_tensor(prompt).float().contiguous()
    return out

"""The full network of RAM++: RAMPlus (RestormerRFR of the authors with its frozen DINOv2-giant branch; restore() of
dbis/restore.py) and fold() (the authors' checkpoint + the DINOv2 checkpoint -> the state dict of RAMPlus).
See dbis/ram/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.dino_fusion import DinoFeatureFusion, DinoRestoreFeatureFusion, DRAdaptation
from .blocks.dino_preprocess import dino_pixel_values
from .blocks.dinov2 import Dinov2, grid_shape
from .blocks.restormer import TransformerBlock, Upsample
from .encoder import RAMPlusEncoder, _level

MEAN = (0.485, 0.456, 0.406)       # options/RAM_Plus/5task/5task_benchmark.yaml, val.normalize (ImageNet)
STD = (0.229, 0.224, 0.225)
DINO_LAYERS = (7, 15, 20, 22, 33, 39)  # hidden states taken: shallow 1/2, mid 1/2, deep 1/2 (dino_feature_extractor.py)


class RAMPlus(Restorer, RAMPlusEncoder):
    """RAM++ (5-task all-in-one model, RestormerRFR.pth): a Restormer U-Net (dim 48, blocks 4, 6, 6, 8, refinement 4)
    whose decoder takes in features of six layers of a frozen DINOv2 ViT-g/14 (float16, as the authors run it).
    forward(x) takes [B, 3, H, W] in [0, 1], any H, W: replicate-padded to a multiple of 16 (the benchmark adapter),
    ImageNet-normalised, restored, de-normalised, cropped back. DINOv2 sees the frame resized (Pillow bicubic, uint8, as
    transformers' BitImageProcessor does it) to a patch grid of H/8 x W/8. Defaults of restore: the whole frame, one
    frame per call, fp16 autocast (the precision of the benchmark run; DINOv2 is float16 in either precision)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock", "Dinov2Layer")

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias", dino_dim=1536):
        super().__init__(dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.dr_adaptation1 = DRAdaptation(dino_dim, dim)
        self.dr_adaptation2 = DRAdaptation(dino_dim, dim)
        self.dr_adaptation3 = DRAdaptation(dino_dim, dim)
        self.dr_fusion1 = DinoRestoreFeatureFusion(dim * 8, bias)
        self.dr_fusion2 = DinoRestoreFeatureFusion(dim * 4, bias)
        self.dr_fusion3 = DinoRestoreFeatureFusion(dim * 2, bias)
        self.up_4_3_dino1 = Upsample(dim * 8)
        self.up_4_3_dino2 = Upsample(dim * 8)
        self.up_3_2_dino = Upsample(dim * 4)
        self.dino_fusion_shallow = DinoFeatureFusion(dino_dim)
        self.dino_fusion_mid = DinoFeatureFusion(dino_dim)
        self.dino_fusion_deep = DinoFeatureFusion(dino_dim)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = _level(num_blocks[2], dim * 4, heads[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = _level(num_blocks[1], dim * 2, heads[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = _level(num_blocks[0], dim * 2, heads[0], *a)
        self.refinement = _level(num_refinement_blocks, dim * 2, heads[0], *a)
        self.output = nn.Conv2d(dim * 2, 3, kernel_size=3, stride=1, padding=1, bias=bias)
        self.dino = Dinov2(dim=dino_dim).half()

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16")

    # ------------------------------------------------------------ DINOv2 branch (ram/utils/dino_feature_extractor.py)
    @torch.no_grad()
    def dino_features(self, xn):
        """xn: the normalised frame [B, 3, H, W] -> the six DINOv2 maps [B, 1536, H/8, W/8] (float32)."""
        dev = xn.device
        den = xn * torch.tensor(STD, device=dev).view(1, 3, 1, 1) + torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
        den = self.check_image_size(den)
        th, tw = (den.shape[2] // 8) * 14, (den.shape[3] // 8) * 14
        pv = dino_pixel_values(den, min(th, tw))
        hs = self.dino(pv, max(DINO_LAYERS))
        h, w = pv.shape[-2:]
        out = []
        for i in DINO_LAYERS:
            f = hs[i][:, 1:, :]
            b, n, c = f.shape
            gh, gw = grid_shape(n, h, w)
            out.append(f.reshape(b, gh, gw, c).permute(0, 3, 1, 2).float())
        return out

    def restore_normalized(self, xn, feats):
        """RestormerRFR.forward: xn normalised [B, 3, H, W], feats from dino_features -> normalised output."""
        h, w = xn.shape[-2:]
        s1, s2, m1, m2, d1, d2 = feats
        e1, e2, e3, latent = self.encode(self.check_image_size(xn))
        shallow = self.dr_adaptation1(self.dino_fusion_shallow(s1, s2))
        mid = self.dr_adaptation2(self.dino_fusion_mid(m1, m2))
        deep = self.dr_adaptation3(self.dino_fusion_deep(d1, d2))
        latent = self.dr_fusion1(deep, latent)
        shallow = self.up_4_3_dino1(shallow)
        mid = self.up_4_3_dino2(mid)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(latent), e3], 1)))
        d3 = self.dr_fusion2(mid, d3)
        shallow = self.up_3_2_dino(shallow)
        d2_ = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d2_ = self.dr_fusion3(shallow, d2_)
        d1_ = self.decoder_level1(torch.cat([self.up2_1(d2_), e1], 1))
        return self.output(self.refinement(d1_))[:, :, :h, :w]

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate") if (h % 16 or w % 16) else x
        m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        xn = (xp - m) / s
        y = self.restore_normalized(xn, self.dino_features(xn)) * s + m
        return y[..., :h, :w]


def fold(sd, dino_sd):
    """sd: key "params" of ram_plus/5task/RestormerRFR.pth; dino_sd: model.safetensors of facebook/dinov2-giant (HF).
    The Restormer weights are kept as they are (float32); DINOv2 goes under "dino." in float16, the dtype the authors
    load it in (AutoModel.from_pretrained(torch_dtype=float16))."""
    out = {k: v.float().contiguous() for k, v in sd.items()}
    for k, v in dino_sd.items():
        k = k[len("dinov2."):] if k.startswith("dinov2.") else k
        out["dino." + k] = v.half().contiguous()
    return out

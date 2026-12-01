"""DFPIR (Tian, Liao, Liu, Li, Ren, "Degradation-Aware Feature Perturbation for All-in-One Image Restoration",
CVPR 2025) for inference: dbis-DFPIR.

Architecture and weights by the authors: https://github.com/TxpHome/DFPIR, commit
b9ba223d655d2c174507c83527ba3958dfb90f7d. The repository states NO license (no LICENSE file, none in the README):
all rights reserved by the authors; redistribution of the weights is not granted. The Restormer parts follow
Restormer (Zamir et al., CVPR 2022, https://github.com/swz30/Restormer, ACADEMIC PUBLIC LICENSE, non-commercial).
This package is a re-implementation in plain PyTorch.

The released 5-degradation checkpoint (DFPIR-5D, trained on a mix: noise, rain, haze, GoPro blur, low light) is
text-conditioned; for deblurring the authors feed the CLIP ViT-B/32 (OpenAI) embedding of
"Blur degradation with motion blur". That embedding is a constant here: the buffer `text_code` (text_code_deblur.pt,
computed with the benchmark's fp16 CLIP as test_5D_DFPIR.py does), added to the weights by fold().

Layout:
  net.py        DFPIR (restore()), fold()
  encoder.py    DFPIREncoder: patch embedding, encoder levels 1-3 and the latent blocks (1, 1/2, 1/4, 1/8)
  blocks/       restormer.py (LayerNorm, GDFN, MDTA, TransformerBlock, down/up), perturbation.py (the DGPB:
                text-guided channel shuffle + top-90 % masked cross attention)
"""
from .encoder import DFPIREncoder
from .net import DFPIR, fold

ENCODER = "DFPIREncoder"
ENCODER_PREFIX = ""
__all__ = ["DFPIR", "DFPIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

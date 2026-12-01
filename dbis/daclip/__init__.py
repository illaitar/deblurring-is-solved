"""DA-CLIP (Luo, Gustafsson, Zhao, Sjolund, Schon, "Controlling Vision-Language Models for Multi-Task Image
Restoration", ICLR 2024) for inference: dbis-DA-CLIP, the universal (10-degradation, "mix" training) model.

Architecture and weights by the authors: https://github.com/Algolzw/daclip-uir (commit
c2cc14146faac85680b4cb39ece4ef9e2a7c7c24), MIT License, Copyright (c) 2023 Ziwei Luo. The image towers come from
open_clip (https://github.com/mlfoundations/open_clip, MIT License, Copyright (c) 2012-2021 Gabriel Ilharco, Mitchell
Wortsman, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, John Miller, Hongseok Namkoong, Hannaneh
Hajishirzi, Ali Farhadi, Ludwig Schmidt) and OpenAI CLIP (MIT); the SpatialTransformer from latent diffusion (MIT).
Weights: HF weblzw/daclip-uir-ViT-B-32-irsde (universal-ir.pth + daclip_ViT-B-32.pt). This package is a
re-implementation in plain PyTorch.

The model: DA-CLIP's controller ViT predicts a degradation embedding and steers the frozen CLIP ViT-B/32, whose image
embedding enters the cross-attention of the ConditionalUNet; the degradation embedding becomes a prompt added to the
time embedding. Restoration is IR-SDE (mean-reverting SDE towards the degraded frame) with 100 posterior sampling steps.
The output is stochastic: restore() reseeds torch with 0 before every frame (the benchmark preset), so it reproduces
the leaderboard row. PIL's bicubic resize of the CLIP input is reproduced in integer arithmetic (blocks/pil_resize.py).

Layout:
  net.py        DACLIP (restore()), fold(universal-ir.pth, daclip_ViT-B-32.pt) -> its state dict
  encoder.py    DACLIPEncoder: init conv, time / prompt embeddings, the four down stages of the ConditionalUNet
  blocks/       unet_parts.py, spatial_transformer.py, clip_vit.py, pil_resize.py, irsde.py
"""
from .encoder import DACLIPEncoder
from .net import DACLIP, fold

ENCODER = "DACLIPEncoder"
ENCODER_PREFIX = ""
__all__ = ["DACLIP", "DACLIPEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

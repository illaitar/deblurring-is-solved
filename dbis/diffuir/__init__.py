"""DiffUIR (Zheng et al., "Selective Hourglass Mapping for Universal Image Restoration Based on Diffusion Model",
CVPR 2024) for inference: dbis-DiffUIR-L.

Architecture and weights by the authors: https://github.com/iSEE-Laboratory/DiffUIR (commit
c71437ce86ad1b098aa9be4678dc82e8b99649df), MIT License, Copyright (c) 2024 iSEE. This package is a re-implementation
in plain PyTorch (no einops, no accelerate).

dbis-DiffUIR-L gives the outputs of the authors' ResidualDiffusion + UnetRes (src/model.py, test.py) with model-300.pt
(EMA weights, 64-1248, trained on the authors' all-in-one mix): objective pred_res, 3 DDIM steps with eta 0,
sum_scale 0.01, delta_end 1.8e-3, noise seeded with 10 before every frame, as the benchmark adapter (nb_aio.py) runs it.

Layout:
  net.py        DiffUIR: the U-Net decoder and the sampler (forward), fold()
  encoder.py    DiffUIREncoder: init conv, time MLP, the four down stages; schedule() (the coefficient tables)
  blocks/       resnet.py (weight-standardised conv, Block, ResnetBlock, time embedding, samplers),
                attention.py (LayerNorm, PreNorm, Residual, LinearAttention, Attention)
"""
from .encoder import DiffUIREncoder
from .net import DiffUIR, fold

ENCODER = "DiffUIREncoder"
ENCODER_PREFIX = ""
__all__ = ["DiffUIR", "DiffUIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

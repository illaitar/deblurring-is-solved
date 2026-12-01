"""RAM++ (Zhang, Qin, Guo, Zhang, Xue, Cheng, Li, "RAM++: Robust Representation Learning via Adaptive Mask for
All-in-One Image Restoration", arXiv 2509.12039, 2025) for inference: dbis-RAMPlusPlus.

Architecture and weights by the authors: https://github.com/Dragonisss/RAM (commit
41de43cb6a6299d16ff5a0bf58d60913e45ef728), checkpoint ram_plus/5task/RestormerRFR.pth from
https://huggingface.co/233zzl/RAM_plus_plus. License of the code and weights: Pi-Lab License 1.0, Copyright 2024
Pi-Lab, NON-COMMERCIAL use only (redistribution and use for non-commercial purposes, with the copyright notice kept).
The frozen feature branch is DINOv2 ViT-g/14 (Oquab et al., "DINOv2: Learning Robust Visual Features without
Supervision", TMLR 2024), weights facebook/dinov2-giant from Hugging Face, Apache License 2.0, Copyright Meta Platforms.
This package is a re-implementation in plain PyTorch (no transformers, einops or Pillow).

dbis-RAMPlusPlus gives the outputs of the authors' RestormerRFR with their DinoFeatureModule as the benchmark adapter
runs them (eval/adapters/nb_aio.py, b_ramplus): replicate pad to 16, ImageNet normalisation of the input, DINOv2 (float16)
on the frame resized so that its patch grid is H/8 x W/8, hidden states 7, 15, 20, 22, 33, 39 into the decoder,
de-normalised output. The DINOv2 input repeats transformers' slow BitImageProcessor: uint8 truncation and Pillow's
fixed-point bicubic resize (blocks/dino_preprocess.py, integer arithmetic, bit for bit).

Layout (the same for every method of dbis):
  net.py        the full network: RAMPlus (restore()), fold() (RestormerRFR.pth + DINOv2 -> the state dict of RAMPlus)
  encoder.py    RAMPlusEncoder: patch embedding, the three encoder levels and the latent blocks (1, 1/2, 1/4, 1/8)
  blocks/       restormer.py (MDTA, GDFN, transformer block, resizing), dino_fusion.py (gate, adapter, fusion),
                dinov2.py (the ViT-g/14), dino_preprocess.py (the processor and Pillow's bicubic resize)
"""
from .encoder import RAMPlusEncoder
from .net import RAMPlus, fold

ENCODER = "RAMPlusEncoder"
ENCODER_PREFIX = ""
__all__ = ["RAMPlus", "RAMPlusEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

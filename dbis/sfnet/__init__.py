"""SFNet (Cui et al., "Selective Frequency Network for Image Restoration", ICLR 2023) for inference: dbis-SFNet,
dbis-SFNetTLC and their fast versions dbisf-SFNet, dbisf-SFNetTLC.

Architecture and weights by the authors: https://github.com/c-yn/SFNet (commit 7792478ee36d089b746bfb01458ff594bc9be89a),
MIT License, Copyright (c) 2023 Yuning Cui. The local mean window (AvgPool2d) is borrowed by the authors from TLC
("Improving image restoration by revisiting global information aggregation", Chu et al., ECCV 2022). This package is a
re-implementation in plain PyTorch (no einops), the motion deblurring network of Motion_deblurring/models. The Triton
3x3 conv of dbisf (blocks/triton_conv.py, triton_gelu.py) is ours, copied from dbisf-ChaIR.

dbis-SFNet: global pooling (the authors' mode "train"); dbis-SFNetTLC: the authors' test mode for GOPRO
(AvgPool2d(base_size=80) local windows). Same checkpoint GOPRO.pkl. Default precision fp16, as the benchmark rows.
dbisf-*: SFNet(fast=True), the same network and state dict through blocks/fast.py (see there), weights stored qc64.

Layout:
  net.py        SFNet (restore()), fold()
  encoder.py    SFNetEncoder: input pyramid, feat_extract, FAM/SCM and the three encoder stages (1, 1/2, 1/4)
  blocks/       layers.py (BasicConv, Gap, Patch_ap, dynamic_filter, SFconv, ResBlock, the TLC window mean),
                stages.py (EBlock, DBlock, SCM, FAM), fast.py (the dbisf inference path), triton_conv.py, triton_gelu.py
"""
from .encoder import SFNetEncoder
from .net import SFNet, fold

ENCODER = "SFNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["SFNet", "SFNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

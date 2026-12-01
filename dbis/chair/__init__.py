"""ChaIR (Cui and Knoll, "Exploring the potential of channel interactions for image restoration",
Knowledge-Based Systems 2023) for inference: dbis-ChaIR and dbisf-ChaIR (ChaIR(fast=True): the same weights through
blocks/fast.py, Triton convs / depthwise conv with fused GELU and residual, weights stored qc64).

Architecture and weights by the authors: https://github.com/c-yn/ChaIR (commit 313d3ce78a43a8c2a0ada9079559250f53fef62c),
MIT License, Copyright (c) 2023 Yuning Cui. This package is a re-implementation in plain PyTorch of
Motion_Deblurring/models/ChaIR.py and layers.py with the authors' module names, so the checkpoint loads unchanged.

Preset of the leaderboard row: whole frame, replicate pad to a multiple of 4 (the authors' eval.py pads with reflect:
ChaIR(pad_mode="reflect")), fp16 autocast, output = the full-resolution head (outputs[2]).

Layout: net.py (ChaIR, fold), encoder.py (ChaIREncoder), blocks/ (conv, channel_attention, sfconv, resblock, scm; dbisf:
fast, triton_conv, triton_dw, triton_gelu).
"""
from .encoder import ChaIREncoder
from .net import ChaIR, fold

ENCODER = "ChaIREncoder"
ENCODER_PREFIX = ""
__all__ = ["ChaIR", "ChaIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

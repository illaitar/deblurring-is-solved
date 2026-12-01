"""ConvIR (Cui, Ren, Cao, Knoll, "Revitalizing Convolutional Network for Image Restoration", IEEE TPAMI 2024) for
inference: dbis-ConvIR-L (GoPro) and dbis-ConvIR-L-RSBlur (RSBlur).

Architecture and weights by the authors: https://github.com/c-yn/ConvIR (commit
05dcbffa2047fab79a7fe238fd52615ca31a33d5), MIT License, Copyright (c) 2024 Yuning Cui:

  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
  documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
  rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
  permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
  notice and this permission notice shall be included in all copies or substantial portions of the Software.
  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.

This package is a re-implementation in plain PyTorch with the authors' module and weight names
(Motion_Deblurring/models/ConvIR.py, layers.py).

Layout:
  net.py        ConvIR (restore()), fold() (checkpoint -> state dict: the same tensors)
  encoder.py    ConvIREncoder: input pyramid, SCMs, FAMs, the three EBlocks (features at 1, 1/2, 1/4)
  blocks/       layers.py (BasicConv, ResBlock, DeepPoolLayer and its dynamic filters), stages.py (EBlock, DBlock,
                SCM, FAM)
"""
from .encoder import ConvIREncoder
from .net import ConvIR, fold

ENCODER = "ConvIREncoder"
ENCODER_PREFIX = ""
__all__ = ["ConvIR", "ConvIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

"""IRNeXt (Cui, Ren, Knoll, "IRNeXt: Rethinking Convolutional Network Design for Image Restoration", ICML 2023) for
inference: dbis-IRNeXt (num_res 14, gopro14.pkl, the code default) and dbis-IRNeXt-N16 (num_res 16, gopro.pkl), and their
fast versions dbisf-IRNeXt and dbisf-IRNeXt-N16 (IRNeXt(fast=True): blocks/fast.py, Triton convs, qc32 weights).

Architecture and weights by the authors: https://github.com/c-yn/IRNeXt (commit 3504754da5c672fbee7c27743d992548ecb1ade5),
MIT License, Copyright (c) 2023 Yuning Cui. The AvgPool2d window mean in the dynamic filter is borrowed by the authors
from TLC (Chu et al., "Improving image restoration by revisiting global information aggregation", ECCV 2022).
This package is a re-implementation in plain PyTorch with the authors' weight names; fold() is the identity.

Benchmark preset (eval/adapters/nb_freqtrans.py): whole frame, batch 1, replicate pad to a multiple of 32 (the authors'
eval.py pads with reflect: pad="reflect"), the last of the three outputs, fp16 autocast.

Layout:
  net.py        IRNeXt (restore()), fold()
  encoder.py    IRNeXtEncoder: SCMs, FAMs, the feat_extract convs and the three encoder stages (features at 1, 1/2, 1/4)
  blocks/       conv.py (BasicConv), resblock.py (ResBlock, Stage = EBlock/DBlock), deeppool.py (DeepPoolLayer,
                dynamic_filter, window mean), scm.py (SCM, FAM), fast.py (the dbisf forward and its prepared weights),
                triton_conv.py (3x3 conv with bias, GELU and residual in one Triton kernel; needs triton, else cuDNN)
"""
from .encoder import IRNeXtEncoder
from .net import IRNeXt, fold

ENCODER = "IRNeXtEncoder"
ENCODER_PREFIX = ""
__all__ = ["IRNeXt", "IRNeXtEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

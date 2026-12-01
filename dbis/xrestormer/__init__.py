"""X-Restormer (Chen, Gu, Liu, Liu, Zhou, Dong, "A Comparative Study of Image Restoration Networks for General Backbone
Network Design", ECCV 2024, arXiv 2310.11881) for inference: dbis-X-Restormer, the authors' deblurring (GoPro) model.

Credits and licenses
  X-Restormer  https://github.com/Andrew0613/X-Restormer (commit e096da6), MIT License (the repository's LICENSE,
               "Copyright (c) 2021 Xintao Wang and BasicSR-examples contributors", carried over from the
               BasicSR-examples template). Architecture (xrestormer/archs/xrestormer_arch.py), the test configuration
               (options/test/003_xrestormer_deblur.yml) and the weights (Deblurring/net_g_latest.pth) are theirs.
This package is a re-implementation in plain PyTorch (no einops, no basicsr, no torchstat).

What differs from the authors' code, none of it changing the computation: the einops rearranges are written as
reshapes and permutes; the padding to 64 is inside forward (replicate, as the benchmark ran it; pad_mode="reflect" is
the authors' own pre_process). The benchmark ran whole 1280x720 frames with float16 autocast, restore()'s default here.

Layout (the same for every method of dbis):
  net.py        the full network: XRestormer (restore()), fold() (the authors' checkpoint -> the state dict)
  encoder.py    XRestormerEncoder: patch embedding, encoder levels 1-3 and the latent level (1, 1/2, 1/4, 1/8)
  blocks/       transformer.py (LayerNorm, GDFN, channel attention MDTA, overlapping cross-attention OCAB, the block)
"""
from .encoder import XRestormerEncoder
from .net import XRestormer, fold

ENCODER = "XRestormerEncoder"
ENCODER_PREFIX = ""
__all__ = ["XRestormer", "XRestormerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

"""AdaIR (Cui, Zamir, Khan, Knoll, Shah, Khan, "AdaIR: Adaptive All-in-One Image Restoration via Frequency Mining and
Modulation", ICLR 2025, arXiv 2403.14614) for inference: dbis-AdaIR, the all-in-one 5D model (noise, haze, rain,
GoPro blur, low light; checkpoint adair5d.ckpt), run blind on deblurring.

Credits and licenses
  AdaIR  https://github.com/c-yn/AdaIR (commit ccb8b98), MIT License, Copyright (c) 2024 Yuning Cui.
         Architecture (net/model.py, built on Restormer) and the weights are theirs.
This package is a re-implementation in plain PyTorch (no einops): the rearranges are the reshapes they stand for.

Preset (the benchmark adapter nb_aio.py b_adair): whole frame, batch 1, float32, replicate pad to a multiple of 16,
no clamp, no TLC / tiling / self-ensemble. float16 autocast gives NaN (overflow), so fp32 is the default.

Layout:
  net.py        AdaIR (restore()), fold() (Lightning checkpoint -> state dict; only strips the "net." prefix)
  encoder.py    AdaIREncoder: patch embedding, encoder levels 1-3 and the latent level (1, 1/2, 1/4, 1/8)
  blocks/       transformer.py (Restormer LayerNorm, MDTA, GDFN, block, resizers),
                frequency.py (FreModule = AFLB with the FFT band split, FreRefine = FMoM, channel cross attention)
"""
from .encoder import AdaIREncoder
from .net import AdaIR, fold

ENCODER = "AdaIREncoder"
ENCODER_PREFIX = ""
__all__ = ["AdaIR", "AdaIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

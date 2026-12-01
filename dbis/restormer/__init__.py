"""Restormer (Zamir et al., "Restormer: Efficient Transformer for High-Resolution Image Restoration", CVPR 2022)
for inference: dbis-Restormer, dbis-IDBlau-Restormer (+ RealBlur-J / -R), dbis-DCPT-Restormer, and the fast versions
dbisf-Restormer, dbisf-IDBlau-Restormer (Restormer(fast=True): the same weights, blocks/fast.py).

Credits and licenses:
  * Restormer: https://github.com/swz30/Restormer (commit 68dc6ac472db26f16361150cb7a96a1bc87da93f),
    MIT License, Copyright (c) 2022 Syed Waqas Zamir and contributors. Checkpoint motion_deblurring.pth (GoPro).
  * ID-Blau (Wu et al., "ID-Blau: Image Deblurring by Implicit Diffusion-based reBLurring AUgmentation", CVPR 2024):
    https://github.com/plusgood-steven/ID-Blau (commit 414a4a808034b7ed179a5f93d45caa739d54ebeb). The repository states
    NO license. Restormer weights retrained by the ID-Blau authors (GoPro, RealBlur-J, RealBlur-R).
  * DCPT (Hu et al., "Universal Image Restoration Pre-training via Degradation Classification", ICLR 2025):
    https://github.com/MILab-PKU/dcpt (commit edd4c7ac320de52224ef1b8665ecdfb86e3e25dd). The repository states NO
    license. Its Restormer is a variant: BiasFree LayerNorm with eps 1e-6 and ReLU instead of softmax in the attention
    (all-in-one 5-degradation checkpoint dcpt_restormer_5d.pth, key params_ema).
This package is a re-implementation in plain PyTorch with the authors' module and weight names.

Layout:
  net.py        Restormer (restore()), fold()
  encoder.py    RestormerEncoder: patch_embed, encoder levels 1-3, latent (features at 1, 1/2, 1/4, 1/8)
  blocks/       transformer.py (LayerNorm, MDTA, GDFN, TransformerBlock), resize.py (patch embed, down/upsample),
                fast.py (dbisf: the blocks on channels-last token maps, folded LayerNorms, MDTA as one Gram matrix)
"""
from .encoder import RestormerEncoder
from .net import Restormer, fold

ENCODER = "RestormerEncoder"
ENCODER_PREFIX = ""
__all__ = ["Restormer", "RestormerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

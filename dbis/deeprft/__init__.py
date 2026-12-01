"""DeepRFT (Mao et al., "Deep Residual Fourier Transformation for Single Image Deblurring", arXiv 2111.11745v1, 2021):
dbis-DeepRFT-S / dbis-DeepRFT / dbis-DeepRFTPlus (num_res 4 / 8 / 20), whole frame or the authors' 256 windows.

Architecture and weights by the authors: https://github.com/INVOKERer/DeepRFT (commit ab286ca19c33def072882298afaf5265dc99ca1c),
checkpoints DeepRFT-MIMO-v1.zip. License: "ACADEMIC PUBLIC LICENSE" (license.md of the repository): free for
NON-COMMERCIAL use only (academic institutions, teaching, research, non-profit); modification and distribution allowed
under the same license with the license and copyright notice kept; commercial use needs the authors' permission
(mxt_invoker1997@163.com). This package is a re-implementation in plain PyTorch of their inference network
(DeepRFT(inference=True) with DOConv2d_eval) and is distributed under that same license.

dbisf (fast=True, blocks/fast.py, fold_fast()): the same network in float16 channels_last with orthonormal float32 FFTs,
the spectral 1x1 convs as matmuls on the interleaved real view, AFF's 1x1 conv split by scale, compiled in restore().

fold(): the training checkpoints store DO-Conv parameters (W, D, D_diag); they are folded into one kernel exactly as the
authors' utils.load_checkpoint_compress_doconv does.

Layout:
  net.py        DeepRFT (restore()), fold()
  encoder.py    DeepRFTEncoder: SCMs, feat_extract, encoder stages, FAMs (features at 1, 1/2, 1/4)
  blocks/       conv.py (DO-Conv eval, BasicConv), resfft.py (Res FFT-Conv block), fusion.py (SCM, FAM, AFF),
                windows.py (the authors' 256 test windows), fast.py (dbisf)
"""
from .encoder import DeepRFTEncoder
from .net import DeepRFT, fold, fold_fast

ENCODER = "DeepRFTEncoder"
ENCODER_PREFIX = ""
__all__ = ["DeepRFT", "DeepRFTEncoder", "fold", "fold_fast", "ENCODER", "ENCODER_PREFIX"]

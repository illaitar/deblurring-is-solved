"""UniDeblur (DeepRFTv3: Mao, Song, Wang, Wang, Li, Wang, "DeepRFTv3: Deep Residual Fourier Convolution for Unified
Image Deblurring", arXiv 2610.12941, 2026) for inference: dbis-UniDeblur-B-k3-UniMotionDeblur,
dbis-UniDeblur-B-k123-UniMotionDeblur, dbis-UniDeblur-L-k3-UniMotionDeblur, dbis-UniDeblur-L-k123-UniMotionDeblur.

Architecture by the authors: https://github.com/INVOKERer/DeepRFTv3 (commit 65cbda27500ebcb5349dd61e84a13be91cff0a49),
basicsr/archs/uniDeblur_arch.py (class uniDeblur), util_basicblock.py, BioIR_arch.py. The repository states NO
license (no LICENSE file, nothing in the README); it is a fork of BasicSR (Apache-2.0). Weights: Hugging Face
XintianMao1997/UniMotionDeblur (revision b45deabc5c3494cf7ee33b0d2abc71a819831797), Apache-2.0 as its model card
states; key params_ema (the EMA network the authors test). All four were trained on one unified set (GoPro, HIDE,
REDS, RSBlur, LOLBlur, RealBlur-J/R; 300k iterations, 256 crops). BioBlock is BioIR's AttBlock (Cui et al., NeurIPS
2025, https://github.com/c-yn/BioIR, MIT); the selective scan follows mamba_ssm (Apache-2.0, Tri Dao and Albert Gu).
This package is a re-implementation in plain PyTorch (no einops, kornia, basicsr or mamba_ssm).

Configurations (network_g of the training logs): dim 48, ker_size 256 / 128 / 64 with overlap 32 / 16 / 8, k_channels
48 / 96 / 192, LayerNorm + 4 blocks per kernel branch. B: BioBlock (1, 4, 12), ResGateBlock; L: EVSBlock (6, 6, 12),
ResSS2D. k3 = kernel_learning [False, False, True], k123 = [True, True, True]. B-k123 has no training log: B-k3 with
kernel_learning all True (strict load of every tensor confirms the shapes).

What differs from the authors' code:
  * the mamba_ssm selective-scan CUDA kernel (UniDeblur-L) is blocks/scan.py, a chunked float32 scan in plain PyTorch
    (the same recurrence, different float rounding); it is much slower than the kernel (the scans run over whole maps);
  * the side heads up_decs / up_decs_mid / up_decs_max are dropped by fold() (training-only MultiScale supervision);
    the training-only paths (non-overlapping windows, flip_transpose_max, the losses, kornia's pyramid) are left out;
    the kernel branch always takes the authors' eval path (overlapping patches), which equals their training path on
    256 px crops;
  * replicate padding to 8 as the benchmark adapter (the authors' test reflect-pads to 8).
Kept as the authors': the kernel branches with their patch blending (blocks/grids.py), the transposes and flips each
EVSBlock leaves on the map, the whole-map scans (EVSBlock hands its patch size to SS2D under a name SS2D ignores).

Layout:
  net.py        UniDeblur (restore()), fold() (the authors' checkpoint -> our state dict: same names, no up_decs*)
  encoder.py    UniDeblurEncoder: patch_embed, encoder_level1..3 (features at 1, 1/2, 1/4)
  blocks/       bioblock.py, evsblock.py, ss2d.py, scan.py, gateblock.py, norm.py, grids.py, resize.py
"""
from .encoder import UniDeblurEncoder
from .net import UniDeblur, fold

ENCODER = "UniDeblurEncoder"
ENCODER_PREFIX = ""
__all__ = ["UniDeblur", "UniDeblurEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

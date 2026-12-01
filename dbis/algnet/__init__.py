"""ALGNet (Gao et al., "Learning Enriched Features via Selective State Spaces Model for Efficient Image Deblurring",
ACM Multimedia 2024) for inference: dbis-ALGNet, dbis-ALGNetTLC and their RealBlur checkpoints, and the fast versions
dbisf-ALGNet, dbisf-ALGNetTLC (ALGNet(fast=True): the same state dict; blocks/fast.py, blocks/scan_triton.py).

Architecture and weights by the authors: https://github.com/Tombs98/ALGNet (commit
81c4328764b9a0b731ee769e26ba73e2ec620b5f), Apache License 2.0 (LICENSE file of the repository; no copyright line
beyond the license text). The Mamba block follows mamba_ssm (https://github.com/state-spaces/mamba, Apache 2.0,
Copyright (c) 2023 Tri Dao, Albert Gu). This package is a re-implementation in plain PyTorch: the authors' CUDA
kernels (causal_conv1d, selective_scan) are replaced by a depthwise conv1d and a blockwise doubling scan. dbisf
replaces the scan by its own Triton kernel (needs triton, which comes with torch on CUDA).

The released file deblur_model_best.pth is the paper's ALGNet (width 32, enc 1, 1, 1, 28, middle 1, dec 1, 1, 1, 1),
33.49 dB with TLC on GoPro in the paper; its training data are not GoPro-only (benchmark notes).
tlc=True is the authors' ALGNetLocal (TLC: the Llayer mean over a window of 1.5 x the 256 training crop per scale).

Layout: net.py (ALGNet, fold), encoder.py (ALGNetEncoder), blocks/ (basicblock.py: block, Glayer, Llayer, LayerNorm2d,
TLC window mean; mamba.py: Mamba and the selective scan; sfe.py: SFE, BasicConv, FAM; fast.py: the dbisf block;
scan_triton.py: the dbisf selective scan).
"""
from .encoder import ALGNetEncoder
from .net import ALGNet, fold

ENCODER = "ALGNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["ALGNet", "ALGNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

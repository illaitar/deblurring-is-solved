"""DGUNet and DGUNet+ (Mou, Wang, Zhang, "Deep Generalized Unfolding Networks for Image Restoration", CVPR 2022):
dbis-DGUNet and dbis-DGUNet-plus.

Architecture and weights by the authors: https://github.com/MC-E/Deep-Generalized-Unfolding-Networks-for-Image-Restoration
(commit bae845c2612d0df56a479020d59896441168d07a; Deblurring/DGUNet.py and DGUNet_plus.py; checkpoints
checkpoints_DGUNet.zip -> Deblurring/DGUNet.pth, DGUNet_plus.pth from the README's Google Drive link).
LICENSE: the repository states no license (no LICENSE file, none in the README). All rights stay with the authors;
use of the code and weights beyond research reproduction is not granted by them. This package is a re-implementation
in plain PyTorch.

The networks unfold proximal gradient descent: each stage takes a step x - r * phi^T(phi(x) - y) with learned operators
phi, phi^T (ResBlocks), then a U-Net proximal mapping with half instance norm, cross-stage feature fusion and a subspace
projection (mergeblock, a 16 x 16 matrix inverse) of the previous stage's features. DGUNet shares stages 2-6 (one
Basic_block applied 5 times, n_feat 80); DGUNet+ has seven independent stages (n_feat 96). The output is the last
stage's image. The authors share one PReLU between all CABs and one between all ResBlocks of a network; that sharing is
kept, so the weights load with their own keys and fold() only makes the aliases equal to the value a strict load keeps.

Layout:
  net.py        DGUNet, DGUNetPlus (restore()), Basic_block, fold()
  encoder.py    DGUNetEncoder: stage 1 up to its U-Net bottleneck (features at 1, 1/2, 1/4, 1/8)
  blocks/       common.py (ResBlock, CAB, SAM, mergeblock), unet.py (UNetConvBlock, Encoder, Decoder)
"""
from .encoder import DGUNetEncoder
from .net import DGUNet, DGUNetPlus, fold

ENCODER = "DGUNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["DGUNet", "DGUNetPlus", "DGUNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

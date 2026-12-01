"""UFPNet (Fang et al., "Self-supervised Non-uniform Kernel Estimation with Flow-based Motion Prior for Blind Image
Deblurring", CVPR 2023) for inference: dbis-UFPNet, dbis-UFPNet-TLC and their RealBlur-J/R checkpoints.

Architecture and weights by the authors: https://github.com/Fangzhenxuan/UFPDeblur (commit b43d867b31bc79be08364d90bd7e43454603fa89).
LICENSE: the repository states no license (no LICENSE file, none in the README). Its network is modified from NAFNet
(https://github.com/megvii-research/NAFNet, MIT License, Copyright (c) 2022 megvii-model), its kernel prior from FKP
(https://github.com/JingyunLiang/FKP). With no license stated, all rights stay with the authors: use for research
reproduction only, and ask the authors before any other use. This package is a re-implementation in plain PyTorch.

dbis-UFPNet is the authors' UFPNet_code_uncertainty; dbis-UFPNet-TLC (tlc=True) their UFPNet_code_uncertainty_Local
(the type in their test yml): the channel attention averages over a window of 1.5 x the 256 training crop at each
scale. The weights keep the authors' names, so fold() only strips "module.". Note that the network is stochastic:
the kernel code gets Gaussian noise scaled by its estimated uncertainty (torch.randn_like), as in the authors' code.

Layout:
  net.py        UFPNet (restore()), fold()
  encoder.py    UFPNetEncoder: kernel estimation, intro, encoder stages, middle block (1, 1/2, 1/4, 1/8, 1/16)
  blocks/       nafblock.py (NAFBlock, NAFBlockKernel, kernel attention, TLC pool), kernel_code.py (code
                estimator), flow.py (kernel prior)
"""
from .encoder import UFPNetEncoder
from .net import UFPNet, fold

ENCODER = "UFPNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["UFPNet", "UFPNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

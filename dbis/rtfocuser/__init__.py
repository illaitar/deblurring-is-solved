"""RT-Focuser (Wu et al., "RT-Focuser: A Real-Time Lightweight Model for Edge-side Image Deblurring", 2025) for
inference: dbis-RT-Focuser.

Architecture and weights by the authors: https://github.com/ReaganWu/RT-Focuser
(commit 554b6a5ce564611332ddcd6dc612a661101ca855), MIT License, Copyright (c) 2025 ReaganWu.
This package is a re-implementation in plain PyTorch of model/rt_focuser_model.py (RT_Focuser_Standard) with the
checkpoint Pretrained_Weights/GoPro_RT_Focuser_Standard_256.pth, loaded unchanged (fold() is the identity).

Layout:
  net.py        RTFocuser (restore()), fold()
  encoder.py    RTFocuserEncoder: stem + encoder1..encoder5 (features at 1, 1/2, 1/4, 1/8, 1/16)
  blocks/       ldblock.py: conv_block, up_conv, SN_Module, Residual, LD_Block, MLIA, XFuse_Block
"""
from .encoder import RTFocuserEncoder
from .net import RTFocuser, fold

ENCODER = "RTFocuserEncoder"
ENCODER_PREFIX = ""
__all__ = ["RTFocuser", "RTFocuserEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

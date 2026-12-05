"""MIMO-UNet and MIMO-UNet+ (Cho et al., "Rethinking Coarse-to-Fine Approach in Single Image Deblurring", ICCV 2021)
for inference: dbis-MIMO-UNet, dbis-MIMO-UNetPlus, dbis-MIMO-UNetPlus-RealBlur, and MIMO-UNet+ retrained with ID-Blau
(Wu et al., "ID-Blau: Image Deblurring by Implicit Diffusion-based reBLurring AUgmentation", CVPR 2024):
dbis-IDBlau-MIMO-UNetPlus, -RealBlurJ, -RealBlurR; and the fast versions of the GoPro-trained ones, dbisf-MIMO-UNet,
dbisf-MIMO-UNetPlus, dbisf-IDBlau-MIMO-UNetPlus (MIMOUNet(fast=True): the same weights, rounded per channel to std / 32
in the weight file, through blocks/fast.py and our Triton conv; triton is needed only for this fast float16 path).

Architecture and weights by the authors: https://github.com/chosj95/MIMO-UNet (commit
5c580135ed1c03344ac9c741267324ff90b5f209). The repository states no license (no LICENSE file, none in the README):
all rights stay with the authors; no permission beyond research use is given. ID-Blau checkpoints:
https://github.com/plusgood-steven/ID-Blau (commit 414a4a808034b7ed179a5f93d45caa739d54ebeb), likewise no license
stated. This package is a re-implementation in plain PyTorch with the authors' module and weight names.

dbis-MIMO-UNet-UniMotionDeblur: MIMO-UNet (num_res 8) trained on the unified UniMotionDeblur set (GoPro, HIDE, REDS,
RSBlur, LOLBlur, RealBlur-J, RealBlur-R) by Mao et al., "DeepRFTv3: Deep Residual Fourier Convolution for Unified Image
Deblurring" (arXiv 2610.12941). Weights: https://huggingface.co/XintianMao1997/UniMotionDeblur (revision
b45deabc5c3494cf7ee33b0d2abc71a819831797, ckpts/MIMOUNet/uniMotionDeblur.pth, key params_ema), Apache-2.0 as the model
card states. Code: https://github.com/INVOKERer/DeepRFTv3 (commit 65cbda27500ebcb5349dd61e84a13be91cff0a49,
basicsr/archs/MIMOUNet_arch.py), no license stated in that repository. The fork's MIMO-UNet has no conv biases
(MIMOUNet(bias=False)) and names the ResBlock convs main.conv1 / main.conv2 (renamed by fold()); its benchmark adapter
pads to 8 (mult=8) and runs float32 (precision="fp32").

Layout:
  net.py        MIMOUNet (restore()), fold() (checkpoint -> state dict: the same tensors)
  encoder.py    MIMOUNetEncoder: input pyramid, SCMs, FAMs, the three EBlocks (features at 1, 1/2, 1/4)
  blocks/       layers.py (BasicConv, ResBlock), stages.py (EBlock, DBlock, SCM, FAM, AFF), fast.py (the dbisf
                inference path), triton_conv.py (3x3 conv with bias, ReLU and residual in one kernel; our code)
"""
from .encoder import MIMOUNetEncoder
from .net import MIMOUNet, fold

ENCODER = "MIMOUNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["MIMOUNet", "MIMOUNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

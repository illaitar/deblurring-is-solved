"""LoFormer (Mao et al., "LoFormer: Local Frequency Transformer for Image Deblurring", ACM MM 2024) for inference:
dbis-LoFormer-L, dbis-LoFormer-L-RealBlurJ, dbis-LoFormer-L-RealBlurR, dbis-LoFormer-L-UniMotionDeblur,
dbis-LoFormer-Ltiled-UniMotionDeblur.

Architecture and weights by the authors: https://github.com/INVOKERer/LoFormer, commit
5c2041591ececb5fcc7df51b2d6ab1ae4bf3f50c. License as stated in the repository (LICENSE.md, "Academic Public License"):
free for non-commercial use (teaching and research at academic institutions, non-profit research organisations),
modification and distribution under the same license with the license and copyright notice kept; NO commercial use,
no liability, no warranty. The weights and this re-implementation are non-commercial for that reason.

dbis-LoFormer-L-UniMotionDeblur and dbis-LoFormer-Ltiled-UniMotionDeblur: the LoFormer checkpoint of the
UniMotionDeblur release (Mao et al., "DeepRFTv3: Deep Residual Fourier Convolution for Unified Image Deblurring", arXiv
2610.12941; weights https://huggingface.co/XintianMao1997/UniMotionDeblur, ckpts/LoFormer/uniMotionDeblur.pth, key
params_ema, Apache-2.0), trained on GoPro, HIDE, REDS, RSBlur, LOLBlur, RealBlur-J and RealBlur-R. Its network is
basicsr/archs/LoFormer_arch.py of https://github.com/INVOKERer/DeepRFTv3 (commit
65cbda27500ebcb5349dd61e84a13be91cff0a49), built from the training yml (dim 48, [1, 2, 6] / 9 / [6, 2, 2]): the same
layers and names as LoFormer-L, except that the fork's own LayerNorm has eps 1e-6 (LoFormer(ln_eps=1e-6)). The first
runs the whole frame; the tiled one runs the authors' in-model grid of 384 x 384 windows overlapping by 32
(LoFormer(train_size=384, overlap=32), the original test_LoformerLarge.yml), both in float32.

This package re-implements basicsr/models/archs/LoFormer_arch.py (class LoFormer, the configuration of
Motion_Deblurring/Options/test_LoformerLarge.yml: cs = channel_mlp, window 8, no DCT windows, so every block takes the
DCT of the whole feature map) in plain PyTorch, with the authors' weight names. Preset of the benchmark adapter
(eval/adapters/fastbl.py b_loformer): the whole frame (train_size=None), input replicate-padded to a multiple of 8,
float32.

Layout: net.py (LoFormer, fold), encoder.py (LoFormerEncoder), blocks/ (dct, norm, block, resize).
"""
from .encoder import LoFormerEncoder
from .net import LoFormer, fold

ENCODER = "LoFormerEncoder"
ENCODER_PREFIX = ""
__all__ = ["LoFormer", "LoFormerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

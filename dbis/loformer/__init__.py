"""LoFormer (Mao et al., "LoFormer: Local Frequency Transformer for Image Deblurring", ACM MM 2024) for inference:
dbis-LoFormer-L, dbis-LoFormer-L-RealBlurJ, dbis-LoFormer-L-RealBlurR.

Architecture and weights by the authors: https://github.com/INVOKERer/LoFormer, commit
5c2041591ececb5fcc7df51b2d6ab1ae4bf3f50c. License as stated in the repository (LICENSE.md, "Academic Public License"):
free for non-commercial use (teaching and research at academic institutions, non-profit research organisations),
modification and distribution under the same license with the license and copyright notice kept; NO commercial use,
no liability, no warranty. The weights and this re-implementation are non-commercial for that reason.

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

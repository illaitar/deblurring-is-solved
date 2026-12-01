"""M3SNet (Gao et al., "A Mountain-Shaped Single-Stage Network for Accurate Image Restoration", arXiv 2305.05146,
2023) for inference: dbis-M3SNet-32, dbis-M3SNet-64 and their TLC variants.

Architecture and weights by the authors: https://github.com/Tombs98/M3SNet (commit 3e16bd2aad7aadb4130575286dfa357cfce36007).
License as the repository states it (LICENSE.md): "ACADEMIC PUBLIC LICENSE" -- non-commercial use, modification and
distribution allowed with the license and copyright notice and under the same license; NO commercial use. "M3SNet is
free for use in noncommercial settings: at academic institutions for teaching and research use, and at non-profit
research organizations." This package is a re-implementation in plain PyTorch and inherits that non-commercial license.

The network is NAFNet's U-Net (NAFBlocks, reused from dbis/nafnet with the same folding) plus a Restormer-style
transposed attention bottleneck and a two-pass "mountain" fusion of neighbouring skip scales (middle, middle_ups).
TLC variants (tlc="exact") reproduce the authors' M3SNetLocal (train_size 256, base_size 384): the channel attention of
every NAFBlock averages over a window 1.5 x the training crop at its scale.

dbisf-M3SNet-* (M3SNet(fast=True), same state dict): channels-last token maps, 1x1 convs as matrix products fused by
torch.compile, cudnn NHWC depthwise convs, the fast TLC window of dbisf-NAFNet-64, float16 with power-of-2 range
scales folded into the float16 weight copies (M3SNet-32 overflows float16 without them), weights rounded per output
channel (wpack). See blocks/fast.py.

Layout:
  net.py       M3SNet (restore()), fold() (authors' checkpoint -> our state dict)
  encoder.py   M3SNetEncoder: intro, four encoder stages, attention bottleneck (1, 1/2, 1/4, 1/8, 1/16)
  blocks/      nafblock.py (the NAFBlock of dbis/nafnet), attention.py (the bottleneck attention),
               fast.py (the dbisf inference path)
"""
from .encoder import M3SNetEncoder
from .net import M3SNet, fold

ENCODER = "M3SNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["M3SNet", "M3SNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

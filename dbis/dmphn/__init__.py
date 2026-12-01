"""DMPHN (Zhang, Dai, Li, Koniusz, "Deep Stacked Hierarchical Multi-Patch Network for Image Deblurring", CVPR 2019)
for inference: dbis-DMPHN-1-2-4 and its fast version dbisf-DMPHN-1-2-4.

Architecture and weights by the authors: https://github.com/HongguangZhang/DMPHN-cvpr19-master
(commit 9fff261daca8beb0cbaaa0b64df4239b5a05dd17). The repository states NO LICENSE (no LICENSE file, nothing in the
README): all rights stay with the authors, and use beyond research needs their permission. The GoPro weights are the
six files of checkpoints/DMPHN_1_2_4 in that repository. This package is a re-implementation in plain PyTorch.

Layout:
  net.py        DMPHN (restore(); fast=True: dbisf), fold() (six checkpoint files -> one state dict)
  encoder.py    DMPHNEncoder: the three level encoders; alone it gives the stitched level-3 features (128 ch, 1/4)
  blocks/       resblock.py (conv-ReLU-conv), coder.py (Encoder and Decoder of one level),
                fast.py (the dbisf inference path: patches of a level as one batch, prepared weights),
                triton_conv.py (3x3 conv with bias, ReLU and residual add fused, float16 channels_last),
                triton_convt.py (the 4x4 stride-2 transposed conv split by output phase)
"""
from .encoder import DMPHNEncoder
from .net import DMPHN, fold

ENCODER = "DMPHNEncoder"
ENCODER_PREFIX = ""
__all__ = ["DMPHN", "DMPHNEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

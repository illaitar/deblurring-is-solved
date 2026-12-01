"""LaKDNet (Ruan et al., "Revisiting Image Deblurring with an Efficient ConvNet", 2023, arXiv:2302.02234) for
inference: dbis-LaKDNet-S and dbis-LaKDNet-L, trained on GoPro, RealBlur-J and RealBlur-R, and the fast
versions dbisf-LaKDNet-S / dbisf-LaKDNet-L (LaKDNet(fast=True): the same weights, blocks/fast.py and
the Triton depthwise kernels of blocks/triton_dw.py).

Architecture and weights by the authors: https://github.com/lingyanruan/LaKDNet (commit
0c6b262cd84bfaa407d79e085010fa90ea7446e6), GNU Affero General Public License v3.0 (AGPL-3.0) as the repository's
LICENSE states. This package re-implements the network in plain PyTorch (no einops) and is a derivative work under
the AGPL-3.0: copyleft terms apply, including to network use.

Layout:
  net.py        LaKDNet (restore()), fold() (the authors' checkpoint -> our state dict; names unchanged)
  encoder.py    LaKDNetEncoder: embed, encoder levels 1-3 and the latent blocks (features at 1, 1/2, 1/4, 1/8)
  blocks/       norm.py (channel LayerNorm), mixerblock.py (Mixerblock), resample.py (Down/Upsample),
                fast.py (dbisf forward), triton_dw.py (depthwise 7x7 / 3x3 kernels with fused epilogues)
"""
from .encoder import LaKDNetEncoder
from .net import LaKDNet, fold

ENCODER = "LaKDNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["LaKDNet", "LaKDNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

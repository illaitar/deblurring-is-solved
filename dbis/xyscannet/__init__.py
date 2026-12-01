"""XYScanNet (Liu et al., "XYScanNet: A State Space Model for Single Image Deblurring", CVPR 2025 Workshops, NTIRE)
for inference: dbis-XYScanNet, dbis-XYScanNet-RealBlurJ, dbis-XYScanNet-RealBlurR, and the fast version
dbisf-XYScanNet (XYScanNet(fast=True), the same weights rounded per output channel, wpack qc128).

Architecture and weights by the authors: https://github.com/HanzhouLiu/XYScanNet (commit
787f853bc4f7cbe3363336d7aeec4aaae9df1cb3), network models/XYScanNetP.py (config_stage2.yaml). This package is a
re-implementation in plain PyTorch; the Mamba layer (borrowed by the authors from state-spaces/mamba, Apache-2.0) runs
its selective scan in PyTorch instead of the mamba_ssm / causal_conv1d CUDA kernels (dbis), or in our own Triton kernel
(dbisf, blocks/scan_triton.py; needs triton).

License as the repository states it (file `license`): a modified MIT text restricted to NON-COMMERCIAL use,
"Copyright (c) 2025 Hanzhou Liu"; permission is granted "to deal in the Software with non-commercial usage", provided
the copyright and permission notice are kept. The repository also carries the BSD license of DeblurGANv2 (training code).

Layout:
  net.py        XYScanNet (restore()), fold()
  encoder.py    XYScanNetEncoder: patch embedding and the three encoder levels (1, 1/2, 1/4)
  blocks/       mamba.py (Mamba + selective scan), vssm.py (Intra_VSSM, Inter_VSSM), strip_vssb.py (Strip_VSSB, GDFN,
                LayerNorm, resize convs), clff.py (cross-level feature fusion); dbisf only: fast.py (the forward pass on
                channels-last token maps), scan_triton.py (the selective scan kernel)
"""
from .encoder import XYScanNetEncoder
from .net import XYScanNet, fold

ENCODER = "XYScanNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["XYScanNet", "XYScanNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

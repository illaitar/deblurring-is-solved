"""Motion-ETR (Youjian Zhang, Chaoyue Wang, Stephen J. Maybank, Dacheng Tao, "Exposure Trajectory Recovery from Motion Blur", TPAMI 2021) for
inference: dbis-Motion-ETR, and its fast version dbisf-Motion-ETR (MotionETR(fast=True), blocks/fast.py).

Architecture and weights by the authors: https://github.com/yjzhang96/Motion-ETR (commit 87af7b6). The repository
states NO license (no LICENSE file, none in the README): all rights reserved by the authors unless they say otherwise.
Its deformable convolution comes from DCN_v2 (CharlesShang/DCNv2, BSD 3-Clause); here it is
torchvision.ops.deform_conv2d, the same op (mask of ones), and in dbisf our Triton kernel of the same formula. This
package is a re-implementation in plain PyTorch.

Layout:
  net.py        MotionETR (restore(); fast=True for dbisf), fold() (identity on the authors' state dict)
  encoder.py    MotionETREncoder: the trajectory U-Net offset_net up to its bottleneck (1/2, 1/4, 1/8)
  blocks/       resblocks.py (residual blocks, space-to-depth, bottleneck), offsetnet.py (OffsetNet_quad, the
                quadratic exposure trajectory), dmphn.py (DMPHN 1-2-4 encoders, trajectory-guided deformable decoders);
                dbisf: fast.py (the inference plan), triton_dcn.py (deformable 3x3 conv), triton_conv.py and
                triton_convt.py (3x3 and 4x4 stride-2 transposed convs, the kernels of dbisf-DMPHN-1-2-4)
"""
from .encoder import MotionETREncoder
from .net import MotionETR, fold

ENCODER = "MotionETREncoder"
ENCODER_PREFIX = ""
__all__ = ["MotionETR", "MotionETREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

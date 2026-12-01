"""MVSSM ("Motion-aware Visual State Space Model for Efficient Video Deblurring", CVPR 2026 Findings) for inference:
dbis-MVSSM, dbis-MVSSM-L and their BSD / DVD-trained checkpoints.

Credits and licenses
  MVSSM   https://github.com/Frank-Zhou-01/MVSSM (commit 0e6a8af464b3abc3e4864ac1e64ca224051ce226), weights from
          https://huggingface.co/FrankZhou01/MVSSM (GOPRO.pth, GOPRO_L.pth, BSD*.pth, DVD*.pth, SPyNet.pth).
          The README states: "This project is open sourced under MIT license" (no LICENSE file and no copyright line
          in the repository). Architecture, inference procedure and weights are the authors'.
  SPyNet  Ranjan and Black, CVPR 2017; the code is the mmagic / BasicVSR version copied into the MVSSM repository
          (Apache 2.0 in mmagic); the weights are the authors' SPyNet.pth.
  The selective scan (mamba-ssm, Apache 2.0, CUDA kernel) and the dynamic depthwise conv (CuPy kernel) are plain
  PyTorch here (blocks/ss2d.py, blocks/fusion.py).
This package is a re-implementation in plain PyTorch.

What differs from the released code (none of it changes the computation; rounding order differs in the scan):
  * fusion block: the released code builds EDTFF in Forward/BackwardPropagation, but both checkpoints hold AMDFF under
    the attribute name EDTFF (the benchmark adapter eval/adapters/nb_mvssm.py patches the same; strict load then);
  * the selective scan is a parallel prefix scan in float32 instead of mamba-ssm's CUDA kernel;
  * the CuPy per-pixel conv is a loop of torch.addcmul in the kernel's order;
  * conv_in / conv_out (Conv3d with temporal kernel 1) run 4 frames at a time (as the adapter, NB_MVSSM_TCHUNK=4);
  * SPyNet is inside the network (weights under "spynet."); the flows are computed in forward().
Kept as released: the propagation state stays zero (each frame fused with a zero map), Backward / Forward attribute
names, GatePropagation uses conv1 for both halves, IDynamicDWConv uses Block2 twice, scans for flow angles in
(180, 360) are zero, the reverse of the diagonal scans flips channels / positions of the sequence (not H and W). No x8 self-ensemble (the benchmark does not use it).

dbisf-MVSSM, dbisf-MVSSM-L: MVSSM(fast=True), the same network computed by blocks/fast.py (FastPath: float16, a Triton
selective scan in blocks/scan_triton.py, folded encoder / output convs, keep = only the frames the output needs,
torch.compile of the blocks) with weights rounded per output channel (qc32, dbis/wpack.py). See blocks/fast.py.

Layout (the same for every method of dbis):
  net.py        MVSSM (restore()), fold() (checkpoint + SPyNet.pth -> state dict)
  encoder.py    MVSSMEncoder: conv_in and the two Haar splits
  blocks/       common.py (Haar, LayerNorm, warping, resampling), ss2d.py (selective scan), mamba_layer.py (motion-aware
                Mamba U-Net), fusion.py (AMDFF, dynamic conv, propagation), spynet.py (flows),
                fast.py + scan_triton.py (dbisf)
"""
from .encoder import MVSSMEncoder
from .net import MVSSM, fold

ENCODER = "MVSSMEncoder"
ENCODER_PREFIX = ""
__all__ = ["MVSSM", "MVSSMEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

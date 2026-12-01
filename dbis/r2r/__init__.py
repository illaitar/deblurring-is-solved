"""R2R (Wang et al., "Retrieve-to-Restore: Efficient All-in-One Image Restoration with a Retrieval-Based Degradation
Bank", CVPR 2026) for inference: dbis-R2R and dbis-R2R-TLC.

Architecture, checkpoint and prompt banks by the authors: https://github.com/cscxwang/R2R, commit
bf387d56095aaf4edc0b685f8ea58cce5c64c2fc. The repository states NO LICENSE (no license file, none in the README);
all rights remain with the authors, so use beyond research reproduction needs their permission. This package is a
re-implementation in plain PyTorch.

The released 5D all-in-one model (train_ckpt_5D_f/last.ckpt + save_prompts_5D/last): a NAFNet-style U-Net (width 32,
encoder 1, 1, 1, 28, middle 1, decoder 1, 1, 1, 1) whose bottleneck retrieves a prompt from a bank of 5 x 53 learned
key / value maps. As the authors' test_5D.py --mode 3 (GoPro), retrieval is restricted to the deblur bank (label 3).
dbis-R2R: plain network, whole frame. dbis-R2R-TLC: the authors' R2RLocal test protocol (TLC: channel attention over a
window 1.5 x the map size of a 224 training crop). The weights are the authors' tensors unchanged (no folding); the
modules that only build the banks during training (mem_encoder, value_proj, value_comp, the 3D update convs) are
dropped.

Layout:
  net.py        R2R (restore()), fold() (the Lightning checkpoint + ten bank files -> the state dict of R2R)
  encoder.py    R2REncoder: intro and the key encoder (features at 1, 1/2, 1/4, 1/8, 1/16)
  blocks/       nafblock.py (NAFBlock, LayerNorm2d, TLC window mean), memory.py (the degradation bank)
"""
from .encoder import R2REncoder
from .net import R2R, fold

ENCODER = "R2REncoder"
ENCODER_PREFIX = ""
__all__ = ["R2R", "R2REncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

"""dbis-CATF: CATF, a video restoration network built on VDTR (local and temporal window transformers), NAFNet blocks
and a mixture of experts. Recurrent with a look-ahead of two frames: frame t from [B_t, B_t+1, B_t+2, previous output].

Credits
  Method   CATF, Y. Zhang et al., Sensors 2026
  Code     https://github.com/ZHANGYW1/CATF, commit f263aa7fab1b0359ded8202a4c8ee4492ecc0abd
  License  the repository states NO license (no LICENSE file, none in the README): all rights reserved by the authors
           unless they say otherwise. It is partly built on VDTR (https://github.com/ljzycmd/VDTR, by Mingdeng Cao) and
           NAFNet (https://github.com/megvii-research/NAFNet, MIT, Copyright (c) 2022 megvii-model).
  Weights  the authors' Google Drive checkpoints from the README: DVD, BSD 1ms-8ms, BSD 3ms-24ms. The released GoPro
           checkpoint does not match the released code (extra sub-networks ResNet6to3 and CrossAlign, num_layer_rec 3)
           and is not ported.

What differs from the authors' code: only the writing (einops rearranges as reshapes and permutes, the MoE's sparse
dispatcher as one index_add per expert, the training-only MoE loss and the never-called upsample1 / out_proj1 dropped).
The recurrence start uses the blurry frame t-1 where the authors read the sharp GT frame t-1 (as the benchmark).

Layout (the same for every method of dbis):
  net.py        the full network: CATF (restore()), fold() (the authors' checkpoint -> the state dict)
  encoder.py    CATFEncoder: the CNN patch embedding img2feats (256 channels at 1/4 of every frame)
  blocks/       common.py (layer norms, SimpleGate, NAFNet block, FFN), attention.py (local and temporal window
                transformers, temporal fusion), moe.py (the three experts and the top-2 gating)
"""
from .encoder import CATFEncoder
from .net import CATF, fold

ENCODER = "CATFEncoder"
ENCODER_PREFIX = ""
__all__ = ["CATF", "CATFEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

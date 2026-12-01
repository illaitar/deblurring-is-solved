"""TSRN-RTVD ("TSRN-RTVD: Real-Time Video Deblurring System", arXiv 2026) for inference: dbis-TSRN-RTVD, the GoPro model
(TSRNN_BT1 tsrnn_bt1_exact_ft.pth + TinyDelta3D trajectory net tinydelta3d_k3_108x192.pt and its stats file, the
Hugging Face pair egorchistov/deblurring-tsrn-rtvd that the package's TSRNRTVD.from_pretrained() builds).

Credits and licenses
  TSRN-RTVD   https://github.com/msu-video-group/tsrn-rtvd (commit 144587a), BSD 3-Clause License, Copyright (c) 2026,
              MSU Graphics & Media Lab. Architecture (models/tsrnn_bt1.py, models/new_blocks.py, models/shift_ops.py,
              tiny_delta3d/), the streaming protocol (demo/pipeline.py) and the weights are theirs.
This package is a re-implementation in plain PyTorch (no import of the authors' package). What differs, none of it
changing the computation:
  * ShiftWarp is written only in the authors' "exact" shift mode (the mode of the released checkpoint);
  * the trajectory net's preprocessing constants and time offsets are made in forward (no non-persistent buffers),
    and the statistics of the stats file are buffers of TSRNRTVD.traj, so one state dict holds the method;
  * init_state's encoding of a dummy zero frame (overwritten by the protocol) is skipped.
The benchmark runs the restoration network under fp16 autocast and the trajectory net in float32; restore() does the
same by default (precision "fp16").

dbisf-TSRN-RTVD: TSRNRTVD(fast=True) with the qc32 weight file (4.5 MB). The same network: the trajectory descriptors
cached per frame (1 trajectory encoder pass per step instead of 3), the restoration network on float16 weights,
the pose maps folded into the fusion convs, channels_last, one function per streamed frame; restore(compile=
"max-autotune") captures it with the state update in one CUDA graph (blocks/fast.py).

Layout (the same for every method of dbis):
  net.py        TSRNRTVD (restore(), start(), step()), fold() (the authors' three files -> the state dict)
  encoder.py    TSRNRTVDEncoder: the shared per-frame encoder (1/2, 1/4, 1/8), loaded alone by dbis.load_encoder()
  blocks/       common.py (RB, LReLU, pad_dp), shift.py (ShiftWarp, translation), fusion.py (PoseEmbed, UpBlock),
                trajectory.py (TinyDelta3D, preprocessing, projection), fast.py (dbisf: fast_step, GraphStep)
"""
from .encoder import TSRNRTVDEncoder
from .net import TSRNRTVD, fold

ENCODER = "TSRNRTVDEncoder"
ENCODER_PREFIX = ""
__all__ = ["TSRNRTVD", "TSRNRTVDEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

"""RVRT (Liang, Fan, Xiang, Ranjan, Ilg, Green, Cao, Zhang, Timofte and Van Gool, "Recurrent Video Restoration
Transformer with Guided Deformable Attention", NeurIPS 2022) for video deblurring: dbis-RVRT (GoPro weights) and
dbis-RVRT-DVD (DVD weights), the same network; dbisf-rvrt (RVRT(fast=True), GoPro weights rounded qc128) its fast
version.

Credits and licenses
  RVRT     https://github.com/JingyunLiang/RVRT (commit a5d406cd77c687774c5553bc57048e92b161829b), by Jingyun Liang et
           al. License of the repository: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0),
           NON-COMMERCIAL USE ONLY. Architecture, inference procedure (main_test_rvrt.py test_video / test_clip) and the
           weights 005_RVRT_videodeblurring_GoPro_16frames.pth and 004_RVRT_videodeblurring_DVD_16frames.pth are
           theirs. The source files carry a "Copyright (c) Facebook, Inc. and its affiliates, BSD license" header
           (inherited from earlier code); the repository LICENSE is CC BY-NC 4.0.
  SpyNet   Ranjan and Black, CVPR 2017, as in RVRT (its weights are part of the RVRT checkpoints).
  The guided deformable attention CUDA op of the authors (models/op, built on the mmcv/DCNv2 modulated deformable
  im2col) is re-implemented here in plain PyTorch (F.grid_sample), equal up to float rounding.

What differs from the authors' code
  * no einops: a parameter-free Permute stands where Rearrange stood, so every weight keeps its name (fold() is the
    identity apart from dtype and the checked relative_position_index buffers).
  * the CPU cache (authors: on for clips longer than 100 frames) is dropped; it only moves tensors between devices.
  * the deformable attention runs on all output frames of a clip at once (the authors loop over them).
  * tiles are blended on the GPU in the authors' order with the same float32 sums (authors: on the CPU).
  * window=n (not used by the benchmark): non-overlapping n-frame clips instead of the authors' averaged overlapping
    temporal tiles.

Preset (the benchmark adapter runs/baselines/rvrt/run_rvrt.py, the authors' README settings for deblurring
--tile 0 256 256 --tile_overlap 2 20 20): the whole clip as one window (mirror-padded to an even length), 256 x 256
tiles with 20 px overlap, fp32.

dbisf (RVRT(fast=True), fast.py): the same network, tiles and clip as the preset, run in float16 autocast with
  the per-clip blocks compiled; the guided deformable attention and flow_warp are Triton kernels on channels-last
  maps, window attention is scaled_dot_product_attention, the 18 tiles of a 720p frame run in one batch. Within
  0.006 dB of the leaderboard on GoPro, REDS, BSD and DVD (8,111 frames). Whole frames instead of the 256 px tiles
  cost 0.35 dB on GoPro and DVD (RVRT was trained on 256 px crops), so the tiles stay.

Layout
  fast.py       the dbisf path (FastRVRT mixin, Triton kernels gda_op / warp_op, tiles)
  net.py        RVRT (the full network + restore()), fold()
  encoder.py    RVRTEncoder: SpyNet + the shallow feature extraction (features at 1/4)
  blocks/       common.py, spynet.py, swin.py, gda.py (guided deformable attention), upsample.py
"""
from .encoder import RVRTEncoder
from .net import RVRT, fold

ENCODER = "RVRTEncoder"
ENCODER_PREFIX = ""
__all__ = ["RVRT", "RVRTEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

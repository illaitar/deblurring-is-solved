"""Shift-Net+ (Dasong Li et al., "A Simple Baseline for Video Restoration with Grouped Spatial-temporal Shift",
CVPR 2023) for inference: dbis-Shift-NetPlus (GoPro weights), dbis-Shift-NetPlus-DVD (DVD weights), and
dbisf-Shift-NetPlus (the fast version of the GoPro model: ShiftNetPlus(fast=True), rounded weights).

Credits and licenses
  Shift-Net   https://github.com/dasongli1/Shift-Net (commit 450a4f2), by Dasong Li et al. The repository states NO
              license (no LICENSE file, none in the README). Architecture (basicsr/models/archs/gshift_deblur1.py,
              GShiftNet), inference procedure and the weights (net_gopro_deblur.pth, net_dvd_deblur.pth, Google Drive
              links in the README) are theirs. Without a license no reuse rights are granted: ask the authors before
              redistributing the weights.
This package is a re-implementation in plain PyTorch with the authors' module and weight names.

What differs from the authors' code, none of it changing the computation: LayerNorm2d is a plain forward (the
authors' autograd Function has the same forward ops); the repeated blocks are built in loops; restore() pads H and W
to a multiple of 8 by replication (the authors' code has no padding and needs multiples of 8).
Benchmark preset (runs/baselines/shiftnet/run_shift.py): fp16 as net.half(), windows of 52 input frames -> 48 outputs,
the clip padded in time by the edge frame repeated twice at both ends.

dbisf (fast=True, blocks/fast.py): a folded float16 copy (layer norm scale/shift, RepConv / RepConv2 + identity and
beta folded into convs), channels_last; each window runs as per-frame parts (stage 0 and the encoder side of the
temporal U-Net), the temporal decoder on the dependency cone of the wanted frames only (exact: the same outputs as the
whole-window forward), and the per-frame tail. A streaming caller (the benchmark's 21-frame sliding window, centre
emitted) computes the per-frame parts once per frame and the decoder on the cone of one frame.

Layout: net.py (ShiftNetPlus, fold), encoder.py (ShiftNetPlusEncoder: feat_extract + stage 0, per frame), blocks/
layers.py (norm, CAB, gated CAB1/CAB2, up/down), shift.py (grouped spatial-temporal shift block), unet.py (TFR_UNet,
the temporal Encoder2), fast.py (dbisf: FastGated, the cone).
"""
from .encoder import ShiftNetPlusEncoder
from .net import ShiftNetPlus, fold

ENCODER = "ShiftNetPlusEncoder"
ENCODER_PREFIX = ""
__all__ = ["ShiftNetPlus", "ShiftNetPlusEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

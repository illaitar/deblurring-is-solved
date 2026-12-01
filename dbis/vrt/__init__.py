"""VRT (Liang, Cao, Fan, Zhang, Ranjan, Li, Timofte and Van Gool, "VRT: A Video Restoration Transformer", IEEE TIP 2024,
arXiv 2201.12288) for video deblurring: dbis-VRT (GoPro, task 006), dbis-VRT-DVD (task 005), dbis-VRT-REDS (task 007).
Credits and licenses
  VRT     https://github.com/JingyunLiang/VRT (commit 94a5f504eb84aedf1314de5389f45f4ba1c2d022), by Jingyun Liang et al.
          The repository's LICENSE is Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0):
          NON-COMMERCIAL USE ONLY. models/network_vrt.py carries the header "Copyright (c) Facebook, Inc. and its
          affiliates. This source code is licensed under the BSD license" (parts from Video Swin Transformer / KAIR).
          Architecture, test procedure (main_test_vrt.py) and the released checkpoints
          (006/005/007_VRT_videodeblurring_{GoPro,DVD,REDS}.pth, SpyNet weights included) are theirs.
  SpyNet  Ranjan and Black, CVPR 2017 (the basicsr implementation vendored by VRT); timm's helper code (DropPath,
          trunc_normal_) is not needed at inference and is not copied.
This package is a re-implementation in plain PyTorch (torch, torchvision.ops.deform_conv2d as the authors). blocks/ is
the authors' code copied verbatim (generated from network_vrt.py) with these changes, none of which changes the maths:
  * einops rearrange / Rearrange -> permute / reshape layers without weights (blocks/layers.py), so nn.Sequential
    indices and the weight names stay the authors'; numpy ceil -> math.ceil
  * torch.utils.checkpoint removed (the authors hard-code it in Stage.residual_group2; at inference it only calls the
    function); training checkpointing comes from dbis/train.py via train_checkpoint
  * DropPath -> Identity (drop_path 0 at inference), no random init in __init__ (meta-device build), no SpyNet download
  * only the deblurring configuration: upscale 1, pa_frames 2, no non-blind denoising, no frame interpolation branch
restore() reproduces main_test_vrt.py test_video + test_clip (net.py). One deviation: when a frame is smaller than the
tile, the authors' tiler would feed an unpadded patch; here the whole frame is flip-padded to a multiple of 8 instead.
dbisf-VRT (VRT(fast=True), fast.py; GoPro checkpoint 006 only): the same network and test plan, computed faster -
fused FlexAttention / SDPA with the position bias and shifted-window mask inside the kernel, batched warping and SpyNet,
bfloat16 autocast (float16 overflows in VRT), one torch.compile graph - with weights rounded per output channel to
std/32 (qc32, 17.5 MB; the architecture's constant buffers are rebuilt at load).
Layout (the same for every method of dbis):
  net.py      VRT (the full network, restore() window/tile logic), fold() (checkpoint -> state dict, same names)
  encoder.py  VRTEncoder: SpyNet, input warping, conv_first and stages 1-4 (dbis.load_encoder)
  fast.py     the dbisf fast path (class swaps of the attention / group / stage / SpyNet modules, same weights)
  blocks/     flow.py, dcn.py (DCNv2PackFlowGuided), spynet.py, window.py, attention.py (TMSA), stage.py, layers.py
"""
from .encoder import VRTEncoder
from .net import VRT, fold

ENCODER = "VRTEncoder"
ENCODER_PREFIX = ""
__all__ = ["VRT", "VRTEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

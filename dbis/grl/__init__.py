"""GRL (Li, Fan, Xiang, Demandolx, Ranjan, Timofte, Van Gool, "Efficient and Explicit Modelling of Image
Hierarchies for Image Restoration", CVPR 2023, arXiv 2303.00748) for inference: GRL-B for motion deblurring,
dbis-GRL-B (whole frame) and dbis-GRL-Btiled (tiles 480, overlap 48), each trained on GoPro, RealBlur-J and
RealBlur-R (the authors' three released db_motion checkpoints).

Credits and licenses
  GRL  https://github.com/ofsoundof/GRL-Image-Restoration (commit 3123fca), MIT License (the repository's LICENSE,
       Copyright (c) 2023 Yawei Li). Architecture (models/networks/grl.py, models/common/mixed_attn_block_efficient.py,
       mixed_attn_block.py, ops.py, swin_v1_block.py), the test configuration (config/model/grl/grl_base.yaml +
       config/experiment/db_motion/grl_p480.yaml, tiles 480 / overlap 48 in engines/base.py) and the weights are theirs.
This package is a re-implementation in plain PyTorch (no timm, fairscale, omegaconf or numpy).

What differs, none of it changing the computation:
  * the relative-coordinate tables, relative-position indices and shift masks are rebuilt per input size and cached
    (the authors register them as buffers for the 480 x 480 training size and rebuild them on the CPU in every call
    for any other size); they are not in the weights;
  * only the GRL-B configuration is implemented (linear QKV, avgpool anchors, one stage, 1conv, local connection,
    upsampler "", no dropout / drop path at inference).
The network reflect-pads to a multiple of 96 itself, subtracts its RGB mean and crops back. The benchmark ran it in
float32 (float16 autocast overflows on GoPro: 8.6 dB; the residual stream reaches 6e3 and the last stage's conv 1.5e5).

dbisf-GRL-B and dbisf-GRL-Btiled (GRL(fast=True), the GoPro weights rounded per channel to std / 128, one file for
both): the same network through blocks/fast.py: attention biases computed once instead of in every call, fused
attention (scaled_dot_product_attention) with the shift masks only on the border windows, float16 for the linear
layers, convs and attention around a float32 residual stream (the last stage's conv on its input / 32), compiled;
dbisf-GRL-Btiled runs the 6 tiles of a 1280x720 frame in one call. Frames whose fast output is not finite are
recomputed by the exact path in float32.

Layout (the same for every method of dbis):
  net.py        the full network: GRL (restore()), fold() (the authors' Lightning checkpoint -> the state dict)
  encoder.py    GRLEncoder: conv_first, norm_start, the seven transformer stages, norm_end (all at full resolution)
  blocks/       ops.py (layouts, windows, tables / indices / masks), attention.py (window + anchored stripe
                attention, CPB bias), stage.py (CAB, MLP, the transformer block and stage), fast.py (dbisf)
"""
from .encoder import GRLEncoder
from .net import GRL, fold

ENCODER = "GRLEncoder"
ENCODER_PREFIX = ""
__all__ = ["GRL", "GRLEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

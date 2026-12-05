"""NAFNet+ORNet: NAFNet-64 (GoPro) followed by ORNet, the output refinement network of Ryou et al., "Beyond the Ground
Truth: Enhanced Supervision for Image Restoration", CVPR 2026 (arXiv 2512.03932), for inference: dbis-NAFNetPlusORNet.

ORNet: architecture and weights by the authors, https://github.com/dhryougit/Beyond-the-Ground-Truth (commit 369b93b),
checkpoint ORNet.pkl (README Google Drive link). The repository states NO license (no LICENSE file, no terms in the
README): its code and weights carry no stated terms of use.
NAFNet-64: Chen et al., "Simple Baselines for Image Restoration", ECCV 2022, https://github.com/megvii-research/NAFNet,
MIT License, Copyright (c) 2022 megvii-model; checkpoint NAFNet-GoPro-width64.pth (dbis.nafnet, plain: global channel
attention, as the benchmark adapter builds it with fastbl.b_nafnet(64, False)).
This package is a re-implementation in plain PyTorch; the NAFNet part is dbis.nafnet.

The pipeline (the benchmark adapter eval/adapters/nb_img.py b_nafnet_ornet, after the authors' test_refinement.py):
NAFNet-64 restores the frame, the result is clamped to [0, 1] and rounded to 8 bits (floor(255 y + 0.5) / 255: the
authors refine saved PNGs of a base model), then ORNet refines it. ORNet is a NAFNet-64 U-Net (1, 1, 1, 1 encoder
blocks, 1 middle, 1, 1, 1, 1 decoder) whose input has a fourth channel, a constant map of the refinement strength c
(cond; test_refinement.py cond_list = [0.3], the paper's lambda = 0.3 at evaluation); it predicts a residual on the
zero-padded (multiple of 16) image. c = 0 gives back the base output (checked by the benchmark: 8 frames, 0.0 dB).
ORNet and its GT enhancer CFMG (not used at test time) were trained on GoPro + SIDD towards "enhanced" targets
(OSEDiff super-resolved ground truth mixed in the frequency domain): a perceptual refinement whose GoPro PSNR is below
the base network's (the paper reports no PSNR for it).

fold(ornet_sd, nafnet_sd) (net.py) takes the two checkpoints in this order (the source ORNet.pkl first, then its
"extra" NAFNet-GoPro-width64.pth, key "params"), folds the NAFBlocks of each as dbis.nafnet.fold does and writes them
under refiner.* and base.* of one state dict, so one weight file holds both parts.

Layout (the same for every method of dbis):
  net.py        the full network: NAFNetPlusORNet (base NAFNet, 8-bit rounding, refiner; restore()), fold()
  encoder.py    NAFNetPlusORNetEncoder: the encoder of the base NAFNet-64 (its weights under base.*)
  blocks/       refiner.py: ORNet, the NAFNet U-Net with the strength map as a fourth input channel
"""
from .encoder import NAFNetPlusORNetEncoder
from .net import NAFNetPlusORNet, fold

ENCODER = "NAFNetPlusORNetEncoder"   # dbis.load_encoder: the encoder class and the prefix of its weights in the state dict
ENCODER_PREFIX = "base."
__all__ = ["NAFNetPlusORNet", "NAFNetPlusORNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

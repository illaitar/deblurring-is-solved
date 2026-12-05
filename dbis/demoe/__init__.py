"""DeMoE (Feijoo, Garrido-Mellado, Rim, Garcia, Conde, "Towards Unified Image Deblurring using a Mixture-of-Experts
Decoder", arXiv 2508.06228, 2025) for inference: dbis-DeMoE-AIOBlur and dbis-DeMoE-synthGM-AIOBlur.

Architecture and weights by the authors: https://github.com/cidautai/DeMoE (commit b94965e), checkpoint DeMoE.pt from
Hugging Face Cidaut/DeMoE. License (LICENSE of the repository and the Hugging Face model card):
Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), Copyright (c) 2025 Fundacion CIDAUT.
NON-COMMERCIAL USE ONLY: the code and the weights may not be used for commercial purposes, and derived works must be
shared under the same license. This package is a re-implementation in plain PyTorch.

The network: a NAFNet-32 U-Net (encoder 2, 2, 2, 2 blocks; middle 2; decoder 2, 2, 2, 2) whose bottleneck and each
decoder stage are followed by a mixture-of-experts block (5 NAFBlocks, one per blur type; options/inference/DeMoE.yml:
k_used = 1, so one expert runs). A small classification head on the bottleneck (before the middle blocks) picks the
expert: the router, the authors' "-t auto". The five experts (archs/DeMoE.py TASKS): defocus (DPDD), global_motion
(RealBlur), local_motion (ReLoBlur), synth_global_motion (GoPro), low_light (LOLBlur).
  dbis-DeMoE-AIOBlur          task="auto": the router (inference.sh default; the benchmark row DeMoE@AIOBlur)
  dbis-DeMoE-synthGM-AIOBlur  task="synth_global_motion": the GoPro expert forced (row DeMoE-synthGM@AIOBlur)
Trained on AIO-Blur (GoPro, RealBlur-J, ReLoBlur, LOLBlur, DPDD).

fold() (net.py) renames the authors' CustomSequential (modules_list) to plain Sequential and folds the LayerNorm scale
and shift and the residual scales of every NAFBlock into the convolutions after them, as dbis.nafnet does; the router's
BatchNorms are kept as the authors' tensors.

Layout (the same for every method of dbis):
  net.py        the full network: DeMoE (restore()), fold() (the authors' checkpoint -> the state dict of DeMoE)
  encoder.py    DeMoEEncoder: the NAFNet encoder of dbis.nafnet with DeMoE's sizes (intro, four stages, middle blocks)
  blocks/       moe.py (the mixture-of-experts block), router.py (the classification head that picks the expert); the
                NAFBlock is dbis.nafnet's
"""
from .encoder import DeMoEEncoder
from .net import DeMoE, fold

ENCODER = "DeMoEEncoder"         # dbis.load_encoder: the encoder class and the prefix of its weights in the state dict
ENCODER_PREFIX = ""
__all__ = ["DeMoE", "DeMoEEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

"""ProRes (Ma et al., "ProRes: Exploring Degradation-aware Visual Prompt for Universal Image Restoration",
arXiv 2306.13653, 2023) for inference: dbis-ProRes.

Architecture, weights and task prompts by the authors: https://github.com/leonmakise/ProRes (commit
8e028c95ad3019a09930d25279c4b996f92f723b), MIT License, Copyright (c) 2023 Jiaqi Ma. Parts of their code come from
ViTDet / detectron2 (util/vitdet_utils.py, Apache-2.0, Copyright (c) Facebook, Inc. and its affiliates) and MAE / timm.
This package is a re-implementation in plain PyTorch.

dbis-ProRes gives the outputs of the authors' uip_vit_large_patch16_input448x448_win_dec64_8glb_sl1 (models_ours.py)
with checkpoint-49.pth (prores_vitl_pretrained_sl1_mprnetprompt_add, trained on a mix of deblurring (GoPro), deraining,
denoising (SIDD) and low-light sets) and the learned deblurring prompt datasets/low_level/deblur.npy, run as the
authors' test (demo/ours_inference_deblur_v2.py): the frame is resized to 448x448 with Pillow's bicubic resize
(reproduced bit for bit in blocks/pil_resize.py), normalised, prompted, restored and resized back (bicubic). The model
always sees 448x448, whatever the frame size.

Layout (the same for every method of dbis):
  net.py        the full network: ProRes (restore()), fold() (checkpoint + prompt -> the state dict of ProRes)
  encoder.py    ProResEncoder: patch embedding, position embedding and the 24 ViT-L blocks (four 1/16 token maps of
                the 448x448 input), which dbis.load_encoder() loads alone
  blocks/       vit_block.py (attention with decomposed relative positions, MLP, block), layernorm2d.py (decoder
                norm), pil_resize.py (Pillow's bicubic resize in PyTorch)
"""
from .encoder import ProResEncoder
from .net import ProRes, fold

ENCODER = "ProResEncoder"
ENCODER_PREFIX = ""
__all__ = ["ProRes", "ProResEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

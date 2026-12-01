"""VLU-Net (Zeng et al., "Vision-Language Gradient Descent-driven All-in-One Deep Unfolding Networks", CVPR 2025)
for inference: dbis-VLU-Net.

Architecture and weights by the authors: https://github.com/xianggkl/VLU-Net, commit
b714efc894e71a6aaf097b30689a376432a301de. The repository states NO license (no LICENSE file, none in the README), so
the code and the released weights carry no granted rights beyond what their authors allow; ask them before any reuse
beyond research. The degradation extractor is a fine-tuned open_clip ViT-B/32 (open_clip: MIT License, Copyright (c)
2012-2021 Gabriel Ilharco, Mitchell Wortsman, Nicholas Carlini, Rohan Taori, Achal Dave, Vaishaal Shankar, John Miller,
Hongseok Namkoong, Hannaneh Hajishirzi, Ali Farhadi, Ludwig Schmidt; its initial weights laion2b_s34b_b79k). This
package is a re-implementation in plain PyTorch.

dbis-VLU-Net gives the outputs of the authors' VLUNet(de_dim=7) + DA_adapter (net/Final.py, net/clip.py, the
five-task checkpoint 5task_vlunet.ckpt, test task NHRBL) as the benchmark runs them: the 512-d degradation vector is
the adapted CLIP image feature of the 224 CLIP view of the frame (Resize 224 bicubic, CenterCrop 224, OpenAI
normalisation), the frame replicate-padded to a multiple of 16. The authors' forward feeds the image branch of level 1
through down1_2 (not down1_2_i); this port keeps that, and keeps the unused down1_2_i weights.

Layout:
  net.py        VLUNet (restore()), fold() (the Lightning checkpoint -> the state dict of VLUNet)
  encoder.py    VLUNetEncoder: the CLIP degradation extractor, patch embeddings, encoder levels 1-3 and the latent
  blocks/       restormer.py (LayerNorm, GDFN, MDTA, transformer block, resizing), unfolding.py (GDM, cross attention,
                DUN_BaseBlock), clip.py (ViT-B/32 image tower, adapter, the 224 view)
"""
from .encoder import VLUNetEncoder
from .net import VLUNet, fold

ENCODER = "VLUNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["VLUNet", "VLUNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

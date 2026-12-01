"""SwinIR as the DCPT backbone, for inference: dbis-DCPT-SwinIR.

Network: SwinIR (Liang et al., "SwinIR: Image Restoration Using Swin Transformer", ICCV Workshops 2021,
https://github.com/JingyunLiang/SwinIR, Apache License 2.0), in the modified form of DCPT (Hu et al., "Universal Image
Restoration Pre-training via Degradation Classification", ICLR 2025, https://github.com/MILab-PKU/dcpt, commit
edd4c7ac320de52224ef1b8665ecdfb86e3e25dd). The DCPT repository states NO license (no LICENSE file, none in the
README); its weights (dcpt_swinir_5d.pth, all-in-one 5 degradations incl. GoPro deblurring) are used here for research
only. This package is a re-implementation in plain PyTorch.

DCPT's swinir_arch.py differs from the original SwinIR: no relative position bias, no shifted-window attention mask,
the RSTBs are named encode_layers.0-2 and decode_layers0-2. dbis keeps those names, so fold() only casts.

Layout:
  net.py        SwinIR (restore()), fold()
  encoder.py    SwinIREncoder: conv_first, patch_embed.norm and encode_layers
  blocks/       swin.py (window attention, Swin block), rstb.py (RSTB)
"""
from .encoder import SwinIREncoder
from .net import SwinIR, fold

ENCODER = "SwinIREncoder"
ENCODER_PREFIX = ""
__all__ = ["SwinIR", "SwinIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

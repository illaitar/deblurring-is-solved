"""PromptIR (Potlapalli, Zamir, Khan, Khan, "PromptIR: Prompting for All-in-One Blind Image Restoration",
NeurIPS 2023) for inference, with the weights of DCPT (Hu et al., "Universal Image Restoration Pre-training via
Degradation Classification", ICLR 2025): dbis-DCPT-PromptIR.

Architecture: https://github.com/va1shn9v/PromptIR (MIT License, Copyright (c) 2023 Vaishnav Potlapalli).
Checkpoint and the copy of the architecture followed here: https://github.com/MILab-PKU/dcpt, commit
edd4c7ac320de52224ef1b8665ecdfb86e3e25dd, basicsr/archs/promptir_arch.py, dcpt_promptir_5d.pth (key params_ema,
all-in-one 5-degradation training that includes GoPro deblurring). The DCPT repository states NO license (no LICENSE
file, none in the README), so the reuse terms of its weights are unknown. This package is a re-implementation in plain
PyTorch (no einops / basicsr); weight names are the authors', fold() only casts to float32.

dbis-PromptIR-UniMotionDeblur: the same architecture trained on the unified UniMotionDeblur set (GoPro, HIDE, REDS,
RSBlur, LOLBlur, RealBlur-J, RealBlur-R) by Mao et al., "DeepRFTv3: Deep Residual Fourier Convolution for Unified Image
Deblurring" (arXiv 2610.12941). Weights: https://huggingface.co/XintianMao1997/UniMotionDeblur (revision
b45deabc5c3494cf7ee33b0d2abc71a819831797, ckpts/PromptIR/uniMotionDeblur.pth, key params_ema), Apache-2.0 as the
model card states. Code: https://github.com/INVOKERer/DeepRFTv3 (commit 65cbda27500ebcb5349dd61e84a13be91cff0a49,
basicsr/archs/promptir_arch.py = DCPT's file; no license stated in that repository). Run in float32
(PromptIR(precision="fp32")) as its benchmark.

Layout:
  net.py        PromptIR (restore()), fold()
  encoder.py    PromptIREncoder: patch embedding, encoder levels 1-3, latent (features at 1, 1/2, 1/4, 1/8)
  blocks/       norm.py (channel LayerNorm), attention.py (MDTA), feedforward.py (GDFN), transformer.py,
                resample.py (patch embedding, pixel-(un)shuffle), prompt.py (PromptGenBlock)
"""
from .encoder import PromptIREncoder
from .net import PromptIR, fold

ENCODER = "PromptIREncoder"
ENCODER_PREFIX = ""
__all__ = ["PromptIR", "PromptIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

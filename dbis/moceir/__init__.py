"""MoCE-IR (Zamfir, Wu, Mehta, Tan, Paudel, Zhang, Timofte, "Complexity Experts are Task-Discriminative Learners for
Any Image Restoration", CVPR 2025) for inference: dbis-MoCE-IR (dim 48) and dbis-MoCE-IR-S (dim 32), the all-in-one
five-degradation (AIO5) checkpoints.

Architecture and weights by the authors: https://github.com/eduardzamfir/MoCE-IR (commit
94203ce86052fbcbfb711e17138b178193284db3). License as the repository states it: CC BY-NC-SA 4.0
(Attribution-NonCommercial-ShareAlike 4.0 International), https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.
NON-COMMERCIAL: the code and the weights may not be used commercially; derivatives must be shared under the same
license. This package is a re-implementation in plain PyTorch (no einops / fvcore).

Noise at test time: the authors' router adds Gaussian noise (std 1/4) to the gate logits also in eval mode, so the
expert chosen can depend on the random draw. dbis draws it from a generator seeded with MoCEIR.seed (default 0) at
every forward call, which reproduces the benchmark (torch.manual_seed(0) before every frame).

dbis-MoCE-IR-UniMotionDeblur: MoCE-IR trained on the unified UniMotionDeblur set (GoPro, HIDE, REDS, RSBlur, LOLBlur,
RealBlur-J, RealBlur-R) by Mao et al., "DeepRFTv3: Deep Residual Fourier Convolution for Unified Image Deblurring"
(arXiv 2610.12941). Weights: https://huggingface.co/XintianMao1997/UniMotionDeblur (revision
b45deabc5c3494cf7ee33b0d2abc71a819831797, ckpts/MoCEIR/uniMotionDeblur.pth, key params_ema), Apache-2.0 as the model
card states. Code: https://github.com/INVOKERer/DeepRFTv3 (commit 65cbda27500ebcb5349dd61e84a13be91cff0a49,
basicsr/archs/MoceIR_arch.py, a copy of the authors' moce_ir.py: the architecture code stays CC BY-NC-SA 4.0; the
fork states no license of its own). The fork's defaults: heads (1, 1, 1, 1), with_complexity (training loss only);
the same noisy gate, seeded 0 before every frame by its benchmark adapter; replicate pad to 8 (mult=8).

Layout:
  net.py        MoCEIR (restore()), fold() (Lightning checkpoint -> state dict, prefix "net." stripped)
  encoder.py    MoCEIREncoder: patch_embed, enc (3 stages + downsampling), latent (1/1 ... 1/8 features)
  blocks/       transformer.py (LayerNorm, attention, FFN, encoder block), experts.py (FFT experts, router,
                adapter, decoder block, frequency embedding)
"""
from .encoder import MoCEIREncoder
from .net import MoCEIR, fold

ENCODER = "MoCEIREncoder"
ENCODER_PREFIX = ""
__all__ = ["MoCEIR", "MoCEIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

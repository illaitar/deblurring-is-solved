"""SLAIR (all-in-one image restoration in the latent space of a VA-VAE with a LightningDiT flow model) for inference:
dbis-SLAIR.

Architecture and weights by the authors: https://github.com/Fightforql/SLAIR (commit
8fe375cf96bf9a377947dee1350b2eda3caad7ad), MIT License, Copyright (c) 2024 HUST Vision Lab (the LICENSE file of the
repository, inherited from LightningDiT / VA-VAE). Weights: Hugging Face ash1313/SLAIR (Setting-II, 5 tasks), whose
model card states no license of its own. No paper or venue is given in the repository. This package is a
re-implementation in plain PyTorch.

dbis-SLAIR gives the outputs of the benchmark adapter (eval/adapters/nb_aio.py, b_slair(False)): the native frame,
replicate-padded to 16, the VA-VAE f16d32 encoder (vavae.ckpt, built without LoRA: the released file holds a plain VAE),
a posterior sample with torch seed 0 per frame, latent normalisation by setting-ii/5task-val.pt, LightningDiT-XL/1
(EMA weights of setting-ii/0100000.pt) integrated by Euler on 5 time points, the decoder with the fusion layers of
setting-ii/decoder.pt, and the authors' 8-bit cast. The authors' batch_inference.py instead resizes every frame to
720x720 (Lanczos) and back; that protocol (SLAIR_sq720 of the adapter) is not a leaderboard row and is not ported.

Layout (the same for every method of dbis):
  net.py        the full network: SLAIR (restore()), fold() (the four released files -> the state dict of SLAIR)
  encoder.py    SLAIREncoder: the VA-VAE encoder and quant_conv (features at 1, 1/2, 1/4, 1/8, 1/16, then the
                latent moments), which dbis.load_encoder() loads alone
  blocks/       vae.py (VA-VAE encoder / decoder), fusion.py (Fuse_sft_block_RRDB), dit.py (LightningDiT),
                rope.py (2-D RoPE with the authors' resolution rule)
"""
from .encoder import SLAIREncoder
from .net import SLAIR, fold

ENCODER = "SLAIREncoder"
ENCODER_PREFIX = ""
__all__ = ["SLAIR", "SLAIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

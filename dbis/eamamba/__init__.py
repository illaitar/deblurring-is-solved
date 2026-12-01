"""EAMamba (Lin et al., "EAMamba: Efficient All-Around Vision State Space Model for Image Restoration", ICCV 2025)
for inference: dbis-EAMamba.

Architecture and weights by the authors: https://github.com/daidaijr/EAMamba, commit
478f86bf2701f177d88d65b203c12966fd22eb39. The repository states no license (no LICENSE file, none in the README):
all rights stay with the authors; use of the weights and code is not licensed for any purpose by the repository.
This package is a re-implementation in plain PyTorch.

The selective scan of mamba_ssm (a CUDA kernel) is replaced by a two-level chunked scan in PyTorch (blocks/scan.py):
the same recurrence in float32, different rounding order. The diagonal scan order is built with argsort instead of the
authors' Python loops (same permutation).

Layout:
  net.py        EAMamba (restore()), fold() (gopro.pth ["model"]["sd_e"] -> our state dict, same names)
  encoder.py    EAMambaEncoder: patch_embed, encoder levels 1-3, downsamplings, latent (1, 1/2, 1/4, 1/8)
  blocks/       block.py (MambaFormerBlock, LayerNorm, SimpleFFN, GDFN, resizing), mamba.py (ExtendedMamba),
                scan.py (ScanTransform, selective_scan)
"""
from .encoder import EAMambaEncoder
from .net import EAMamba, fold

ENCODER = "EAMambaEncoder"
ENCODER_PREFIX = ""
__all__ = ["EAMamba", "EAMambaEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

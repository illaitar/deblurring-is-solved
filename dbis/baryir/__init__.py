"""BaryIR (Tang et al., "Learning Continuous Wasserstein Barycenter Space for Generalized All-in-One Image
Restoration", TPAMI 2026, arXiv 2602.23169) for inference: dbis-BaryIR.

Architecture and weights by the authors: https://github.com/xl-tang3/BaryIR (commit
af5cb9ac57d142874f08f267523f122fd927b86d), MIT License, Copyright (c) 2026 Xiaole Tang. The network code of the
authors builds on Restormer / PromptIR blocks (Zamir et al., Potlapalli et al.). This package is a re-implementation in
plain PyTorch of BaryNet(decoder=True) of model_bary.py.

Checkpoint: model_allBaryNet__61_1.0_5D.pt, the 5-degradation all-in-one release (trained on a mix including GoPro).
It pickles the whole nn.Module under key "BaryIR", so it cannot be read with weights_only=True: take its state_dict()
once (after checking the pickle's globals, as the benchmark adapter nb_aio.py does) and fold() that.

Layout:
  net.py        BaryIR (restore()), fold()
  encoder.py    BaryIREncoder: patch embedding, encoder levels 1-3 and the layer-normed source latent (1/8)
  blocks/       transformer.py (Restormer block: LayerNorm, MDTA, GDFN), resample.py (Downsample, Upsample)
"""
from .encoder import BaryIREncoder
from .net import BaryIR, fold

ENCODER = "BaryIREncoder"
ENCODER_PREFIX = ""
__all__ = ["BaryIR", "BaryIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

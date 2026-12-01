"""PVDNet (Son, Lee, Cho, Lee, "Recurrent Video Deblurring with Blur-Invariant Motion Estimation and Pixel Volumes",
ACM TOG 2021) for inference: dbis-PVDNet (GoPro = "nah" weights) and dbis-PVDNet-DVD.

Credits and licenses
  PVDNet      https://github.com/codeslake/PVDNet (commit f29db89), GNU Affero General Public License v3.0 (AGPL-3.0),
              Copyright (c) the authors (Junyong Lee, POSTECH). Architecture (models/archs/PVDNet.py, liteFlowNet.py,
              models/pixel_volume.py, models/trainers/trainer.py DeblurNet), inference procedure (eval.py) and the
              weights (PVDNet_nah.pytorch, PVDNet_DVD.pytorch) are theirs. AGPL-3.0 is a strong copyleft license: this
              package, being derived from their code, is under AGPL-3.0 as well.
  LiteFlowNet BIMNet is LiteFlowNet (Hui, Tang, Loy, CVPR 2018) in the PyTorch port of S. Niklaus (pytorch-liteflownet),
              retrained by the PVDNet authors on blurry frames.
This package is a re-implementation in plain PyTorch: the CuPy correlation kernel of LiteFlowNet is written as 49
shifted products (blocks/bimnet.py correlation; same values up to the order of the float sums), the nearest
grid_sample at integer positions of the pixel volume is an index gather (the same values).

Layout (the same for every method of dbis):
  net.py        the full network: PVDNet (restore(), step()), fold()
  encoder.py    PVDNetEncoder: BIMNet, the pixel volume, the restoration network's encoder (d0, d1, temp)
  blocks/       bimnet.py (LiteFlowNet, correlation, warp), pixel_volume.py, restoration.py (ResBlock, Restoration)
"""
from .encoder import PVDNetEncoder
from .net import PVDNet, fold

ENCODER = "PVDNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["PVDNet", "PVDNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

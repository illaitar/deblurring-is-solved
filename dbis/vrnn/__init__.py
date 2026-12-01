"""VRNN (Yadong Wang and Xiangzhi Bai, "Versatile recurrent neural network for wide types of video restoration",
Pattern Recognition 138, 109360, 2023) for inference: dbis-VRNN, and dbisf-VRNN (the same class with fast=True:
float16, FastRDB, every frame encoded once, window 10; see net.py and blocks/fast.py).

Credits and licenses
  VRNN   https://github.com/Ydo-W/Versatile-recurrent-neural-network (commit 5f35e2b), by Yadong Wang and Xiangzhi Bai.
         The repository states NO license (no LICENSE file, nothing in the README): all rights stay with the authors.
         Architecture, inference procedure (test.py) and the weights (checkpoints/VRNN_GOPRO.pth, shipped in the
         repository) are theirs. The README calls the repository a demo on a small GoPro subset; whether the checkpoint
         was trained on the full GoPro train set is not stated.
This package is a re-implementation in plain PyTorch with the authors' module and weight names (fusion_new is the class
Fusion here, its weights keep the names fusion.*). VRNN.forward takes RGB in [0, 1] and does the BGR 0..255 conversion
and the 0..255 clamp of the authors' test.py inside.

Layout (the same for every method of dbis):
  net.py        the full network: VRNN (restore()), fold() (the authors' checkpoint -> the state dict)
  encoder.py    VRNNEncoder: the forward and backward recurrent cells; forward() gives the per-frame features of the
                forward cell at 1, 1/2 and 1/4 of the frame size
  blocks/       rdb.py (convs, RDB, RDNet), cell.py (RNNcell), fusion.py (channel/spatial attention, Fusion),
                reconstructor.py (decoder), fast.py (dbisf: FastRDB)
"""
from .encoder import VRNNEncoder
from .net import VRNN, fold

ENCODER = "VRNNEncoder"
ENCODER_PREFIX = ""
__all__ = ["VRNN", "VRNNEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

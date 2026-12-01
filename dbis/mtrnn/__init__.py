"""MT-RNN (Park, Kang, Chun, "Multi-Temporal Recurrent Neural Networks for Progressive Non-Uniform Single Image
Deblurring with Incremental Temporal Training", ECCV 2020) for inference: dbis-MT-RNN, dbisf-MT-RNN.

Architecture and weights (model_best.pt, in the repository) by the authors: https://github.com/Dong1P/MTRNN, commit
e27c29b8b720050e1f8b5788f8373ad505ba708b. The repository states NO LICENSE: all rights stay with the authors.
This package is a re-implementation in plain PyTorch.

Inference as the authors' test.py: input in 0..255, 6 recurrent passes, the first pass starts from the input with
its own features in place of the recurrent ones, the last estimate is the output.

dbisf-MT-RNN: MTRNN(fast=True), the same weights through blocks/fast.py (biases / 255 so float16 does not
overflow, mean shifts folded, the last upsampling as a sub-pixel conv, full-resolution 3x3 convs in Triton
(blocks/triton_conv.py)); default precision fp16.

Layout: net.py (MTRNN, fold), encoder.py (MTRNNEncoder: sub_mean, conv1_* .. conv4_*), blocks/layers.py,
blocks/fast.py and blocks/triton_conv.py (dbisf).
"""
from .encoder import MTRNNEncoder
from .net import MTRNN, fold

ENCODER = "MTRNNEncoder"
ENCODER_PREFIX = ""
__all__ = ["MTRNN", "MTRNNEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

"""InstructIR (Conde, Geigle, Timofte, "InstructIR: High-Quality Image Restoration Following Human Instructions",
ECCV 2024): dbis-InstructIR-7D.

Architecture and weights by the authors: https://github.com/mv-lab/InstructIR
(commit 5959746f21d2eb17c27aec5818536cf24f289138), MIT License, Copyright (c) 2024 Marcos V. Conde.
The NAFBlock is from NAFNet (https://github.com/megvii-research/NAFNet, MIT License, Copyright (c) 2022 megvii-model).
The instruction encoder used once to make the stored embedding is TaylorAI/bge-micro-v2 (MIT).
This package is a re-implementation in plain PyTorch.

The network is a NAFNet U-Net whose stages are each followed by an Instruction Condition Block (ICB) gated by a text
embedding. The benchmark always feeds the same instruction, "Please, clean up this blurry photo." (the authors'
deblurring sample prompt), through their bge-micro-v2 sentence encoder and LM head. That 256-d embedding is a constant,
stored as the buffer `txt` in the weights (fold(im_sd, {"txt": embd})), so no language model is needed at inference.

Layout: net.py (InstructIR, fold), encoder.py (InstructIREncoder: intro, encoder stages + ICBs, middle blocks),
blocks/nafblock.py (NAFBlock, LayerNorm2d), blocks/icb.py (ICB).
"""
from .encoder import InstructIREncoder
from .net import InstructIR, fold

ENCODER = "InstructIREncoder"
ENCODER_PREFIX = ""
__all__ = ["InstructIR", "InstructIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

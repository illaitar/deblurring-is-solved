"""ShuffleFormer (Xiao et al., "Random Shuffle Transformer for Image Restoration", ICML 2023) for
inference: dbis-ShuffleFormer (whole frame, 16 shuffles), dbis-ShuffleFormertiled (512 px tiles, overlap 32, as the
authors' test.py) and dbis-ShuffleFormerr1 (whole frame, one shuffle pass), all from the GoPro checkpoint.

Credits and licenses
  ShuffleFormer  https://github.com/jiexiaou/ShuffleFormer (commit c144699), architecture (shuffleformer.py,
                 ShuffleFormer_B of utils.get_arch), test protocol (test.py, README: repeat_num 16) and the weights
                 (ShuffleFormer_GoPro.pth) are the authors'. The repository states NO LICENSE: all rights are the
                 authors'; ask them before any use beyond research. The code builds on Uformer (MIT).
This package is a re-implementation in plain PyTorch (no einops, no timm).

What differs from the authors' code, none of it changing the computation:
  * the token-map size travels as an argument (the authors take sqrt of the token count, square inputs only);
  * the random row/column permutations come from a random.Random owned by the network (reseeded per frame) instead
    of Python's global random, with the same calls in the same order, so the shuffles are the authors' for seed 0;
  * the gathers and inverse scatters of the shuffle are written as index gathers with the inverse permutation;
  * unused options (shift windows, modulators, masks, dropout, conv projection) are left out.
The benchmark pads with replicate to a multiple of 128 and ran in float16 autocast (restore()'s default here).

dbisf-ShuffleFormer, dbisf-ShuffleFormertiled, dbisf-ShuffleFormerr1 (ShuffleFormer(fast=True), blocks/fast.py and
blocks/winattn.py): the same network, weights and random shuffles, computed in another order. In a shuffle block the
PEG, LayerNorm and q/k/v projection run once instead of on every copy, the shuffle + window partition of every copy is
an index table (built once per input size from the authors' random draws), one Triton kernel gathers q, k, v, attends
inside the windows (relative position bias added) and writes every copy's result back in place, the copies are
averaged and the output projection runs once on the average. Local blocks use the same kernel with the plain windows.
float16 weight copies, tokens as channels_last maps for the convs, the tiles of a frame in one batch, torch.compile of
the network on padded inputs (inductor's layout optimisation off). Weights: qc16 (dbis/wpack.py), one file for all three.

Layout (the same for every method of dbis):
  net.py        ShuffleFormer (restore()), fold()
  encoder.py    ShuffleFormerEncoder: input projection, encoder layers 0-3 with downsamplings, bottleneck (`conv`)
  blocks/       attention.py (window attention), leff.py (LeFF), sampling.py (projections, down/upsampling),
                shuffle.py (BasicLocalBlock, BasicShuffleBlock, BasicShuffleLayer), fast.py (dbisf: tables and the
                reordered blocks), winattn.py (dbisf: the Triton window attention on gathered tokens)
"""
from .encoder import ShuffleFormerEncoder
from .net import ShuffleFormer, fold

ENCODER = "ShuffleFormerEncoder"
ENCODER_PREFIX = ""
__all__ = ["ShuffleFormer", "ShuffleFormerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]

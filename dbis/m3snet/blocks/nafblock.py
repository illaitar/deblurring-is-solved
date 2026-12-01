"""The NAFBlock of M3SNet is the NAFNet block unchanged (LayerNorm scale/shift and beta/gamma folded into the convs),
with the same TLC window mean: reused from dbis/nafnet."""
from ...nafnet.blocks.nafblock import Block, norm, window_mean

__all__ = ["Block", "norm", "window_mean"]

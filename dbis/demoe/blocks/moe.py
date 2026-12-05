"""The mixture-of-experts block of DeMoE (archs/moeblocks.py MoEBlock): n NAFBlocks; each sample of the batch runs its
top-k experts (k = k_used) and sums their outputs weighted by the top-k routing weights, renormalised to sum 1. With
k = 1 the weight is exactly 1 and the output is the chosen expert's output."""
import torch
import torch.nn as nn

from ...nafnet.blocks.nafblock import Block


class MoEBlock(nn.Module):
    def __init__(self, c, n=5, used=1):
        super().__init__()
        self.used = int(used)
        self.num_experts = n
        self.experts = nn.ModuleList([Block(c) for _ in range(n)])

    def forward(self, feat, weights):
        """feat [B, C, H, W], weights [B, n] (the router's softmax or a one-hot task) -> [B, C, H, W]."""
        topk_w, topk_i = torch.topk(weights, self.used, dim=1)
        topk_w = topk_w / topk_w.sum(dim=1, keepdim=True)
        out = torch.zeros_like(feat)
        for e, expert in enumerate(self.experts):
            hit = topk_i == e                                  # (B, k): at most one True per row
            rows = hit.any(1)
            if rows.any():
                w = (topk_w * hit).sum(1)[rows]                # the weight of expert e for each of its samples
                out[rows] += expert(feat[rows]) * w.view(-1, 1, 1, 1)
        return out

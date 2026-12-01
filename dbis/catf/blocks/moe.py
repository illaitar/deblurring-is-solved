"""The mixture of experts of CATF (model/MOE.py): three NAFNet-style experts (the first half of a NAFNet block, the
second half, the full block), top-2 gating on the channel means, no gating noise at inference. The authors' sparse
dispatcher is written as one index_add per expert (the same sums: every sample gets two terms added to zero)."""
import torch
import torch.nn as nn

from .common import LayerNorm2dFn, SimpleGate


class NAFBlock_half1(nn.Module):
    def __init__(self, c, DW_Expand=2):
        super().__init__()
        dw = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.sg = SimpleGate()
        self.norm1 = LayerNorm2dFn(c)

    def forward(self, inp):
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        return self.conv3(x * self.sca(x))


class NAFBlock_half2(nn.Module):
    def __init__(self, c, FFN_Expand=2):
        super().__init__()
        self.sg = SimpleGate()
        ffn = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.norm2 = LayerNorm2dFn(c)

    def forward(self, inp):
        return self.conv5(self.sg(self.conv4(self.norm2(inp))))


class NAFBlock_full(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2):
        super().__init__()
        dw = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.sg = SimpleGate()
        ffn = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.norm1 = LayerNorm2dFn(c)
        self.norm2 = LayerNorm2dFn(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class MoE(nn.Module):
    """forward(x (B, C, H, W)) -> (B, C, H, W) float32: sum over the top-k experts of gate * expert(x), per sample.
    (The authors also return a load-balancing loss, used only in training; it is not computed here.)"""

    def __init__(self, input_size=256, num_experts=3, k=2):
        super().__init__()
        self.num_experts, self.k = num_experts, k
        self.experts = nn.ModuleList([NAFBlock_half1(input_size), NAFBlock_half2(input_size), NAFBlock_full(input_size)])
        self.w_gate = nn.Parameter(torch.zeros(input_size, num_experts))
        self.w_noise = nn.Parameter(torch.zeros(input_size, num_experts))      # training only (noisy gating)
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))

    def gates(self, x):
        logits = x.mean(2).mean(2) @ self.w_gate
        if self.training:
            noise = torch.nn.functional.softplus(x.mean(2).mean(2) @ self.w_noise) + 1e-2
            logits = logits + torch.randn_like(logits) * noise
        top_logits, top_idx = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        g = torch.softmax(top_logits[:, :self.k], dim=1)
        return torch.zeros_like(logits).scatter(1, top_idx[:, :self.k], g)

    def forward(self, x):
        gates = self.gates(x)
        y = None
        for e in range(self.num_experts):
            idx = torch.nonzero(gates[:, e] > 0).flatten()
            if idx.numel() == 0:
                continue
            out = self.experts[e](x[idx]) * gates[idx, e].view(-1, 1, 1, 1)
            if y is None:
                y = torch.zeros((x.shape[0],) + out.shape[1:], device=x.device)
            y = y.index_add(0, idx, out.float())
        return y

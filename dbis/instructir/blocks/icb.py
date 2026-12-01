"""Instruction Condition Block (InstructIR paper Sec. 3.3): scale and shift, text gating, a NAFBlock, residual."""
import torch
import torch.nn as nn

from .nafblock import NAFBlock


class ICB(nn.Module):
    def __init__(self, c, text_dim=256):
        super().__init__()
        self.fc = nn.Linear(text_dim, c)
        self.block = NAFBlock(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x, txt):
        g = torch.sigmoid(self.fc(txt)).unsqueeze(-1).unsqueeze(-1)
        return self.block((x * self.gamma + self.beta) * g) + x

"""A linear layer with RealVDeblur's LoRA factors kept beside the Wan2.1 weight (model/src/lora.py GeneralLoRALoader).
The authors merge each pair into the weight once, after the base model has been cast to the pipeline's dtype and moved
to the GPU: weight = weight + 1 * (lora_B @ lora_A), the product and the sum in that dtype. merge() does exactly that
(RealVDeblur._prepare calls it before the first forward), then zeroes the factors so a merged state dict stays valid."""
import torch
import torch.nn as nn


class LoRALinear(nn.Linear):
    def __init__(self, in_features, out_features, rank=64, bias=True):
        super().__init__(in_features, out_features, bias=bias)
        self.register_buffer("lora_up", torch.zeros(out_features, rank))      # lora_B.default.weight
        self.register_buffer("lora_down", torch.zeros(rank, in_features))     # lora_A.default.weight

    @torch.no_grad()
    def merge(self, alpha=1):
        self.weight.data = self.weight.data + alpha * torch.mm(self.lora_up, self.lora_down)
        self.lora_up.zero_()

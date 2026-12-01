"""PromptGenBlock: a softmax mix of prompt_len learned prompts (weights from the pooled features), resized
bilinearly to the feature map and passed through a 3x3 conv."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptGenBlock(nn.Module):
    def __init__(self, prompt_dim=128, prompt_len=5, prompt_size=96, lin_dim=192):
        super().__init__()
        # the authors' shape (1, len, dim, size, size); left empty (meta-device build), the checkpoint fills it
        self.prompt_param = nn.Parameter(torch.empty(1, prompt_len, prompt_dim, prompt_size, prompt_size))
        self.linear_layer = nn.Linear(lin_dim, prompt_len)
        self.conv3x3 = nn.Conv2d(prompt_dim, prompt_dim, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        b = x.shape[0]
        w = F.softmax(self.linear_layer(x.mean(dim=(-2, -1))), dim=1)
        prompt = torch.sum(w[:, :, None, None, None] * self.prompt_param.expand(b, -1, -1, -1, -1), dim=1)
        prompt = F.interpolate(prompt, x.shape[-2:], mode="bilinear")
        return self.conv3x3(prompt)

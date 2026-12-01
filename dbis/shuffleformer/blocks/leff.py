"""LeFF, the locally-enhanced feed-forward of ShuffleFormer (Uformer's): linear, depthwise 3x3 conv on the token map,
linear."""
import torch.nn as nn


class LeFF(nn.Module):
    def __init__(self, dim=32, hidden_dim=128, act_layer=nn.GELU):
        super().__init__()
        self.linear1 = nn.Sequential(nn.Linear(dim, hidden_dim), act_layer())
        self.dwconv = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, groups=hidden_dim, kernel_size=3, stride=1,
                                              padding=1), act_layer())
        self.linear2 = nn.Sequential(nn.Linear(hidden_dim, dim))

    def forward(self, x, hw):
        b, _, _ = x.shape
        h, w = hw
        x = self.linear1(x)
        c = x.shape[-1]
        x = x.view(b, h, w, c).permute(0, 3, 1, 2)          # 'b (h w) c -> b c h w'
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1).reshape(b, h * w, c)      # 'b c h w -> b (h w) c'
        return self.linear2(x)

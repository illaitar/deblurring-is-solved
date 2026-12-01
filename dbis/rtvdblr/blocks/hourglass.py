"""HG: the hourglass of one multi-task unit (authors' models/archs/MTU.py, class HG): conv encoder to 1/4, residual
blocks, transposed-conv decoder with skips."""
import torch.nn as nn


class HG(nn.Module):
    def __init__(self, ch_in=52, ch_out=26, ch=26, RB_num=8):
        super().__init__()
        self.RB_num = RB_num
        self.enc1 = nn.Sequential(nn.Conv2d(ch_in, ch, 5, stride=1, padding=2), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(ch, ch, 3, stride=2, padding=1), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1), nn.ReLU())
        self.RBs = nn.ModuleList([nn.Sequential(nn.Conv2d(ch * 2, ch * 2, 3, 1, 1), nn.ReLU(),
                                                nn.Conv2d(ch * 2, ch * 2, 3, 1, 1), nn.ReLU()) for _ in range(RB_num)])
        self.RB_end = nn.Sequential(nn.Conv2d(ch * 2, ch * 2, 3, 1, 1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(ch, ch_out, 4, stride=2, padding=1), nn.ReLU())

    def encode(self, x):
        f1 = self.enc1(x)
        f2 = self.enc2(f1)
        return f1, f2, self.enc3(f2)

    def forward(self, x):
        f1, f2, n = self.encode(x)
        n0 = n
        for rb in self.RBs:
            n = n + rb(n)
        n = n0 + self.RB_end(n)
        return self.dec2(self.dec1(n) + f2) + f1

"""The restoration network of PVDNet (the authors' models/archs/PVDNet.py): pixel volume and three blurry frames in,
an encoder (to 1/4), 12 residual blocks, a decoder with skips, the residual added to the current frame."""
import torch
import torch.nn as nn


class ResBlock(nn.Sequential):
    """conv-ReLU-conv-ReLU at 128 channels (the residual is added by the caller, as the authors do)."""

    def __init__(self, ch=128):
        super().__init__(nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU(), nn.Conv2d(ch, ch, 3, 1, 1), nn.ReLU())


class Restoration(nn.Module):
    def __init__(self, pv_dim=25):
        super().__init__()
        self.PV_dec = nn.Sequential(nn.Conv2d(pv_dim, 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU())
        self.img_dec = nn.Sequential(nn.Conv2d(9, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 32, 3, 1, 1), nn.ReLU())
        self.d0 = nn.Conv2d(96, 64, 5, 1, 2)
        self.d1 = nn.Sequential(nn.Conv2d(64, 64, 5, 2, 2), nn.ReLU(), nn.Conv2d(64, 64, 5, 1, 2))
        self.temp = nn.Sequential(nn.Conv2d(64, 128, 5, 2, 2), nn.ReLU(), nn.Conv2d(128, 128, 5, 1, 2), nn.ReLU())
        self.RBs = nn.ModuleList([ResBlock(128) for _ in range(12)])
        self.RB_end = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU())
        self.dconv1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.dconv1_end = nn.Sequential(nn.ReLU(), nn.Conv2d(64, 64, 5, 1, 2), nn.ReLU())
        self.dconv2 = nn.ConvTranspose2d(64, 64, 4, 2, 1)
        self.dconv2_end = nn.Sequential(nn.ReLU(), nn.Conv2d(64, 64, 5, 1, 2), nn.ReLU())
        self.end = nn.Conv2d(64, 3, 5, 1, 2)

    def encode(self, PV, I_prev, I_curr, I_next):
        n = torch.cat((self.PV_dec(PV), self.img_dec(torch.cat((I_curr, I_prev, I_next), 1))), 1)
        d0 = self.d0(n)
        d1 = self.d1(d0)
        return [d0, d1, self.temp(d1)]

    def forward(self, PV, I_prev, I_curr, I_next):
        d0, d1, temp = self.encode(PV, I_prev, I_curr, I_next)
        n = temp.clone()
        for rb in self.RBs:
            n = n + rb(n)
        n = self.RB_end(n) + temp
        n = self.dconv1_end(self.dconv1(n) + d1)
        n = self.dconv2_end(self.dconv2(n) + d0)
        return I_curr + self.end(n)

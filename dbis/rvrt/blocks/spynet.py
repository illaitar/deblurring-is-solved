"""SpyNet optical flow (Ranjan and Black, CVPR 2017) as RVRT uses it (network_rvrt.py), weights inside the RVRT
checkpoint (prefix spynet.)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import flow_warp


class BasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.Sequential(
            nn.Conv2d(8, 32, 7, 1, 3), nn.ReLU(inplace=False),
            nn.Conv2d(32, 64, 7, 1, 3), nn.ReLU(inplace=False),
            nn.Conv2d(64, 32, 7, 1, 3), nn.ReLU(inplace=False),
            nn.Conv2d(32, 16, 7, 1, 3), nn.ReLU(inplace=False),
            nn.Conv2d(16, 2, 7, 1, 3))

    def forward(self, x):
        return self.basic_module(x)


class SpyNet(nn.Module):
    """forward(ref, supp (n, 3, h, w)) -> flow (n, 2, h, w) at the finest level (return_levels=[5])."""

    def __init__(self, return_levels=(5,)):
        super().__init__()
        self.return_levels = list(return_levels)
        self.basic_module = nn.ModuleList([BasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def preprocess(self, x):
        return (x - self.mean) / self.std

    def process(self, ref, supp, w, h, w_floor, h_floor):
        flow_list = []
        ref = [self.preprocess(ref)]
        supp = [self.preprocess(supp)]
        for _ in range(5):
            ref.insert(0, F.avg_pool2d(ref[0], kernel_size=2, stride=2, count_include_pad=False))
            supp.insert(0, F.avg_pool2d(supp[0], kernel_size=2, stride=2, count_include_pad=False))
        flow = ref[0].new_zeros([ref[0].size(0), 2, int(math.floor(ref[0].size(2) / 2.0)),
                                 int(math.floor(ref[0].size(3) / 2.0))])
        for level in range(len(ref)):
            up = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            if up.size(2) != ref[level].size(2):
                up = F.pad(up, pad=[0, 0, 0, 1], mode="replicate")
            if up.size(3) != ref[level].size(3):
                up = F.pad(up, pad=[0, 1, 0, 0], mode="replicate")
            flow = self.basic_module[level](torch.cat([
                ref[level], flow_warp(supp[level], up.permute(0, 2, 3, 1), interp_mode="bilinear",
                                      padding_mode="border"), up], 1)) + up
            if level in self.return_levels:
                scale = 2 ** (5 - level)
                flow_out = F.interpolate(flow, size=(h // scale, w // scale), mode="bilinear", align_corners=False)
                flow_out[:, 0, :, :] *= float(w // scale) / float(w_floor // scale)
                flow_out[:, 1, :, :] *= float(h // scale) / float(h_floor // scale)
                flow_list.insert(0, flow_out)
        return flow_list

    def forward(self, ref, supp):
        h, w = ref.size(2), ref.size(3)
        w_floor = math.floor(math.ceil(w / 32.0) * 32.0)
        h_floor = math.floor(math.ceil(h / 32.0) * 32.0)
        ref = F.interpolate(ref, size=(h_floor, w_floor), mode="bilinear", align_corners=False)
        supp = F.interpolate(supp, size=(h_floor, w_floor), mode="bilinear", align_corners=False)
        flow_list = self.process(ref, supp, w, h, w_floor, h_floor)
        return flow_list[0] if len(flow_list) == 1 else flow_list

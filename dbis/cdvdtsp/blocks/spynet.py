"""SpyNet and flow_warp as CDVD-TSPNL uses them (basicsr/archs/spynet_arch.py, arch_util.flow_warp), weight names
kept (spynet.basic_module.N.basic_module.M, buffers spynet.mean / spynet.std)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def flow_warp(x, flow, interp_mode="bilinear", padding_mode="zeros", align_corners=True):
    """x (n, c, h, w), flow (n, h, w, 2) in pixels."""
    _, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h).type_as(x), torch.arange(0, w).type_as(x), indexing="ij")
    grid = torch.stack((grid_x, grid_y), 2).float()
    vgrid = grid + flow
    vgrid_x = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vgrid_y = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(x, torch.stack((vgrid_x, vgrid_y), dim=3), mode=interp_mode, padding_mode=padding_mode,
                         align_corners=align_corners)


class BasicModule(nn.Module):
    def __init__(self):
        super().__init__()
        chs = [8, 32, 64, 32, 16, 2]
        layers = []
        for i in range(5):
            layers.append(nn.Conv2d(chs[i], chs[i + 1], 7, 1, 3))
            if i < 4:
                layers.append(nn.ReLU(inplace=False))
        self.basic_module = nn.Sequential(*layers)

    def forward(self, x):
        return self.basic_module(x)


class SpyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic_module = nn.ModuleList([BasicModule() for _ in range(6)])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def process(self, ref, supp):
        ref = [(ref - self.mean) / self.std]
        supp = [(supp - self.mean) / self.std]
        for _ in range(5):
            ref.insert(0, F.avg_pool2d(input=ref[0], kernel_size=2, stride=2, count_include_pad=False))
            supp.insert(0, F.avg_pool2d(input=supp[0], kernel_size=2, stride=2, count_include_pad=False))
        flow = ref[0].new_zeros([ref[0].size(0), 2, int(math.floor(ref[0].size(2) / 2.0)),
                                 int(math.floor(ref[0].size(3) / 2.0))])
        for level in range(len(ref)):
            up = F.interpolate(input=flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.0
            if up.size(2) != ref[level].size(2):
                up = F.pad(input=up, pad=[0, 0, 0, 1], mode="replicate")
            if up.size(3) != ref[level].size(3):
                up = F.pad(input=up, pad=[0, 1, 0, 0], mode="replicate")
            flow = self.basic_module[level](torch.cat([
                ref[level], flow_warp(supp[level], up.permute(0, 2, 3, 1), interp_mode="bilinear",
                                      padding_mode="border"), up], 1)) + up
        return flow

    def forward(self, ref, supp):
        h, w = ref.size(2), ref.size(3)
        wf, hf = math.floor(math.ceil(w / 32.0) * 32.0), math.floor(math.ceil(h / 32.0) * 32.0)
        ref = F.interpolate(input=ref, size=(hf, wf), mode="bilinear", align_corners=False)
        supp = F.interpolate(input=supp, size=(hf, wf), mode="bilinear", align_corners=False)
        flow = F.interpolate(input=self.process(ref, supp), size=(h, w), mode="bilinear", align_corners=False)
        flow[:, 0, :, :] *= float(w) / float(wf)
        flow[:, 1, :, :] *= float(h) / float(hf)
        return flow

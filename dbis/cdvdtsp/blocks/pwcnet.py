"""PWC-Net as CDVD-TSP uses it (model/flow_pwc.py: Flow_PWC around sniklaus' PWC-Net Network), weight names kept
(flow_net.moduleNetwork.*). Warps use align_corners=True, the PyTorch 0.4.1 behaviour the code was written for (as the
benchmark adapter does). Flow_PWC's Sobel gradient warp is left out: CDVD_TSP.forward never uses it."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .correlation import correlation


def _lrelu():
    return nn.LeakyReLU(inplace=False, negative_slope=0.1)


def backward_warp(tensor_input, tensor_flow):
    """flow_pwc.Backward: sample with the flow (zeros outside), zero where the sampled ones-channel is < 1."""
    B, _, H, W = tensor_flow.shape
    dev = tensor_flow.device
    hor = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W).expand(B, -1, H, -1)
    ver = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1).expand(B, -1, -1, W)
    grid = torch.cat([hor, ver], 1)
    partial = tensor_flow.new_ones([B, 1, H, W])
    tensor_flow = torch.cat([tensor_flow[:, 0:1] / ((tensor_input.size(3) - 1.0) / 2.0),
                             tensor_flow[:, 1:2] / ((tensor_input.size(2) - 1.0) / 2.0)], 1)
    tensor_input = torch.cat([tensor_input, partial], 1)
    out = F.grid_sample(input=tensor_input, grid=(grid + tensor_flow).permute(0, 2, 3, 1), mode="bilinear",
                        padding_mode="zeros", align_corners=True)
    m = out[:, -1:, :, :]
    m[m > 0.999] = 1.0
    m[m < 1.0] = 0.0
    return out[:, :-1, :, :] * m


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        chs = [3, 16, 32, 64, 96, 128, 196]
        names = ["moduleOne", "moduleTwo", "moduleThr", "moduleFou", "moduleFiv", "moduleSix"]
        for i, n in enumerate(names):
            setattr(self, n, nn.Sequential(
                nn.Conv2d(chs[i], chs[i + 1], 3, 2, 1), _lrelu(),
                nn.Conv2d(chs[i + 1], chs[i + 1], 3, 1, 1), _lrelu(),
                nn.Conv2d(chs[i + 1], chs[i + 1], 3, 1, 1), _lrelu()))
        self.names = names

    def forward(self, x):
        out = []
        for n in self.names:
            x = getattr(self, n)(x)
            out.append(x)
        return out


class Decoder(nn.Module):
    def __init__(self, level):
        super().__init__()
        table = [None, None, 81 + 32 + 2 + 2, 81 + 64 + 2 + 2, 81 + 96 + 2 + 2, 81 + 128 + 2 + 2, 81, None]
        prev, cur = table[level + 1], table[level]
        if level < 6:
            self.moduleUpflow = nn.ConvTranspose2d(2, 2, 4, 2, 1)
            self.moduleUpfeat = nn.ConvTranspose2d(prev + 128 + 128 + 96 + 64 + 32, 2, 4, 2, 1)
            self.dblBackward = [None, None, None, 5.0, 2.5, 1.25, 0.625, None][level + 1]
        self.moduleOne = nn.Sequential(nn.Conv2d(cur, 128, 3, 1, 1), _lrelu())
        self.moduleTwo = nn.Sequential(nn.Conv2d(cur + 128, 128, 3, 1, 1), _lrelu())
        self.moduleThr = nn.Sequential(nn.Conv2d(cur + 256, 96, 3, 1, 1), _lrelu())
        self.moduleFou = nn.Sequential(nn.Conv2d(cur + 352, 64, 3, 1, 1), _lrelu())
        self.moduleFiv = nn.Sequential(nn.Conv2d(cur + 416, 32, 3, 1, 1), _lrelu())
        self.moduleSix = nn.Sequential(nn.Conv2d(cur + 448, 2, 3, 1, 1))

    def forward(self, first, second, prev, exact=True):
        if prev is None:
            vol = F.leaky_relu(correlation(first, second, exact), negative_slope=0.1, inplace=False)
            feat = torch.cat([vol], 1)
        else:
            flow = self.moduleUpflow(prev["tensorFlow"])
            feat = self.moduleUpfeat(prev["tensorFeat"])
            vol = F.leaky_relu(correlation(first, backward_warp(second, flow * self.dblBackward), exact),
                               negative_slope=0.1, inplace=False)
            feat = torch.cat([vol, first, flow, feat], 1)
        for m in (self.moduleOne, self.moduleTwo, self.moduleThr, self.moduleFou, self.moduleFiv):
            feat = torch.cat([m(feat), feat], 1)
        return {"tensorFlow": self.moduleSix(feat), "tensorFeat": feat}


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.moduleMain = nn.Sequential(
            nn.Conv2d(81 + 32 + 2 + 2 + 128 + 128 + 96 + 64 + 32, 128, 3, 1, 1, 1), _lrelu(),
            nn.Conv2d(128, 128, 3, 1, 2, 2), _lrelu(),
            nn.Conv2d(128, 128, 3, 1, 4, 4), _lrelu(),
            nn.Conv2d(128, 96, 3, 1, 8, 8), _lrelu(),
            nn.Conv2d(96, 64, 3, 1, 16, 16), _lrelu(),
            nn.Conv2d(64, 32, 3, 1, 1, 1), _lrelu(),
            nn.Conv2d(32, 2, 3, 1, 1, 1))

    def forward(self, x):
        return self.moduleMain(x)


class Network(nn.Module):
    """PWC-Net: forward(first, second) -> flow / 20 at 1/4 of the (multiple-of-64) input size."""

    def __init__(self):
        super().__init__()
        self.moduleExtractor = Extractor()
        self.moduleTwo = Decoder(2)
        self.moduleThr = Decoder(3)
        self.moduleFou = Decoder(4)
        self.moduleFiv = Decoder(5)
        self.moduleSix = Decoder(6)
        self.moduleRefiner = Refiner()
        self.exact = True

    def forward(self, first, second):
        first = self.moduleExtractor(first)
        second = self.moduleExtractor(second)
        est = self.moduleSix(first[-1], second[-1], None, self.exact)
        est = self.moduleFiv(first[-2], second[-2], est, self.exact)
        est = self.moduleFou(first[-3], second[-3], est, self.exact)
        est = self.moduleThr(first[-4], second[-4], est, self.exact)
        est = self.moduleTwo(first[-5], second[-5], est, self.exact)
        return est["tensorFlow"] + self.moduleRefiner(est["tensorFeat"])


class FlowPWC(nn.Module):
    """Flow_PWC: forward(frame_1, frame_2) -> (frame_2 warped to frame_1, its validity mask)."""

    def __init__(self):
        super().__init__()
        self.moduleNetwork = Network()

    def estimate_flow(self, first, second):
        _, _, h, w = first.size()
        pw, ph = int(math.floor(math.ceil(w / 64.0) * 64.0)), int(math.floor(math.ceil(h / 64.0) * 64.0))
        first = F.interpolate(input=first, size=(ph, pw), mode="bilinear", align_corners=False)
        second = F.interpolate(input=second, size=(ph, pw), mode="bilinear", align_corners=False)
        flow = 20.0 * F.interpolate(input=self.moduleNetwork(first, second), size=(h, w), mode="bilinear",
                                    align_corners=False)
        flow[:, 0, :, :] *= float(w) / float(pw)
        flow[:, 1, :, :] *= float(h) / float(ph)
        return flow

    @staticmethod
    def warp(x, flo):
        B, _, H, W = x.size()
        xx = torch.arange(0, W, device=x.device).view(1, -1).repeat(H, 1)
        yy = torch.arange(0, H, device=x.device).view(-1, 1).repeat(1, W)
        grid = torch.cat((xx.view(1, 1, H, W).repeat(B, 1, 1, 1), yy.view(1, 1, H, W).repeat(B, 1, 1, 1)), 1).float()
        vgrid = grid + flo
        vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :].clone() / max(W - 1, 1) - 1.0
        vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :].clone() / max(H - 1, 1) - 1.0
        vgrid = vgrid.permute(0, 2, 3, 1)
        output = F.grid_sample(x, vgrid, padding_mode="border", align_corners=True)
        mask = F.grid_sample(torch.ones(x.size(), device=x.device), vgrid, align_corners=True)
        mask[mask < 0.999] = 0
        mask[mask > 0] = 1
        return output * mask, mask

    def forward(self, frame_1, frame_2):
        flow = self.estimate_flow(frame_1, frame_2)
        return self.warp(frame_2, flow)

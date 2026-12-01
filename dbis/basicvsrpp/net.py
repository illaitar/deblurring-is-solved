"""BasicVSR++ for video deblurring (the "x4 down" model: same-size output, propagation at 1/4 resolution)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.alignment import SecondOrderDeformableAlignment
from .blocks.flow_warp import flow_warp
from .blocks.residual import PixelShufflePack, ResidualBlocksWithInputConv
from .blocks.spynet import SPyNet
from .encoder import BasicVSRPlusPlusEncoder
from .fast import FastMixin


class BasicVSRPlusPlus(FastMixin, Restorer, BasicVSRPlusPlusEncoder):
    """forward(lqs (n, t, 3, h, w) in [0, 1], h and w multiples of 4, h/4 and w/4 at least 64) -> (n, t, 3, h, w).
    Bidirectional (offline): every output depends on the whole clip.
    restore(frames, ...): window None (default) = the whole clip as one call, as the benchmark and the authors test;
    window n = clips of n frames that do not overlap, the last one moved back to end at the last frame.
    fast=True (dbisf): the same network run as fast.py describes (compiled recurrent steps, channels_last, batched
    second-order flows; fast.WindowStepper for the benchmark's sliding window); fast=False is the authors' forward."""
    kind = "video"
    min_frames = 2
    train_checkpoint = ("ResidualBlockNoBN",)

    def __init__(self, mid_channels=64, num_blocks=15, max_residue_magnitude=10, window=None, precision="fp16",
                 fast=False, channels_last=True, dcn="triton"):
        super().__init__(mid_channels=mid_channels)
        self.mid_channels = mid_channels
        self.window, self.precision = window, precision
        self.fast, self.channels_last, self.dcn = fast, channels_last and fast, dcn
        self.spynet = SPyNet()
        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        for i, module in enumerate(["backward_1", "forward_1", "backward_2", "forward_2"]):
            self.deform_align[module] = SecondOrderDeformableAlignment(
                2 * mid_channels, mid_channels, 3, padding=1, deform_groups=16,
                max_residue_magnitude=max_residue_magnitude)
            self.backbone[module] = ResidualBlocksWithInputConv((2 + i) * mid_channels, mid_channels, num_blocks)
        self.reconstruction = ResidualBlocksWithInputConv(5 * mid_channels, mid_channels, 5)
        self.upsample1 = PixelShufflePack(mid_channels, mid_channels, 2, upsample_kernel=3)
        self.upsample2 = PixelShufflePack(mid_channels, 64, 2, upsample_kernel=3)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    # ------------------------------------------------------------ the authors' forward (without cpu_cache)
    def compute_flow(self, lqs, mirror):
        n, t, c, h, w = lqs.size()
        lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
        lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
        flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
        flows_forward = None if mirror else self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def propagate(self, feats, flows, module_name):
        n, t, _, h, w = flows.size()
        frame_idx = range(0, t + 1)
        flow_idx = range(-1, t)
        mapping_idx = list(range(0, len(feats["spatial"])))
        mapping_idx += mapping_idx[::-1]
        if "backward" in module_name:
            frame_idx = frame_idx[::-1]
            flow_idx = frame_idx
        feat_prop = flows.new_zeros(n, self.mid_channels, h, w)
        for i, idx in enumerate(frame_idx):
            feat_current = feats["spatial"][mapping_idx[idx]]
            if i > 0:
                flow_n1 = flows[:, flow_idx[i]]
                cond_n1 = flow_warp(feat_prop, flow_n1.permute(0, 2, 3, 1))
                feat_n2 = torch.zeros_like(feat_prop)
                flow_n2 = torch.zeros_like(flow_n1)
                cond_n2 = torch.zeros_like(cond_n1)
                if i > 1:
                    feat_n2 = feats[module_name][-2]
                    flow_n2 = flows[:, flow_idx[i - 1]]
                    flow_n2 = flow_n1 + flow_warp(flow_n2, flow_n1.permute(0, 2, 3, 1))
                    cond_n2 = flow_warp(feat_n2, flow_n2.permute(0, 2, 3, 1))
                cond = torch.cat([cond_n1, feat_current, cond_n2], dim=1)
                feat_prop = torch.cat([feat_prop, feat_n2], dim=1)
                feat_prop = self.deform_align[module_name](feat_prop, cond, flow_n1, flow_n2)
            feat = [feat_current] + [feats[k][idx] for k in feats if k not in ["spatial", module_name]] + [feat_prop]
            feat = torch.cat(feat, dim=1)
            feat_prop = feat_prop + self.backbone[module_name](feat)
            feats[module_name].append(feat_prop)
        if "backward" in module_name:
            feats[module_name] = feats[module_name][::-1]
        return feats

    def upsample(self, lqs, feats):
        outputs = []
        mapping_idx = list(range(0, len(feats["spatial"])))
        mapping_idx += mapping_idx[::-1]
        for i in range(0, lqs.size(1)):
            hr = [feats[k].pop(0) for k in feats if k != "spatial"]
            hr.insert(0, feats["spatial"][mapping_idx[i]])
            hr = self.reconstruction(torch.cat(hr, dim=1))
            hr = self.lrelu(self.upsample1(hr))
            hr = self.lrelu(self.upsample2(hr))
            hr = self.lrelu(self.conv_hr(hr))
            hr = self.conv_last(hr)
            hr += lqs[:, i]
            outputs.append(hr)
        return torch.stack(outputs, dim=1)

    def forward(self, lqs):
        n, t, c, h, w = lqs.size()
        lqs_downsample = F.interpolate(lqs.view(-1, c, h, w), scale_factor=0.25, mode="bicubic").view(
            n, t, c, h // 4, w // 4)
        mirror = False
        if t % 2 == 0:
            a, b = torch.chunk(lqs, 2, dim=1)
            mirror = bool(torch.norm(a - b.flip(1)) == 0)
        feats_ = self.feat_extract(lqs.view(-1, c, h, w))
        fh, fw = feats_.shape[2:]
        feats_ = feats_.view(n, t, -1, fh, fw)
        feats = {"spatial": [feats_[:, i] for i in range(0, t)]}
        assert lqs_downsample.size(3) >= 64 and lqs_downsample.size(4) >= 64, (
            f"The height and width of low-res inputs must be at least 64, but got {h // 4} and {w // 4}.")
        flows_forward, flows_backward = self.compute_flow(lqs_downsample, mirror)
        for iter_ in [1, 2]:
            for direction in ["backward", "forward"]:
                module = f"{direction}_{iter_}"
                feats[module] = []
                if direction == "backward":
                    flows = flows_backward
                elif flows_forward is not None:
                    flows = flows_forward
                else:
                    flows = flows_backward.flip(1)
                feats = self.propagate(feats, flows, module)
        return self.upsample(lqs, feats)

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("BasicVSR++ runs on whole frames (tile=None)")
        if o["window"] is not None and o["window"] < 2:
            raise ValueError("window: at least 2 frames")

    def _pad(self, x):
        return 4, 1                              # replicate pad to a multiple of 4 (the benchmark adapter)

    def _plan(self, t, n):
        if n is None or t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        self.fast_compile(lambda f: torch.compile(f, mode=mode, dynamic=False))

    def _window(self, x, o):
        fwd = self.fast_forward if self.fast else (getattr(self, "_compiled", None) or self.forward)
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(x).float()


def fold(sd):
    """The authors' checkpoint (state_dict with "generator." keys, mmedit) -> the state dict of BasicVSRPlusPlus."""
    sd = sd.get("state_dict", sd)
    g = {k[len("generator."):]: v for k, v in sd.items() if k.startswith("generator.")}
    return {k: v.float().contiguous() for k, v in (g or sd).items()}

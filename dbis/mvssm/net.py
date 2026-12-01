"""The full network of MVSSM: MVSSM (MVSSM_arch, or MVSSML_arch with large=True; SPyNet flows inside; restore() of
dbis/restore.py) and fold() (the authors' checkpoint + SPyNet.pth -> the state dict of MVSSM). See __init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.common import conv_tframes
from .blocks.fusion import Propagation
from .blocks.mamba_layer import MambaLayer
from .blocks.spynet import SPyNet
from .encoder import MVSSMEncoder


def _scale_branch(c):
    return nn.Sequential(nn.Conv2d(c * 3, c * 3, 1, groups=3), nn.LeakyReLU(inplace=True, negative_slope=0.1),
                         nn.Conv2d(c * 3, c * 3, 1, groups=3))


class MVSSM(Restorer, MVSSMEncoder):
    """forward(x (b, t, 3, h, w) in [0, 1], h and w multiples of 64) -> (b, t, 3, h, w): one clip, offline (the Mamba
    scans and the (3, 1, 1) convolutions mix the frames of the clip). Flows: SPyNet between neighbouring frames, at 1/4
    and 1/8. large=True: MVSSM-L (Mamba at 1.5 c, fusion at 1.75 c, 1x1 channel convs around them).
    restore(frames): window = 35 (the authors' test clips, no overlap, the last clip moved back to end at the last frame,
    its new frames kept), replicate padding to a multiple of 64 (as the benchmark adapter), float32, no tiles."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("MambaBlock", "AMDFF")

    def __init__(self, channels=64, mamba_blocks=(3, 4), fusion_blocks=15, large=False, window=35, fast=False):
        super().__init__(channels)
        self.large, self.window, self.fast = large, window, fast
        mc, fc = (int(channels * 1.5), int(channels * 1.75)) if large else (channels, channels)
        self.conv_out = nn.Conv3d(channels, 3, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), bias=True)
        self.FlowAvg = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_scale1 = _scale_branch(channels)
        self.conv_scale2 = _scale_branch(channels)
        self.MambaLayer = MambaLayer(mc, list(mamba_blocks))
        self.Backward = Propagation(fc, fusion_blocks)
        self.Forward = Propagation(fc, fusion_blocks)
        if large:
            self.channel_up1 = nn.Conv2d(channels, mc, 1)
            self.channel_down1 = nn.Conv2d(mc, channels, 1)
            self.channel_up2 = nn.Conv2d(channels, fc, 1)
            self.channel_down2 = nn.Conv2d(fc, channels, 1)
        self.spynet = SPyNet()

    def compute_flow(self, x):
        """basicsr sr_model.compute_flow of the authors: flows of neighbouring frames (zero at the clip ends), at 1/4
        and 1/8 (bilinear)."""
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        ff = self.spynet(x[:-1], x[1:])
        bf = self.spynet(x[1:], x[:-1])
        ff = torch.cat((ff.new_zeros((B, 2, H, W)), ff), dim=0)
        bf = torch.cat((bf, bf.new_zeros((B, 2, H, W))), dim=0)
        return (F.interpolate(ff, scale_factor=(0.25, 0.25), mode="bilinear"),
                F.interpolate(bf, scale_factor=(0.25, 0.25), mode="bilinear"),
                F.interpolate(ff, scale_factor=(0.125, 0.125), mode="bilinear"),
                F.interpolate(bf, scale_factor=(0.125, 0.125), mode="bilinear"))

    def train_forward(self, x):
        return self._forward(x)

    @torch.no_grad()
    def forward(self, x):
        return self._forward(x)

    def _forward(self, x):
        ff1, bf1, ff2, bf2 = self.compute_flow(x)
        res0 = x
        angles = self.FlowAvg(ff1).squeeze(-1).squeeze(-1).detach()
        angles = torch.atan2(angles[:, 1], angles[:, 0]) * 180 / torch.pi
        angles[angles < 0.0] += 360.0
        B, T = x.shape[:2]
        f = conv_tframes(self.conv_in, x).flatten(0, 1)
        low1, high1 = self.WT(f)
        del f
        low2, high2 = self.WT(low1)
        high2 = self.conv_scale2(high2)
        if self.large:
            low2 = self.channel_up1(low2)
        low2 = self.MambaLayer(low2.view(B, T, *low2.shape[1:]), ff1, bf1, ff2, bf2, angles).flatten(0, 1)
        if self.large:
            low2 = self.channel_down1(low2)
        low1 = self.WT(torch.cat((low2, high2), dim=1), rev=True)
        if self.large:
            low1 = self.channel_up2(low1)
        low1 = self.Forward(self.Backward(low1.view(B, T, *low1.shape[1:]))).flatten(0, 1)
        if self.large:
            low1 = self.channel_down2(low1)
        y = self.WT(torch.cat((low1, self.conv_scale1(high1)), dim=1), rev=True)
        y = conv_tframes(self.conv_out, y.view(B, T, *y.shape[1:]))
        return y.contiguous() + res0

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("MVSSM runs on whole frames (tile=None)")
        if o["precision"] != "fp32" and not self.fast:
            raise ValueError("MVSSM: fp32 only (the benchmark runs it in float32; the scan is float32 inside)")

    # ------------------------------------------------------------ dbisf (fast=True): blocks/fast.py
    def fast_path(self, precision="fp16"):
        """The fast path's module copies for 'fp16' or 'fp32' (made once; SPyNet stays float32 in both)."""
        from .blocks.fast import FastPath
        cache = self.__dict__.setdefault("_fast_paths", {})
        if precision not in cache:
            cache[precision] = FastPath(self, torch.float16 if precision == "fp16" else torch.float32)
            if getattr(self, "_compile_mode", None):
                cache[precision].compile(self._compile_mode)
        return cache[precision]

    def _compile(self, mode):
        if not self.fast:
            raise ValueError("MVSSM: compile is for dbisf (fast=True)")
        object.__setattr__(self, "_compile_mode", mode)
        for fp in self.__dict__.get("_fast_paths", {}).values():
            fp.compile(mode)

    def _pad(self, x):
        return 64, 1

    def _plan(self, t, n):
        """Clips of n frames without overlap; if n does not divide t, one more clip = the last n frames, of which the
        frames not covered before are kept (the authors' VideoRecurrentSplitClipsTestDataset, num_overlap 0)."""
        if t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _window(self, x, o):
        if self.fast:
            if x.shape[0] != 1:
                return torch.stack([self._window(x[i:i + 1], o)[0] for i in range(x.shape[0])])
            with torch.autocast(x.device.type, enabled=False):
                return self.fast_path(o["precision"]).forward(x[0].float())[None]
        return self.forward(x).float()


def fold(sd, spynet_sd):
    """The authors' checkpoint (key "params" of GOPRO.pth / GOPRO_L.pth ...; strict for MVSSM_arch / MVSSML_arch with
    the AMDFF fusion block) and SPyNet.pth -> the state dict of MVSSM (SPyNet under "spynet.")."""
    sd = sd.get("params", sd.get("params_ema", sd))
    spynet_sd = spynet_sd.get("state_dict", spynet_sd)
    out = {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
    out.update({"spynet." + k: v.float().contiguous() for k, v in spynet_sd.items()})
    return out

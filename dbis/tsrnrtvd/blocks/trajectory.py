"""The camera-trajectory network of TSRN-RTVD: TinyDelta3D (the authors' tiny_delta3d/model.py, training graph with
BatchNorm, deploy False as in the released config), its fixed derivative preprocessing (tiny_delta3d/preprocess.py)
and the projection of its 3D deltas to pixel displacements (utils/traj3d_projection.py). The statistics of the stats
file live in the buffers of Trajectory, so one state dict holds the whole method."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel, stride, padding, groups=1, act=True):
        layers = [nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, groups=groups, bias=False),
                  nn.BatchNorm2d(out_ch)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class RepDWConv3x3(nn.Module):
    """MobileOne-style depthwise 3x3: BN(DW 3x3) + BN(DW 1x1) + BN(identity) if stride 1, then ReLU."""

    def __init__(self, channels, stride=1):
        super().__init__()
        self.branch_3x3 = nn.Sequential(nn.Conv2d(channels, channels, 3, stride, 1, groups=channels, bias=False),
                                        nn.BatchNorm2d(channels))
        self.branch_1x1 = nn.Sequential(nn.Conv2d(channels, channels, 1, stride, 0, groups=channels, bias=False),
                                        nn.BatchNorm2d(channels))
        self.branch_id = nn.BatchNorm2d(channels) if stride == 1 else None
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.branch_3x3(x)
        y = y + self.branch_1x1(x)
        if self.branch_id is not None:
            y = y + self.branch_id(x)
        return self.act(y)


class DSRepBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.dw = RepDWConv3x3(in_ch, stride=stride)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class FrameEncoder(nn.Module):
    """Per-frame descriptor (pooling "gap")."""

    def __init__(self, in_ch=3, D=128, stem_channels=16, stage_channels=(24, 48, 96), stage_depths=(2, 3, 4)):
        super().__init__()
        self.stem = ConvBNAct(in_ch, stem_channels, kernel=3, stride=2, padding=1)
        blocks, c = [], stem_channels
        for oc, depth in zip(stage_channels, stage_depths):
            blocks.append(DSRepBlock(c, oc, stride=2))
            blocks += [DSRepBlock(oc, oc, stride=1) for _ in range(depth - 1)]
            c = oc
        self.stages = nn.Sequential(*blocks)
        self.proj = ConvBNAct(c, D, kernel=1, stride=1, padding=0)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.gap(self.proj(self.stages(self.stem(x)))).flatten(1)


class TemporalDSBlock(nn.Module):
    def __init__(self, D=128, kernel_size=3):
        super().__init__()
        self.dw = nn.Conv1d(D, D, kernel_size, padding=kernel_size // 2, groups=D, bias=False)
        self.bn1 = nn.BatchNorm1d(D)
        self.act = nn.ReLU(inplace=True)
        self.pw = nn.Conv1d(D, D, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(D)

    def forward(self, x):
        return x + self.bn2(self.pw(self.act(self.bn1(self.dw(x)))))


class TemporalMixer(nn.Module):
    def __init__(self, D=128, num_blocks=2, kernel_size=3):
        super().__init__()
        self.blocks = nn.Sequential(*[TemporalDSBlock(D, kernel_size) for _ in range(num_blocks)])

    def forward(self, t):
        return self.blocks(t.transpose(1, 2).contiguous()).transpose(1, 2).contiguous()


class TinyDelta3D(nn.Module):
    """[B, K=3, 3, h, w] (preprocessed left, centre, right) -> 3D deltas [B, 2, 3] of the neighbours (and log-variances
    [B, 2, 1])."""

    def __init__(self, K=3, in_ch=3, D=128, stem_channels=16, stage_channels=(24, 48, 96), stage_depths=(2, 3, 4),
                 temporal_blocks=2, temporal_kernel=3):
        super().__init__()
        self.K, self.center = K, K // 2
        self.neighbor_indices = [i for i in range(K) if i != self.center]
        self.encoder = FrameEncoder(in_ch, D, stem_channels, stage_channels, stage_depths)
        self.temporal_in = nn.Sequential(nn.Linear(2 * D + 1, D), nn.LayerNorm(D), nn.ReLU(inplace=True))
        self.temporal = TemporalMixer(D, temporal_blocks, temporal_kernel)
        self.head = nn.Sequential(nn.Linear(3 * D + 1, 128), nn.LayerNorm(128), nn.ReLU(inplace=True),
                                  nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, 4))

    def forward(self, x):
        B, K, Cin, H, W = x.shape
        x = x.reshape(B * K, Cin, H, W)
        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        f = self.encoder(x).reshape(B, K, -1)
        c = f[:, self.center:self.center + 1, :]
        r = torch.linspace(-1.0, 1.0, steps=K, device=f.device).view(1, K, 1).to(dtype=f.dtype).expand(B, -1, -1)
        t = self.temporal(self.temporal_in(torch.cat([f, f - c, r], dim=-1)))
        center_rep = t[:, self.center:self.center + 1, :].expand(-1, K - 1, -1)
        neigh = t[:, self.neighbor_indices, :]
        out = self.head(torch.cat([center_rep, neigh, neigh - center_rep, r[:, self.neighbor_indices, :]], dim=-1))
        return out[..., :3], out[..., 3:4]


class Trajectory(nn.Module):
    """(prev, cur, next) frames (B, 3, H, W) in [0, 1] -> (dp_prev->cur, dp_next->cur), each (B, 2) in full-resolution
    pixels: bilinear resize to size, gray / Sobel magnitude / Laplacian normalised by the stats file, TinyDelta3D, its
    deltas de-normalised and projected with dx = fx / z_ref * tx, dy = fy / z_ref * ty (the package's from_pretrained
    defaults fx = fy = 1000, z_ref = 10). Always float32 (the authors run it outside autocast)."""

    def __init__(self, size=(108, 192), fx=1000.0, fy=1000.0, z_ref=10.0, eps=1e-6):
        super().__init__()
        self.size, self.fx, self.fy, self.z_ref, self.eps = tuple(size), fx, fy, z_ref, eps
        self.net = TinyDelta3D()
        self.register_buffer("in_mean", torch.zeros(3))      # preprocess_mean of the stats file
        self.register_buffer("in_std", torch.ones(3))        # preprocess_std (clamped at eps, as set_stats)
        self.register_buffer("out_mean", torch.zeros(3))     # delta_mean
        self.register_buffer("out_std", torch.ones(3))       # delta_std

    def preprocess(self, x):
        b, k, c, h, w = x.shape
        x = x.reshape(b * k, c, h, w)
        dev, dt = x.device, x.dtype
        luma = torch.tensor([0.299, 0.587, 0.114], device=dev, dtype=dt).view(1, 3, 1, 1)
        sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev, dtype=dt).view(1, 1, 3, 3)
        sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev, dtype=dt).view(1, 1, 3, 3)
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=dev, dtype=dt).view(1, 1, 3, 3)
        gray = (x * luma).sum(dim=1, keepdim=True)
        gx, gy = F.conv2d(gray, sx, padding=1), F.conv2d(gray, sy, padding=1)
        mag = torch.sqrt(gx.square() + gy.square() + self.eps)
        out = torch.cat([gray, mag, F.conv2d(gray, lap, padding=1)], dim=1).reshape(b, k, 3, h, w)
        return (out - self.in_mean.view(1, 1, 3, 1, 1)) / self.in_std.clamp_min(self.eps).view(1, 1, 3, 1, 1)

    def project(self, d):
        d = d[:, :3] * self.out_std.view(1, 3) + self.out_mean.view(1, 3)
        return torch.stack([(self.fx / self.z_ref) * d[:, 0], (self.fy / self.z_ref) * d[:, 1]], dim=1).float()

    def forward(self, prev, cur, nxt):
        r = lambda t: F.interpolate(t, size=self.size, mode="bilinear", align_corners=False)
        delta3, _ = self.net(self.preprocess(torch.stack([r(prev), r(cur), r(nxt)], dim=1)))
        return self.project(delta3[:, 0, :3]), self.project(delta3[:, 1, :3])

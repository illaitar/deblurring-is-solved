"""The full network of RVRT for video deblurring (upscale 1): RVRT(lqs (n, t, 3, h, w)) is the authors' forward on one
patch clip; restore() runs it as the benchmark adapter runs the authors' test_video (runs/baselines/rvrt/run_rvrt.py):
the whole clip as one temporal window (padded to an even length by mirroring its last frame), 256 x 256 spatial
tiles with 20 px overlap, the outer 10 px of every inner tile border dropped, output = sum / count. fold() maps the
authors' checkpoint to our state dict (the names are the same)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer, _pair
from .blocks.common import flow_warp
from .blocks.gda import GuidedDeformAttnPack
from .blocks.swin import RSTBWithInputConv
from .blocks.upsample import Upsample
from .encoder import RVRTEncoder
from .fast import FastRVRT

MODULES = ("backward_1", "forward_1", "backward_2", "forward_2")


class RVRT(Restorer, RVRTEncoder, FastRVRT):
    """RVRT with the settings of the authors' tasks 004/005 (video deblurring, DVD / GoPro) as defaults."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("STL", "GuidedDeformAttnPack")

    def __init__(self, clip_size=2, img_size=(2, 64, 64), window_size=(2, 8, 8), num_blocks=(1, 2, 1),
                 depths=(2, 2, 2), embed_dims=(192, 192, 192), num_heads=(6, 6, 6), mlp_ratio=2., qkv_bias=True,
                 qk_scale=None, inputconv_groups=(1, 3, 3, 3, 3, 3), max_residue_magnitude=10, deformable_groups=12,
                 attention_heads=12, attention_window=(3, 3), nonblind_denoising=False, tile=256, tile_overlap=20,
                 window=None, batch=1, precision="fp32", fast=False, spynet_amp=False):
        super().__init__(clip_size=clip_size, img_size=img_size, window_size=window_size, num_blocks=num_blocks,
                         depths=depths, embed_dims=embed_dims, num_heads=num_heads, mlp_ratio=mlp_ratio,
                         qkv_bias=qkv_bias, qk_scale=qk_scale, inputconv_groups=inputconv_groups,
                         nonblind_denoising=nonblind_denoising)
        self.clip_size = clip_size
        self.temporal_window = window_size[0]
        self.nonblind_denoising = nonblind_denoising
        self.tile, self.tile_overlap, self.window, self.batch, self.precision = tile, tile_overlap, window, batch, precision
        # dbisf (fast.py): float16 autocast, the authors' 256 px tiles 24 per call, SpyNet in float32 unless spynet_amp
        self.fast, self.fast_spynet_amp = fast, spynet_amp
        if fast:
            self.batch, self.precision = 24, "fp16"
        self.deform_align = nn.ModuleDict()
        self.backbone = nn.ModuleDict()
        for i, m in enumerate(MODULES):
            self.deform_align[m] = GuidedDeformAttnPack(embed_dims[1], embed_dims[1], attention_window=attention_window,
                                                        attention_heads=attention_heads,
                                                        deformable_groups=deformable_groups, clip_size=clip_size,
                                                        max_residue_magnitude=max_residue_magnitude)
            self.backbone[m] = RSTBWithInputConv(in_channels=(2 + i) * embed_dims[0], kernel_size=(1, 3, 3),
                                                 groups=inputconv_groups[i + 1], num_blocks=num_blocks[1],
                                                 dim=embed_dims[1], input_resolution=img_size, depth=depths[1],
                                                 num_heads=num_heads[1], window_size=window_size, mlp_ratio=mlp_ratio,
                                                 qkv_bias=qkv_bias, qk_scale=qk_scale, norm_layer=nn.LayerNorm)
        self.reconstruction = RSTBWithInputConv(in_channels=5 * embed_dims[0], kernel_size=(1, 3, 3),
                                                groups=inputconv_groups[5], num_blocks=num_blocks[2],
                                                dim=embed_dims[2], input_resolution=[1, img_size[1], img_size[2]],
                                                depth=depths[2], num_heads=num_heads[2],
                                                window_size=[1, window_size[1], window_size[2]], mlp_ratio=mlp_ratio,
                                                qkv_bias=qkv_bias, qk_scale=qk_scale, norm_layer=nn.LayerNorm)
        self.conv_before_upsampler = nn.Sequential(nn.Conv3d(embed_dims[-1], 64, kernel_size=(1, 1, 1)),
                                                   nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.upsampler = Upsample(4, 64)
        self.conv_last = nn.Conv3d(64, 3, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    # ------------------------------------------------------------------ the authors' forward
    def compute_flow(self, lqs, mirror):
        n, t, c, h, w = lqs.size()
        lqs_1 = lqs[:, :-1].reshape(-1, c, h, w)
        lqs_2 = lqs[:, 1:].reshape(-1, c, h, w)
        flows_backward = self.spynet(lqs_1, lqs_2).view(n, t - 1, 2, h, w)
        flows_forward = None if mirror else self.spynet(lqs_2, lqs_1).view(n, t - 1, 2, h, w)
        return flows_forward, flows_backward

    def propagate(self, feats, flows, module_name, updated_flows):
        n, t, _, h, w = flows.size()
        cs = self.clip_size
        if "backward" in module_name:
            flow_idx = range(0, t + 1)[::-1]
            clip_idx = range(0, (t + 1) // cs)[::-1]
        else:
            flow_idx = range(-1, t)
            clip_idx = range(0, (t + 1) // cs)
        if "_1" in module_name:
            updated_flows[f"{module_name}_n1"] = []
            updated_flows[f"{module_name}_n2"] = []
        feat_prop = torch.zeros_like(feats["shallow"][0])
        last_key = list(feats)[-2]
        back = "backward" in module_name
        for i in range(len(clip_idx)):
            idx_c = clip_idx[i]
            if i > 0:
                if "_1" in module_name:
                    flow_n01 = flows[:, flow_idx[cs * i - 1]]
                    flow_n12 = flows[:, flow_idx[cs * i]]
                    flow_n23 = flows[:, flow_idx[cs * i + 1]]
                    flow_n02 = flow_n12 + flow_warp(flow_n01, flow_n12.permute(0, 2, 3, 1))
                    flow_n13 = flow_n23 + flow_warp(flow_n12, flow_n23.permute(0, 2, 3, 1))
                    flow_n03 = flow_n23 + flow_warp(flow_n02, flow_n23.permute(0, 2, 3, 1))
                    flow_n1 = torch.stack([flow_n02, flow_n13], 1)
                    flow_n2 = torch.stack([flow_n12, flow_n03], 1)
                else:
                    old = module_name.replace("_2", "_1")
                    flow_n1 = updated_flows[f"{old}_n1"][i - 1]
                    flow_n2 = updated_flows[f"{old}_n2"][i - 1]
                feat_q = feats[last_key][idx_c]
                feat_k = feats[last_key][clip_idx[i - 1]]
                if back:
                    feat_q, feat_k = feat_q.flip(1), feat_k.flip(1)
                fw1 = flow_warp(feat_prop.flatten(0, 1), flow_n1.permute(0, 1, 3, 4, 2).flatten(0, 1)) \
                    .view(n, feat_prop.shape[1], feat_prop.shape[2], h, w)
                fw2 = flow_warp(feat_prop.flip(1).flatten(0, 1), flow_n2.permute(0, 1, 3, 4, 2).flatten(0, 1)) \
                    .view(n, feat_prop.shape[1], feat_prop.shape[2], h, w)
                if "_1" in module_name:
                    feat_prop, flow_n1, flow_n2 = self.deform_align[module_name](
                        feat_q, feat_k, feat_prop, [fw1, fw2], [flow_n1, flow_n2], True)
                    updated_flows[f"{module_name}_n1"].append(flow_n1)
                    updated_flows[f"{module_name}_n2"].append(flow_n2)
                else:
                    feat_prop = self.deform_align[module_name](feat_q, feat_k, feat_prop, [fw1, fw2],
                                                               [flow_n1, flow_n2], False)
            if back:
                feat = [feats[k][idx_c].flip(1) for k in feats if k != module_name] + [feat_prop]
            else:
                feat = [feats[k][idx_c] for k in feats if k != module_name] + [feat_prop]
            feat_prop = feat_prop + self.backbone[module_name](torch.cat(feat, dim=2))
            feats[module_name].append(feat_prop)
        if back:
            feats[module_name] = [f.flip(1) for f in feats[module_name][::-1]]
        return feats

    def upsample(self, lqs, feats):
        for k in list(feats):
            feats[k] = torch.cat(feats[k], 1)
        hr = torch.cat([feats[k] for k in feats], dim=2)
        hr = self.reconstruction(hr)
        hr = self.conv_last(self.upsampler(self.conv_before_upsampler(hr.transpose(1, 2)))).transpose(1, 2)
        hr += F.interpolate(lqs, size=hr.shape[-3:], mode="trilinear", align_corners=False)
        return hr

    def forward(self, lqs):
        """lqs (n, t, 3, h, w), t a multiple of clip_size -> (n, t, 3, h, w): the authors' RVRT.forward (upscale 1)
        without the CPU cache (used for t > 100, it only moves tensors)."""
        n, t, _, h, w = lqs.size()
        lqs_down = F.interpolate(lqs[:, :, :3].reshape(-1, 3, h, w), scale_factor=0.25, mode="bicubic") \
            .view(n, t, 3, h // 4, w // 4)
        mirror = False
        if t % 2 == 0:                                 # the authors' check_if_mirror_extended
            a, b = torch.chunk(lqs, 2, dim=1)
            mirror = bool(torch.norm(a - b.flip(1)) == 0)
        feats = {"shallow": list(torch.chunk(self.feat_extract(lqs), t // self.clip_size, dim=1))}
        flows_forward, flows_backward = self.compute_flow(lqs_down, mirror)
        updated_flows = {}
        for it in (1, 2):
            for direction in ("backward", "forward"):
                if direction == "backward":
                    flows = flows_backward
                else:
                    flows = flows_forward if flows_forward is not None else flows_backward.flip(1)
                name = f"{direction}_{it}"
                feats[name] = []
                feats = self.propagate(feats, flows, name, updated_flows)
        return self.upsample(lqs[:, :, :3], feats)

    # ------------------------------------------------------------------ restore()
    def _defaults(self):
        return {"tile": self.tile, "tile_overlap": self.tile_overlap, "window": self.window, "batch": self.batch,
                "precision": self.precision}

    def _pad(self, x):
        return (4, 1) if self.fast else (1, 1)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_units", None) is None:
            import functools
            self.fast_compile(functools.partial(torch.compile, mode=mode, dynamic=False))

    def _plan(self, t, n):
        """None: the whole clip as one window (the benchmark: temporal tile 0). n: clips of n frames that do not
        overlap, the last one moved back to end at the last frame (only its new frames kept)."""
        if n is None or t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _window(self, x, o):
        """The authors' test_video with tile [0, tile, tile] and tile_overlap [_, ov, ov] (main_test_rvrt.py)."""
        d_old = x.size(1)
        tw = self.temporal_window
        d_pad = (tw - d_old % tw) % tw
        if d_pad:
            x = torch.cat([x, torch.flip(x[:, -d_pad:], [1])], 1)
        fwd = self.fast_forward if self.fast else (getattr(self, "_compiled", None) or self.forward)

        def run(t):
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return fwd(t).float()
        if o["tile"] is None:
            return run(x)[:, :d_old]
        if self.fast:
            return self.fast_tiled(x, o, run)[:, :d_old]
        b, d, c, h, w = x.shape
        th, tw_ = _pair(o["tile"])
        oy, ox = _pair(o["tile_overlap"])
        if th != tw_ or oy != ox:
            raise ValueError("RVRT: square tiles and one overlap (the authors' test_clip)")
        size, ov = th, oy
        stride = size - ov
        h_idx = list(range(0, h - size, stride)) + [max(0, h - size)]
        w_idx = list(range(0, w - size, stride)) + [max(0, w - size)]
        E = torch.zeros(b, d, c, h, w, device=x.device)
        Wt = torch.zeros_like(E)
        boxes = [(i, j) for i in h_idx for j in w_idx]
        for k in range(0, len(boxes), o["batch"]):
            chunk = boxes[k:k + o["batch"]]
            out = run(torch.cat([x[..., i:i + size, j:j + size] for i, j in chunk]))
            for m, (i, j) in enumerate(chunk):
                p = out[m * b:(m + 1) * b]
                mask = torch.ones_like(p)
                q = ov // 2
                if i < h_idx[-1]:
                    p[..., -q:, :] *= 0
                    mask[..., -q:, :] *= 0
                if j < w_idx[-1]:
                    p[..., :, -q:] *= 0
                    mask[..., :, -q:] *= 0
                if i > h_idx[0]:
                    p[..., :q, :] *= 0
                    mask[..., :q, :] *= 0
                if j > w_idx[0]:
                    p[..., :, :q] *= 0
                    mask[..., :, :q] *= 0
                E[..., i:i + size, j:j + size].add_(p)
                Wt[..., i:i + size, j:j + size].add_(mask)
        return E.div_(Wt)[:, :d_old]


def fold(sd):
    """The authors' checkpoint (its "params") -> the state dict of RVRT: the same names; the relative position
    indices are checked against the ones this package builds."""
    from .blocks.swin import relative_position_index
    sd = sd.get("params", sd)
    out = {}
    for k, v in sd.items():
        k = k[7:] if k.startswith("module.") else k
        if k.endswith("relative_position_index"):
            ws = (1, 8, 8) if k.startswith(("feat_extract", "reconstruction")) else (2, 8, 8)
            assert torch.equal(v, relative_position_index(ws)), k
        out[k] = (v.float() if v.is_floating_point() else v).clone().contiguous()
    return out

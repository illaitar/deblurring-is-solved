"""The full network of VRT (VRT: the authors' network for video deblurring, upscale 1, pa_frames 2), its restore()
window logic (the authors' test_video / test_clip of main_test_vrt.py) and fold() (the authors' checkpoint -> our state
dict). See dbis/vrt/__init__.py for the credits and what differs from the authors' code."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.attention import RTMSA
from .blocks.layers import ToChannelsFirst, ToChannelsLast
from .encoder import VRTEncoder, make_stage


class VRT(Restorer, VRTEncoder):
    """forward(x (b, t, 3, h, w) in [0, 1], h and w multiples of 8) -> (b, t, 3, h, w): one clip, as the authors' VRT.
    restore(frames): the authors' test_video (temporal clips of `window` frames that overlap by `window_overlap`, the
    overlapping outputs averaged) with test_clip in every clip (spatial tiles of `tile` px that overlap by
    `tile_overlap`, overlap / 2 px dropped at every inner tile border, the rest averaged). Defaults: task 006 (GoPro):
    window 18, tile 192, overlap 20; tasks 005 (DVD) and 007 (REDS): window 12, tile 256 (README, as the benchmark).
    tile=None: the whole frame (flip-padded to a multiple of 8 as the authors); window=None: the whole clip at once
    (flip-padded to a multiple of 6 frames as the authors).
    fast=True (dbisf-VRT, dbis/vrt/fast.py): the same maths computed faster (fused FlexAttention with the position bias
    and the shifted-window mask inside the kernel when compiled, batched warping of all frame pairs, SpyNet in float32);
    precision "fp16" then means 16-bit autocast in `amp_dtype` (dbisf: bfloat16, because VRT overflows float16: the
    authors' fp16 output is 5.4 dB on GoPro). Use it with restore(compile=...): eager it runs the authors' attention."""
    kind = "video"
    min_frames = 2
    train_checkpoint = ("TMSA",)

    def __init__(self, in_chans=3, out_chans=3, img_size=(6, 192, 192), window_size=(6, 8, 8),
                 depths=(8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4), indep_reconsts=(9, 10),
                 embed_dims=(96, 96, 96, 96, 96, 96, 96, 120, 120, 120, 120), num_heads=(6,) * 11, mul_attn_ratio=0.75,
                 mlp_ratio=2., qkv_bias=True, qk_scale=None, pa_frames=2, deformable_groups=16,
                 window=18, window_overlap=2, tile=192, tile_overlap=20, batch=1, precision="fp32", fast=False,
                 amp_dtype="float16", tf32=False):
        super().__init__(in_chans, img_size, window_size, depths, embed_dims, num_heads, mul_attn_ratio, mlp_ratio,
                         qkv_bias, qk_scale, pa_frames, deformable_groups)
        self.fast, self.amp_dtype, self.tf32 = fast, getattr(torch, amp_dtype), tf32
        self.window_size = list(window_size)
        for i in range(4, 7):
            setattr(self, f'stage{i + 1}', make_stage(i, *self._stage_args))
        self.stage8 = nn.ModuleList([nn.Sequential(ToChannelsLast(), nn.LayerNorm(embed_dims[6]),
                                                   nn.Linear(embed_dims[6], embed_dims[7]), ToChannelsFirst())])
        for i in range(7, len(depths)):
            self.stage8.append(RTMSA(dim=embed_dims[i], input_resolution=list(img_size), depth=depths[i],
                                     num_heads=num_heads[i],
                                     window_size=[1, window_size[1], window_size[2]] if i in indep_reconsts
                                     else list(window_size),
                                     mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop_path=0.,
                                     norm_layer=nn.LayerNorm))
        self.norm = nn.LayerNorm(embed_dims[-1])
        self.conv_after_body = nn.Linear(embed_dims[-1], embed_dims[0])
        self.conv_last = nn.Conv3d(embed_dims[0], out_chans, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.window, self.window_overlap, self.tile, self.tile_overlap = window, window_overlap, tile, tile_overlap
        self.batch, self.precision = batch, precision
        if fast:
            from .fast import convert
            convert(self)

    # ---------------------------------------------------------------- dbisf: batched flows and input warping
    def get_flows(self, x):
        if self.fast:
            from .fast import get_flow_2frames
            return get_flow_2frames(self, x)
        return VRTEncoder.get_flows(self, x)

    def get_aligned_image_2frames(self, x, flows_backward, flows_forward):
        if self.fast:
            from .fast import get_aligned_image_2frames
            return get_aligned_image_2frames(x, flows_backward, flows_forward)
        return VRTEncoder.get_aligned_image_2frames(self, x, flows_backward, flows_forward)

    # ---------------------------------------------------------------- the authors' forward (upscale 1)
    def forward_features(self, x, flows_backward, flows_forward):
        x1, x2, x3, x4 = self.encode(x, flows_backward, flows_forward)
        x = self.stage5(x4, flows_backward[2::4], flows_forward[2::4])
        x = self.stage6(x + x3, flows_backward[1::4], flows_forward[1::4])
        x = self.stage7(x + x2, flows_backward[0::4], flows_forward[0::4])
        x = x + x1
        for layer in self.stage8:
            x = layer(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.norm(x)
        return x.permute(0, 4, 1, 2, 3)

    def forward(self, x):
        x_lq = x.clone()
        x, flows_backward, flows_forward = self.embed(x)
        x = x + self.conv_after_body(self.forward_features(x, flows_backward, flows_forward).transpose(1, 4)).transpose(1, 4)
        x = self.conv_last(x).transpose(1, 2)
        return x + x_lq

    # ---------------------------------------------------------------- restore(): main_test_vrt.py test_video / test_clip
    def _defaults(self):
        return {"tile": self.tile, "tile_overlap": self.tile_overlap, "window": self.window, "batch": self.batch,
                "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None and (not isinstance(o["tile"], int) or o["tile"] % 8):
            raise ValueError(f"VRT: tile is one int, a multiple of 8 (square tiles, as the authors), not {o['tile']!r}")
        if not isinstance(o["tile_overlap"], int):
            raise ValueError(f"VRT: tile_overlap is one int, not {o['tile_overlap']!r}")
        if o["window"] is not None and o["window"] <= self.window_overlap:
            raise ValueError(f"VRT: window must be larger than the temporal overlap {self.window_overlap}")

    def _net(self, x, o):
        fwd = getattr(self, "_compiled", None) or self.forward
        if self.fast and not getattr(self, "_fast_ready", False):
            from .fast import setup
            setup(self)
        if self.fast and self.tf32:                     # dbisf in fp32: TF32 matmuls / convs for this call only
            keep = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        try:
            with torch.autocast(x.device.type, dtype=self.amp_dtype, enabled=o["precision"] == "fp16"):
                return fwd(x).float()
        finally:
            if self.fast and self.tf32:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = keep

    @staticmethod
    def _flip_pad(x, m, dim):
        """The authors' padding: the last frames / rows / columns mirrored (torch.flip of the last p)."""
        p = (m - x.shape[dim] % m) % m
        return torch.cat([x, torch.flip(x.narrow(dim, x.shape[dim] - p, p), [dim])], dim) if p else x

    def _clip(self, lq, o):
        """test_clip: one clip (b, d, 3, h, w) on the device -> float32 (b, d, 3, h, w)."""
        size = o["tile"]
        b, d, c, h, w = lq.shape
        if size is None or h < size or w < size:      # whole frame (the authors' tile = 0 branch)
            x = self._flip_pad(self._flip_pad(lq, self.window_size[1], 3), self.window_size[2], 4)
            return self._net(x, o)[..., :h, :w]
        ov = o["tile_overlap"]
        stride = size - ov
        hs = list(range(0, h - size, stride)) + [max(0, h - size)]
        ws = list(range(0, w - size, stride)) + [max(0, w - size)]
        E = torch.zeros(b, d, c, h, w, device=lq.device)
        W = torch.zeros_like(E)
        boxes = [(i, j) for i in hs for j in ws]
        for k in range(0, len(boxes), o["batch"]):
            chunk = boxes[k:k + o["batch"]]
            out = self._net(torch.cat([lq[..., i:i + size, j:j + size] for i, j in chunk]), o)
            for m, (hi, wi) in enumerate(chunk):
                op = out[m * b:(m + 1) * b]
                mask = torch.ones_like(op)
                if hi < hs[-1]:
                    op[..., -ov // 2:, :] *= 0
                    mask[..., -ov // 2:, :] *= 0
                if wi < ws[-1]:
                    op[..., :, -ov // 2:] *= 0
                    mask[..., :, -ov // 2:] *= 0
                if hi > hs[0]:
                    op[..., :ov // 2, :] *= 0
                    mask[..., :ov // 2, :] *= 0
                if wi > ws[0]:
                    op[..., :, :ov // 2] *= 0
                    mask[..., :, :ov // 2] *= 0
                E[..., hi:hi + size, wi:wi + size].add_(op)
                W[..., hi:hi + size, wi:wi + size].add_(mask)
        return E.div_(W)

    def _restore_video(self, x, y, o, prep, put):
        """test_video: clips of `window` frames with stride window - window_overlap, the last one moved back to end at
        the last frame; the outputs of overlapping frames averaged (the authors' E / W, not_overlap_border False)."""
        b, d = x.shape[:2]
        if d < self.min_frames:
            raise ValueError(f"VRT needs at least {self.min_frames} frames, got {d}")
        n = o["window"]
        if n is None:                                   # the whole clip at once, padded to a multiple of 6 frames
            put(y, self._clip(self._flip_pad(prep(x), self.window_size[0], 1), o)[:, :d].to(y.device))
            return
        stride = n - self.window_overlap
        starts = list(range(0, d - n, stride)) + [max(0, d - n)]
        if len(starts) == 1:
            put(y, self._clip(prep(x), o).to(y.device))
            return
        E = torch.zeros(y.shape, dtype=torch.float32, device=y.device)
        W = torch.zeros(b, d, 1, 1, 1, device=y.device)
        for s in starts:
            E[:, s:s + n].add_(self._clip(prep(x[:, s:s + n]), o).to(y.device))
            W[:, s:s + n].add_(1)
        put(y, E.div_(W))


def fold(sd):
    """The authors' checkpoint (dict with 'params', or the state dict itself) -> the state dict of VRT: the same names
    (the einops layers had no weights), SpyNet included."""
    sd = sd.get("params", sd)
    return {k: v for k, v in sd.items()}

"""The full network of EDVR: EDVR (encoder.py, PCD alignment, TSA fusion, reconstruction; restore() of dbis/restore.py)
and fold() (the authors' checkpoint -> the state dict). See dbis/edvr/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.pcd import PCDAlignment
from .blocks.resblock import make_layer
from .blocks.tsa import TSAFusion
from .encoder import EDVREncoder


class EDVR(Restorer, EDVREncoder):
    """EDVR of BasicSR. forward(x (b, t, 3, h, w) in [0, 1]) -> (b, 3, h, w), the restored centre frame of a t-frame
    window (h, w multiples of 16 with hr_in; restore() pads by replication as the benchmark does). Defaults: EDVR-L
    deblur (num_feat 128, 5 frames, 8 deformable groups, 5 extraction and 40 reconstruction blocks, hr_in, pre-deblur,
    TSA). restore(frames): every frame t from the window [t-2 .. t+2], indices clamped to the clip (BasicSR
    VideoTestDataset padding 'replicate'); batch = centre frames per network call; window is fixed to num_frame."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("ResidualBlockNoBN",)

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=128, num_frame=5, deformable_groups=8, num_extract_block=5,
                 num_reconstruct_block=40, center_frame_idx=None, hr_in=True, with_predeblur=True, with_tsa=True,
                 precision="fp32"):
        super().__init__(num_in_ch, num_feat, num_extract_block, hr_in, with_predeblur)
        self.num_frame = num_frame
        self.center_frame_idx = num_frame // 2 if center_frame_idx is None else center_frame_idx
        self.with_tsa, self.precision = with_tsa, precision
        self.pcd_align = PCDAlignment(num_feat, deformable_groups)
        if with_tsa:
            self.fusion = TSAFusion(num_feat, num_frame, self.center_frame_idx)
        else:
            self.fusion = nn.Conv2d(num_frame * num_feat, num_feat, 1, 1)
        self.reconstruction = make_layer(num_reconstruct_block, num_feat)
        self.upconv1 = nn.Conv2d(num_feat, num_feat * 4, 3, 1, 1)
        self.upconv2 = nn.Conv2d(num_feat, 64 * 4, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
        self.conv_last = nn.Conv2d(64, num_out_ch, 3, 1, 1)

    def forward(self, x):
        b, t, c, h, w = x.size()
        m = 16 if self.hr_in else 4
        assert h % m == 0 and w % m == 0, f"the height and width must be multiples of {m}"
        ci = self.center_frame_idx
        x_center = x[:, ci].contiguous()
        f1, f2, f3 = self.encode(x.view(-1, c, h, w))
        if self.with_predeblur and self.hr_in:
            h, w = h // 4, w // 4
        f1, f2, f3 = f1.view(b, t, -1, h, w), f2.view(b, t, -1, h // 2, w // 2), f3.view(b, t, -1, h // 4, w // 4)
        ref = [f1[:, ci].clone(), f2[:, ci].clone(), f3[:, ci].clone()]
        aligned = torch.stack([self.pcd_align([f1[:, i].clone(), f2[:, i].clone(), f3[:, i].clone()], ref)
                               for i in range(t)], dim=1)
        if not self.with_tsa:
            aligned = aligned.view(b, -1, h, w)
        out = self.reconstruction(self.fusion(aligned))
        out = self.lrelu(self.pixel_shuffle(self.upconv1(out)))
        out = self.lrelu(self.pixel_shuffle(self.upconv2(out)))
        out = self.conv_last(self.lrelu(self.conv_hr(out)))
        base = x_center if self.hr_in else F.interpolate(x_center, scale_factor=4, mode="bilinear", align_corners=False)
        return out + base

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.num_frame, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("EDVR runs on whole frames (tile=None)")
        if o["window"] != self.num_frame:
            raise ValueError(f"EDVR takes windows of exactly num_frame = {self.num_frame} frames")

    def _pad(self, x):
        return (16 if self.hr_in else 4), 1

    def _restore_video(self, x, y, o, prep, put):
        """Every frame c restored from the frames [c - n//2 .. c + n//2] clamped to the clip (replicate padding at the
        ends, BasicSR generate_frame_indices), the frame padded by replication to a multiple of 16 (the adapter's
        pad_frames), o['batch'] centre frames per call."""
        b, t, _, h, w = x.shape
        mult, _ = self._pad(x)
        ph, pw = (mult - h % mult) % mult, (mult - w % mult) % mult
        half = self.num_frame // 2
        fwd = getattr(self, "_compiled", None) or self.forward
        for s in range(0, t, o["batch"]):
            cs = list(range(s, min(s + o["batch"], t)))
            idx = [[min(max(j, 0), t - 1) for j in range(c - half, c + half + 1)] for c in cs]
            xw = torch.cat([prep(x[:, ix]) for ix in idx], dim=0)            # (len(cs) b, n, 3, h, w)
            if ph or pw:
                xw = F.pad(xw.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(*xw.shape[:3], h + ph, w + pw)
            with torch.autocast(xw.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                out = fwd(xw).float()[..., :h, :w]
            out = out.view(len(cs), b, 3, h, w).transpose(0, 1)
            put(y[:, cs[0]:cs[-1] + 1], out.to(y.device))


def fold(sd):
    """The authors' state dict (key "params" of EDVR_L_deblur_REDS_official-ca46bd8c.pth) -> the state dict of EDVR: the
    same names (without "module."), float32."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

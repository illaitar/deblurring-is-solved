"""The full network of CATF (model/catf.py of the authors with configs/CATF/catf_dvd.yaml) and fold() (the authors'
checkpoint -> our state dict). See dbis/catf/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.attention import EncoderBlock, TemporalFusion
from .blocks.common import NAFBlock
from .blocks.moe import MoE
from .encoder import CATFEncoder

DEAD = ("upsample1.", "out_proj1.")       # defined by model/catf.py, never called by its forward (BSD1ms lacks upsample1)


class CATF(Restorer, CATFEncoder):
    """forward(x (b, 4, 3, h, w) in [0, 1]) -> (b, 3, h, w): the frames [B_t, B_t+1, B_t+2, P], P = the previous
    restored frame (raw, not clamped); returns restored frame t (a residual on B_t). h and w are replicate-padded to a
    multiple of 16 inside and cropped back.

    restore(): recurrent over the clip as the benchmark runs the authors' code (eval/adapters/nb_catf.py): frame t from
    [B_t, B_t+1, B_t+2, P]; P = blurry frame t-1 for t <= init_until (the authors read the sharp GT frame t-1 there; the
    benchmark and dbis never use GT), else the previous output. The benchmark restores frames 2 .. n-3 only; dbis also
    returns frames 0, 1 (P = blurry frame max(t-1, 0)) and n-2, n-1 (look-ahead frames clamped to the last frame), which
    leave frames 2 .. n-3 unchanged. window = n restarts the recurrence every n frames (None: one pass, the benchmark)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("NAFBlock", "LocalAttnLayer")

    def __init__(self, in_channels=3, inner_channels=256, num_frames=3, patch_size=4, temporal_patchsize=4,
                 num_layer_rec=3, num_heads=8, n_naf=(5, 25, 5), init_until=2, precision="fp32"):
        super().__init__(in_channels, inner_channels)
        c = inner_channels
        self.temporal_fusion = TemporalFusion(c, num_frames, temporal_patchsize, num_heads)
        self.reconstructor = nn.Sequential(EncoderBlock(c, patch_size, num_layer_rec, num_heads))
        self.upsample = nn.Sequential(nn.Conv2d(c, c * 4, 1), nn.PixelShuffle(2), nn.Conv2d(c, c * 4, 1),
                                      nn.PixelShuffle(2))
        self.out_proj = nn.Sequential(nn.Conv2d(c, 3, 1))
        self.NAFBlock = nn.Sequential(*[NAFBlock(c) for _ in range(n_naf[0])])
        self.NAFBlock1 = nn.Sequential(*[NAFBlock(c) for _ in range(n_naf[1])])
        self.NAFBlock2 = nn.Sequential(*[NAFBlock(c) for _ in range(n_naf[2])])
        self.alpha = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.MoE = MoE(c, num_experts=3, k=2)
        self.init_until, self.precision = init_until, precision

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.pad(x)
        B, N, C, H, W = x.shape
        feats = self.img2feats(x.flatten(0, 1)).reshape(B, N, -1, H // 4, W // 4)
        out = self.temporal_fusion(torch.stack((feats[:, 1], feats[:, 3], feats[:, 2]), 1))   # [B_t+1, P, B_t+2]
        out = self.NAFBlock2(self.reconstructor(out))
        out = self.MoE(out) + out
        outt = self.NAFBlock(feats[:, 0])                                                      # B_t
        outt = self.MoE(outt) + outt
        out2 = self.NAFBlock1(out + self.alpha * outt)
        out2 = out2 + self.MoE(out2)
        out5 = self.out_proj(self.upsample(out2)) + x[:, 0]
        return out5[..., :h, :w]

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("CATF: whole frames only (tile None), as the benchmark")

    def _net(self, win, precision):
        fwd = getattr(self, "_compiled", None) or self.forward
        with torch.autocast(win.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            return fwd(win).float()

    def _restore_video(self, x, y, o, prep, put):
        b, t = x.shape[:2]
        n = o["window"] or t
        for i in range(b):
            for s in range(0, t, n):
                e = min(s + n, t)
                xs = [prep(x[i, j:j + 1]) for j in range(s, e)]          # each (1, 3, H, W)
                m, prev = len(xs), None
                for c in range(m):
                    last = xs[max(c - 1, 0)] if c <= self.init_until else prev
                    win = torch.stack([xs[c], xs[min(c + 1, m - 1)], xs[min(c + 2, m - 1)], last], 1)
                    prev = self._net(win, o["precision"])
                    put(y[i, s + c], prev[0].to(y.device))


def fold(*state_dicts):
    """The authors' checkpoint ({'model': state dict} or the state dict) -> the state dict of CATF: 'module.' stripped,
    the unused upsample1 / out_proj1 dropped."""
    sd = state_dicts[0]
    sd = sd.get("model", sd)
    out = {}
    for k, v in sd.items():
        k = k[len("module."):] if k.startswith("module.") else k
        if not k.startswith(DEAD):
            out[k] = v
    return out

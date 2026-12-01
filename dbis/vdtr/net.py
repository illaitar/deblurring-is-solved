"""The full network of VDTR (the per-frame encoder of encoder.py, temporal fusion, the 20-layer reconstructor, pixel
shuffle up, global residual on the centre frame) and fold(). See dbis/vdtr/__init__.py.

dbisf-VDTR is the same class with fast=True (blocks/fast.py): channels-last maps, SDPA, folded last layers, every
frame encoded once and its features reused by the five windows it belongs to, fp16 autocast, torch.compile of the
encoder and of the fusion + reconstruction, longer chunks (window 48)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer, to_uint8
from .blocks import fast as FB
from .blocks.temporal_transformer import TemporalFusion
from .blocks.trans_unet import EncoderBlock
from .encoder import VDTREncoder


class VDTR(Restorer, VDTREncoder):
    """forward(x (b, 5, 3, h, w) in [0, 1], h and w multiples of 16) -> the restored centre frame (b, 3, h, w), not
    clamped. restore(frames): every frame t from the window [t-2 .. t+2] (the authors' SimDeblur test, stride 1); at the
    clip ends the missing neighbours are the edge frame repeated (the benchmark restores only frames 2 .. n-3, where
    this never applies). window = frames per chunk the clip is cut into (chunks overlap by 4), batch = centre windows
    per network call. H and W are replicate-padded to a multiple of 16 (the adapter's padding) and cropped.
    fast=True (dbisf): the same windows, computed by blocks/fast.py (see the module docstring); batch is not used
    (one window per call), stream = dtype of the residual stream under fp16 ("fp16" or "fp32")."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("LocalAttnLayer", "TemporalTransformer")

    def __init__(self, in_channels=3, inner_channels=256, num_frames=5, patch_size=4, patch_embedding_size=4,
                 temporal_patchsize=4, temporal_two_layer=True, num_layer_rec=20, num_heads=8, dropout=0.0,
                 ms_fuse=True, window=12, batch=1, precision="fp32", fast=False, stream="fp16"):
        super().__init__(in_channels, inner_channels, patch_embedding_size, num_heads, dropout, ms_fuse)
        self.num_frames = num_frames
        self.temporal_fusion = TemporalFusion(inner_channels, num_frames, temporal_patchsize, num_heads, dropout,
                                              temporal_two_layer)
        self.reconstructor = nn.Sequential(EncoderBlock(inner_channels, inner_channels, down_times=1,
                                                        patch_size=patch_size, num_layers=num_layer_rec,
                                                        num_heads=num_heads, dropout=dropout))
        self.upsample = nn.Sequential(nn.Conv2d(inner_channels, inner_channels * 4, 1), nn.PixelShuffle(2),
                                      nn.Conv2d(inner_channels, inner_channels * 4, 1), nn.PixelShuffle(2))
        self.out_proj = nn.Sequential(nn.Conv2d(inner_channels, 3, 1))
        self.window, self.batch, self.precision = window, batch, precision
        self.fast, self.stream = fast, stream

    def forward(self, x):
        B, N, C, H, W = x.shape
        feats = self.encode(x.flatten(0, 1)).reshape(B, N, -1, H // self.down_times, W // self.down_times)
        out = self.reconstructor(self.temporal_fusion(feats))
        out = self.out_proj(self.upsample(out))
        return out + x[:, self.num_frames // 2]

    # ------------------------------------------------------------ dbisf (fast=True)
    def fast_setup(self, half):
        """Position tables and folded weights, once per device / residual-stream dtype."""
        key = (next(self.parameters()).device, half and self.stream == "fp16")
        if getattr(self, "_fkey", None) == key:
            return
        FB.setup(self)
        if key[1]:
            for mod in self.modules():
                if hasattr(mod, "_fpos"):
                    mod._fpos = mod._fpos.half()
        object.__setattr__(self, "_fkey", key)

    def fast_encode(self, x):
        """Frames (n, 3, H, W) float -> features (n, H/4, W/4, c)."""
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=self._fhalf):
            return FB.encode(self, x)

    def fast_decode(self, feats, centre):
        """Window features (b, 5, h, w, c), centre frame (b, 3, H, W) -> restored centre (b, 3, H, W) float32."""
        with torch.autocast(centre.device.type, dtype=torch.float16, enabled=self._fhalf):
            return FB.decode(self, feats, centre)

    def fast_fns(self, o):
        half = o["precision"] == "fp16"
        self.fast_setup(half)
        object.__setattr__(self, "_fhalf", half)
        c = getattr(self, "_fcompiled", None)
        return c if c is not None else (self.fast_encode, self.fast_decode)

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": self.batch,
                "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("VDTR runs on whole frames (tile=None)")

    def _pad(self, x):
        return 16, 16

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fcompiled", None) is None:
            import torch._dynamo
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            object.__setattr__(self, "_fcompiled", (torch.compile(self.fast_encode, mode=mode, dynamic=False),
                                                    torch.compile(self.fast_decode, mode=mode, dynamic=False)))

    def _window(self, x, o):
        """A chunk (b, t, 3, h, w) -> (b, t, 3, h, w): frame c from frames clamp(c-2 .. c+2) of the chunk (chunks overlap
        by 4, so only frames at the clip ends use the clamped neighbours)."""
        b, t = x.shape[:2]
        k = self.num_frames // 2
        idx = [[min(max(c + d, 0), t - 1) for d in range(-k, k + 1)] for c in range(t)]
        if self.fast:
            enc, dec = self.fast_fns(o)
            feats = [enc(x[:, j].contiguous()) for j in range(t)]
            return torch.stack([dec(torch.stack([feats[j] for j in idx[c]], 1), x[:, c].contiguous())
                                for c in range(t)], 1)
        outs, step = [], max(1, int(o["batch"]))
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            for i in range(0, t, step):
                win = torch.stack([x[:, j] for c in idx[i:i + step] for j in c], 1)   # (b, s*5, 3, h, w)
                s = len(idx[i:i + step])
                win = win.view(b, s, self.num_frames, *x.shape[2:]).flatten(0, 1)
                outs.append(self(win).float().view(b, s, *x.shape[2:]))
        return torch.cat(outs, 1)

    def _restore_video(self, x, y, o, prep, put):
        """As Restorer's; dbisf rounds to uint8 on the GPU (the same to_uint8) before the copy to y's device."""
        if not self.fast or y.dtype != torch.uint8:
            return super()._restore_video(x, y, o, prep, put)
        b, t, _, h, w = x.shape
        mult, least = self._pad(x)
        ph, pw = max(least, -(-h // mult) * mult) - h, max(least, -(-w // mult) * mult) - w
        for s, e, lo, hi in self._plan(t, o["window"]):
            xw = prep(x[:, s:e])
            if ph or pw:
                xw = F.pad(xw.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(b, e - s, 3, h + ph, w + pw)
            out = self._window(xw, o)[..., :h, :w]
            y[:, lo:hi].copy_(to_uint8(out[:, lo - s:hi - s]))

    # ------------------------------------------------------------ dbisf stream step (bench)
    def fast_stepper(self, compiler=None, precision="fp16"):
        return FastStepper(self, compiler, precision)


class FastStepper:
    """One new frame in, the centre of the last five out (the harness's stepper, as nb_video's WindowStepper for
    VDTR: prefill 4, look-ahead 2, first output frame 2): the new frame is encoded once, its features kept in a ring of
    five, the fusion + reconstruction run on the ring."""
    lookahead, first_output, prefill = 2, 2, 4

    def __init__(self, net, compiler=None, precision="fp16"):
        self.net, self.o = net, {"precision": precision}
        net.fast_fns(self.o)
        comp = compiler or (lambda f: f)
        self.enc, self.dec = comp(net.fast_encode), comp(net.fast_decode)

    def _pad(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % 16, (-w) % 16
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def reset(self, frames):
        with torch.inference_mode():       # the harness calls reset() outside its no-grad context
            self.frames = [self._pad(f.float()) for f in frames]
            self.feats = [self.enc(f) for f in self.frames]

    def step(self, x):
        h, w = x.shape[-2:]
        x = self._pad(x.float())
        self.frames = (self.frames + [x])[-5:]
        self.feats = (self.feats + [self.enc(x)])[-5:]
        return self.dec(torch.stack(self.feats, 1), self.frames[2])[..., :h, :w]


def fold(sd):
    """The authors' checkpoint (key "model" of *_VDTR_*.pth) -> the state dict of VDTR: the same names (without
    "module."), float32."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

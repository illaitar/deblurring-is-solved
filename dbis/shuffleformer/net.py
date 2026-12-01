"""The full network of ShuffleFormer: ShuffleFormer (the encoder of encoder.py, then the decoder; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> the state dict). See dbis/shuffleformer/__init__.py.
fast=True is dbisf (blocks/fast.py): the same network and shuffles, computed without the repeated per-token work."""
import torch
import torch.nn.functional as F

from ..restore import Restorer, _pair
from .blocks import fast as fastmod
from .blocks.sampling import OutputProj, Upsample
from .encoder import ShuffleFormerEncoder


class ShuffleFormer(Restorer, ShuffleFormerEncoder):
    """Uformer-style U-Net of alternating local-window and random-shuffle blocks (authors' ShuffleFormer_B).
    forward(x [B, 3, H, W] in [0, 1]) -> x + residual, replicate-padded to a multiple of 128 inside and cropped back.
    At eval every image of the batch is restored with the shuffles of seed `seed` (the benchmark reseeds Python's
    random with 0 before every frame); restore() with tiles reseeds once per frame and draws on across its tiles, as
    the benchmark's split/merge did. repeat: shuffles averaged per block (16 = the authors' test, 1 = one pass).
    tile: the preset of restore() (None = whole frame; 512 with overlap 32 = the authors' test.py split).
    fast (dbisf, eval only): blocks/fast.py; the shuffles are the same draws, the tiles of a frame go through the
    network in one batch (`batch` tiles per call)."""
    kind = "image"
    train_checkpoint = ("BasicLocalBlock", "BasicShuffleBlock")

    def __init__(self, img_size=128, dd_in=3, embed_dim=32, depths=(1, 2, 8, 8, 2, 8, 8, 2, 1),
                 num_heads=(1, 2, 4, 8, 16, 16, 8, 4, 2), win_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 repeat=16, seed=0, tile=None, tile_overlap=32, precision="fp16", fast=False, batch=None):
        super().__init__(img_size, dd_in, embed_dim, depths, num_heads, win_size, mlp_ratio, qkv_bias, qk_scale,
                         repeat, seed)
        layer, e = self._layer, embed_dim
        self.upsample_0 = Upsample(e * 16, e * 8)
        self.decoderlayer_0 = layer(5, e * 16, 3)
        self.upsample_1 = Upsample(e * 16, e * 4)
        self.decoderlayer_1 = layer(6, e * 8, 2)
        self.upsample_2 = Upsample(e * 8, e * 2)
        self.decoderlayer_2 = layer(7, e * 4, 1)
        self.upsample_3 = Upsample(e * 4, e)
        self.decoderlayer_3 = layer(8, e * 2, 0)
        self.output_proj = OutputProj(2 * e, 3)
        del self._layer
        self.reseed()
        self.tile, self.tile_overlap, self.precision = tile, tile_overlap, precision
        self._per_image_seed = True
        self.fast = fast
        self.batch = batch if batch is not None else (64 if fast and tile is not None else 1)
        self._fast_ready, self._tables, self._tile_o = False, {}, None

    def _one(self, x):
        h, w = x.shape[-2:]
        xp = self.pad(x)
        skips, y, hws = self.encode(xp)
        for i in range(4):
            y = getattr(self, f"upsample_{i}")(y, hws[4 - i])
            y = getattr(self, f"decoderlayer_{i}")(torch.cat([y, skips[3 - i]], -1), hws[3 - i])
        y = self.output_proj(y, hws[0])
        return (xp + y if self.dd_in == 3 else y)[..., :h, :w]

    def forward(self, x):
        if self.fast and not self.training:
            self.prepare_frame(x.shape)
            return self.fast_frame(x)
        if self.training or not self._per_image_seed:
            return self._one(x)
        outs = []
        for i in range(x.shape[0]):                     # every frame with the same shuffles (seed per frame)
            self.reseed()
            outs.append(self._one(x[i:i + 1]))
        return torch.cat(outs)

    def train_forward(self, x):
        return self(x)

    # ---------------------------------------------------------------- dbisf (fast=True)
    def fast_setup(self):
        """Derived tensors of blocks/fast.py (after the weights are loaded; restore() calls it when needed)."""
        fastmod.setup(self)
        self._fast_ready, self._tables = True, {}

    def use_tables(self, H, W, items, replicate, start=0):
        """Put the shuffle tables for a batch of `items` padded H x W maps into the shuffle blocks (cached per shape;
        replicate: whole frames, each with the first pass's shuffles; else tiles start .. start + items - 1)."""
        if not self._fast_ready:
            self.fast_setup()
        key = (H, W, items, replicate, start)
        t = self._tables.get(key)
        if t is None:
            if len(self._tables) >= 4:
                self._tables.pop(next(iter(self._tables)))
            dev = next(self.parameters()).device
            t = self._tables[key] = fastmod.tables(self, H, W, items, replicate, dev, start)
        fastmod.apply_tables(self, t)

    def _padded(self, h, w):
        m = self.pad_mult
        return -(-h // m) * m, -(-w // m) * m

    def prepare_frame(self, shape):
        """Tables for fast_frame on whole frames of this shape (B, 3, H, W)."""
        self.use_tables(*self._padded(*shape[-2:]), shape[0], True)

    def fast_frame(self, x):
        """Whole frames (B, 3, H, W) -> restored, tables set by prepare_frame (or use_tables for tiles)."""
        h, w = x.shape[-2:]
        return fastmod.core(self, self.pad(x))[..., :h, :w]

    def _tile_plan(self, h, w, o):
        th, tw = _pair(o["tile"])
        oy, ox = _pair(o["tile_overlap"])
        ph, pw = max(0, th - h), max(0, tw - w)
        H, W = h + ph, w + pw
        ys = list(range(0, H - th, max(1, th - oy))) + [H - th]
        xs = list(range(0, W - tw, max(1, tw - ox))) + [W - tw]
        return (th, tw, ph, pw), [(i, j) for i in ys for j in xs]

    def prepare_tiles(self, shape, o=None):
        """Tables for fast_tiles on one frame of this shape (the tile plan of o, default the model's)."""
        o = o or self._defaults()
        (th, tw, _, _), boxes = self._tile_plan(*shape[-2:], o)
        self._tile_o = (o["tile"], o["tile_overlap"])
        self.use_tables(*self._padded(th, tw), len(boxes), False)

    def fast_tiles(self, x):
        """One frame (1, 3, H, W) in tiles, all tiles in one batch (tables set by prepare_tiles): the authors'
        split/merge with the shuffles of the dbis tiles (seeded once per frame, drawn tile after tile)."""
        h, w = x.shape[-2:]
        o = {"tile": self._tile_o[0], "tile_overlap": self._tile_o[1]}
        (th, tw, ph, pw), boxes = self._tile_plan(h, w, o)
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        out = self.fast_frame(torch.cat([xp[..., i:i + th, j:j + tw] for i, j in boxes])).float()
        acc = torch.zeros(1, 3, h + ph, w + pw, device=x.device)
        cnt = torch.zeros(1, 1, h + ph, w + pw, device=x.device)
        for m, (i, j) in enumerate(boxes):
            acc[..., i:i + th, j:j + tw] += out[m:m + 1]
            cnt[..., i:i + th, j:j + tw] += 1
        return (acc / cnt)[..., :h, :w]

    # ---------------------------------------------------------------- restore() presets
    def _defaults(self):
        return {"tile": self.tile, "tile_overlap": self.tile_overlap, "window": None, "batch": self.batch,
                "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None and o["batch"] != 1 and not self.fast:
            raise ValueError("ShuffleFormer with tiles: batch 1 (the shuffles are drawn tile by tile, as the authors)")

    def _compile(self, mode):
        """dbisf: the network on padded inputs (padding, tiling and merging stay outside, so a set of many frame sizes
        compiles once per padded size)."""
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_compiled", None) is None:
            import torch._dynamo.config as dcfg
            dcfg.cache_size_limit = max(dcfg.cache_size_limit, 32)
            object.__setattr__(self, "_compiled", torch.compile(self.fast_core, mode=mode, dynamic=False))

    def fast_core(self, xp):
        """Padded input (multiple of 128), tables set -> restored padded input."""
        return fastmod.core(self, xp)

    def _restore_images(self, x, y, o, prep, put):
        """dbisf: out="uint8" rounded on the GPU (one byte per value to copy back); the same values."""
        if not self.fast or y.dtype != torch.uint8:
            return super()._restore_images(x, y, o, prep, put)
        from ..restore import to_uint8
        b, t = x.shape[:2]
        flat_x, flat_y = x.reshape(b * t, *x.shape[2:]), y.view(b * t, *y.shape[2:])
        if o["tile"] is None:
            for s in range(0, b * t, o["batch"]):
                flat_y[s:s + o["batch"]].copy_(to_uint8(self._run_images(prep(flat_x[s:s + o["batch"]]), o)))
            return
        for i in range(b * t):
            flat_y[i].copy_(to_uint8(self._tiled(prep(flat_x[i:i + 1]), o)[0]))

    def _run_images(self, t, o):
        if not self.fast:
            return super()._run_images(t, o)
        h, w = t.shape[-2:]
        xp = self.pad(t)
        self.use_tables(*xp.shape[-2:], t.shape[0], True)
        fwd = getattr(self, "_compiled", None) or self.fast_core
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(xp)[..., :h, :w].float()

    def _tiled(self, x, o):
        """The authors' split/merge (test.py splitimage / mergeimage): frames smaller than the tile are first
        replicate-padded to it (as the benchmark did), the shuffles are seeded once per frame."""
        if self.fast:
            return self._tiled_fast(x, o)
        h, w = x.shape[-2:]
        th, tw = _pair(o["tile"])
        ph, pw = max(0, th - h), max(0, tw - w)
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        self.reseed()
        self._per_image_seed = False
        try:
            return super()._tiled(xp, o)[..., :h, :w]
        finally:
            self._per_image_seed = True

    def _tiled_fast(self, x, o):
        """The tiles of a frame in batches of o["batch"] (default all of them in one call), tile k with the shuffles
        of pass k as in dbis; split and merge as dbis."""
        (th, tw, ph, pw), boxes = self._tile_plan(*x.shape[-2:], o)
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        acc = torch.zeros(1, 3, h + ph, w + pw, device=x.device)
        cnt = torch.zeros(1, 1, h + ph, w + pw, device=x.device)
        fwd = getattr(self, "_compiled", None) or self.fast_core
        for k in range(0, len(boxes), o["batch"]):
            chunk = boxes[k:k + o["batch"]]
            tiles = self.pad(torch.cat([xp[..., i:i + th, j:j + tw] for i, j in chunk]))
            self.use_tables(*tiles.shape[-2:], len(chunk), False, start=k)
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                out = fwd(tiles)[..., :th, :tw].float()
            for m, (i, j) in enumerate(chunk):
                acc[..., i:i + th, j:j + tw] += out[m:m + 1]
                cnt[..., i:i + th, j:j + tw] += 1
        return (acc / cnt)[..., :h, :w]


def fold(sd):
    """The authors' checkpoint (key "state_dict" of ShuffleFormer_GoPro.pth) -> the state dict of ShuffleFormer (the
    same names, float32; a "module." prefix dropped)."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

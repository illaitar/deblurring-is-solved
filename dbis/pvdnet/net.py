"""The full network of PVDNet: PVDNet (BIMNet + pixel volume + restoration network, restore() of dbis/restore.py and
step()) and fold() (the authors' checkpoint -> the state dict). See dbis/pvdnet/__init__.py.
fast=True is dbisf-PVDNet (blocks/fast.py): the same weights, faster arithmetic, one compilable function per frame."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FAST
from .encoder import PVDNetEncoder


class PVDNet(Restorer, PVDNetEncoder):
    """The authors' DeblurNet (models/trainers/trainer.py) at inference. Causal with one frame of look-ahead: frame t is
    restored from blurry frames t-1, t, t+1 (clamped at the ends of the clip) and the restored frame t-1, fed back
    without clamping; at the first frame the "restored previous frame" is blurry frame 0 (the authors' eval.py).

    forward(I_prev, I_curr, I_next, I_prev_deblurred: (b, 3, h, w) in [-1, 1]) -> (b, 3, h, w) in [-1, 1]: one step.
    restore(): one pass over the whole clip (window None, the benchmark); window=n starts the recurrence again every n
    frames. Frames whose h or w is not a multiple of 4 are replicate-padded to one and cropped back (the authors crop
    them, refine_val = 4; the benchmark only runs sizes that are multiples of 4).

    fast=True (dbisf-PVDNet): every frame is one call of fast_step() (blocks/fast.py: batched BIMNet features, a
    torch cost volume, BIMNet convolutions in float16 when bim_fp16, the flow in float32, a one-expression pixel
    volume, the restoration network in float16 when precision == "fp16", channels_last); restore(compile=mode)
    compiles fast_step."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("ResBlock",)

    def __init__(self, PV_ksize=5, precision="fp32", fast=False, bim_fp16=False, channels_last=False):
        super().__init__(PV_ksize)
        self.precision = precision
        self.fast = fast
        self.bim_fp16 = bim_fp16
        self.channels_last = channels_last

    def forward(self, I_prev, I_curr, I_next, I_prev_deblurred):
        PV = self.volume(I_prev, I_curr, I_prev_deblurred)
        return self.PVDNet(PV, I_prev, I_curr, I_next)

    @torch.no_grad()
    def step(self, prev, curr, nxt, state=None, precision=None):
        """Frames (3, h, w) in [0, 1], state (the previous restored frame as the network gave it, padded, in [-1, 1];
        None at the first frame) -> (the restored frame (3, h, w) float32 in [0, 1], not clamped, state). precision "fp16": autocast around the restoration network
        only (BIMNet and the pixel volume stay float32)."""
        precision = precision or self.precision
        h, w = curr.shape[-2:]
        ph, pw = -h % 4, -w % 4
        if self.fast:
            t = [f[None] for f in (prev, curr, nxt)]
            if ph or pw:
                t = [F.pad(f, (0, pw, 0, ph), mode="replicate") for f in t]
            p, c, n = t
            if state is None:                     # first frame: the state is blurry frame 0, its BIMNet pyramid made
                ff = getattr(self, "_compiled_feat", None) or self.fast_feat
                state = (p * 2.0 - 1.0,) + tuple(ff(p))
            fn = getattr(self, "_compiled", None) or self.fast_step
            r = fn(p, c, n, *state)
            return r[1][0][:, :h, :w], (r[0],) + tuple(r[2:])
        t = [f[None] * 2.0 - 1.0 for f in (prev, curr, nxt)]
        if ph or pw:
            t = [F.pad(f, (0, pw, 0, ph), mode="replicate") for f in t]
        p, c, n = t
        d = p if state is None else state
        PV = self.volume(p, c, d)
        with torch.autocast(c.device.type, dtype=torch.float16, enabled=precision == "fp16"):
            out = self.PVDNet(PV, p, c, n)
        out = out.float()
        return ((out[0] + 1.0) / 2.0)[:, :h, :w], out

    def fast_feat(self, x):
        """fast=True: BIMNet's feature pyramid of frame x (1, 3, h, w) in [0, 1] -> 6 tensors (the stream's cache)."""
        return FAST.feat(self, x)

    def fast_step(self, p, c, n, d, *fp):
        """fast=True: p, c, n (1, 3, h, w) float32 in [0, 1] (h, w multiples of 4), d the state in [-1, 1], fp the
        BIMNet pyramid of p (fast_feat(p), the cache; recomputed when not given) -> (the restored frame in [-1, 1] =
        the next state, the same in [0, 1], the 6 tensors of fast_feat(c) for the next step)."""
        return FAST.step(self, p, c, n, d, fp or None)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_compiled", None) is None:
            object.__setattr__(self, "_compiled", torch.compile(self.fast_step, mode=mode, dynamic=False))
            object.__setattr__(self, "_compiled_feat", torch.compile(self.fast_feat, mode=mode, dynamic=False))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("PVDNet runs on whole frames (the recurrence goes through the whole frame): tile=None")

    def _restore_video(self, x, y, o, prep, put):
        if self.fast and self.channels_last and not getattr(self, "_cl_done", False):
            self.to(memory_format=torch.channels_last)
            object.__setattr__(self, "_cl_done", True)
        b, t = x.shape[:2]
        n = o["window"] or t
        for i in range(b):
            for s in range(0, t, n):
                e = min(s + n, t)
                cache, state = {}, None

                def fr(j):
                    if j not in cache:
                        cache[j] = prep(x[i, j])
                    return cache[j]

                for j in range(s, e):
                    out, state = self.step(fr(max(j - 1, s)), fr(j), fr(min(j + 1, e - 1)), state, o["precision"])
                    put(y[i, j], out.to(y.device))
                    cache.pop(j - 1, None)

    def train_forward(self, x):
        """Training (dbis/train.py): x (B, T, 3, H, W) in [0, 1] -> (B, T, 3, H, W), the recurrence through the clip."""
        t = x.shape[1]
        f = x * 2.0 - 1.0
        outs, prev = [], f[:, 0]
        for j in range(t):
            prev = self(f[:, max(j - 1, 0)], f[:, j], f[:, min(j + 1, t - 1)], prev)
            outs.append((prev + 1.0) / 2.0)
        return torch.stack(outs, 1)


def fold(sd):
    """The authors' checkpoint (PVDNet_nah.pytorch / PVDNet_DVD.pytorch: the state dict of DeblurNet, BIMNet.* and
    PVDNet.*) -> the state dict of PVDNet (the same names, without a "module." prefix)."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

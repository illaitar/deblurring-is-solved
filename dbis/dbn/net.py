"""The full network of DBN (SimDeblur's PyTorch DBN, simdeblur/model/backbone/dbn/dbn.py) and fold() (the SimDeblur
checkpoint -> the state dict of DBN). See dbis/dbn/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.conv_bn import conv_bn, deconv_bn
from .encoder import DBNEncoder


class DBN(Restorer, DBNEncoder):
    """forward(x (b, 5, 3, h, w) in [0, 1]) -> (b, 3, h, w): the centre frame restored (residual on the centre frame).
    h and w are replicate-padded to multiples of 8 (bottom / right) inside, as the benchmark adapter does, and cropped.
    restore(frames): the authors' sliding 5-frame window [t-2..t+2] -> t, stride 1; batch = windows per network call.
    The benchmark scores frames 2 .. n-3 only; for the first and last two frames restore() repeats the end frames of the
    clip to fill the window (a dbis addition, not in the authors' test)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ()

    def __init__(self, num_frames=5, in_channels=3, inner_channels=64):
        super().__init__(num_frames, in_channels, inner_channels)
        c, n, ci = inner_channels, num_frames, in_channels
        self.U1 = deconv_bn(8 * c, 4 * c)
        self.F4_1 = conv_bn(4 * c, 4 * c)
        self.F4_2 = conv_bn(4 * c, 4 * c)
        self.F4_3 = conv_bn(4 * c, 4 * c)
        self.U2 = deconv_bn(4 * c, 2 * c)
        self.F5_1 = conv_bn(2 * c, 2 * c)
        self.F5_2 = conv_bn(2 * c, c)
        self.U3 = deconv_bn(c, c)
        self.F6_1 = conv_bn(c, ci * n)
        self.F6_2 = conv_bn(n * ci, 3)

    def forward(self, x):
        b, n, c, h, w = x.shape
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        if ph or pw:
            x = F.pad(x.reshape(b * n, c, h, w), (0, pw, 0, ph), mode="replicate").view(b, n, c, h + ph, w + pw)
        centre = x[:, self.num_frames // 2]
        f0, f1, f2, f3 = self.encode(x)
        f4 = F.relu(F.relu(self.U1(f3)) + f2)
        f4 = F.relu(self.F4_3(F.relu(self.F4_2(F.relu(self.F4_1(f4))))))
        f5 = F.relu(F.relu(self.U2(f4)) + f1)
        f5 = F.relu(self.F5_2(F.relu(self.F5_1(f5))))
        f6 = F.relu(F.relu(self.U3(f5)) + f0)
        f6 = self.F6_2(F.relu(self.F6_1(f6))) + centre
        return f6[..., :h, :w]

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": None, "batch": 1, "precision": "fp32"}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("DBN runs on whole frames (tile=None)")
        if o["window"] is not None:
            raise ValueError("DBN has a fixed 5-frame sliding window (window=None)")

    def _restore_video(self, x, y, o, prep, put):
        b, t = x.shape[:2]
        r = self.num_frames // 2
        fwd = getattr(self, "_compiled", None) or self.forward
        for s in range(0, t, o["batch"]):
            idx = range(s, min(s + o["batch"], t))
            # windows [i-r .. i+r], the end frames repeated at the clip borders; each frame moved to the device once
            lo, hi = max(0, s - r), min(t, idx[-1] + r + 1)
            xs = prep(x[:, lo:hi])
            wins = torch.cat([xs[:, [min(max(j, 0), t - 1) - lo for j in range(i - r, i + r + 1)]] for i in idx])
            with torch.autocast(xs.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                out = fwd(wins).float()
            put(y[:, s:idx[-1] + 1], out.view(len(idx), b, *out.shape[1:]).transpose(0, 1).to(y.device))


def fold(sd):
    """SimDeblur's checkpoint (ck["model"], keys with "module.") -> the state dict of DBN: "module." stripped, the
    BatchNorm buffers (num_batches_tracked included) kept; nothing is folded (BatchNorm stays as the authors' tensors)."""
    return {(k[7:] if k.startswith("module.") else k): v.contiguous() for k, v in sd.items()}

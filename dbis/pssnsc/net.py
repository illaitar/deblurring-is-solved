"""The full network of PSS-NSC (restore() of dbis/restore.py) and fold() (the authors' TF checkpoint -> our state
dict). See dbis/pssnsc/__init__.py."""
import numpy as np
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .encoder import PSSNSCEncoder


class PSSNSC(Restorer, PSSNSCEncoder):
    """Three-level coarse-to-fine network (scale 0.5) of dense blocks with nested skips and shared parameters.
    forward(x [B, 3, H, W] in [0, 1]): every colour channel as a gray image; portrait frames are transposed to
    landscape (run_model.py), replicate-padded to a multiple of 16, the output cropped back, not clamped.

    fast=True (dbisf): the same weights through blocks/fast.py (weights prepared once per precision in channels_last,
    TF stride-1 padding as the conv's own padding, dense blocks as residual chains whose 3x3 convs (32, 64 and 128
    channels) run in a Triton kernel with bias / ReLU / residual in its epilogue); default precision fp16. Inference
    only."""
    kind = "image"
    train_checkpoint = ("DenseBlock",)

    def __init__(self, n_levels=3, fast=False, **kw):
        super().__init__(n_levels=n_levels, **kw)
        self.fast = fast

    def _defaults(self):
        d = super()._defaults()
        if self.fast:
            d["precision"] = "fp16"
        return d

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16, **kw):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype, **kw))
        return getattr(self, name)

    def _fast_weights(self, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else torch.float32
        if x.device.type != "cuda":
            dt = torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1], None)
        return fw if fw is not None else self.prepare_fast(dt)

    def _compile(self, mode):
        if self.fast:                 # the weights first: no graph break in the compiled forward
            self.prepare_fast(torch.float16)
            self.prepare_fast(torch.float32)
        super()._compile(mode)

    def forward(self, x):
        rot = x.shape[-2] > x.shape[-1]
        if rot:
            x = x.transpose(-1, -2)
        b, _, h, w = x.shape
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        g = xp.reshape(b * 3, 1, *xp.shape[-2:])
        if self.fast:
            fw = self._fast_weights(x)
            with torch.autocast(x.device.type, enabled=False):
                y = fastpath.gray_forward(self, fw, g.float())
        else:
            y = self.gray_forward(g, self.n_levels)
        y = y.reshape(b, 3, *xp.shape[-2:])[..., :h, :w]
        return y.transpose(-1, -2) if rot else y


def tf_name(n):
    """our parameter name -> TF variable name (g_net/...)."""
    p = n.split(".")
    leaf = "weights" if p[-1] == "weight" else "biases"
    if p[0] == "db":                            # db.enc1_2.d1.conv1.weight -> g_net/enc1_2/d1/conv1/weights
        return "g_net/%s/%s/%s/%s" % (p[1], p[2], p[3], leaf)
    return "g_net/%s_%s/%s" % (p[2], p[1], leaf)    # lv.0.enc1_1.weight -> g_net/enc1_1_0/weights


def fold(sd):
    """The authors' TF variables (dict or npz of g_net/... -> array; deblur_model_default.npz, a tf->npz dump of
    checkpoints/default) -> our state dict. Conv [kh,kw,in,out] and conv2d_transpose [kh,kw,out,in] -> permute(3,2,0,1)."""
    if not isinstance(sd, dict):
        sd = dict(np.load(sd))
    names = _names()
    out = {}
    for n in names:
        a = torch.as_tensor(np.asarray(sd[tf_name(n)]))
        out[n] = (a.permute(3, 2, 0, 1) if a.dim() == 4 else a).float().contiguous()
    unused = sorted(set(sd) - {tf_name(n) for n in names})
    assert not unused, unused
    return out


def _names():
    with torch.device("meta"):
        return [n for n, _ in PSSNSC().named_parameters()]

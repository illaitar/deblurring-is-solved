"""The encoder of SIUN: conv1 and the encoder half of the first U-Net of the scale step (Keras conv2d_1 ... conv2d_22).
The full network (net.py) subclasses it and creates the rest of its layers after these, in the order of the Keras
code, so every layer keeps its Keras auto name (convs.conv2d_N, deconvs.conv2d_transpose_N)."""
import torch
import torch.nn as nn

from .blocks.resblock import ResBlock, run_res
from .blocks.tfops import TFConv, TFDeconv


class SIUNEncoder(nn.Module):
    """forward(x [B, 6, h, w]: the blurred image at this scale and the previous estimate, H, W multiples of 4) ->
    [1/1 (32 ch), 1/2 (64), 1/4 (128)]: the skip features of the first U-Net of one scale step."""

    def __init__(self, **_):
        super().__init__()
        self.convs = nn.ModuleDict()
        self.deconvs = nn.ModuleDict()
        self._nc = self._nd = 0
        object.__setattr__(self, "conv1", self._conv(6, 32, 3))     # a reference: the weights live in convs
        self.unet1 = self._unet_enc(32)
        self.feature_info = [{"num_chs": 32, "reduction": 1, "module": "convs.conv2d_8"},
                             {"num_chs": 64, "reduction": 2, "module": "convs.conv2d_15"},
                             {"num_chs": 128, "reduction": 4, "module": "convs.conv2d_22"}]

    # Keras auto naming: layers numbered in the order they are created
    def _conv(self, i, o, k, s=1, bias=True):
        self._nc += 1
        m = TFConv(i, o, k, s, bias=bias)
        self.convs["conv2d_%d" % self._nc] = m
        return m

    def _deconv(self, i, o):
        self._nd += 1
        m = TFDeconv(i, o)
        self.deconvs["conv2d_transpose_%d" % self._nd] = m
        return m

    def _res(self, c, n=3):
        return [ResBlock(self._conv(c, c, 3), self._conv(c, c, 3)) for _ in range(n)]

    def _unet_enc(self, cin):
        return {"e32": (self._conv(cin, 32, 5, 1), self._res(32)),
                "e64": (self._conv(32, 64, 5, 2), self._res(64)),
                "e128": (self._conv(64, 128, 5, 2), self._res(128))}

    def _unet_dec(self, u, out_block):
        u["d64"] = (self._res(128), self._deconv(128, 64))
        u["d32"] = (self._res(64), self._deconv(64, 32))
        if out_block:
            u["out"] = (self._res(32), self._conv(32, 3, 5))
        return u

    @staticmethod
    def _enc(u, x):
        feats = []
        for k in ("e32", "e64", "e128"):
            c, rb = u[k]
            x = run_res(torch.relu(c(x)), rb)
            feats.append(x)
        return feats

    @staticmethod
    def _dec(u, feats):
        e32, e64, e128 = feats
        rb, dc = u["d64"]
        d64 = torch.relu(dc(run_res(e128, rb))) + e64
        rb, dc = u["d32"]
        d32 = torch.relu(dc(run_res(d64, rb))) + e32
        if "out" in u:
            rb, c = u["out"]
            return torch.tanh(c(run_res(d32, rb))) / 2 + 0.5
        return d32

    def forward(self, x):
        return self._enc(self.unet1, self.conv1(x))

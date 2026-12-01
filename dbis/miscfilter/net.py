"""The full network of MISCFilter (models/MISCFilterNet.py MISCKernelNet) and fold(). See dbis/miscfilter/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.conv import BasicConv
from .blocks.misc_kernel import misc_kernel
from .blocks.stages import AFF, DBlock, flow_warp
from .encoder import MISCFilterEncoder


def _windows(x, ws):
    """The authors' window_partitionx (models/layers.py): non-overlapping ws x ws windows of the frame, plus the
    right column, bottom row and corner windows taken flush with the right / bottom edges."""
    B, C, H, W = x.shape
    h, w = ws * (H // ws), ws * (W // ws)

    def part(t):
        b, c, hh, ww = t.shape
        return t.reshape(b, c, hh // ws, ws, ww // ws, ws).permute(0, 2, 4, 1, 3, 5).reshape(-1, c, ws, ws)
    pieces = [part(x[:, :, :h, :w])]
    if w != W:
        pieces.append(part(x[:, :, :h, -ws:]))
    if h != H:
        pieces.append(part(x[:, :, -ws:, :w]))
    if h != H and w != W:
        pieces.append(x[:, :, -ws:, -ws:])
    return torch.cat(pieces, 0)


def _unwindows(y, ws, B, H, W):
    """window_reversex: the edge windows fill only the strip the main grid leaves."""
    h, w = ws * (H // ws), ws * (W // ws)
    C = y.shape[1]

    def rev(t, hh, ww):
        return t.reshape(B, hh // ws, ww // ws, C, ws, ws).permute(0, 3, 1, 4, 2, 5).reshape(B, C, hh, ww)
    res = y.new_zeros(B, C, H, W)
    n = B * (h // ws) * (w // ws)
    res[:, :, :h, :w] = rev(y[:n], h, w)
    if w != W:
        m = B * (h // ws)
        res[:, :, :h, w:] = rev(y[n:n + m], h, ws)[:, :, :, w - W:]
        n += m
    if h != H:
        m = B * (w // ws)
        res[:, :, h:, :w] = rev(y[n:n + m], ws, w)[:, :, h - H:, :]
        n += m
    if h != H and w != W:
        res[:, :, h:, w:] = y[n:n + B][:, :, h - H:, w - W:]
    return res


class MISCFilter(Restorer, MISCFilterEncoder):
    """MISCKernelNet (dim 32, 12 ResBlocks per stage, kernel 7) of the authors' GoPro / RealBlur releases, inference.
    forward(x [B, 3, H, W] in [0, 1]) -> the full-resolution output (the authors' outputs[0], not clamped); the frame
    is replicate-padded to a multiple of 4 (the benchmark adapter) and cropped back.
    window=None: the whole frame (leaderboard MISCFilter); window=256: the authors' test_GoPro.py windows
    (window_partitionx, all windows of a frame in one batch; leaderboard MISCFilter_tiled).
    fast=True: dbisf (blocks/fast.py): the same weights and state dict, cast to float16 after loading, and the fast
    forward (float16 + channels_last, orthonormal FFT branch, merged heads, Triton warp and kernel), inference only."""
    kind = "image"
    train_checkpoint = ("ResBlock",)
    fast_dtype = torch.float16          # fast=True: the dtype of the weights and features (float32 checks the algebra)

    def __init__(self, dim=32, num_blocks=(12, 12, 12), kernel_size=7, window=None, fast=False):
        super().__init__(dim, num_blocks)
        c, k = dim, kernel_size
        self.kernel_size, self.kernel_pad, self.window, self.fast = k, (k - 1) // 2, window, fast
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _keys: _fast().setup(m))
        self.Decoder = nn.ModuleList([DBlock(4 * c, num_blocks[2]), DBlock(2 * c, num_blocks[1]),
                                      DBlock(c, num_blocks[0])])
        self.Convs = nn.ModuleList([BasicConv(4 * c, 2 * c, 1, relu=True), BasicConv(2 * c, c, 1, relu=True)])
        self.AFFs = nn.ModuleList([AFF(7 * c, c), AFF(7 * c, 2 * c)])
        chs, cat = (4 * c, 2 * c, c), (8 * c, 4 * c, 2 * c)

        def heads(cins, cout):
            return nn.ModuleList([BasicConv(ci, cout, 3, relu=False) for ci in cins])
        self.KernelPredictFlow = heads(chs, 2)
        self.KernelPredictFlowMask = heads(chs, 1)
        self.KernelOutBias = heads(chs, 3)
        self.KernelOutWeight = heads(cat, k * k)
        self.KernelOutkernelx = heads(cat, k)
        self.KernelOutkernely = heads(cat, k)
        self.KernelOutAlpha = heads(cat, k * k)
        self.KernelOutBeta = heads(cat, k * k)

    def _scale(self, i, z, img, flow_prev):
        """One decoder scale: flow + mask, warped features and image, the per-pixel kernel, the filtered image."""
        flow = self.KernelPredictFlow[i](z)
        if flow_prev is not None:
            flow = flow + F.interpolate(flow_prev, scale_factor=2, mode="bilinear", align_corners=True) * 2
        mask = torch.sigmoid(self.KernelPredictFlowMask[i](z))
        n = z.shape[1]
        zx = torch.cat([z, img], 1)
        f0, i0 = torch.split(flow_warp(zx, flow.permute(0, 2, 3, 1)), n, 1)
        f1, i1 = torch.split(flow_warp(zx, -flow.permute(0, 2, 3, 1)), n, 1)
        img = i0 * mask + i1 * (1 - mask)
        bias = self.KernelOutBias[i](z)
        z = torch.cat([z, f0 * mask + f1 * (1 - mask)], 1)
        weight = torch.softmax(self.KernelOutWeight[i](z), 1)
        alpha, beta = self.KernelOutAlpha[i](z), self.KernelOutBeta[i](z)
        posx, posy = self.KernelOutkernelx[i](z), self.KernelOutkernely[i](z)
        p = self.kernel_pad
        src = F.pad(torch.cat([img, img.new_ones(img.shape[0], 1, *img.shape[2:])], 1), (p, p, p, p), mode="replicate")
        out = misc_kernel(src, posx, posy, alpha, beta, weight)
        norm = out[:, -1:]
        norm = torch.where(norm.abs() < 0.01, torch.ones_like(norm), norm)
        return out[:, :-1] / norm + bias, z, flow

    def _net(self, x):
        x_2, x_4, res1, res2, z = self.encode(x)
        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)
        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)
        z = self.Decoder[0](z)
        _, z, flow = self._scale(0, z, x_4, None)
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], 1)))
        _, z, flow = self._scale(1, z, x_2, flow)
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], 1)))
        out, _, _ = self._scale(2, z, x, flow)
        return out

    def forward(self, x):
        H, W = x.shape[-2:]
        x = F.pad(x, (0, -W % 4, 0, -H % 4), mode="replicate") if (H % 4 or W % 4) else x
        net = (lambda t: self._fast_net(t.float())) if self.fast else self._net
        if self.window is None:
            return net(x)[..., :H, :W]
        Hp, Wp = x.shape[-2:]
        return _unwindows(net(_windows(x, self.window)), self.window, x.shape[0], Hp, Wp)[..., :H, :W]

    def _fast_net(self, x):
        """dbisf: the network on the padded frame (or the batch of windows); compiled by restore(compile=...)."""
        f = getattr(self, "_fast_compiled", None)
        return f(x) if f is not None else _fast().net_forward(self, x)

    def _compile(self, mode):
        """dbisf compiles only the network on the padded frame / window batch (fast.net_forward): the window
        partition and the padding stay eager (inductor fails on the window indexing), and with mode "reduce-overhead"
        or "max-autotune" the CUDA graph covers the whole network. dbis compiles its forward as before."""
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fast_compiled", None) is None:
            import functools
            fn = functools.partial(_fast().net_forward, self)
            object.__setattr__(self, "_fast_compiled", torch.compile(fn, mode=mode, dynamic=False))

    def train_forward(self, x):
        return self._net(x)


def _fast():
    """blocks/fast.py, imported on first use (it needs Triton; dbis does not)."""
    from .blocks import fast
    return fast


def fold(sd):
    """The authors' checkpoint (key "state_dict", DataParallel "module." prefix) -> our state dict. Each DO-Conv
    (W, D, D_diag) becomes the plain conv weight it computes at every forward, DoW = einsum('ims,ois->oim', D + D_diag,
    W), computed in float64 and stored as float32."""
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    out = {}
    for k, v in sd.items():
        if k.endswith(".D") or k.endswith(".D_diag"):
            continue
        if k.endswith(".W"):
            p = k[:-2]
            W = v.double()
            if p + ".D" in sd:
                D = sd[p + ".D"].double() + sd[p + ".D_diag"].double()
                k2 = int(round(D.shape[1] ** 0.5))
                w = torch.einsum("ims,ois->oim", D, W).reshape(W.shape[0], W.shape[1], k2, k2)
            else:
                w = W.reshape(W.shape[0], W.shape[1], 1, 1)
            out[p + ".weight"] = w.float().contiguous()
        else:
            out[k] = v.float().contiguous()
    return out

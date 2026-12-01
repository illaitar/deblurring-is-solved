"""dbisf-StarIR: the fast path of a StarBlock (blocks/starblock.py, fast=True), the same function as the authors' block.

- The 8x8 patch FFT filter (rfft2, times a real filter of 8 x 5 values per channel, irfft2) is a linear map of every
  8x8 patch, one 64 x 64 matrix per channel. patch_matrix() takes that matrix once from the authors' own function
  (float64 FFT of the 64 unit patches); patch_apply() is then one batched matrix product (float16 with float32
  accumulation under autocast) instead of a float32 rfft2 / multiply / irfft2 with its casts and copies.
- The block works on channels-last maps ([B, H, W, C] views of channels_last NCHW tensors): the 1x1 convs are matrix
  products (F.linear), the channel LayerNorms reductions over the last dimension, and under torch.compile the 3x3
  depthwise convs are cuDNN's; the SpatialOperation (depthwise conv, bias, sigmoid, times its input) is one Triton
  kernel (blocks/dwk.py) in float16. (Depthwise convs as nine shifted multiply-adds fused by inductor,
  DBISF_STARIR_DW=shift, are slower: 276 ms instead of 197 per 720p frame.)
- The scale and shift of norm1 and norm2 are folded into the next 1x1 conv (to_hidden, project_in); LayerNorm
  statistics in float32, float32 residual stream (as dbis after the first block of a level).
- Float16 copies of every weight (autocast would cast them in every call).
- TLC (basesize): the window mean exactly as the authors (integral image, replicate padding), with the 1x1 conv of the
  channel unit after it; or, with cells=True, the window mean taken on the map pooled into r x r cells (r = 8, 4 or 2,
  at least 12 cells per window side) and bilinearly upsampled after the 1x1 conv, as dbisf-NAFNet-64 does.
"""
import os

import torch
import torch.nn.functional as F

from .dwk import sgate

PATCH = 8
TRAIN_SIZE = 256
RES16 = os.environ.get("DBISF_STARIR_RES16") == "1"          # experiment: float16 residual stream
SHIFT_DW = os.environ.get("DBISF_STARIR_DW") == "shift"       # experiment: depthwise convs as shifted sums


@torch.no_grad()
def patch_matrix(filt):
    """filt [C, 1, 1, 8, 5] (the authors' fft parameter) -> M [C, 64, 64] (out, in) float32: the patch filter of
    patch_fft_filter() as a matrix, from the float64 FFT of the 64 unit patches."""
    c = filt.shape[0]
    eye = torch.eye(PATCH * PATCH, dtype=torch.float64, device=filt.device).view(PATCH * PATCH, 1, 1, 1, PATCH, PATCH)
    y = torch.fft.irfft2(torch.fft.rfft2(eye.expand(-1, c, 1, 1, PATCH, PATCH)) * filt.double(), s=(PATCH, PATCH))
    return y.reshape(PATCH * PATCH, c, PATCH * PATCH).permute(1, 2, 0).float().contiguous()


def patch_apply(x, m):
    """x [B, C, H, W] (H, W multiples of 8), m [C, 64, 64] -> M_c applied to every 8x8 patch of channel c."""
    b, c, h, w = x.shape
    xp = x.reshape(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 1, 2, 4, 3, 5)
    xp = xp.reshape(b, c, (h // PATCH) * (w // PATCH), PATCH * PATCH)
    y = torch.matmul(xp, m.transpose(1, 2))
    return y.reshape(b, c, h // PATCH, w // PATCH, PATCH, PATCH).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)


def patch_apply_hwc(x, m):
    """The same on x [B, H, W, C] -> [B, H, W, C]."""
    b, h, w, c = x.shape
    xp = x.reshape(b, h // PATCH, PATCH, w // PATCH, PATCH, c).permute(0, 5, 1, 3, 2, 4)
    xp = xp.reshape(b, c, (h // PATCH) * (w // PATCH), PATCH * PATCH)
    y = torch.matmul(xp, m.transpose(1, 2))
    return y.reshape(b, c, h // PATCH, w // PATCH, PATCH, PATCH).permute(0, 2, 4, 3, 5, 1).reshape(b, h, w, c)


def ln_hwc(x, eps=1e-5):
    """LayerNorm over the last dimension without scale and shift, statistics in float32 (unbiased=False)."""
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return (xf - mu) * torch.rsqrt(var + eps)


def dw3_hwc(x, w, b=None):
    """3x3 depthwise conv (zero padding 1) of x [B, H, W, C], w [C, 1, 3, 3] -> float32 [B, H, W, C].
    Compiled: nine shifted multiply-adds (fused by inductor); eager: cuDNN."""
    if not (SHIFT_DW and torch.compiler.is_compiling()):
        y = F.conv2d(x.permute(0, 3, 1, 2), w.to(x.dtype), None if b is None else b.to(x.dtype), padding=1,
                     groups=x.shape[-1])
        return y.permute(0, 2, 3, 1).float()
    h, wd = x.shape[1:3]
    xp = F.pad(x, (0, 0, 1, 1, 1, 1)).float()
    wf = w.float()
    y = 0 if b is None else b.float()
    for i in range(3):
        for j in range(3):
            y = y + xp[:, i:i + h, j:j + wd, :] * wf[:, 0, i, j]
    return y


def window_mean(x, k1, k2):
    """The authors' AvgPool2d on NCHW x: mean over k1 x k2 windows (integral image), replicate padded back."""
    h, w = x.shape[-2:]
    k1, k2 = min(h, k1), min(w, k2)
    s = F.pad(x.float().cumsum(-1).cumsum(-2), (1, 0, 1, 0))
    out = (s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]) / (k1 * k2)
    return F.pad(out, ((k2 - 1) // 2, k2 // 2, (k1 - 1) // 2, k1 // 2), mode="replicate")


def cell(k1, k2, h, w):
    return next((r for r in (8, 4, 2) if min(k1, k2) // r >= 12 and h % r == 0 and w % r == 0), 1)


def channel_unit_hwc(out, wc, basesize, cells):
    """plain_channel(out) for out [B, H, W, C] float32: window mean (basesize) or global mean, then the 1x1 conv wc
    [C, C, 1, 1] (no bias) -> float32, broadcastable to out."""
    h, w = out.shape[1:3]
    wm = wc[:, :, 0, 0].float()
    if basesize:
        k1, k2 = min(h, h * basesize // TRAIN_SIZE), min(w, w * basesize // TRAIN_SIZE)
    if not basesize or (k1 >= h and k2 >= w):
        return F.linear(out.mean((1, 2), keepdim=True), wm)
    o = out.permute(0, 3, 1, 2)
    r = cell(k1, k2, h, w) if cells else 1
    if r == 1:
        return F.linear(window_mean(o, k1, k2).permute(0, 2, 3, 1), wm)
    a = F.linear(window_mean(F.avg_pool2d(o, r), k1 // r, k2 // r).permute(0, 2, 3, 1), wm)
    return F.interpolate(a.permute(0, 3, 1, 2), scale_factor=r, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


@torch.no_grad()
def prepare(blk):
    """Derived tensors of one StarBlock (fast path), float32 and float16 (suffix _h), as non-persistent buffers."""
    a, f = blk.attn, blk.ffn
    dev = a.to_hidden.weight.device
    d = {}
    for nm, norm, conv in (("hid", blk.norm1, a.to_hidden), ("in", blk.norm2, f.project_in)):
        g, b = norm.body.weight.double(), norm.body.bias.double()
        wt = conv.weight.double()[:, :, 0, 0]
        d[f"w_{nm}"] = wt * g.view(1, -1)
        d[f"b_{nm}"] = wt @ b + (conv.bias.double() if conv.bias is not None else 0)
    c = a.dim
    d["w_hq"], d["w_hv"] = d["w_hid"][:c], d["w_hid"][c:]
    d["b_hq"], d["b_hv"] = d["b_hid"][:c], d["b_hid"][c:]
    del d["w_hid"], d["b_hid"]
    d["w_qdw"], d["w_vdw"] = a.to_hidden_dw.weight[:c], a.to_hidden_dw.weight[c:]
    d["w_sp"], d["b_sp"] = a.spatial.block[0].weight, a.spatial.block[0].bias
    d["g_n"], d["b_n"] = a.norm.body.weight, a.norm.body.bias
    d["w_ch"] = a.plain_channel[1].weight
    d["w_po"] = a.project_out.weight[:, :, 0, 0]
    d["w_fdw"] = f.dwconv.weight
    d["w_fo"] = f.project_out.weight[:, :, 0, 0]
    d["m_q"], d["m_f"] = patch_matrix(a.fft_FSAS), patch_matrix(f.fft)
    for k, v in d.items():
        v = v.float().to(dev).contiguous()
        blk.register_buffer("f_" + k, v, persistent=False)
        blk.register_buffer("f_" + k + "_h", v.half(), persistent=False)


def forward(blk, x, basesize, cells):
    """The StarBlock on NCHW x (any memory format) -> float32 NCHW in channels_last memory."""
    h16 = torch.is_autocast_enabled()
    sfx = "_h" if h16 else ""
    dt = torch.float16 if h16 else torch.float32

    def g(k):
        return getattr(blk, "f_" + k + sfx)
    x = x.permute(0, 2, 3, 1)                          # [B, H, W, C] (a view for channels_last x)
    x = x.to(dt) if RES16 else x.float()
    with torch.autocast("cuda", enabled=False):
        n = ln_hwc(x).to(dt)
        q = dw3_hwc(F.linear(n, g("w_hq"), g("b_hq")), g("w_qdw")).to(dt)
        vh = dw3_hwc(F.linear(n, g("w_hv"), g("b_hv")), g("w_vdw")).to(dt)
        qf = patch_apply_hwc(q, g("m_q")).float()
        out = ln_hwc(qf) * blk.f_g_n + blk.f_b_n
        if h16 and vh.is_cuda:
            out = out * sgate(vh.contiguous(), g("w_sp"), g("b_sp")).float()
        else:
            out = out * (vh.float() * torch.sigmoid(dw3_hwc(vh, g("w_sp"), g("b_sp"))))
        out = (channel_unit_hwc(out, blk.f_w_ch, basesize, cells) * out).to(dt)
        x = x + F.linear(out, g("w_po")).to(x.dtype)
        t = F.linear(ln_hwc(x).to(dt), g("w_in"), g("b_in"))
        t = dw3_hwc(t, g("w_fdw"))
        x1, x2 = t.chunk(2, dim=-1)
        z = F.linear((F.gelu(x1) * x2).to(dt), g("w_fo"))
        x = x + patch_apply_hwc(z, g("m_f")).to(x.dtype)
    return x.permute(0, 3, 1, 2)

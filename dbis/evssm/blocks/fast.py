"""dbisf-EVSSM: the forward of the EVS blocks for EVSSM(fast=True). The same weights as dbis; the maps stay channels
last (1, h, w, c) from block to block, so every 1x1 layer is one matmul and nothing is transposed back.

One EVS block is one function of (map, weight tensors) with static (orientation, window size, ranks): evs_block. It is
what gets compiled (net.fast_compile): a level's blocks share the graph, so the whole network compiles as 6 graphs
in about a minute (the whole forward as one graph takes 11 minutes).

Per EVS block (the authors' order of operations, the same orientation changes):
  * norm1 and in_proj run once on the whole map, then the windows are cut (both are per pixel, so this equals the
    authors' per-window computation and saves the window overlap, 28 % at 720p);
  * per window: depthwise conv, GELU, x_proj, x_conv, then the selective scan with the dt projection, softplus and
    D skip fused in (fastscan.py, Triton, output float32), out_norm, the GELU gate, out_proj;
  * windows merged as x + (sum of the window outputs) / (windows per pixel): the authors average (x + out) over
    the windows, the same sum (written with pads, no in-place slice updates);
  * EDFFN's filter on the FFT of 8x8 patches is linear and fixed, so it is a 64x64 matrix per channel
    (patch_matrices, float64 from the weight `fft`): one batched matmul instead of rfft2 / irfft2.
Precision follows restore(precision): "fp16" (autocast on) = matmuls and convs in float16 with float16 copies of
the weights (made once by fast_params), "fp32" = all float32 (the benchmark ran its fp32 sets so: in float16 EVSSM
overflows on some frames). In both, normalisations, the scan and the
residual stream in float32, as the authors' fp16 autocast preset."""
import math

import torch
import torch.nn.functional as F

from .fastscan import scan_op


def patch_matrices(fft):
    """fft (c, 1, 1, 8, 5): the filter of EDFFN -> M (c, 8, 8, 8, 8): out[u, v] = sum_ij M[u, v, i, j] in[i, j]
    for each channel, the operator irfft2(rfft2(.) * fft, s=(8, 8)) on an 8x8 patch, computed in float64."""
    c = fft.shape[0]
    e = torch.eye(64, dtype=torch.float64, device=fft.device).view(64, 8, 8)
    y = torch.fft.irfft2(torch.fft.rfft2(e)[None] * fft.double().view(c, 1, 8, 5), s=(8, 8))   # (c, in, 8, 8)
    return y.view(c, 8, 8, 8, 8).permute(0, 3, 4, 1, 2).contiguous()


@torch.no_grad()
def fast_params(blk, dt=torch.float16):
    """The weight tensors of one EVS block in the order evs_block takes them; dt: the dtype of the matmul and conv
    weights (float16: the fp16 preset, float32: the fp32 preset, everything in float32)."""
    s, f = blk.attn, blk.ffn
    h16 = lambda t: t.detach().to(dt).contiguous()          # noqa: E731
    f32 = lambda t: t.detach().float().contiguous()         # noqa: E731
    return [f32(blk.norm1.body.weight), f32(blk.norm1.body.bias), h16(s.in_proj.weight),
            h16(s.conv2d.weight), h16(s.conv2d.bias), h16(s.x_proj_weight[0]), h16(s.x_conv.weight), h16(s.x_conv.bias),
            f32(s.dt_projs_weight[0]), f32(s.dt_projs_bias[0]), f32(-torch.exp(s.A_logs.float())), f32(s.Ds),
            f32(s.out_norm.weight), f32(s.out_norm.bias), h16(s.out_proj.weight),
            f32(blk.norm2.body.weight), f32(blk.norm2.body.bias), h16(f.project_in.weight[:, :, 0, 0]),
            h16(f.dwconv.weight), h16(f.project_out.weight[:, :, 0, 0]), h16(patch_matrices(f.fft))]


def boxes_of(h, w, patch):
    """The authors' window grid (EVS._boxes): windows of min(h, patch) x min(w, patch), the last ones moved back."""
    k1, k2 = min(h, patch), min(w, patch)
    nr, nc = (h - 1) // k1 + 1, (w - 1) // k2 + 1
    step_j = k2 if nc == 1 else math.ceil((w - k2) / (nc - 1) - 1e-8)
    step_i = k1 if nr == 1 else math.ceil((h - k1) / (nr - 1) - 1e-8)
    boxes, i, last_i = [], 0, False
    while i < h and not last_i:
        j, last_j = 0, False
        if i + k1 >= h:
            i, last_i = h - k1, True
        while j < w and not last_j:
            if j + k2 >= w:
                j, last_j = w - k2, True
            boxes.append((i, j))
            j += step_j
        i += step_i
    return k1, k2, boxes


def _rms(x, w, b):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w + b


def _dw(x, w, b=None):
    """Depthwise 3x3 conv on a channels-last map (n, h, w, c), cuDNN (nine shifted multiply-adds fused by inductor
    were slower: 346 vs 315 ms per 720p frame)."""
    return F.conv2d(x.permute(0, 3, 1, 2), w, b, padding=1, groups=x.shape[-1]).permute(0, 2, 3, 1)


def evs_block(x, p, odd: bool, patch: int, R: int, N: int):
    """One EVS block: x (1, h, w, c) float32 channels last (as the previous block left it) -> (1, h', w', c)."""
    (n1w, n1b, inw, cw, cb, xpw, xcw, xcb, dtw, dtb, A, Ds, onw, onb, opw, n2w, n2b, piw, dww, pow_, M) = p
    x = x.flip(1, 2) if odd else x.transpose(1, 2)
    _, h, w, c = x.shape
    k1, k2, boxes = boxes_of(h, w, patch)
    cd = inw.dtype                                                                  # float16 or float32
    xz = _rms(x, n1w, n1b).to(cd) @ inw.t()                                         # (1, h, w, 2 di)
    parts = torch.cat([xz[:, i:i + k1, j:j + k2] for i, j in boxes], dim=0)
    n, di = len(boxes), inw.shape[0] // 2
    xi, z = parts.split(di, dim=-1)
    u = F.gelu(_dw(xi, cw, cb)).reshape(n, k1 * k2, di).contiguous()
    xd = u @ xpw.t()
    xd = F.conv1d(xd.transpose(1, 2), xcw, xcb, padding=3, groups=xd.shape[-1]).transpose(1, 2).contiguous()
    y = scan_op(u, xd, dtw, dtb, A, Ds, R, N, False).view(n, k1, k2, di)            # float32
    y = F.layer_norm(y, (di,), onw, onb) * F.gelu(z.float())
    o = (y.to(cd) @ opw.t()).float()                                                # (n, k1, k2, c)
    if n == 1:
        x = x + o
    else:
        pads = [(0, 0, j, w - k2 - j, i, h - k1 - i) for i, j in boxes]
        acc = sum(F.pad(o[m:m + 1], pd) for m, pd in enumerate(pads))
        one = o.new_ones(1, k1, k2, 1)
        cnt = sum(F.pad(one, pd) for pd in pads)
        x = x + acc / cnt
    t = _rms(x, n2w, n2b).to(cd) @ piw.t()
    x1, x2 = _dw(t, dww).chunk(2, dim=-1)
    t = (F.gelu(x1) * x2) @ pow_.t()                                                # (1, h, w, c) float16
    ph, pw = -h % 8, -w % 8
    if ph or pw:
        t = F.pad(t.permute(0, 3, 1, 2), (0, pw, 0, ph), mode="reflect").permute(0, 2, 3, 1)
    H, W = h + ph, w + pw
    # the authors filter in float32: here float16 on the input scaled by 1/16 (exact) and the output scaled back in
    # float32, so the filter's gain cannot overflow float16 (outputs up to 1e6)
    t = torch.einsum("bpiqjc,cuvij->bpuqvc", (t * 0.0625).reshape(1, H // 8, 8, W // 8, 8, c), M)
    return x + t.reshape(1, H, W, c)[:, :h, :w].float() * 16.0


def _nchw(f, x):
    """A module of NCHW maps (conv, resize + conv) on a channels-last map."""
    return f(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def forward_fast(net, inp, block=evs_block):
    """EVSSM.forward for fast=True: inp (1, 3, H, W) -> (1, 3, H, W). `block` is evs_block or its compiled form."""
    def level(seq, x):
        for blk in seq:
            x = block(x, blk.fast_p[cd], blk.idx % 2 == 1, blk.kernel_size[0], blk.attn.dt_rank, blk.attn.d_state)
        return x

    h, w = inp.shape[-2:]
    cd = torch.float16 if torch.is_autocast_enabled() else torch.float32       # restore(precision=...)
    inp = F.pad(inp, (0, -w % net.mult, 0, -h % net.mult), mode="replicate")
    x = net.patch_embed.proj(inp).permute(0, 2, 3, 1).float()
    e1 = level(net.encoder_level1, x)
    e2 = level(net.encoder_level2, _nchw(net.down1_2, e1).float())
    e3 = level(net.encoder_level3, _nchw(net.down2_3, e2).float())
    d3 = level(net.decoder_level3, e3)
    d2 = level(net.decoder_level2, _nchw(net.up3_2, d3).float() + e2)
    d1 = level(net.decoder_level1, _nchw(net.up2_1, d2).float() + e1)
    return (net.output(d1.permute(0, 3, 1, 2)) + inp)[..., :h, :w]

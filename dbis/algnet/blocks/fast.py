"""dbisf: the fast forward of the ALGNet block (BasicBlock with fast=True). The same state dict as dbis; prepare(blk)
derives the folded tensors once after the weights are loaded (non-persistent buffers, not in the state dict):
- the scales and shifts of norm1, norm2 (LayerNorm2d) and of the Glayer LayerNorm folded into the next 1x1 (conv1,
  conv4, Mamba in_proj): W diag(g), W b + bias; beta into conv5, (inside_all + 1) lamb_g into Mamba out_proj, lamb_l
  into Llayer conv2 (exact algebra);
- the Mamba block token-major as the authors' (b, H*W, channels), the causal conv1d as four shifted products (fused
  by torch.compile with the SiLU); A = -exp(A_log) precomputed; the selective scan is the Triton kernel scan_tm of
  scan_triton.py (float32 inside, one register per state, the tokens of a chunk in sequence), softplus(dt + bias), the
  D skip and the SiLU(z) gate fused in it.
Precision: the convs and products follow the autocast of restore() (float16); the normalisation statistics, the TLC
window sums and the scan run in float32; MAMBA_PREC (see _mamba) sets the Mamba products."""
import torch
import torch.nn.functional as F

from .scan_triton import scan_tm

MAMBA_PREC = "mixed"


def _buf(m, name, t):
    m.register_buffer(name, t.detach().float().contiguous(), persistent=False)


@torch.no_grad()
def prepare(blk):
    c = blk.conv1.in_channels
    g1, b1 = blk.norm1.weight, blk.norm1.bias
    w = blk.conv1.weight.view(2 * c, c)
    _buf(blk, "f_w1", (w * g1[None]).view(2 * c, c, 1, 1))
    _buf(blk, "f_b1", w @ b1 + blk.conv1.bias)
    g2, b2 = blk.norm2.weight, blk.norm2.bias
    w = blk.conv4.weight.view(2 * c, c)
    _buf(blk, "f_w4", (w * g2[None]).view(2 * c, c, 1, 1))
    _buf(blk, "f_b4", w @ b2 + blk.conv4.bias)
    beta = blk.beta.view(c)
    _buf(blk, "f_w5", blk.conv5.weight * beta[:, None, None, None])
    _buf(blk, "f_b5", blk.conv5.bias * beta)
    ll = blk.l_layer
    lam = blk.lamb_l
    _buf(blk, "f_wl2", ll.conv2.weight * lam[:, None, None, None])
    _buf(blk, "f_bl2", ll.conv2.bias * lam)
    gl = blk.g_layer
    m = gl.mamba
    w = m.in_proj.weight                                                     # (2d, c)
    _buf(blk, "f_win", w * gl.norm.weight[None])
    _buf(blk, "f_bin", w @ gl.norm.bias)
    _buf(blk, "f_wconv", m.conv1d.weight.view(-1, m.d_conv))
    _buf(blk, "f_bconv", m.conv1d.bias)
    _buf(blk, "f_wx", m.x_proj.weight)
    _buf(blk, "f_wdt", m.dt_proj.weight)
    _buf(blk, "f_bdt", m.dt_proj.bias)
    _buf(blk, "f_A", -torch.exp(m.A_log.float()))
    _buf(blk, "f_D", m.D)
    sg = (blk.inside_all.view(c) + 1.0) * blk.lamb_g
    _buf(blk, "f_wout", m.out_proj.weight * sg[:, None])
    blk.f_eps_g = gl.norm.eps
    blk.f_ready = True


def _norm(x, eps):
    """Normalisation over the channels (dim 1) without the affine part, float32 statistics."""
    xf = x.float()
    mu = xf.mean(1, keepdim=True)
    var = (xf - mu).pow(2).mean(1, keepdim=True)
    return (xf - mu) * torch.rsqrt(var + eps)


def _mamba(blk, x):
    """x (b, c, h, w) -> the scaled Glayer output (b, c, h, w). Token-major inside (b, L, channels), as the authors'
    Mamba; the scan is the Triton kernel scan_tm. MAMBA_PREC: "fp32" all products in float32 (as the authors),
    "mixed" in_proj and out_proj in float16 under autocast and x_proj, dt_proj in float32, "fp16" all in float16."""
    b, c, h, w = x.shape
    m = blk.g_layer.mamba
    d, n, r = m.d_inner, m.d_state, m.dt_rank
    ac = torch.is_autocast_enabled() and MAMBA_PREC != "fp32"
    with torch.autocast(x.device.type, enabled=ac):
        t = _norm_last(x.reshape(b, c, h * w).transpose(1, 2), blk.f_eps_g)                     # b L c, float32
        xz = F.linear(t, blk.f_win, blk.f_bin)                                                   # b L 2d
        xi, z = xz[..., :d], xz[..., d:]
        xp = F.pad(xi, (0, 0, 3, 0))
        wc = blk.f_wconv
        xi = F.silu(xp[:, :-3] * wc[:, 0] + xp[:, 1:-2] * wc[:, 1] + xp[:, 2:-1] * wc[:, 2] + xp[:, 3:] * wc[:, 3]
                    + blk.f_bconv)                                                               # causal conv, k = 4
    with torch.autocast(x.device.type, enabled=ac and MAMBA_PREC == "fp16"):
        xi32 = xi if MAMBA_PREC == "fp16" else xi.float()
        xd = F.linear(xi32, blk.f_wx)                                                            # b L (r + 2n)
        dl = F.linear(xd[..., :r], blk.f_wdt)                                                    # b L d
    y = scan_tm(xi, dl, blk.f_A, xd[..., r:r + n], xd[..., r + n:], blk.f_D, z, blk.f_bdt)    # b L d, float32
    with torch.autocast(x.device.type, enabled=ac):
        g = F.linear(y, blk.f_wout)
    return g.transpose(1, 2).reshape(b, c, h, w)


def _norm_last(x, eps):
    """LayerNorm over the last dim without the affine part, float32 statistics."""
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return (xf - mu) * torch.rsqrt(var + eps)


def forward(blk, inp):
    from .basicblock import window_mean
    eps = blk.norm1.eps
    a, b = F.conv2d(F.conv2d(_norm(inp, eps), blk.f_w1, blk.f_b1), blk.conv2.weight, blk.conv2.bias, padding=1,
                    groups=blk.conv2.groups).chunk(2, 1)
    x = a * b
    xg = _mamba(blk, x)
    ll = blk.l_layer
    h, w = x.shape[-2:]
    if ll.k is None or (ll.k >= h and ll.k >= w):
        mean = x.float().mean((2, 3), keepdim=True)
    else:
        mean = window_mean(x.float(), ll.k)
    xl = F.conv2d(x * ll.conv1(mean), blk.f_wl2, blk.f_bl2)
    y = inp + xg + xl
    a, b = F.conv2d(_norm(y, blk.norm2.eps), blk.f_w4, blk.f_b4).chunk(2, 1)
    return y + F.conv2d(a * b, blk.f_w5, blk.f_b5)

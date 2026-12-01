"""dbisf-VRT: the fast path of VRT (VRT(fast=True)). Same weights and the same maths as the authors' network; only the
way it is computed changes:
  * window attention: one fused FlexAttention kernel per call when compiled (torch.compile), with the relative position
    bias and the shifted-window mask applied inside the kernel as a score modification, so the N x N attention matrix
    (and the authors' per-window mask of up to 1 GB per stage) is never written; the two directions of the mutual
    attention in one call. Eager (not compiled): the authors' attention, the mask rebuilt from the same region ids.
  * shifted-window mask: per-token region ids (B_, N) computed with tensor ops instead of compute_mask's python loops
    and its (nW, N, N) mask; -100 between tokens of different regions, as the authors.
  * parallel warping (every stage) and the input warping: all frame pairs of both directions in one batched call of
    flow_warp + DCNv2PackFlowGuided instead of 2 (n - 1) python-loop calls; SpyNet: both directions in one batch.
  * SpyNet stays in float32 under autocast (flows feed every warp and offset).
See dbis/vrt/__init__.py and net.py for the credits and the options."""
import math
import os

import torch
import torch.nn.functional as F

from .blocks.attention import TMSAG, WindowAttention
from .blocks.spynet import SpyNet
from .blocks.stage import Stage
from .blocks.window import get_window_size

try:
    from torch.nn.attention.flex_attention import flex_attention
except ImportError:                                     # older torch: the eager attention only
    flex_attention = None


# ------------------------------------------------------------------------------------------------ shifted-window mask
def _axis_region(n, w, s, device):
    """compute_mask's region of every position along one axis: [0, n-w) -> 0, [n-w, n-s) -> 1, [n-s, n) -> 2;
    shift 0: every position in region 2 (the authors' slice(-0, None) covers the whole axis)."""
    pos = torch.arange(n, device=device)
    if s == 0:
        return torch.full((n,), 2, dtype=torch.long, device=device)
    return torch.where(pos >= n - s, 2, torch.where(pos >= n - w, 1, 0))


def region_ids(Dp, Hp, Wp, window_size, shift_size, device):
    """(nW, N) long: the region id compute_mask gives each token of each window (cnt = 9 d + 3 h + w)."""
    wd, wh, ww = window_size
    rd = _axis_region(Dp, wd, shift_size[0], device)
    rh = _axis_region(Hp, wh, shift_size[1], device)
    rw = _axis_region(Wp, ww, shift_size[2], device)
    img = rd[:, None, None] * 9 + rh[None, :, None] * 3 + rw[None, None, :]
    img = img.view(Dp // wd, wd, Hp // wh, wh, Wp // ww, ww).permute(0, 2, 4, 1, 3, 5)
    return img.reshape(-1, wd * wh * ww)


def dense_mask(ids):
    """ids (nW, N) -> the authors' (nW, N, N) mask: 0 within a region, -100 between regions."""
    same = ids[:, :, None] == ids[:, None, :]
    return torch.where(same, 0.0, -100.0)


# ------------------------------------------------------------------------------------------------ attention
# FlexAttention kernel options. None: inductor picks the block sizes. A dict with BLOCK_M / BLOCK_N / num_warps /
# num_stages fixes one config, so max-autotune does not benchmark flex templates (torch 2.10's flex autotuning fails in
# lowering on this graph: "launcher() got multiple values for argument 'stream'"). Set by the bench stepper of the
# harness's max-autotune modes, or env DBISF_VRT_FLEX_FIXED=1.
FLEX_KERNEL_OPTIONS = ({"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 3}
                       if os.environ.get("DBISF_VRT_FLEX_FIXED") == "1" else None)
FLEX_FIXED = {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 3}


def _flex(q, k, v, scale, bias=None, ids=None):
    """softmax(q k^T * scale + bias[h] + mask(ids)) v, q/k/v (B_, nH, L, hd); ids (nW, L) with B_ a multiple of nW.
    L >= 128: FlexAttention (bias and mask inside the kernel). L < 128 (the mutual attention's 64 tokens, stage 8's
    1 x 8 x 8 windows): scaled_dot_product_attention with the mask built (FlexAttention of torch 2.10 is wrong there
    when its inputs are buffers computed in the same graph, a partial 128-block)."""
    hd, L = q.shape[-1], q.shape[-2]
    if L < 128:
        m = None
        if ids is not None:
            m = dense_mask(ids)[:, None]                                   # nW, 1, L, L
            if q.shape[0] != m.shape[0]:
                m = m.repeat(q.shape[0] // m.shape[0], 1, 1, 1)
        if bias is not None:
            m = bias[None] if m is None else m + bias[None]
        if m is not None:
            m = m.to(q.dtype)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=scale)
    pad = int(os.environ.get("DBISF_VRT_PAD", "0")) and (1 << (hd - 1).bit_length()) - hd
    if pad:                                       # optional zero padding of head dims that are not a power of 2
        q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    if ids is not None:
        ids = ids.contiguous()
    if ids is not None:
        nw = ids.shape[0]
    if bias is not None and ids is not None:
        def mod(s, b, h, qi, ki):
            w = b % nw
            return s + bias[h, qi, ki] + torch.where(ids[w, qi] == ids[w, ki], 0.0, -100.0)
    elif bias is not None:
        def mod(s, b, h, qi, ki):
            return s + bias[h, qi, ki]
    elif ids is not None:
        def mod(s, b, h, qi, ki):
            w = b % nw
            return s + torch.where(ids[w, qi] == ids[w, ki], 0.0, -100.0)
    else:
        mod = None
    o = flex_attention(q, k, v, score_mod=mod, scale=scale, kernel_options=FLEX_KERNEL_OPTIONS)
    return o[..., :hd] if pad else o


class FastWindowAttention(WindowAttention):
    """WindowAttention with mask = region ids (nW, N) of fast.region_ids (or None)."""

    def _bias(self, n):
        idx = self.relative_position_index[:n, :n].reshape(-1)
        return self.relative_position_bias_table[idx].reshape(n, n, -1).permute(2, 0, 1)     # nH, N, N

    def setup(self):
        """The dense relative position bias (nH, N, N) of the full window, built once outside the compiled graph
        (call again after loading other weights). Built inside the graph, FlexAttention read it wrongly for N <= 128."""
        n = self.window_size[0] * self.window_size[1] * self.window_size[2]
        with torch.no_grad():
            self._relbias = self._bias(n).float().contiguous()

    def forward(self, x, mask=None):
        if flex_attention is None or not torch.compiler.is_compiling():
            return WindowAttention.forward(self, x, None if mask is None else dense_mask(mask))
        B_, N, C = x.shape
        nh = self.num_heads
        qkv = self.qkv_self(x).reshape(B_, N, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        rb = getattr(self, "_relbias", None)
        bias = rb if rb is not None and rb.shape[-1] == N else self._bias(N).float().contiguous()
        x_out = _flex(q, k, v, self.scale, bias, mask).transpose(1, 2).reshape(B_, N, C)
        if self.mut_attn:
            qkv = self.qkv_mut(x + self.position_bias.repeat(1, 2, 1)).reshape(B_, N, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
            (q1, q2), (k1, k2), (v1, v2) = qkv[0].chunk(2, 2), qkv[1].chunk(2, 2), qkv[2].chunk(2, 2)
            o = _flex(torch.cat([q2, q1]), torch.cat([k1, k2]), torch.cat([v1, v2]), self.scale, None,
                      None if mask is None else mask[:, :N // 2])
            o = o.transpose(1, 2).reshape(2 * B_, N // 2, C)
            x_out = torch.cat([torch.cat([o[:B_], o[B_:]], 1), x_out], 2)
        return self.proj(x_out)


class FastTMSAG(TMSAG):
    """TMSAG with the shifted-window mask as region ids (passed to every block; unshifted blocks ignore it)."""

    def forward(self, x):
        B, C, D, H, W = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.window_size, self.shift_size)
        x = x.permute(0, 2, 3, 4, 1)
        Dp = -(-D // window_size[0]) * window_size[0]
        Hp = -(-H // window_size[1]) * window_size[1]
        Wp = -(-W // window_size[2]) * window_size[2]
        ids = region_ids(Dp, Hp, Wp, window_size, shift_size, x.device)
        for blk in self.blocks:
            x = blk(x, ids)
        return x.view(B, D, H, W, -1).permute(0, 4, 1, 2, 3)


# ------------------------------------------------------------------------------------------------ batched warping
def flow_warp(x, flow, interp_mode='bilinear', padding_mode='zeros', align_corners=True):
    """blocks/flow.py's flow_warp without its `grid.requires_grad = False` (a no-op that breaks the compiled graph);
    the same values."""
    n, _, h, w = x.size()
    grid_y, grid_x = torch.meshgrid(torch.arange(0, h, dtype=x.dtype, device=x.device),
                                    torch.arange(0, w, dtype=x.dtype, device=x.device), indexing="ij")
    vgrid = torch.stack((grid_x, grid_y), 2).float() + flow
    if interp_mode == 'nearest4':
        xf = 2.0 * torch.floor(vgrid[:, :, :, 0]) / max(w - 1, 1) - 1.0
        xc = 2.0 * torch.ceil(vgrid[:, :, :, 0]) / max(w - 1, 1) - 1.0
        yf = 2.0 * torch.floor(vgrid[:, :, :, 1]) / max(h - 1, 1) - 1.0
        yc = 2.0 * torch.ceil(vgrid[:, :, :, 1]) / max(h - 1, 1) - 1.0
        return torch.cat([F.grid_sample(x, torch.stack(g, dim=3), mode='nearest', padding_mode=padding_mode,
                                        align_corners=align_corners)
                          for g in ((xf, yf), (xf, yc), (xc, yf), (xc, yc))], 1)
    vx = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vy = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(x, torch.stack((vx, vy), dim=3), mode=interp_mode, padding_mode=padding_mode,
                         align_corners=align_corners)


class FastSpyNet(SpyNet):
    """SpyNet.process with the graph-friendly flow_warp (same values)."""

    def process(self, ref, supp, w, h, w_floor, h_floor):
        flow_list = []
        ref = [self.preprocess(ref)]
        supp = [self.preprocess(supp)]
        for level in range(5):
            ref.insert(0, F.avg_pool2d(input=ref[0], kernel_size=2, stride=2, count_include_pad=False))
            supp.insert(0, F.avg_pool2d(input=supp[0], kernel_size=2, stride=2, count_include_pad=False))
        flow = ref[0].new_zeros([ref[0].size(0), 2, int(math.floor(ref[0].size(2) / 2.0)),
                                 int(math.floor(ref[0].size(3) / 2.0))])
        for level in range(len(ref)):
            upsampled_flow = F.interpolate(input=flow, scale_factor=2, mode='bilinear', align_corners=True) * 2.0
            if upsampled_flow.size(2) != ref[level].size(2):
                upsampled_flow = F.pad(input=upsampled_flow, pad=[0, 0, 0, 1], mode='replicate')
            if upsampled_flow.size(3) != ref[level].size(3):
                upsampled_flow = F.pad(input=upsampled_flow, pad=[0, 1, 0, 0], mode='replicate')
            flow = self.basic_module[level](torch.cat([
                ref[level],
                flow_warp(supp[level], upsampled_flow.permute(0, 2, 3, 1), interp_mode='bilinear',
                          padding_mode='border'),
                upsampled_flow], 1)) + upsampled_flow
            if level in self.return_levels:
                scale = 2 ** (5 - level)
                flow_out = F.interpolate(input=flow, size=(h // scale, w // scale), mode='bilinear',
                                         align_corners=False)
                flow_out = torch.stack([flow_out[:, 0] * (float(w // scale) / float(w_floor // scale)),
                                        flow_out[:, 1] * (float(h // scale) / float(h_floor // scale))], 1)
                flow_list.insert(0, flow_out)
        return flow_list


class FastStage(Stage):
    def get_aligned_feature_2frames(self, x, flows_backward, flows_forward):
        """All frame pairs of both directions in one call (the authors loop over frames): backward output t =
        pa_deform(x[t+1] warped by flow_b[t], current x[t]), forward output t+1 = pa_deform(x[t] by flow_f[t], x[t+1]);
        zeros at the open ends, as the authors."""
        b, n, c, h, w = x.shape
        m = b * (n - 1)
        src = torch.cat([x[:, 1:].reshape(m, c, h, w), x[:, :-1].reshape(m, c, h, w)])
        cur = torch.cat([x[:, :-1].reshape(m, c, h, w), x[:, 1:].reshape(m, c, h, w)])
        flow = torch.cat([flows_backward[0].reshape(m, 2, h, w), flows_forward[0].reshape(m, 2, h, w)])
        warped = flow_warp(src, flow.permute(0, 2, 3, 1), 'bilinear')
        out = self.pa_deform(src, [warped], cur, [flow])
        z = torch.zeros_like(x[:, :1])
        ob, of = out[:m].view(b, n - 1, -1, h, w), out[m:].view(b, n - 1, -1, h, w)
        return [torch.cat([ob, z], 1), torch.cat([z, of], 1)]


def get_flow_2frames(net, x):
    """SpyNet for both directions in one batch, in float32."""
    b, n, c, h, w = x.size()
    x_1 = x[:, :-1].reshape(-1, c, h, w).float()
    x_2 = x[:, 1:].reshape(-1, c, h, w).float()
    m = x_1.shape[0]
    with torch.autocast(x.device.type, enabled=False):
        flows = net.spynet(torch.cat([x_1, x_2]), torch.cat([x_2, x_1]))
    fb = [f[:m].view(b, n - 1, 2, h // (2 ** i), w // (2 ** i)) for f, i in zip(flows, range(4))]
    ff = [f[m:].view(b, n - 1, 2, h // (2 ** i), w // (2 ** i)) for f, i in zip(flows, range(4))]
    return fb, ff


def get_aligned_image_2frames(x, flows_backward, flows_forward):
    """The input warping (nearest4) of all frame pairs in one call."""
    b, n, c, h, w = x.shape
    m = b * (n - 1)
    src = torch.cat([x[:, 1:].reshape(m, c, h, w), x[:, :-1].reshape(m, c, h, w)])
    flow = torch.cat([flows_backward.reshape(m, 2, h, w), flows_forward.reshape(m, 2, h, w)])
    out = flow_warp(src, flow.permute(0, 2, 3, 1), 'nearest4')
    z = torch.zeros(b, 1, 4 * c, h, w, dtype=out.dtype, device=out.device)
    ob, of = out[:m].view(b, n - 1, 4 * c, h, w), out[m:].view(b, n - 1, 4 * c, h, w)
    return [torch.cat([ob, z], 1), torch.cat([z, of], 1)]


def constant_buffers(net):
    """The buffers of the checkpoint that are constants of the architecture (each attention's relative position index,
    int64, 32 MB in all, and the mutual attention's sine position encoding), computed as the authors' __init__ does:
    the dbisf weight file leaves them out and the loader adds these."""
    out = {}
    for name, m in net.named_modules():
        if isinstance(m, WindowAttention):
            out[f"{name}.relative_position_index"] = m.get_position_index(m.window_size)
            if m.mut_attn:
                out[f"{name}.position_bias"] = m.get_sine_position_encoding(m.window_size[1:], m.dim // 2,
                                                                            normalize=True)
    return out


def setup(net):
    """After the weights are loaded: the constants the compiled graph reads (relative position biases)."""
    for mod in net.modules():
        if isinstance(mod, FastWindowAttention):
            mod.setup()
    net._fast_ready = True


def convert(net):
    """Swap the classes of the attention, group and stage modules of a VRT in place (weights untouched)."""
    swap = {WindowAttention: FastWindowAttention, TMSAG: FastTMSAG, Stage: FastStage, SpyNet: FastSpyNet}
    for mod in net.modules():
        if type(mod) in swap:
            mod.__class__ = swap[type(mod)]
    return net

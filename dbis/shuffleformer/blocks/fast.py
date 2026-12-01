"""dbisf-ShuffleFormer (ShuffleFormer(fast=True)): the eval computation of blocks/shuffle.py, reordered.

* Shuffle blocks. The PEG, the LayerNorm and the q/k/v projections act per token (the PEG is one fixed conv), so they
  run once on the block input instead of on `repeat` copies of it. The random row/column shuffle followed by the
  window partition is one permutation of the tokens per copy: q, k and v are gathered with an index table (built once
  per map size from the same random draws as the authors' code, so the shuffles are theirs), the window attention
  runs on all copies in one call, the outputs are gathered back with the inverse table and averaged, and the output
  projection (linear) runs once on the average instead of on every copy.
* q scale folded into to_q, to_q and to_kv one linear; the relative position bias table expanded once; window
  attention by scaled_dot_product_attention with the bias as the additive mask.
* Under float16 autocast the linears and convs take float16 copies of their weights (no casts per call).
* Tokens (B, H*W, C) are the channels_last layout of the (B, C, H, W) map: the convs (PEG, LeFF depthwise, down- and
  upsampling, input and output projections) read and write them without transposes.
"""
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import WindowAttention
from .shuffle import BasicLocalBlock, BasicShuffleBlock
from .winattn import win_attn

CL = torch.channels_last
ACC = os.environ.get("DBISF_ACC", "0") == "1"      # copies averaged by atomic adds in the kernel (slower: off)


# ------------------------------------------------------------------------------------------------ setup
def _buf(m, name, t):
    if name in m._buffers:
        m._buffers[name] = t
    else:
        m.register_buffer(name, t, persistent=False)


def setup(net):
    """Derived tensors (non-persistent buffers, the state dict stays the authors'), after the weights are loaded.
    Also switches off inductor's layout optimisation: with it, torch.compile moves the depthwise convs to NCHW and
    adds a layout copy around each (slower than eager); the tokens are already channels_last."""
    import torch._inductor.config as icfg
    icfg.layout_optimization = False
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, WindowAttention):
                s = m.scale
                w = torch.cat([m.qkv.to_q.weight * s, m.qkv.to_kv.weight])
                b = torch.cat([m.qkv.to_q.bias * s, m.qkv.to_kv.bias])
                n = m.win_size[0] * m.win_size[1]
                bias = m.relative_position_bias_table[m.relative_position_index.view(-1)].view(n, n, -1)
                bias = bias.permute(2, 0, 1).contiguous()[None]
                for k, v in (("f_w", w), ("f_b", b), ("f_bias", bias)):
                    _buf(m, k, v.float().contiguous())
                    _buf(m, k + "16", v.half().contiguous())
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                _buf(m, "h_w", m.weight.half().contiguous(memory_format=CL) if m.weight.dim() == 4
                     else m.weight.half().contiguous())
                _buf(m, "h_b", None if m.bias is None else m.bias.half().contiguous())
        for blk in shuffle_blocks(net):
            _buf(blk, "f_idx", None)
            _buf(blk, "f_dst", None)
        for lay in [getattr(net, n) for n in [f"encoderlayer_{i}" for i in range(4)] + ["conv"] + [f"decoderlayer_{i}" for i in range(4)]]:
            for blk in lay.blocks:
                if isinstance(blk, BasicLocalBlock):
                    _buf(blk, "f_idx", None)


def _h():
    return torch.is_autocast_enabled("cuda")


def lin(m, x, h):
    return F.linear(x, m.h_w, m.h_b) if h else F.linear(x, m.weight, m.bias)


def conv(m, x, h):
    w, b = (m.h_w, m.h_b) if h else (m.weight, m.bias)
    if isinstance(m, nn.ConvTranspose2d):
        return F.conv_transpose2d(x, w, b, m.stride, m.padding, m.output_padding, m.groups, m.dilation)
    return F.conv2d(x, w, b, m.stride, m.padding, m.dilation, m.groups)


def tok2map(t, H, W):
    B, _, C = t.shape
    return t.view(B, H, W, C).permute(0, 3, 1, 2)          # channels_last view, no copy


def map2tok(m):
    B, C = m.shape[:2]
    return m.permute(0, 2, 3, 1).reshape(B, -1, C)         # no copy when m is channels_last


# ------------------------------------------------------------------------------------------------ the random tables
def shuffle_blocks(net):
    """The shuffle blocks in the order the forward pass calls them (= the order of the authors' random draws)."""
    names = [f"encoderlayer_{i}" for i in range(4)] + ["conv"] + [f"decoderlayer_{i}" for i in range(4)]
    return [b for n in names for b in getattr(net, n).blocks if isinstance(b, BasicShuffleBlock)]


def _levels(net):
    names = [f"encoderlayer_{i}" for i in range(4)] + ["conv"] + [f"decoderlayer_{i}" for i in range(4)]
    lv = [0, 1, 2, 3, 4, 3, 2, 1, 0]
    return [l for n, l in zip(names, lv) for b in getattr(net, n).blocks if isinstance(b, BasicShuffleBlock)]


def draws(net, H, W, items):
    """The row and column permutations of `items` consecutive forward passes on an H x W (padded) input from one
    random.Random(seed), drawn as the authors' code draws them (per pass: blocks in forward order, per block `repeat`
    copies, per copy rows then columns). -> per block a pair of int64 tensors (items, repeat, h) and (items, repeat, w)."""
    rng = random.Random(net.seed)
    blocks, lv = shuffle_blocks(net), _levels(net)
    rows = [[] for _ in blocks]
    cols = [[] for _ in blocks]
    for _ in range(items):
        for j, (blk, l) in enumerate(zip(blocks, lv)):
            h, w = H >> l, W >> l
            rr, cc = [], []
            for _ in range(blk.repeat):
                ph, pw = list(range(h)), list(range(w))
                rng.shuffle(ph)
                rng.shuffle(pw)
                rr.append(ph)
                cc.append(pw)
            rows[j].append(rr)
            cols[j].append(cc)
    return [(torch.tensor(r), torch.tensor(c)) for r, c in zip(rows, cols)]


def _window_order(h, w, ws=8):
    """(rows, cols) of the map position at each position of the window order (window row, window col, i, j)."""
    p = torch.arange(h * w)
    win, inside = p // (ws * ws), p % (ws * ws)
    return (win // (w // ws)) * ws + inside // ws, (win % (w // ws)) * ws + inside % ws


def tables(net, H, W, items, replicate, device, start=0):
    """Index tables of the attention kernel for a batch of `items` maps of H x W (padded).
    Shuffle blocks: replicate=True: every item takes the shuffles of the first pass (whole frames, reseeded per
    frame); False: item i takes those of pass start + i (tiles of one frame, seeded once). Per block idx
    (items * repeat * L,), the token of the batch at each position of the shuffled windows (item, copy, window order),
    and dst, the row of that token in the (items, repeat, L) output of the copies. Local blocks: per level the plain
    window order (idx = dst). int32."""
    d = draws(net, H, W, 1 if replicate else start + items)
    if not replicate:
        d = [(r[start:], c[start:]) for r, c in d]
    shuf = []
    for (rows, cols), l in zip(d, _levels(net)):
        h, w = H >> l, W >> l
        L = h * w
        srow, scol = _window_order(h, w)
        G = rows[..., srow] * w + cols[..., scol]           # (n, repeat, L)
        if replicate and items > 1:
            G = G.expand(items, -1, -1)
        n, R = G.shape[:2]
        idx = G + (torch.arange(n) * L)[:, None, None]
        dst = ((torch.arange(n) * L)[:, None, None] + G) * R + torch.arange(R)[None, :, None]   # (item, token, copy)
        shuf.append((idx.reshape(-1).int().to(device), dst.reshape(-1).int().to(device)))
    local = {}
    for l in range(5):
        h, w = H >> l, W >> l
        srow, scol = _window_order(h, w)
        g = srow * w + scol
        local[l] = (g[None] + (torch.arange(items) * h * w)[:, None]).reshape(-1).int().to(device)
    return {"shuffle": shuf, "local": local}


def apply_tables(net, t):
    for blk, (i, v) in zip(shuffle_blocks(net), t["shuffle"]):
        blk.f_idx, blk.f_dst = i, v
    names = [f"encoderlayer_{i}" for i in range(4)] + ["conv"] + [f"decoderlayer_{i}" for i in range(4)]
    for n, l in zip(names, [0, 1, 2, 3, 4, 3, 2, 1, 0]):
        for blk in getattr(net, n).blocks:
            if isinstance(blk, BasicLocalBlock):
                blk.f_idx = t["local"][l]


# ------------------------------------------------------------------------------------------------ the blocks
def _attend(a, qkv, idx, dst, rows):
    """qkv (T, 3C) of all tokens -> (rows, C): out[dst] = window attention (before the projection) of the windows of
    tokens idx (64 per window)."""
    if qkv.is_cuda:
        return win_attn(qkv.contiguous(), idx, dst, a.f_bias[0], a.num_heads, rows)
    C = qkv.shape[1] // 3                                # CPU: gather, SDPA, scatter
    nh, n = a.num_heads, a.f_bias.shape[-1]
    g = qkv.index_select(0, idx.long()).view(-1, n, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
    o = F.scaled_dot_product_attention(g[0], g[1], g[2], attn_mask=a.f_bias.to(g.dtype), scale=1.0)
    return o.new_empty(rows, C).index_copy_(0, dst.long(), o.transpose(1, 2).reshape(-1, C))


def _qkv(a, x, h):
    return F.linear(x, a.f_w16, a.f_b16) if h else F.linear(x, a.f_w, a.f_b)


def leff(m, x, hw, h):
    t = F.gelu(lin(m.linear1[0], x, h))
    t = map2tok(F.gelu(conv(m.dwconv[0], tok2map(t, *hw), h)))
    return lin(m.linear2[0], t, h)


def local_block(blk, x, hw, h):
    B, L, C = x.shape
    a = blk.attn
    qkv = _qkv(a, blk.norm1(x), h).reshape(B * L, 3 * C)
    o = _attend(a, qkv, blk.f_idx, blk.f_idx, B * L).view(B, L, C)
    x = x + lin(a.proj, o, h)
    return x + leff(blk.mlp, blk.norm2(x), hw, h)


def shuffle_block(blk, x, hw, h):
    B, L, C = x.shape
    H, W = hw
    a = blk.attn
    R = blk.f_idx.numel() // (B * L)
    y = x + map2tok(conv(blk.PEG, tok2map(x, H, W), h))
    qkv = _qkv(a, blk.norm1(y), h).reshape(B * L, 3 * C)
    if ACC and qkv.is_cuda:                             # copies averaged in place
        s = win_attn(qkv.contiguous(), blk.f_idx, blk.f_idx, a.f_bias[0], a.num_heads, B * L, 1.0 / R).to(qkv.dtype)
    else:
        s = _attend(a, qkv, blk.f_idx, blk.f_dst, B * R * L).view(B, L, R, C).mean(2)
    x = x + lin(a.proj, s, h)
    return x + leff(blk.mlp, blk.norm2(x), hw, h)



def layer(lay, x, hw, h):
    for blk in lay.blocks:
        x = (shuffle_block if isinstance(blk, BasicShuffleBlock) else local_block)(blk, x, hw, h)
    return x


def core(net, xp):
    """xp (B, 3, H, W) padded (multiple of 128), tables set (net.use_tables) -> xp + residual, float32 like dbis."""
    h = _h()
    B, _, H, W = xp.shape
    hws = [(H >> i, W >> i) for i in range(5)]
    t = F.leaky_relu(conv(net.input_proj.proj[0], xp.contiguous(memory_format=CL), h), 0.01)
    t = map2tok(t)
    skips = []
    for i in range(4):
        t = layer(getattr(net, f"encoderlayer_{i}"), t, hws[i], h)
        skips.append(t)
        t = map2tok(conv(getattr(net, f"dowsample_{i}").conv[0], tok2map(t, *hws[i]), h))
    t = layer(net.conv, t, hws[4], h)
    for i in range(4):
        t = map2tok(conv(getattr(net, f"upsample_{i}").deconv[0], tok2map(t, *hws[4 - i]), h))
        t = layer(getattr(net, f"decoderlayer_{i}"), torch.cat([t, skips[3 - i]], -1), hws[3 - i], h)
    y = conv(net.output_proj.proj[0], tok2map(t, H, W), h)
    return xp + y

"""dbisf-MemDeblur: the parts of the network as the fast path runs them (dbis/memdeblur/net.py, fast=True).

- FastParts: a float16 (or float32) copy of every module the forward uses, in channels_last, with the BatchNorms of the
  key / value encoders (the ResNet-50 stem and layer1 of STCN) folded into their convolutions. Made once from the loaded
  weights; the network's own parameters and state dict do not change.
- FastBank: the authors' MemoryBank in eval mode (top-20 read-out, the last mem_length memorised frames) with the
  top 20 found by a Triton kernel (blocks/topk.py) and the read-out as a weighted sum of the 20 selected values instead
  of a product with a dense affinity matrix that is zero except for those 20 entries per query (256 x 20 instead of
  256 x 18000 multiply-adds per query at 720p), the squared key norms kept per entry instead of recomputed per query.
- functional forms of the residual stacks, encoders and decoders (no * 1.0, ReLU in place)."""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .topk import top_affinity


def fold_bn(conv, bn):
    """conv followed by eval BatchNorm -> one conv (exact up to float rounding)."""
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=True,
                    device=conv.weight.device)
    out.weight.data.copy_(conv.weight * s.view(-1, 1, 1, 1))
    out.bias.data.copy_((b - bn.running_mean) * s + bn.bias)
    return out


def _fold_stem(e):
    e.conv1, e.bn1 = fold_bn(e.conv1, e.bn1), nn.Identity()
    for blk in e.layer1:
        blk.conv1, blk.bn1 = fold_bn(blk.conv1, blk.bn1), nn.Identity()
        blk.conv2, blk.bn2 = fold_bn(blk.conv2, blk.bn2), nn.Identity()
        blk.conv3, blk.bn3 = fold_bn(blk.conv3, blk.bn3), nn.Identity()
        if blk.downsample is not None:
            blk.downsample = fold_bn(blk.downsample[0], blk.downsample[1])


class FastParts(nn.Module):
    NAMES = ("downsampling", "upsampling", "forward_input_convs", "forward_resblocks", "backward_resblocks", "fusion",
             "memory")

    def __init__(self, net, dtype):
        super().__init__()
        with torch.no_grad():
            for n in self.NAMES:
                setattr(self, n, copy.deepcopy(getattr(net, n)))
            m = self.memory
            for e in (m.key_encoder, m.value_encoder_mem, m.value_encoder_feat):
                _fold_stem(e)
        self.to(dtype=dtype, memory_format=torch.channels_last).eval().requires_grad_(False)

    # the per-frame blocks (FAST_KERNELS): fixed shapes, compiled one by one
    def down(self, x):
        return self.downsampling(x)

    def key(self, d):
        return encode_key(self.memory, d)

    def bwd(self, *parts):
        return rbwic(self.backward_resblocks, torch.cat(parts, 1))

    def fwd(self, s, x_cur, back, *parts):
        """input conv of scale s, the 30 forward blocks, fusion with the backward feature, upsampling, + input."""
        feat = F.leaky_relu(self.forward_input_convs[s][0](torch.cat(parts, 1)), 0.1, inplace=True)
        feat = resblocks(self.forward_resblocks.main[0], feat)
        out = F.leaky_relu(self.fusion(torch.cat([back, feat], 1)), 0.1, inplace=True)
        out = self.upsampling(out)
        out += x_cur                      # float16 += float32, as the authors' out += x_cur under autocast
        return out, feat

    def dec_feat(self, v):
        return decode(self.memory.decoder_feat, v)

    def dec_mem(self, v):
        return decode(self.memory.decoder_mem, v)

    def val_feat(self, d, g):
        return encode_value(self.memory.value_encoder_feat, d, g)

    def val_mem(self, d, g):
        return encode_value(self.memory.value_encoder_mem, d, g)


FAST_KERNELS = ("down", "key", "bwd", "fwd", "dec_feat", "dec_mem", "val_feat", "val_mem")


# ------------------------------------------------------------------------------------------------ functional blocks
def resblocks(blocks, x):
    for b in blocks:
        x = x + b.conv2(F.relu(b.conv1(x), inplace=True))
    return x


def rbwic(m, x):
    """ResidualBlocksWithInputConv: conv, LeakyReLU(0.1), residual blocks."""
    return resblocks(m.main[2], F.leaky_relu(m.main[0](x), 0.1, inplace=True))


def stem(e, x):
    x = F.max_pool2d(F.relu(e.conv1(x), inplace=True), 3, 2, 1)
    for b in e.layer1:
        o = F.relu(b.conv1(x), inplace=True)
        o = F.relu(b.conv2(o), inplace=True)
        o = b.conv3(o)
        x = F.relu(o + (b.downsample(x) if b.downsample is not None else x), inplace=True)
    return x


def encode_key(m, d):
    e = m.key_encoder
    return m.key_proj.key_proj(stem(e, rbwic(e.forward_resblocks, d)))


def encode_value(e, d, g):
    return stem(e, rbwic(e.forward_resblocks, torch.cat([d, g], 1)))


def decode(dm, x):
    x = rbwic(dm.forward_resblocks, x)
    return F.pixel_shuffle(dm.upsample[0](x), 4) + F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)


class FastBank:
    """MemoryBank (eval). Kept per entry: the keys as rows kT [B, N, CK], the squared key norms a [B, N] in float32 (as
    the authors' |k|^2 under autocast) and the values as rows [B, N, CV].

    match(): the product q.k of every query with every entry in the working dtype (the authors' bmm), the top 20 of
    the authors' float32 affinity (2 q.k - |k|^2) / sqrt(CK) by blocks/topk.py (the same entries and values as
    torch.topk, without the [HW, N] affinity in memory), the softmax over them in float32, the weights rounded to the
    working dtype (as the authors' affinity is cast for their bmm under autocast), and the read-out as the weighted
    sum of the 20 selected values (embedding_bag) instead of a product with the dense affinity, which is zero except for
    those 20 entries per query. exact_select=True: torch.topk on the materialised affinity (for checks)."""

    def __init__(self, mem_length=5, top_k=20, exact_select=False):
        self.mem_length, self.top_k, self.exact_select = mem_length, top_k, exact_select
        self.kT = None

    def add(self, key, values):
        k = key.flatten(2)                                            # [B, CK, n]
        a = k.float().pow(2).sum(1)                                   # [B, n] float32
        kT = k.transpose(1, 2)
        vs = [v.flatten(2).transpose(1, 2) for v in values]
        if self.kT is None:
            self.kT, self.a, self.vs = kT.contiguous(), a, [v.contiguous() for v in vs]
            return
        n = k.shape[-1] * self.mem_length
        self.kT = torch.cat([self.kT, kT], 1)[:, -n:]
        self.a = torch.cat([self.a, a], 1)[:, -n:]
        self.vs = [torch.cat([m, v], 1)[:, -n:] for m, v in zip(self.vs, vs)]

    def match(self, qk):
        """-> one read-out per value, each [B, CV, h, w] (channels_last), as the authors' match_memory."""
        b, ck, h, w = qk.shape
        q = qk.flatten(2).transpose(1, 2)                                                        # [B, HW, CK]
        s = torch.bmm(q, self.kT.transpose(1, 2))                                                # [B, HW, N]
        if self.exact_select:
            aff = ((2 * s).float() - self.a.unsqueeze(1)) / math.sqrt(ck)
            vals, idx = torch.topk(aff, k=min(self.top_k, aff.shape[-1]), dim=2)
        else:
            vals, idx = top_affinity(s, self.a, self.top_k, ck)
        wts = torch.softmax(vals, dim=2).to(q.dtype)                                             # [B, HW, top]
        outs = []
        for v in self.vs:
            r = torch.stack([F.embedding_bag(idx[i], v[i], per_sample_weights=wts[i], mode="sum") for i in range(b)])
            outs.append(r.view(b, h, w, v.shape[-1]).permute(0, 3, 1, 2))
        return outs

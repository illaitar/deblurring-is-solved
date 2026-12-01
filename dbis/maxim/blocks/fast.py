"""dbisf: the fast inference path of MAXIM (MAXIM(fast=True)); the same state dict as dbis, inference only.

What differs from the dbis forward (each change is exact algebra up to float rounding):
- 1x1 convs as matrix products on the channels-last maps (F.linear), 3x3 / 4x4 convs as cuDNN convs with symmetric
  padding (SAME padding of XLA is symmetric for these sizes), channels-last throughout.
- the nearest input pyramid as strided slices (jax nearest picks index i*f + f/2).
- UpSampleRatio (bilinear resize, then a 1x1 conv) followed by the 1x1 input conv of the cross-gating block or decoder
  block it feeds: the two linear maps are merged into one (c_j -> c_i) per input, applied at the lower of the two
  resolutions (bilinear weights sum to 1, so the bias passes through); upsampling as F.interpolate (half-pixel
  bilinear = jax.image.resize when enlarging), shrinking by 2 or 4 as separable strided sums with jax's antialiased
  triangle weights and edge normalisation (aten's antialiased interpolate needed slow layout copies). No
  concatenation of the resized maps.
- the output projections after a concatenation (MAB grid|block halves, spatial gating u|v) split into two products.
- ConvTranspose 2x2/2 followed by a 1x1 conv (decoder input, cross-gating y input) merged into one transposed conv.
- spatial gating Dense over the grid / block axis as one matrix product W @ v (no transposes).
- only the final output (last stage, full scale) is computed: the output convs of the coarser scales are skipped.
The merged weights are non-persistent buffers made by prepare_fast() after load_state_dict.
"""
import torch
import torch.nn.functional as F

from .ops import block_images, gelu, unblock_images


# ------------------------------------------------------------------------------------------- basic layers
def conv(m, x):
    """ops.Conv on NHWC (SAME padding; symmetric for k=3 s=1 and k=4 s=2 on even sizes)."""
    if m.k == 1 and m.stride == 1:
        return F.linear(x, m.weight[:, :, 0, 0], m.bias)
    p = (m.k - 1) // 2 if m.stride == 1 else (m.k - m.stride) // 2
    y = F.conv2d(x.permute(0, 3, 1, 2), m.weight, m.bias, stride=m.stride, padding=p)
    return y.permute(0, 2, 3, 1)


def convT(w, b, x):
    """2x2 stride-2 transposed conv, NHWC."""
    return F.conv_transpose2d(x.permute(0, 3, 1, 2), w, b, stride=2).permute(0, 2, 3, 1)


def _down_axis(x, f, dim):
    """Antialiased triangle downsampling by an even integer f along dim (1 = H, 2 = W) of NHWC x, as
    jax.image.scale_and_translate: output i averages inputs f*i - f/2 ... f*i + 3f/2 - 1 with weights
    1 - |t - f + 0.5| / f, normalised by the sum of the weights inside the image. Strided sums (fused by inductor)."""
    n = x.shape[dim]
    o, p = n // f, f // 2
    taps = [1.0 - abs(t - f + 0.5) / f for t in range(2 * f)]
    pad = [0, 0, 0, 0, 0, 0]
    pad[2 * (3 - dim)], pad[2 * (3 - dim) + 1] = p, p
    xp = F.pad(x, pad)
    y = None
    for t, wt in enumerate(taps):
        s = xp.narrow(dim, t, f * (o - 1) + 1)
        s = s[:, ::f] if dim == 1 else s[:, :, ::f]
        y = s * wt if y is None else y + s * wt
    norm = [sum(wt for t, wt in enumerate(taps) if 0 <= f * i - p + t < n) for i in range(o)]
    shape = [1, 1, 1, 1]
    shape[dim] = o
    return y * torch.tensor([1.0 / v for v in norm], device=x.device, dtype=y.dtype).view(shape)


def resize(x, oh, ow):
    """jax.image.resize(x, (n, oh, ow, c), 'bilinear') on NHWC: half-pixel bilinear, antialiased when shrinking."""
    h, w = x.shape[1:3]
    if (oh, ow) == (h, w):
        return x
    if oh < h and h % oh == 0 and w % ow == 0 and (h // oh) % 2 == 0 and h // oh == w // ow:
        return _down_axis(_down_axis(x, h // oh, 1), w // ow, 2)
    y = F.interpolate(x.permute(0, 3, 1, 2), size=(oh, ow), mode="bilinear", align_corners=False,
                      antialias=oh < h)
    return y.permute(0, 2, 3, 1)


def linear_resized(x, w, oh, ow):
    """resize(x) @ w^T, computed at the lower resolution (exact: both linear, resize weights sum to 1)."""
    h = x.shape[1]
    if oh > h:
        return resize(F.linear(x, w), oh, ow)
    return F.linear(resize(x, oh, ow), w)


def mab(m, x):
    """ResidualSplitHeadMultiAxisGmlpLayer."""
    sc = x
    x = gelu(m.in_project(m.LayerNorm_in(x)))
    u, v = x.chunk(2, dim=-1)
    return _split_out(m.out_project, grid_gmlp(m.GridGmlpLayer, u), block_gmlp(m.BlockGmlpLayer, v)) + sc


def _split_out(dense, a, b):
    """dense(cat([a, b], -1)) without the concatenation."""
    k = a.shape[-1]
    return F.linear(a, dense.weight[:, :k], dense.bias) + F.linear(b, dense.weight[:, k:])


def _mix_grid(dense, v):
    """Dense over axis -3 of v [n, G, P, c]: W @ v."""
    n, g, p, c = v.shape
    y = torch.matmul(dense.weight, v.reshape(n, g, p * c)).view(n, g, p, c)
    return y + dense.bias.view(g, 1, 1).to(y.dtype)


def _mix_block(dense, v):
    """Dense over axis -2 of v [n, G, P, c]: W @ v per block."""
    n, g, p, c = v.shape
    y = torch.matmul(dense.weight, v.reshape(n * g, p, c)).view(n, g, p, c)
    return y + dense.bias.view(p, 1).to(y.dtype)


def grid_gmlp(m, x):
    n, h, w, c = x.shape
    gh, gw = m.grid_size
    fh, fw = h // gh, w // gw
    x = block_images(x, fh, fw)
    y = gelu(m.in_project(m.LayerNorm(x)))
    u, v = y.chunk(2, dim=-1)
    gu = m.GridGatingUnit
    y = u * (_mix_grid(gu.Dense_0, gu.intermediate_layernorm(v)) + 1.0)
    return unblock_images(x + m.out_project(y), gh, gw, fh, fw)


def block_gmlp(m, x):
    n, h, w, c = x.shape
    fh, fw = m.block_size
    gh, gw = h // fh, w // fw
    x = block_images(x, fh, fw)
    y = gelu(m.in_project(m.LayerNorm(x)))
    u, v = y.chunk(2, dim=-1)
    gu = m.BlockGatingUnit
    y = u * (_mix_block(gu.Dense_0, gu.intermediate_layernorm(v)) + 1.0)
    return unblock_images(x + m.out_project(y), gh, gw, fh, fw)


def calayer(m, x):
    y = x.mean(dim=(1, 2), keepdim=True)
    y = conv(m.Conv_1, F.relu(conv(m.Conv_0, y)))
    return x * y.sigmoid()


def rcab(m, x):
    y = F.leaky_relu(conv(m.conv1, m.LayerNorm(x)), m.slope)
    return calayer(m.channel_attention, conv(m.conv2, y)) + x


def rdcab(m, x):
    cm = m.channel_mixing
    y = cm.Dense_1(gelu(cm.Dense_0(m.LayerNorm(x))))
    return x + calayer(m.channel_attention, y)


def spatial_gating(m, x):
    """GetSpatialGatingWeights."""
    n, h, w, c = x.shape
    x = gelu(m.in_project(m.LayerNorm_in(x)))
    u, v = x.chunk(2, dim=-1)
    gh, gw = m.grid_size
    fh, fw = h // gh, w // gw
    u = unblock_images(_mix_grid(m.Dense_0, block_images(u, fh, fw)), gh, gw, fh, fw)
    fh, fw = m.block_size
    gh, gw = h // fh, w // fw
    v = unblock_images(_mix_block(m.Dense_1, block_images(v, fh, fw)), gh, gw, fh, fw)
    return _split_out(m.out_project, u, v)


def cgb(m, x0, y):
    """CrossGatingBlock from x0 = Conv_0(x) (already computed) and the raw y."""
    if m.upsample_y:
        y = convT(m.fast_ct_w, m.fast_ct_b, y)          # ConvTranspose_0 and Conv_1 merged
    else:
        y = conv(m.Conv_1, y)
    sx, sy = x0, y
    x = gelu(m.in_project_x(m.LayerNorm_x(x0)))
    gx = spatial_gating(m.SplitHeadMultiAxisGating_x, x)
    y = gelu(m.in_project_y(m.LayerNorm_y(y)))
    gy = spatial_gating(m.SplitHeadMultiAxisGating_y, y)
    y = m.out_project_y(y * gx) + sy
    x = m.out_project_x(x * gy) + y + sx
    return x, y


def enc_body(m, x):
    """UNetEncoderBlock after its Conv_0: groups of (MAB, RCAB), the block residual."""
    sc = x
    for i in range(m.num_groups):
        if m.use_global_mlp:
            x = mab(getattr(m, f"SplitHeadMultiAxisGmlpLayer_{i}"), x)
        x = rcab(getattr(m, f"channel_attention_block_1{i}"), x)
    return x + sc


def enc_block(m, x, skip=None, enc=None, dec=None):
    if skip is not None:
        x = torch.cat([x, skip], dim=-1)
    x = enc_body(m, conv(m.Conv_0, x))
    if enc is not None and dec is not None:
        x, _ = cgb(m.cross_gating_block, conv(m.cross_gating_block.Conv_0, x), enc + dec)
    if m.downsample:
        return conv(m.Conv_1, x), x
    return x


def bottleneck(m, x):
    x = conv(m.input_proj, x)
    sc = x
    for i in range(m.num_groups):
        x = mab(getattr(m, f"SplitHeadMultiAxisGmlpLayer_{i}"), x)
        x = rdcab(getattr(m, f"channel_attention_block_1_{i}"), x)
    return x + sc


def sam(m, x, x_image):
    x1 = conv(m.Conv_0, x)
    image = conv(m.Conv_1, x) + x_image
    x1 = x1 * conv(m.Conv_2, image).sigmoid()
    return x1 + x


# ------------------------------------------------------------------------------------------- merged inputs
def merged_input(ws, b, feats, oh, ow):
    """sum_j linear_resized(feats[j], ws[j]) + b: the 1x1 conv of a concatenation of resized+projected maps."""
    y = None
    for w, f in zip(ws, feats):
        t = linear_resized(f, w, oh, ow)
        y = t if y is None else y + t
    return y + b.to(y.dtype)


@torch.no_grad()
def prepare(net):
    """Merge UpSampleRatio 1x1 convs into the 1x1 input convs they feed, and ConvTranspose + 1x1 conv pairs.
    Computed in float64 from the loaded weights; stored as float32 non-persistent buffers."""
    c = net.cfg
    D = c["depth"]
    dev = net.stage_0_input_conv_0.weight.device

    def w2(m):
        return m.weight[:, :, 0, 0].double()

    def bias(m):
        return m.bias.double() if m.bias is not None else torch.zeros(m.weight.shape[0], dtype=torch.float64,
                                                                       device=dev)

    def reg(mod, name, t):
        if name in mod._buffers:
            del mod._buffers[name]
        mod.register_buffer(name, t.float().contiguous(), persistent=False)

    def ct_merge(ct, cv, mod):
        wt, bt = ct.weight.double(), bias(ct)                       # [cin, f, 2, 2], [f]
        w1, b1 = w2(cv), bias(cv)                                   # [c, f], [c]
        reg(mod, "fast_ct_w", torch.einsum("ifhw,of->iohw", wt, w1))
        reg(mod, "fast_ct_b", w1 @ bt + b1)

    k = 0
    for st in range(c["num_stages"]):
        if st > 0:
            for i in range(c["S"]):
                pass                                                # input_fuse_sam: upsample_y False, plain path
        for i in reversed(range(D)):
            m = getattr(net, f"stage_{st}_cross_gating_block_{i}")
            ci = (2 ** i) * c["features"]
            W0, b = w2(m.Conv_0), bias(m.Conv_0)
            for j in range(D):
                u = getattr(net, f"UpSampleRatio_{k + j}").Conv_0
                blk = W0[:, j * ci:(j + 1) * ci]
                reg(m, f"fast_in_w{j}", blk @ w2(u))
                b = b + blk @ bias(u)
            reg(m, "fast_in_b", b)
            ct_merge(m.ConvTranspose_0, m.Conv_1, m)
            k += D
        for i in reversed(range(D)):
            dec = getattr(net, f"stage_{st}_decoder_block_{i}")
            eb = dec.UNetEncoderBlock_0
            ci = (2 ** i) * c["features"]
            W0, b = w2(eb.Conv_0), bias(eb.Conv_0)
            W0a = W0[:, :ci]
            ct = dec.ConvTranspose_0
            reg(dec, "fast_ct_w", torch.einsum("ifhw,of->iohw", ct.weight.double(), W0a))
            b = b + W0a @ bias(ct)
            for j in range(D):
                u = getattr(net, f"UpSampleRatio_{k + j}").Conv_0
                blk = W0[:, ci + j * ci:ci + (j + 1) * ci]
                reg(dec, f"fast_in_w{j}", blk @ w2(u))
                b = b + blk @ bias(u)
            reg(dec, "fast_in_b", b)
            k += D


def forward_all(net, x):
    """x [N, H, W, 3] -> the last stage's full-scale output (NHWC)."""
    c = net.cfg
    D, S, ns = c["depth"], c["S"], c["num_stages"]
    shortcuts = [x] + [x[:, 2 ** (i - 1)::2 ** i, 2 ** (i - 1)::2 ** i] for i in range(1, S)]
    sizes = [(x.shape[1] // 2 ** i, x.shape[2] // 2 ** i) for i in range(D)]
    sam_features, encs_prev, decs_prev = [], [], []
    out = None
    for st in range(ns):
        x_scales = []
        for i in range(S):
            xs = conv(getattr(net, f"stage_{st}_input_conv_{i}"), shortcuts[i])
            if st > 0:
                m = getattr(net, f"stage_{st}_input_fuse_sam_{i}")
                xs, _ = cgb(m, conv(m.Conv_0, xs), sam_features.pop())
            x_scales.append(xs)
        encs, h = [], x_scales[0]
        for i in range(D):
            xs = x_scales[i] if i < S else None
            ep = encs_prev.pop() if st > 0 else None
            dp = decs_prev.pop() if st > 0 else None
            h, bridge = enc_block(getattr(net, f"stage_{st}_encoder_block_{i}"), h, skip=xs, enc=ep, dec=dp)
            encs.append(bridge)
        for i in range(c["nb"]):
            h = bottleneck(getattr(net, f"stage_{st}_global_block_{i}"), h)
        g = h
        skip_features = []
        for i in reversed(range(D)):
            m = getattr(net, f"stage_{st}_cross_gating_block_{i}")
            x0 = merged_input([getattr(m, f"fast_in_w{j}") for j in range(D)], m.fast_in_b, encs, *sizes[i])
            skips, g = cgb(m, x0, g)
            skip_features.append(skips)
        decs = []
        for i in reversed(range(D)):
            dec = getattr(net, f"stage_{st}_decoder_block_{i}")
            h0 = merged_input([getattr(dec, f"fast_in_w{j}") for j in range(D)], dec.fast_in_b, skip_features,
                              *sizes[i])
            h0 = h0 + convT(dec.fast_ct_w, None, h)
            h = enc_body(dec.UNetEncoderBlock_0, h0)
            decs.append(h)
            if i < S:
                if st < ns - 1:
                    sam_features.append(sam(getattr(net, f"stage_{st}_supervised_attention_module_{i}"), h,
                                            shortcuts[i]))
                elif i == 0:
                    out = conv(getattr(net, f"stage_{st}_output_conv_{i}"), h) + shortcuts[i]
        encs_prev, decs_prev = encs[::-1], decs
    return out

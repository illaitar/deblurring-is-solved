"""dbisf of MISCFilter: the fast forward over the same modules and weights (MISCFilter(fast=True), see net.py).

Why each change is the same function as dbis (up to float rounding):
- Frequency branch of every ResBlock: its two 1x1 convs (no bias) with a ReLU between them are positively homogeneous
  of degree 1, so irfft2(f(rfft2(x))) = irfft2_ortho(f(rfft2_ortho(x))). With the orthonormal FFT the spectrum has the
  size of the features (Parseval), which float16 holds; the authors' unnormalised spectrum overflows float16 (the
  benchmark's fp16 modes fail or give 5 dB). The FFTs stay float32 (cuFFT half needs powers of 2); the 1x1 convs are
  two float16 matrix products on the [2C, H (W/2+1)] map, in one Triton kernel (fast_kernels.spec_mlp) on the
  unnormalised spectrum with the factor 1/sqrt(HW) applied inside (in and out), then an unnormalised inverse. The
  inverse is irfft2_herm of dbis: columns 0 and W/2 made Hermitian along H (_herm_cols), then one C2R.
- Decoder scales 1/4 and 1/2: their filtered images (bias, kernel heads, the motion-adaptive kernel, the warped image)
  are computed by the authors and thrown away (net.py: `_, z, flow = self._scale(...)`); only the flow, the mask and
  the warped features are used. dbisf computes only those.
- Heads that read the same map are one conv: [flow 2, mask 1, bias 3] on z, and [weight 49, alpha 49, beta 49,
  kernel x 7, kernel y 7] on cat(z, warped z); output channels padded with zeros to a multiple of 8.
- AFF: nearest up- and downsampling by 2 and 4 picks pixels, so it commutes with a 1x1 conv: the conv of the
  224-channel concat is the sum of three convs, each at its input's own scale, then resampled.
- Both flow warps (+flow, -flow) and the mask blend are one Triton kernel (fast_kernels.warp_blend), and the
  motion-adaptive kernel with its softmax, normalisation and bias another (fast_kernels.misc_filter).
- Everything else in float16 (weights cast once after loading) and channels_last; flows, masks and the image the
  kernel filters stay float32.
- Tiled row (256 px windows): the maps are powers of 2 in size, and the FFTs run in float16 too (res_block).
"""
import os

import torch
import torch.nn.functional as F

from . import fast_kernels as FK


def _w(conv):
    """The weight of a BasicConv (its first layer)."""
    return conv.main[0].weight


def _pad8(w):
    n = -w.shape[0] % 8
    return torch.cat([w, w.new_zeros(n, *w.shape[1:])]) if n else w


def setup(net):
    """After load_state_dict: weights in net.fast_dtype (float16; float32 only to check the algebra) (channels_last), the merged heads, the spectral matrices, the split AFF
    convs. Stored as non-persistent buffers: the state dict stays the one of dbis."""
    for m in net.modules():
        for name, p in list(m.named_parameters(recurse=False)):
            q = p.detach().to(net.fast_dtype)
            if q.dim() == 4:
                q = q.contiguous(memory_format=torch.channels_last)
            setattr(m, name, torch.nn.Parameter(q, requires_grad=False))
    for blk in net.modules():
        if type(blk).__name__ == "ResBlock":
            c2 = _w(blk.main_fft[0]).shape[0]
            blk.register_buffer("w1", _w(blk.main_fft[0]).reshape(c2, c2).contiguous(), persistent=False)
            blk.register_buffer("w2", _w(blk.main_fft[1]).reshape(c2, c2).contiguous(), persistent=False)
    for i in range(3):
        fm = [_w(net.KernelPredictFlow[i]), _w(net.KernelPredictFlowMask[i])]
        if i == 2:
            fm.append(_w(net.KernelOutBias[i]))
        net.register_buffer(f"hz{i}", _pad8(torch.cat(fm)).contiguous(memory_format=torch.channels_last),
                            persistent=False)
    hk = torch.cat([_w(net.KernelOutWeight[2]), _w(net.KernelOutAlpha[2]), _w(net.KernelOutBeta[2]),
                    _w(net.KernelOutkernelx[2]), _w(net.KernelOutkernely[2])])
    net.register_buffer("hk2", _pad8(hk).contiguous(memory_format=torch.channels_last), persistent=False)
    c = net.dim
    for j, aff in enumerate(net.AFFs):
        w = _w(aff.conv[0])
        for k, (a, b) in enumerate(((0, c), (c, 3 * c), (3 * c, 7 * c))):
            aff.register_buffer(f"w{k}", w[:, a:b].contiguous(memory_format=torch.channels_last), persistent=False)


def _herm_cols(z, W):
    """Make columns 0 and W/2 (W even) of a half spectrum z [B, C, H, W/2+1] Hermitian along H, in place:
    z[k] <- (z[k] + conj(z[-k])) / 2. A C2R of the result is then defined, and equals irfft2_herm of dbis (C2C along H,
    the imaginary parts of those columns dropped, C2R along W): Re(ifft(z)) = ifft of the Hermitian part of z."""
    r = torch.view_as_real(z)
    cols = [0, W // 2] if W % 2 == 0 else [0]
    for j in cols:
        a = r[:, :, :, j]                                                   # [B, C, H, 2]
        f = torch.roll(torch.flip(a, [2]), 1, 2)                           # f[k] = a[-k mod H]
        a.copy_(torch.stack([(a[..., 0] + f[..., 0]) * 0.5, (a[..., 1] - f[..., 1]) * 0.5], -1))
    return z


use_triton_spec = True
half_fft = os.environ.get("DBISF_HALF_FFT", "1") != "0"     # float16 cuFFT on power-of-2 maps (256 px windows)


def _pow2(n):
    return n & (n - 1) == 0


def res_block(blk, x):
    """ResBlock: main(x) + x + frequency branch; x float16 (or float32) channels_last. FFTs in float32 on NCHW maps."""
    H, W = x.shape[-2:]
    if half_fft and use_triton_spec and x.dtype == torch.float16 and _pow2(H) and _pow2(W) and H * W <= 65536:
        # cuFFT in float16 (power-of-2 sizes, at most 256 x 256: the windows of the tiled row). Scales keep every
        # float16 map away from overflow and from the subnormal range: the input times a = (HW)^(-3/8) (DC at most
        # 1024 x the mean feature), the MLP on the orthonormal spectrum s Y (s = (HW)^(-1/2), input scale s / a), its
        # output times s / a, an unnormalised inverse, times a. With f positively homogeneous:
        # a * IDFT((s / a) f(s Y)) = s^2 IDFT(f(Y)) = IDFT(f(Y)) / HW, the dbis branch.
        s = (H * W) ** -0.5
        a = s ** 0.75
        y = torch.fft.rfft2((x * a).contiguous())                          # complex32 [B, C, H, W/2+1]
        z = torch.view_as_complex(FK.spec_mlp(torch.view_as_real(y), blk.w1, blk.w2, s / a, W, s / a))
        sp = torch.fft.irfft2(z, s=(H, W), norm="forward")
        return blk.main(x) + x + sp * a
    y = torch.fft.rfft2(x.to(torch.float32, memory_format=torch.contiguous_format))   # [B, C, H, W/2+1], unnormalised
    B, Cc, Hf, Wf = y.shape
    s = (H * W) ** -0.5
    if use_triton_spec:
        z = torch.view_as_complex(FK.spec_mlp(torch.view_as_real(y), blk.w1, blk.w2, s, W))   # Hermitian columns too
    else:
        v = (torch.cat([y.real, y.imag], 1) * s).to(x.dtype).reshape(B, 2 * Cc, Hf * Wf)
        v = torch.matmul(blk.w2, F.relu(torch.matmul(blk.w1, v)))
        yr, yi = (v.float() * s).reshape(B, 2 * Cc, Hf, Wf).chunk(2, 1)
        z = _herm_cols(torch.complex(yr, yi), W)
    sp = torch.fft.irfft2(z, s=(H, W), norm="forward")                      # = irfft2(branch(rfft2(x))) of dbis
    return blk.main(x) + x + sp.to(x.dtype)


def stage(st, x):
    for blk in st.layers:
        x = res_block(blk, x)
    return x


def up(x, f):
    return F.interpolate(x, scale_factor=f)


def aff(m, a, b, c, level):
    """AFF level 0 (at 1/1): inputs res1 (1/1), res2 (1/2), z (1/4); level 1 (at 1/2): res1, res2, z."""
    if level == 0:
        t = F.conv2d(a, m.w0) + up(F.conv2d(b, m.w1), 2) + up(F.conv2d(c, m.w2), 4)
    else:
        t = F.conv2d(F.interpolate(a, scale_factor=0.5), m.w0) + F.conv2d(b, m.w1) + up(F.conv2d(c, m.w2), 2)
    return m.conv[1](F.relu(t))


def scale(net, i, z, flow_prev, img=None):
    """Decoder scale i: flow + mask, warped features (and at i = 2 the filtered image)."""
    hz = F.conv2d(z, getattr(net, f"hz{i}"), padding=1)
    flow = hz[:, :2].float()
    if flow_prev is not None:
        flow = flow + F.interpolate(flow_prev, scale_factor=2, mode="bilinear", align_corners=True) * 2
    flow = flow.contiguous()
    mask = torch.sigmoid(hz[:, 2:3].float())
    zc = torch.cat([z, FK.warp_blend(z, flow, mask)], 1)
    if img is None:
        return zc, flow
    im = FK.warp_blend(img, flow, mask)                                    # float32 image
    p = net.kernel_pad
    src = F.pad(im, (p, p, p, p), mode="replicate")
    heads = F.conv2d(zc, net.hk2, padding=1)
    return FK.misc_filter(src, heads, hz[:, 3:6])


def net_forward(net, x):
    """x [B, 3, H, W] float32, H, W multiples of 4 -> float32 output."""
    x16 = x.to(net.fast_dtype).contiguous(memory_format=torch.channels_last)
    x_2 = F.interpolate(x16, scale_factor=0.5)
    x_4 = F.interpolate(x_2, scale_factor=0.5)
    fe = net.feat_extract
    z2 = net.SCM2(x_2)
    z4 = net.SCM1(x_4)
    res1 = stage(net.Encoder[0], fe[0](x16))
    res2 = stage(net.Encoder[1], net.FAM2(fe[1](res1), z2))
    z = stage(net.Encoder[2], net.FAM1(fe[2](res2), z4))
    r2 = aff(net.AFFs[1], res1, res2, z, 1)
    r1 = aff(net.AFFs[0], res1, res2, z, 0)
    z = stage(net.Decoder[0], z)
    z, flow = scale(net, 0, z, None)
    z = stage(net.Decoder[1], net.Convs[0](torch.cat([fe[3](z), r2], 1)))
    z, flow = scale(net, 1, z, flow)
    z = stage(net.Decoder[2], net.Convs[1](torch.cat([fe[4](z), r1], 1)))
    return scale(net, 2, z, flow, img=x.float().contiguous())

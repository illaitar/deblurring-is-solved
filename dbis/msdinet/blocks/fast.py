"""The inference path of dbisf-MSDI-Net (MSDINet(fast=True)): the network of dbis with the same weights, computed in
float16 where float16 holds and with fewer kernels.

- Precision: the degradation encoder (net_prior) runs in float32. Its residual blocks have no normalisation and their
  activations reach 1e16 before the final instance norm brings them back (on GoPro frames), so float16 overflows there;
  this is why the authors' code under fp16 autocast gives 5.5 dB. It works on the 256x256 resized frame (or on each
  256 px tile), so float32 costs little. Everything else runs in `dtype` (float16 by default) in channels_last, with the
  weights cast once (prepare); the final residual is added to the float32 input. Autocast around the call is switched
  off inside, so an outer fp16 autocast cannot pull the encoder into float16.
- SPADE1 (degradation injection): the 1x1 conv over [x, nearest_up(latent)] is split by input and the latent part is
  applied at the latent's own resolution before the nearest upsampling (both linear, nearest copies values: the same
  function); mlp_gamma and mlp_beta are one conv with both outputs and the 1 of (1 + gamma) is folded into its bias.
- conv_4 of every UNetConvBlock (in the checkpoint, unused by the authors' forward) is not built (net.py drops its keys
  on load).
"""
import torch
import torch.nn.functional as F

DT = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


@torch.no_grad()
def prepare(net, dtype=torch.float16, prior="fp32", up=None):
    """Cast the weights once: net_prior to `prior`, prior_upsampling to `up` (default: dtype), everything else to dtype,
    all in channels_last; make the merged SPADE weights (non-persistent buffers)."""
    up = dtype if up is None else DT.get(up, up)
    prior = DT.get(prior, prior)
    for blk in net.ad1_list:
        n = blk.norm_0
        c = blk.conv_0.in_channels
        w0 = n.mlp_shared[0].weight
        n.register_buffer("fx_w", w0[:, :c].clone(), persistent=False)
        n.register_buffer("fs_w", w0[:, c:].clone(), persistent=False)
        n.register_buffer("fs_b", n.mlp_shared[0].bias.clone(), persistent=False)
        n.register_buffer("gb_w", torch.cat([n.mlp_gamma.weight, n.mlp_beta.weight]).clone(), persistent=False)
        n.register_buffer("gb_b", torch.cat([n.mlp_gamma.bias + 1, n.mlp_beta.bias]).clone(), persistent=False)
    net.to(dtype=dtype, memory_format=torch.channels_last)
    net.net_prior.to(dtype=prior)
    net.prior_upsampling.to(dtype=up)
    net._fast_dt, net._prior_dt, net._up_dt = dtype, prior, up
    net._prepared = True


def spade_block(blk, x, seg):
    """SPADEResnetBlock1: x + conv_0(leaky_relu(x * (1 + gamma) + beta)), gamma and beta from [x, latent]."""
    n = blk.norm_0
    s = F.interpolate(F.conv2d(seg, n.fs_w, n.fs_b), size=x.shape[2:], mode="nearest")
    a = F.leaky_relu(F.conv2d(x, n.fx_w) + s, 0.2)
    a = F.leaky_relu(n.mlp_shared[2](a), 0.2)
    a = F.leaky_relu(n.mlp_shared[4](a), 0.2)
    g, b = F.conv2d(a, n.gb_w, n.gb_b, padding=1).chunk(2, 1)
    return x + blk.conv_0(F.leaky_relu(x * g + b, 0.2))


def net(m, image):
    """MSDINet.net (the authors' msdi_net.forward()[-1]) on a float32 input whose sides are multiples of 16."""
    with torch.autocast(image.device.type, enabled=False):
        dt = m._fast_dt
        z = m.net_prior(image.to(m._prior_dt).contiguous(memory_format=torch.channels_last))
        latents = [t.to(dt) for t in m.prior_upsampling(z.to(m._up_dt))]
        xh = image.to(dt).contiguous(memory_format=torch.channels_last)
        x1 = m.conv_01(xh)
        encs = []
        for i, down in enumerate(m.down_path_1):
            if i + 1 < m.depth:
                x1, x1_up = down(x1)
                encs.append(x1_up)
            else:
                x1 = down(x1)
        decs = []
        for i, up in enumerate(m.up_path_1):
            t = m.skip_conv_1[i](encs[-i - 1])
            t = m.skip_conv_3[i](spade_block(m.ad1_list[-1 - i], t, latents[-1 - i]))
            x1 = up(x1, t)
            decs.append(x1)
        sam_feature, _ = m.sam12(x1, xh)
        x2 = m.cat12(torch.cat([m.conv_02(xh), sam_feature], dim=1))
        blocks = []
        for i, down in enumerate(m.down_path_2):
            if i + 1 < m.depth:
                x2, x2_up = down(x2, encs[i], decs[-i - 1])
                blocks.append(x2_up)
            else:
                x2 = down(x2)
        for i, up in enumerate(m.up_path_2):
            t = m.skip_conv_2[i](blocks[-i - 1])
            t = m.skip_conv_6[i](m.skip_conv_5[i](m.skip_conv_4[i](t)))
            x2 = up(x2, t)
        return m.last(x2).float() + image

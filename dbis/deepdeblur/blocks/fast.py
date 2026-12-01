"""The inference path of dbisf-DeepDeblur (DeepDeblur(fast=True)): the same network and state dict as dbis-DeepDeblur,
run in float16 channels_last with the weights prepared once.

What it changes against the dbis forward (net.py):
  * every conv in float16 channels_last on weights cast once per device (non-persistent buffers, prepare());
  * the first conv of each ResBlock is cuDNN's fused conv + bias + ReLU (torch.cudnn_convolution_relu): one kernel
    instead of conv, bias and ReLU; the second conv runs without bias and its bias is added with the residual in one
    elementwise op (fused by torch.compile; cuDNN's own bias path costs a third of the conv at 1280x720);
  * the input pyramid stays float32 (outside autocast); the coarse scales' tail outputs are used only for the up path,
    as in dbis; the finest output is returned as float32.
All of it is algebraically the dbis forward; only float16 rounding differs.
"""
import torch
import torch.nn.functional as F

CL = torch.channels_last


def _cl(t, dtype):
    return t.detach().to(dtype).contiguous(memory_format=CL)


def prepare(net, dtype=torch.float16):
    """Cast the weights of net (a DeepDeblur) once into dtype channels_last buffers (not in the state dict).
    Also sets torch.backends.cudnn.benchmark_limit = 0 (process-wide, speed only): with cudnn.benchmark on, cuDNN then
    times every engine instead of the first 10; for the 5x5 64 -> 64 convs at 1280x720 that finds a 15 % faster one."""
    torch.backends.cudnn.benchmark_limit = 0
    dev = next(net.parameters()).device
    for s, body in enumerate(net.body_models):
        seq = body.body
        convs = [seq[0]] + [m for blk in seq[1:-1] for m in (blk.body[0], blk.body[2])] + [seq[-1]]
        for i, c in enumerate(convs):
            net.register_buffer(f"_fw{s}_{i}", _cl(c.weight, dtype).to(dev), persistent=False)
            net.register_buffer(f"_fb{s}_{i}", c.bias.detach().to(dtype).to(dev).contiguous(), persistent=False)
        if s > 0:
            c = net.conv_end_models[s].uppath[0]
            net.register_buffer(f"_ew{s}", _cl(c.weight, dtype).to(dev), persistent=False)
            net.register_buffer(f"_eb{s}", c.bias.detach().to(dtype).to(dev).contiguous(), persistent=False)
    net._fast_dtype = dtype
    net._fast_ready = (dev, dtype)


def _scale(net, s, x, n_blocks, pad):
    g = lambda i: (getattr(net, f"_fw{s}_{i}"), getattr(net, f"_fb{s}_{i}"))  # noqa: E731
    w, b = g(0)
    f = F.conv2d(x, w, b, padding=pad)
    for k in range(n_blocks):
        w1, b1 = g(1 + 2 * k)
        w2, b2 = g(2 + 2 * k)
        t = torch.cudnn_convolution_relu(f, w1, b1, (1, 1), (pad, pad), (1, 1), 1)
        f = F.conv2d(t, w2, None, padding=pad) + b2.view(1, -1, 1, 1) + f
    w, b = g(1 + 2 * n_blocks)
    return F.conv2d(f, w, b, padding=pad)


def forward(net, x):
    """x [B, 3, H, W] in [0, 1] -> float32 output, as DeepDeblur.forward."""
    h, w = x.shape[-2:]
    dt = net._fast_dtype
    n_blocks = len(net.body_models[0].body) - 2
    pad = net.body_models[0].body[0].padding[0]
    with torch.autocast(x.device.type, enabled=False):
        pyr = net._pyramid(net._pad_input(x.float()))
    inp = pyr[-1].to(dt).contiguous(memory_format=CL)
    out = None
    for s in range(net.n_scales - 1, -1, -1):
        out = _scale(net, s, inp, n_blocks, pad)
        if s > 0:
            up = F.pixel_shuffle(F.conv2d(out, getattr(net, f"_ew{s}"), getattr(net, f"_eb{s}"), padding=pad), 2)
            inp = torch.cat((pyr[s - 1].to(dt), up.to(dt)), 1).contiguous(memory_format=CL)
    y = out.float() + net.mean
    return (y / net.rgb_range)[..., :h, :w]

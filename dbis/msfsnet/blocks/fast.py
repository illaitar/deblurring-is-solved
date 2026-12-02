"""dbisf path of MSFS-Net (MSFSNet(fast=True)): the same weights, prepared once per precision, inference only.

- BatchNorm of the octave blocks folded into their convolutions (exact algebra); the three 1x1 convolutions that read
  the input of an octave block (high branch, low branch before its 2x2 average pool, shortcut) merged into one
  (a 1x1 convolution commutes with the average pool); the two low-resolution 3x3 convolutions of the middle octave
  convolution merged into one over the concatenated input.
- channels_last float16 weights and activations; the residual streams keep the precision of the authors' fp16
  autocast run (the decoder streams start from the float32 adaptive mixup and stay float32 there).
- TLC window mean (MSFS-Net-Local): the k x k box mean of the authors' cumulative sums as two band-matrix products
  (rows, then columns) on the channels-last map, evaluated only at the valid window positions; the channel attention
  MLP runs there and its result is replicate-indexed back to the full map (the authors pad the mean the same way).
- unused parts left out: the training heads, Encoder[0] (its output is overwritten), the high / low outputs of the
  octave blocks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CL = torch.channels_last


@torch.library.custom_op("dbisf_msfsnet::conv_relu", mutates_args=())
def _conv_relu(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad: int) -> torch.Tensor:
    return torch.cudnn_convolution_relu(x, w, b, (1, 1), (pad, pad), (1, 1), 1)


@_conv_relu.register_fake
def _(x, w, b, pad):
    k = w.shape[-1]
    return x.new_empty((x.shape[0], w.shape[0], x.shape[2] + 2 * pad - k + 1, x.shape[3] + 2 * pad - k + 1)
                       ).contiguous(memory_format=CL)


def conv_relu(x, w, b, pad=1):
    """relu(conv(x, w) + b): one cuDNN kernel (bias and ReLU in its epilogue) for float16 channels_last inputs on the
    GPU; the bias is added before the float16 rounding, so the result is a little closer to float32 than the
    authors' conv -> bias -> ReLU."""
    if x.is_cuda and x.dtype == torch.float16:
        return _conv_relu(x.contiguous(memory_format=CL), w, b, pad)
    return F.relu(F.conv2d(x, w, b, padding=pad))


def _bn(bn):
    s = bn.weight.double() / torch.sqrt(bn.running_var.double() + bn.eps)
    return s, bn.bias.double() - bn.running_mean.double() * s


def _up(t, like):
    """nearest 2x upsampling; the authors' octave conv pads one zero column when the widths differ."""
    u = F.interpolate(t, scale_factor=2.0, mode="nearest")
    if u.shape[-1] != like.shape[-1]:
        u = F.pad(u, (0, 1))
    return u


class _W(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dt = dtype

    def put(self, name, t):
        t = t.detach().to(self.dt)
        t = t.contiguous(memory_format=CL) if t.dim() == 4 else t.contiguous()
        self.register_buffer(name, t, persistent=False)


class FastOct(_W):
    def __init__(self, ob, dtype):
        super().__init__(dtype)
        o1, o2, o3 = ob.oct1, ob.oct2, ob.oct3
        sh, th = _bn(o1.bn_h)
        sl, tl = _bn(o1.bn_l)
        self.h1 = o1.conv.conv_h2h.out_channels
        self.l1 = o1.conv.conv_h2l.out_channels
        w = torch.cat([o1.conv.conv_h2h.weight.double() * sh[:, None, None, None],
                       o1.conv.conv_h2l.weight.double() * sl[:, None, None, None], ob.conv.weight.double()])
        self.put("w1", w)
        self.put("b1", torch.cat([th, tl, ob.conv.bias.double()]))
        sh, th = _bn(o2.bn_h)
        sl, tl = _bn(o2.bn_l)
        self.put("w2h", o2.conv.conv_h2h.weight.double() * sh[:, None, None, None])
        self.put("w2lh", o2.conv.conv_l2h.weight.double() * sh[:, None, None, None])
        self.put("b2h", th)
        self.put("w2l", torch.cat([o2.conv.conv_h2l.weight.double(), o2.conv.conv_l2l.weight.double()], 1)
                 * sl[:, None, None, None])
        self.put("b2l", tl)
        s, t = _bn(o3.bn_h)
        self.put("w3h", o3.conv.conv_h2h.weight.double() * s[:, None, None, None])
        self.put("w3l", o3.conv.conv_l2h.weight.double() * s[:, None, None, None])
        self.put("b3", t)

    def forward(self, x):
        y = F.conv2d(x, self.w1, self.b1)
        a, b = self.h1, self.h1 + self.l1
        h = F.relu(y[:, :a])
        lo = F.relu(F.avg_pool2d(y[:, a:b], 2, 2))
        res = y[:, b:]
        h2 = F.relu(F.conv2d(h, self.w2h, self.b2h, padding=1) + _up(F.conv2d(lo, self.w2lh, padding=1), h))
        l2 = conv_relu(torch.cat([F.avg_pool2d(h, 2, 2), lo], 1), self.w2l, self.b2l)
        return res + F.relu(F.conv2d(h2, self.w3h, self.b3) + _up(F.conv2d(l2, self.w3l), h2))


class FastRes(_W):
    def __init__(self, rb, dtype):
        super().__init__(dtype)
        c1, c2 = rb.main[0].main[0], rb.main[1].main[0]
        self.put("w1", c1.weight)
        self.put("b1", c1.bias)
        self.put("w2", c2.weight)
        self.put("b2", c2.bias)

    def forward(self, x):
        return F.conv2d(conv_relu(x, self.w1, self.b1), self.w2, self.b2, padding=1) + x


def window_sum_valid(r, k):
    """[B, C, H, W] (channels_last) -> (s, scale): s [B, H2, W2, C] = 2**-14 x the sum over every k1 x k2 window at its
    valid positions (two band-matrix products with entries 2**-7, float32 accumulation, no overflow in float16),
    scale = 2**14 / (k1 k2), so that the window mean is s * scale; k1 = min(H, k), k2 = min(W, k)."""
    B, C, H, W = r.shape
    k1, k2 = min(H, k), min(W, k)
    H2, W2 = H - k1 + 1, W - k2 + 1
    dev, dt = r.device, r.dtype
    i = torch.arange(H2, device=dev)[:, None]
    j = torch.arange(H, device=dev)[None]
    ah = ((j >= i) & (j < i + k1)).to(dt) * 2 ** -7                         # [H2, H]
    i = torch.arange(W2, device=dev)[:, None]
    j = torch.arange(W, device=dev)[None]
    aw = ((j >= i) & (j < i + k2)).to(dt) * 2 ** -7                         # [W2, W]
    xv = r.permute(0, 2, 3, 1).reshape(B, H, W * C)
    s = torch.bmm(ah.expand(B, H2, H), xv).reshape(B * H2, W, C)            # [B*H2, W, C]
    s = torch.bmm(aw.expand(B * H2, W2, W), s)                              # [B*H2, W2, C]
    return s.reshape(B, H2, W2, C), 2.0 ** 14 / (k1 * k2)


class FastRCAB(_W):
    def __init__(self, rc, dtype, window=None):
        super().__init__(dtype)
        c1, c2 = rc.body[0], rc.body[2]
        du = rc.body[3].conv_du
        self.window = window
        self.put("w1", c1.weight)
        self.put("b1", c1.bias)
        self.put("w2", c2.weight)
        self.put("b2", c2.bias)
        d1 = du[0].weight[:, :, 0, 0].double()
        self.put("d1", d1)
        # the window mean of r = conv2 + b2 is (window mean of conv2) + b2: b2 goes into the MLP's first bias
        self.put("e1", du[0].bias.double() + d1 @ c2.bias.double())
        self.put("d2", du[2].weight[:, :, 0, 0])
        self.put("e2", du[2].bias)

    def att(self, c):
        """channel attention of r = c + b2, from c = conv2 without its bias."""
        if self.window is None:
            m = c.mean((2, 3))                                                  # [B, C]
            a = torch.sigmoid(F.linear(F.relu(F.linear(m, self.d1, self.e1)), self.d2, self.e2))
            return a[:, :, None, None]
        B, C, H, W = c.shape
        s, scale = window_sum_valid(c, self.window)                             # [B, H2, W2, C]
        H2, W2 = s.shape[1:3]
        a = torch.sigmoid(F.linear(F.relu(F.linear(s, self.d1 * scale, self.e1)), self.d2, self.e2))
        ih = (torch.arange(H, device=c.device) - (H - H2) // 2).clamp(0, H2 - 1)
        iw = (torch.arange(W, device=c.device) - (W - W2) // 2).clamp(0, W2 - 1)
        return a[:, ih][:, :, iw].permute(0, 3, 1, 2)                          # [B, C, H, W], channels_last strides

    def forward(self, x):
        """x: the residual stream (float16, or float32 in the decoders as in the authors' autocast run)."""
        xi = x if x.dtype == self.dt else x.to(self.dt)
        c = F.conv2d(conv_relu(xi, self.w1, self.b1), self.w2, None, padding=1)
        return (c + self.b2[:, None, None]) * self.att(c) + x


class FastNet(_W):
    """The forward of MSFSNet for one precision (float16: the authors' fp16 autocast run; float32)."""

    def __init__(self, net, dtype, stream32=False):
        super().__init__(dtype)
        from .rcab import WindowMean
        self.stream32 = stream32 and dtype != torch.float32
        self.put("w0", net.conv.main[0].weight)
        self.put("b0", net.conv.main[0].bias)
        self.oct = nn.ModuleList([FastOct(o, dtype) for o in net.octblock])
        self.put("wd1", net.Encoder[1].dual_module[0][0].weight)
        self.put("wd3", net.Encoder[3].dual_module[0][0].weight)
        self.enc2 = nn.ModuleList([FastRes(r, dtype) for r in net.Encoder[2].layers])

        def win(rc):
            p = rc.body[3].avg_pool
            return p.k if isinstance(p, WindowMean) else None
        self.latent = nn.ModuleList([FastRCAB(r, dtype, win(r)) for r in net.latent])
        self.dec = nn.ModuleList([nn.ModuleList([FastRCAB(r, dtype, win(r)) for r in d.layers]) for d in net.Decoder])
        for i, d in enumerate(net.Decoder):
            self.put(f"wu{i}", d.up[0].weight)
            self.put(f"bu{i}", d.up[0].bias)
        self.register_buffer("m1", net.mix1.w.detach().float().clone(), persistent=False)
        self.register_buffer("m2", net.mix2.w.detach().float().clone(), persistent=False)
        self.put("wt", net.tail_.weight)
        self.put("bt", net.tail_.bias)

    def decoder(self, i, skip, y, m):
        f = torch.sigmoid(m)
        if self.stream32:
            x = torch.cat([skip.float(), skip * f + y * (1 - f)], 1).contiguous(memory_format=CL)
        else:
            x = torch.cat([skip, (skip * f + y * (1 - f)).to(self.dt)], 1)
        for rc in self.dec[i]:
            x = rc(x)
        u = F.conv2d(x.to(self.dt), getattr(self, f"wu{i}"), getattr(self, f"bu{i}"), padding=1)
        return F.pixel_shuffle(u, 2)

    def forward(self, blur):
        with torch.autocast(blur.device.type, enabled=False):
            x = blur.to(self.dt).contiguous(memory_format=CL)
            x = F.relu(F.conv2d(x, self.w0, self.b0, padding=1))
            x_1 = self.oct[0](x)
            down_1 = F.leaky_relu(F.conv2d(x_1, self.wd1, None, 2, 1), 0.2)
            t = self.oct[1](down_1)
            for rb in self.enc2:
                t = rb(t)
            down_2 = F.leaky_relu(F.conv2d(t, self.wd3, None, 2, 1), 0.2)
            lat = self.oct[2](down_2)
            for rc in self.latent:
                lat = rc(lat)
            y_4 = self.oct[3](lat)
            up1 = self.decoder(0, down_2, y_4, self.m1)
            y_2 = self.oct[4](up1)
            up2 = self.decoder(1, down_1, y_2, self.m2)
            y_1 = self.oct[5](up2)
            return blur + F.conv2d(y_1, self.wt, self.bt).float()

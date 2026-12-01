"""Small blocks of DGUNet (the authors' Deblurring/DGUNet.py), same names and weight names: conv helpers, ResBlock (the
learned degradation operators phi / phi^T of the gradient descent module), CAB + CALayer, SAM and mergeblock
(the subspace projection of the inter-stage features)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias, stride=stride)


def default_conv(in_channels, out_channels, kernel_size, stride=1, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias)


IMG_CH = 8               # dbisf: the image path carries 8 channels (RGB + 5 zeros), cuDNN's NHWC kernels want 8 | C


class PadConv(nn.Conv2d):
    """dbisf: a conv run with zero-padded copies of its weights (w8, b8): input and / or output channels padded to
    IMG_CH, so the zero channels of the image path stay exactly zero. Same parameters and keys as nn.Conv2d."""

    def forward(self, x):
        return F.conv2d(x, self.w8, self.b8, self.stride, self.padding)


@torch.no_grad()
def pad_conv(m, cin=None, cout=None, w=None, b=None):
    """Turn the nn.Conv2d m into a PadConv: input channels padded to cin, output channels to cout (zeros)."""
    w = m.weight if w is None else w
    b = m.bias if b is None else b
    if cin:
        w = F.pad(w, (0, 0, 0, 0, 0, cin - w.shape[1]))
    if cout:
        w = F.pad(w, (0, 0, 0, 0, 0, 0, 0, cout - w.shape[0]))
        b = F.pad(b, (0, cout - b.shape[0])) if b is not None else None
    m.register_buffer("w8", w.contiguous(), persistent=False)
    m.register_buffer("b8", None if b is None else b.contiguous(), persistent=False)
    m.__class__ = PadConv
    return m


class ResBlock(nn.Module):
    """conv(n, 64) - PReLU - conv(64, n) + x. The authors' default `act=nn.PReLU()` is one module shared by every
    ResBlock; here the network passes its own shared PReLU (see net.py), so the weights keep the same keys."""

    def __init__(self, conv, n_feats, kernel_size, act, bias=True):
        super().__init__()
        self.body = nn.Sequential(conv(n_feats, 64, kernel_size, bias=bias), act, conv(64, n_feats, kernel_size, bias=bias))

    fast = False         # dbisf: the residual out of place, so a float32 image path stays float32 under autocast

    def fast_setup(self):
        if not self.fast:
            pad_conv(self.body[0], cin=IMG_CH)
            pad_conv(self.body[2], cout=IMG_CH)
            self.fast = True

    def forward(self, x):
        if self.fast:
            return self.body(x) + x
        res = self.body(x)
        res += x
        return res


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
            nn.Sigmoid())

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class CAB(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, bias, act):
        super().__init__()
        self.CA = CALayer(n_feat, reduction, bias=bias)
        self.body = nn.Sequential(conv(n_feat, n_feat, kernel_size, bias=bias), act,
                                  conv(n_feat, n_feat, kernel_size, bias=bias))

    def forward(self, x):
        res = self.CA(self.body(x))
        res += x
        return res


class SAM(nn.Module):
    def __init__(self, n_feat, kernel_size, bias):
        super().__init__()
        self.conv1 = conv(n_feat, n_feat, kernel_size, bias=bias)
        self.conv2 = conv(n_feat, 3, kernel_size, bias=bias)

    fast = False         # dbisf: conv1 and conv2 (both 1x1 on x) as one conv, the image part padded to IMG_CH

    @torch.no_grad()
    def fast_setup(self):
        w2 = F.pad(self.conv2.weight, (0, 0, 0, 0, 0, 0, 0, IMG_CH - self.conv2.weight.shape[0]))
        self.register_buffer("w12", torch.cat([self.conv1.weight, w2]), persistent=False)
        b = [self.conv1.bias, self.conv2.bias]
        b12 = torch.cat([b[0], F.pad(b[1], (0, IMG_CH - b[1].shape[0]))]) if b[0] is not None else None
        self.register_buffer("b12", b12, persistent=False)
        self.fast = True

    def forward(self, x, x_img):
        if self.fast:
            y = F.conv2d(x, self.w12, self.b12, padding=self.conv1.padding)
            n = x.shape[1]
            return y[:, :n] + x, y[:, n:] + x_img
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img
        return x1 + x, img


class mergeblock(nn.Module):          # noqa: N801 (the authors' name, kept for the weight keys)
    def __init__(self, n_feat, kernel_size, bias, subspace_dim=16):
        super().__init__()
        self.conv_block = conv(n_feat * 2, n_feat, kernel_size, bias=bias)
        self.num_subspace = subspace_dim
        self.subnet = conv(n_feat * 2, self.num_subspace, kernel_size, bias=bias)

    fast = False

    def _fast(self, x, bridge):
        """dbisf: the subspace projection in float32 outside autocast (in float16 the products of V's entries, each
        about 1 / (H W) after the L1 normalisation, underflow and the 16 x 16 matrix turns singular: the NaN of the
        authors' code in fp16). Channels-last maps are (B, H W, C) row-major, so the projection needs no permute copies:
        P b = V (V^T V)^-1 (V^T b), the 16 x C product first (the authors' order is (V^T V)^-1 V^T, a 16 x HW map)."""
        b_, c_, h_, w_ = bridge.shape
        s = self.subnet(torch.cat([x, bridge], 1))
        with torch.autocast(x.device.type, enabled=False):
            v = s.float().permute(0, 2, 3, 1).reshape(b_, h_ * w_, self.num_subspace)          # V: (B, HW, 16)
            v = v / (1e-6 + v.abs().sum(1, keepdim=True))
            vt = v.transpose(1, 2)
            br = bridge.float().permute(0, 2, 3, 1).reshape(b_, h_ * w_, c_)                   # (B, HW, C)
            pf = torch.inverse(vt @ v) @ (vt @ br)
            proj = (v @ pf).view(b_, h_, w_, c_).permute(0, 3, 1, 2)
        out = self.conv_block(torch.cat([x, proj.to(x.dtype)], 1))
        return out + x

    def forward(self, x, bridge):
        if self.fast:
            return self._fast(x, bridge)
        out = torch.cat([x, bridge], 1)
        b_, c_, h_, w_ = bridge.shape
        V_t = self.subnet(out).view(b_, self.num_subspace, h_ * w_)
        V_t = V_t / (1e-6 + torch.abs(V_t).sum(axis=2, keepdims=True))
        V = V_t.permute(0, 2, 1)
        mat = torch.matmul(V_t, V)
        mat_inv = torch.inverse(mat.float()).to(mat.dtype)       # linalg.inv has no fp16 kernel (no-op in fp32)
        project_mat = torch.matmul(mat_inv, V_t)
        bridge_ = bridge.view(b_, c_, h_ * w_)
        project_feature = torch.matmul(project_mat, bridge_.permute(0, 2, 1))
        bridge = torch.matmul(V, project_feature).permute(0, 2, 1).view(b_, c_, h_, w_)
        out = self.conv_block(torch.cat([x, bridge], 1))
        return out + x

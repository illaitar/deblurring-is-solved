"""TensorFlow / Keras operations of SIUN in plain PyTorch: Conv2D with 'same' padding, Conv2DTranspose(5, 2, 'same'),
tf.depth_to_space(2) and one level of skimage.transform.pyramid_gaussian(downscale=2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def tf_same_pad(x, k, s):
    """TensorFlow 'SAME' padding for a k x k conv with stride s (the odd pixel at the bottom / right)."""
    pads = []
    for n in (x.shape[-1], x.shape[-2]):
        total = max(k - s, 0) if n % s == 0 else max(k - n % s, 0)
        pads += [total // 2, total - total // 2]
    return F.pad(x, pads)


class TFConv(nn.Conv2d):
    """keras Conv2D(padding='same')."""

    def forward(self, x):
        return super().forward(tf_same_pad(x, self.kernel_size[0], self.stride[0]))


class TFDeconv(nn.ConvTranspose2d):
    """keras Conv2DTranspose(kernel 5, strides 2, 'same'): output 2H x 2W. TF crops the full (2H + 3) result by 1 at the
    top / left and by 2 at the bottom / right."""

    def __init__(self, cin, cout):
        super().__init__(cin, cout, 5, 2, 0)

    def forward(self, x):
        h, w = x.shape[-2:]
        return super().forward(x)[..., 1:1 + 2 * h, 1:1 + 2 * w]


def depth_to_space(x, r=2):
    """tf.depth_to_space (NHWC): output channel c of block (i, j) is input channel (i * r + j) * C + c."""
    b, c, h, w = x.shape
    return x.view(b, r, r, c // (r * r), h, w).permute(0, 3, 4, 1, 5, 2).reshape(b, c // (r * r), r * h, r * w)


def gauss_reduce(x):
    """One level of skimage.transform.pyramid_gaussian(downscale=2) for even H, W: gaussian_filter (sigma 2/3,
    truncate 4, 7 taps, scipy 'reflect' = symmetric with the edge sample repeated), then the order-1 resize to half
    size, which for even sizes is the mean of each 2 x 2 block."""
    sigma = 2.0 * 2 / 6.0
    r = int(4.0 * sigma + 0.5)
    t = torch.arange(-r, r + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).to(device=x.device, dtype=x.dtype)
    c = x.shape[1]

    def sym(v, dim):
        n = v.shape[dim]
        idx = torch.cat([torch.arange(r - 1, -1, -1), torch.arange(n), torch.arange(n - 1, n - 1 - r, -1)]).to(v.device)
        return v.index_select(dim, idx)

    v = sym(sym(x, 2), 3)
    v = F.conv2d(v, k.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous(), groups=c)
    v = F.conv2d(v, k.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous(), groups=c)
    return F.avg_pool2d(v, 2)

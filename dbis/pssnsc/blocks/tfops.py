"""TensorFlow 1.x operations the authors' graph uses: 'SAME' padding of a strided conv and legacy bilinear resize."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def tf_same_pad(x, k, s):
    """TensorFlow 'SAME' padding for a k x k conv with stride s (the extra row / column at the bottom / right)."""
    pads = []
    for n in (x.shape[-1], x.shape[-2]):
        total = max(k - s, 0) if n % s == 0 else max(k - n % s, 0)
        pads += [total // 2, total - total // 2]
    return F.pad(x, pads)


def tf_resize_bilinear(x, oh, ow):
    """tf.image.resize_images(method=BILINEAR) of TF 1.x: align_corners=False, half_pixel_centers=False
    (source = dst * in / out, the upper neighbour clamped to the border)."""
    ih, iw = x.shape[-2:]
    if (ih, iw) == (oh, ow):
        return x

    def axis(n_in, n_out):
        src = torch.arange(n_out, dtype=torch.float32, device=x.device) * (n_in / n_out)
        lo = torch.floor(src).long()
        return lo, torch.clamp(lo + 1, max=n_in - 1), (src - lo).to(x.dtype)
    ylo, yhi, ly = axis(ih, oh)
    xlo, xhi, lx = axis(iw, ow)
    top_l, top_r = x[..., ylo, :][..., xlo], x[..., ylo, :][..., xhi]
    bot_l, bot_r = x[..., yhi, :][..., xlo], x[..., yhi, :][..., xhi]
    top = top_l + (top_r - top_l) * lx
    bot = bot_l + (bot_r - bot_l) * lx
    return top + (bot - top) * ly.view(-1, 1)


class Conv(nn.Conv2d):
    """slim.conv2d with TF 'SAME' padding."""

    def forward(self, x):
        return super().forward(tf_same_pad(x, self.kernel_size[0], self.stride[0]))

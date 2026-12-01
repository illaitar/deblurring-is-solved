"""2-D rotary position embedding of LightningDiT (models/pos_embed.py: VisionRotaryEmbeddingFast) with the authors'
training-free resolution rule (_compute_freqs_for_hw: linear rescaling up to 2x the training grid, spacing >= 1 and the
1e-7 positional perturbation beyond it)."""
import torch
import torch.nn as nn


def rotate_half(x):
    x = x.unflatten(-1, (-1, 2))
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _grid(fh, fw):
    """(h, d) and (w, d) frequencies -> (h * w, 2 d), h first (broadcat of the authors)."""
    h, w = fh.shape[0], fw.shape[0]
    return torch.cat([fh[:, None, :].expand(h, w, -1), fw[None, :, :].expand(h, w, -1)], dim=-1)


class VisionRotaryEmbeddingFast(nn.Module):
    def __init__(self, dim, pt_seq_len=16, theta=10000):
        super().__init__()
        self.dim, self.pt_seq_len, self.theta = dim, pt_seq_len, theta
        n = pt_seq_len * pt_seq_len
        self.register_buffer("freqs_cos", torch.zeros(n, 2 * dim))     # in the checkpoint
        self.register_buffer("freqs_sin", torch.zeros(n, 2 * dim))

    def base_freqs(self):
        d = self.dim
        return 1. / (self.theta ** (torch.arange(0, d, 2)[:(d // 2)].float() / d))

    def freqs_for_hw(self, h, w):
        """(cos, sin) [h * w, 2 dim] for a grid that is not the training one (authors' _compute_freqs_for_hw)."""
        device = self.freqs_cos.device
        base = self.base_freqs().to(device).double()
        th = torch.arange(h, device=device, dtype=torch.float64)
        tw = torch.arange(w, device=device, dtype=torch.float64)
        p = self.pt_seq_len
        if h > p * 2 or w > p * 2:
            th = th * max(1.0, h / p * 0.5)
            tw = tw * max(1.0, w / p * 0.5)
            safety = p * 20.0
            out = []
            for t in (th, tw):
                if t.max() > safety:
                    m = t > safety
                    n = int(m.sum().item())
                    t = t.clone()
                    t[m] = torch.linspace(safety - n * 0.1, safety - 0.1, n, device=device, dtype=t.dtype)
                out.append(torch.clamp(t, min=0.0))
            th, tw = out
        else:
            th = torch.clamp(th / h * p, min=0.0, max=p * 1.1)
            tw = torch.clamp(tw / w * p, min=0.0, max=p * 1.1)
        fh = torch.einsum("i, f -> i f", th, base).repeat_interleave(2, dim=-1)
        fw = torch.einsum("i, f -> i f", tw, base).repeat_interleave(2, dim=-1)
        freqs = _grid(fh, fw)
        cos = freqs.cos().view(h * w, -1).float()
        sin = freqs.sin().view(h * w, -1).float()
        hi = torch.arange(h, device=cos.device, dtype=cos.dtype)
        wi = torch.arange(w, device=cos.device, dtype=cos.dtype)
        hg, wg = torch.meshgrid(hi, wi, indexing="ij")
        pert = ((hg * w + wg).flatten() % 10000) * 1e-7
        cos = cos + pert.unsqueeze(1) * cos.std(dim=0, keepdim=True)
        sin = sin + pert.unsqueeze(1) * sin.std(dim=0, keepdim=True)
        return torch.nan_to_num(cos, nan=0.0), torch.nan_to_num(sin, nan=0.0)

    def for_hw(self, h, w):
        if h * w == self.freqs_cos.shape[0]:
            return self.freqs_cos, self.freqs_sin
        return self.freqs_for_hw(h, w)


def apply_rope(t, cos, sin):
    t = t.to(cos.dtype)
    r = t * cos + rotate_half(t) * sin
    return torch.where(torch.isnan(r) | torch.isinf(r), torch.zeros_like(r), r)

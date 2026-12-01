"""Flow-guided sparse window attention (FGSW_MSA), the flow-guided attention block (FGAB) and a stack of them (FGABs),
as mmedit/models/backbones/sr_backbones/FGST_util.py of VR-Baseline, with einops/einsum written as reshape/matmul."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ResidualBlockNoBN, _grid, flow_warp, make_layer


class FeedForward(nn.Module):
    def __init__(self, dim, num_resblocks):
        super().__init__()
        self.net = nn.Sequential(make_layer(ResidualBlockNoBN, num_resblocks, mid_channels=dim))

    def forward(self, x):
        return self.net(x)


def _nearest(k, flow, grid, h, w):
    vgrid = grid + flow.permute(0, 2, 3, 1)
    vx = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vy = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(k.float(), torch.stack((vx, vy), dim=3), mode="nearest")


class FGSW_MSA(nn.Module):  # noqa: N801  (the authors' name, kept for the weights)
    def __init__(self, dim, window_size=(3, 3, 3), dim_head=32, heads=2, shift=False):
        super().__init__()
        self.dim, self.heads, self.scale = dim, heads, dim_head ** -0.5
        self.window_size, self.shift = window_size, shift
        inner = dim_head * heads
        self.static_a = nn.Parameter(torch.empty(1, heads, window_size[1] * window_size[2],
                                                 window_size[0] * window_size[1] * window_size[2]))
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Conv2d(dim, inner, 3, 1, 1, bias=False)
        self.to_kv = nn.Conv2d(dim, inner * 2, 3, 1, 1, bias=False)
        self.to_out = nn.Conv2d(inner, dim, 3, 1, 1, bias=False)

    def forward(self, q_inp, k_inp, flow):
        """q_inp (n, 1, c, h, w), k_inp (n, 3, c, h, w), flow [forward or None, backward or None] (n, 2, h, w)."""
        b, f_q, c, h, w = q_inp.shape
        _, hb, wb = self.window_size
        flow_f, flow_b = flow
        if self.shift:
            q_inp, k_inp = (torch.roll(t, shifts=(-hb // 2, -wb // 2), dims=(-2, -1)) for t in (q_inp, k_inp))
            if flow_f is not None:
                flow_f = torch.roll(flow_f, shifts=(-hb // 2, -wb // 2), dims=(-2, -1))
            if flow_b is not None:
                flow_b = torch.roll(flow_b, shifts=(-hb // 2, -wb // 2), dims=(-2, -1))
        k_f, k_r, k_b = k_inp[:, 0], k_inp[:, 1], k_inp[:, 2]
        grid = _grid(h, w, k_f)
        if flow_f is not None:
            k_f = _nearest(k_f, flow_f, grid, h, w)
        if flow_b is not None:
            k_b = _nearest(k_b, flow_b, grid, h, w)
        k_inp = torch.stack([k_f, k_r, k_b], dim=1)
        q = self.norm_q(q_inp.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        kv = self.norm_kv(k_inp.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        q = self.to_q(q.flatten(0, 1))
        k, v = self.to_kv(kv.flatten(0, 1)).chunk(2, dim=1)
        nh, nw = h // hb, w // wb

        def windows(t):        # (b f) c (h p1) (w p2) -> (b h w) heads (f p1 p2) d
            f = t.shape[0] // b
            ch = t.shape[1]
            t = t.reshape(b, f, ch, nh, hb, nw, wb).permute(0, 3, 5, 1, 4, 6, 2).reshape(b * nh * nw, f * hb * wb, ch)
            return t.reshape(t.shape[0], t.shape[1], self.heads, ch // self.heads).permute(0, 2, 1, 3)

        q, k, v = windows(q), windows(k), windows(v)
        q = q * self.scale
        attn = (torch.matmul(q, k.transpose(-1, -2)) + self.static_a).softmax(dim=-1)
        out = torch.matmul(attn, v)                                  # (b h w) heads (p1 p2) d
        n_, hd, nq, d = out.shape
        out = out.permute(0, 2, 1, 3).reshape(n_, nq, hd * d)
        out = out.reshape(b, nh, nw, 1, hb, wb, hd * d).permute(0, 3, 6, 1, 4, 2, 5).reshape(b, hd * d, h, w)
        out = self.to_out(out).view(b, f_q, c, h, w)
        if self.shift:
            out = torch.roll(out, shifts=(hb // 2, wb // 2), dims=(-2, -1))
        return out

    sdpa = False                       # dbisf: scaled_dot_product_attention (set by FGST(sdpa=True))
    triton = False                     # dbisf: the attention as one Triton kernel (blocks/winattn.py, FGST(triton=True))

    def step(self, q_inp, k_f, k_r, k_b, flow_f, flow_b, has_f, has_b):
        """dbisf: forward() for one frame with tensors only (no None): q_inp (n, c, h, w); k_f / k_b are sampled along
        flow_f / flow_b where has_f / has_b (0-dim bool tensors) are true and taken as they are otherwise (the authors'
        first and last frames). The same values as forward() (the selection is exact)."""
        b, c, h, w = q_inp.shape
        _, hb, wb = self.window_size
        if self.shift:
            q_inp, k_f, k_r, k_b, flow_f, flow_b = (torch.roll(t, shifts=(-hb // 2, -wb // 2), dims=(-2, -1))
                                                    for t in (q_inp, k_f, k_r, k_b, flow_f, flow_b))
        grid = _grid(h, w, flow_f)
        k_f = torch.where(has_f, _nearest(k_f, flow_f, grid, h, w).to(k_f.dtype), k_f)
        k_b = torch.where(has_b, _nearest(k_b, flow_b, grid, h, w).to(k_b.dtype), k_b)
        q = self.norm_q(q_inp.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        kv = self.norm_kv(torch.stack([k_f, k_r, k_b], dim=1).permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        q = self.to_q(q)
        if self.triton and b == 1 and (hb, wb) == (3, 3) and q.is_cuda:
            from .winattn import window_attention
            out = window_attention(q, self.to_kv(kv.flatten(0, 1)), self.static_a[0].float(), self.scale, self.heads)
            out = self.to_out(out)
            if self.shift:
                out = torch.roll(out, shifts=(hb // 2, wb // 2), dims=(-2, -1))
            return out
        k, v = self.to_kv(kv.flatten(0, 1)).chunk(2, dim=1)
        nh, nw = h // hb, w // wb

        def windows(t):
            f = t.shape[0] // b
            ch = t.shape[1]
            t = t.reshape(b, f, ch, nh, hb, nw, wb).permute(0, 3, 5, 1, 4, 6, 2).reshape(b * nh * nw, f * hb * wb, ch)
            return t.reshape(t.shape[0], t.shape[1], self.heads, ch // self.heads).permute(0, 2, 1, 3)

        q, k, v = windows(q), windows(k), windows(v)
        if self.sdpa:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.static_a.to(q.dtype), scale=self.scale)
        else:
            attn = (torch.matmul(q * self.scale, k.transpose(-1, -2)) + self.static_a).softmax(dim=-1)
            out = torch.matmul(attn, v)
        n_, hd, nq, d = out.shape
        out = out.permute(0, 2, 1, 3).reshape(n_, nq, hd * d)
        out = out.reshape(b, nh, nw, hb, wb, hd * d).permute(0, 5, 1, 3, 2, 4).reshape(b, hd * d, h, w)
        out = self.to_out(out)
        if self.shift:
            out = torch.roll(out, shifts=(hb // 2, wb // 2), dims=(-2, -1))
        return out


class FGAB(nn.Module):
    """One recurrent pass over the frames: query = conv(warped previous output, frame), keys = the frame and its two
    neighbours sampled along the flows."""

    def __init__(self, q_dim, emb_dim, window_size=(3, 3, 3), dim_head=32, heads=2, num_resblocks=5, shift=False):
        super().__init__()
        self.window_size, self.heads, self.embed_dim, self.q_dim, self.shift = window_size, heads, emb_dim, q_dim, shift
        self.attn = FGSW_MSA(q_dim, window_size, dim_head, heads, shift=shift)
        self.feed_forward = FeedForward(q_dim, num_resblocks)
        self.conv = nn.Conv2d(q_dim + emb_dim, q_dim, 3, 1, 1, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x, flows_forward, flows_backward):
        t = len(x)
        n, _, h, w = x[0].shape
        outs = []
        embedding = flows_forward[0].new_zeros(n, self.embed_dim, h, w)
        for i in range(t):
            flow_f = flow_b = None
            if i > 0:
                flow_f = flows_forward[i - 1]
                embedding = flow_warp(embedding, flow_f.permute(0, 2, 3, 1))
                k_f = x[i - 1]
            else:
                k_f = x[i]
            if i < t - 1:
                flow_b = flows_backward[i]
                k_b = x[i + 1]
            else:
                k_b = x[i]
            cur = x[i]
            q_inp = self.lrelu(self.conv(torch.cat((embedding, cur), dim=1))).unsqueeze(1)
            k_inp = torch.stack([k_f, cur, k_b], dim=1)
            out = self.attn(q_inp, k_inp, [flow_f, flow_b]) + q_inp
            out = out.squeeze(1)
            out = self.feed_forward(out) + out
            embedding = out
            outs.append(out)
        return outs

    def step(self, emb, flow_f, k_f, cur, k_b, flow_b, has_f, has_b):
        """dbisf: one frame of forward(). emb = the previous output (zeros at the first frame: warping zeros gives
        zeros, as the authors' unwarped zero embedding), flow_f warps it and k_f, flow_b warps k_b; has_f / has_b say
        whether k_f / k_b are neighbours (see FGSW_MSA.step). Works for both directions (the caller passes the flows)."""
        embedding = flow_warp(emb, flow_f.permute(0, 2, 3, 1))
        q_inp = self.lrelu(self.conv(torch.cat((embedding.to(cur.dtype), cur), dim=1)))
        out = self.attn.step(q_inp, k_f, cur, k_b, flow_f, flow_b, has_f, has_b) + q_inp
        return self.feed_forward(out) + out


class FGABs(nn.Module):
    def __init__(self, q_dim, emb_dim, window_size=(3, 3, 3), heads=4, dim_head=32, num_resblocks=5, num_FGAB=1,  # noqa: N803
                 reverse=(False,), shift=(False,)):
        super().__init__()
        # the authors pass the whole `shift` list to every FGAB (a non-empty list is truthy): all layers shift iff any
        self.layers = nn.ModuleList([FGAB(q_dim, emb_dim, window_size, dim_head, heads, num_resblocks,
                                          shift=bool(shift)) for _ in range(num_FGAB)])
        self.reverse = reverse

    def forward(self, video, flows_forward, flows_backward):
        for layer, rev in zip(self.layers, self.reverse):
            if not rev:
                video = layer(video, flows_forward, flows_backward)
            else:
                video = layer(video[::-1], flows_backward[::-1], flows_forward[::-1])[::-1]
        return video

"""dbisf: Stoformer's test-time window attention (the mean over all win**2 shifts of the window grid) in one pass.

At test time every block of the authors' code runs its window attention 64 times, once for each shift (ho, wo) of the
8 x 8 window grid (torch.roll, and a mask that adds -100 to the keys the roll brought in from the opposite border),
and averages the 64 outputs. For a query p the 64 shifts give the 64 windows w of 8 x 8 that contain p, taken
cyclically over the frame. The relative position bias of a key k depends only on k - p, so with
e_pk = exp(q_p . k_k * scale + bias(k - p) - 100 [k wrapped] - m_p) (m_p any constant of p) and Z_w(p) = sum of e_pk
over k in w,

    out_p = 1/64 sum_w sum_{k in w} e_pk v_k / Z_w(p) = sum_k e_pk c_pk v_k,   c_pk = 1/64 sum_{w contains p and k} 1/Z_w(p)

k runs over the 15 x 15 neighbourhood of p. The Z_w are the 8 x 8 box sums of the 15 x 15 map e_p (64 windows) and
c_p is the "full" box sum of the 8 x 8 map 1/Z (each key gets the windows that hold it): two cumulative 8-tap sums
each way. The output projection is linear with weights that sum to 1 over the shifts, so it is applied once to the
mean. This is the authors' function up to float rounding. (The -100 is not a cut: at the 1/16 bottleneck the scores
across the border are large enough for those keys to carry weight, 0.4 of the output there if they are dropped.)

Layout: queries in 8 x 8 blocks; the keys of a block are the 22 x 22 region around it (block + 7 px each side,
circular padding). Scores of the 64 queries against the 484 keys are one batched matmul; each query
takes its 225 neighbours from them, and the 225 weights go back into the 484 layout for the matmul with the values.
"""
import torch
import torch.nn.functional as F

_TABLES = {}
_DEBUG = []          # tests: append a sentinel to record the smallest window sum of every call (eager only)


def _tables(win, device):
    """(qsel [n, 1], kidx [n, R*R], inv [n, P*P], rel [R*R]) for n = win*win queries of a block, R = 2 win - 1 offsets,
    P = win + R - 1 region size: kidx = region index of each neighbour, inv = neighbour index of each region key
    (R*R = none), rel = the authors' relative_position_index of each neighbour offset."""
    key = (win, str(device))
    t = _TABLES.get(key)
    if t is None:
        R, P, n = 2 * win - 1, 3 * win - 2, win * win
        i, d = torch.arange(win), torch.arange(R)
        qy, qx = (a.reshape(-1) for a in torch.meshgrid(i, i, indexing="ij"))
        dy, dx = (a.reshape(-1) for a in torch.meshgrid(d, d, indexing="ij"))
        kidx = (qy[:, None] + dy[None]) * P + qx[:, None] + dx[None]
        inv = torch.full((n, P * P), R * R, dtype=torch.long)
        inv.scatter_(1, kidx, torch.arange(R * R).expand(n, -1).contiguous())
        rel = (2 * win - 2 - dy) * R + (2 * win - 2 - dx)      # (query - key + win - 1) per axis, the authors' index
        t = tuple(a.to(device) for a in (torch.arange(n)[:, None], kidx, inv, rel))
        if not torch.compiler.is_compiling():    # made inside a compiled graph they would be graph outputs
            _TABLES[key] = t                      # (overwritten by the next CUDA-graph replay): constants there
    return t


def _valid(nb, win, size, device):
    """[nb, win, R] bool: the neighbour at offset (d - win + 1) of query row i of block b lies inside the frame."""
    R = 2 * win - 1
    r = (torch.arange(nb, device=device)[:, None, None] * win + torch.arange(win, device=device)[None, :, None]
         + torch.arange(R, device=device)[None, None, :] - (win - 1))
    return (r >= 0) & (r < size)


def _widx(win, device):
    """[n windows, n keys]: the neighbour index (of R x R) of key (i, j) of the window that starts at offset (a, b)."""
    key = ("w", win, str(device))
    t = _TABLES.get(key)
    if t is None:
        R, i = 2 * win - 1, torch.arange(win)
        a, b = (x.reshape(-1) for x in torch.meshgrid(i, i, indexing="ij"))
        t = ((a[:, None] + a[None]) * R + b[:, None] + b[None]).to(device)
        if not torch.compiler.is_compiling():
            _TABLES[key] = t
    return t


def sto_attention(q, k, v, bias_table, win, heads, exact=False):
    """q (already scaled), k, v: [B, H, W, C] (H, W multiples of win) -> the mean over all win**2 grid shifts of the
    windowed softmax(q k^T + bias) v, [B, H*W, C] (before the output projection). exact: a softmax per window (for
    maps whose scores spread too far for one exponential per neighbour in float32)."""
    B, H, W, C = q.shape
    h, d = heads, C // heads
    nby, nbx, n = H // win, W // win, win * win
    R, P = 2 * win - 1, 3 * win - 2
    qsel, kidx, inv, rel = _tables(win, q.device)
    qb = q.reshape(B, nby, win, nbx, win, h, d).permute(0, 1, 3, 5, 2, 4, 6).reshape(B, nby, nbx, h, n, d)

    def region(t):                    # circular padding: the authors' roll brings the opposite border into a window
        t = torch.cat([t[:, H - win + 1:], t, t[:, :win - 1]], 1)
        t = torch.cat([t[:, :, W - win + 1:], t, t[:, :, :win - 1]], 2).unfold(1, P, win).unfold(2, P, win)
        return t.reshape(B, nby, nbx, h, d, P * P)                   # [B, nby, nbx, h, d, 484]

    s = torch.matmul(qb, region(k))                                   # [B, nby, nbx, h, n, 484]
    s = s[..., qsel, kidx].float()                                    # [B, nby, nbx, h, n, 225]
    s = s + bias_table[rel].t().float()[:, None, :]                   # [h, 1, 225]
    vy, vx = _valid(nby, win, H, q.device), _valid(nbx, win, W, q.device)
    ok = (vy[:, None, :, None, :, None] & vx[None, :, None, :, None, :]).reshape(nby, nbx, 1, n, R * R)
    s = s - (~ok).float() * 100.0                                     # the authors' mask: -100 across the border
    s2 = s.view(*s.shape[:-1], R, R)
    if exact:                         # every window its own softmax (its own max): 64 x 64 terms per query
        widx = _widx(win, q.device)                                   # [64 windows, 64 keys] -> neighbour index
        p = torch.softmax(s[..., widx], -1) / n                       # [..., n, 64, 64]
        wq = torch.zeros_like(s).scatter_add_(-1, widx.reshape(-1).expand(*s.shape[:-1], -1), p.flatten(-2))
    else:
        # one exponential per neighbour, referred to the middle of the largest and the smallest window maximum:
        # no window sum under- or overflows in float32 while the window maxima of a query lie within ~170 of
        # each other (the 1/16 bottleneck, where they do not, runs exact)
        wmax = s2.unfold(-1, win, 1).amax(-1).unfold(-2, win, 1).amax(-1).flatten(-2)    # [..., 64]
        ref = 0.5 * (wmax.amax(-1, keepdim=True) + wmax.amin(-1, keepdim=True))
        if _DEBUG:
            _DEBUG.append(float((wmax.amax(-1) - wmax.amin(-1)).max()))
        e2 = torch.exp(s - ref).view_as(s2)
        z = e2.unfold(-1, win, 1).sum(-1).unfold(-2, win, 1).sum(-1)  # [..., win, win]: the windows holding p
        rz = 1.0 / (z * n)
        c = F.pad(rz, (win - 1,) * 4).unfold(-1, win, 1).sum(-1).unfold(-2, win, 1).sum(-1)   # [..., R, R]
        wq = (e2 * c).flatten(-2)
    wgt = F.pad(wq, (0, 1))[..., qsel, inv]                           # [B, nby, nbx, h, n, 484]
    vr = region(v).transpose(-1, -2)                                  # [B, nby, nbx, h, 484, d]
    o = torch.matmul(wgt.to(vr.dtype), vr)
    o = o.reshape(B, nby, nbx, h, win, win, d).permute(0, 1, 4, 2, 5, 3, 6)
    return o.reshape(B, H * W, C)

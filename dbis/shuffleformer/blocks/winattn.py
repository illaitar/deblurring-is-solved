"""Window attention on gathered tokens, one Triton kernel (dbisf): for every window of 64 tokens (listed by `idx`, any
order: the shuffled windows of every copy, or the plain windows of a local block) and every head, load q, k, v of its
tokens straight from the (tokens, 3C) projection, softmax(q k^T + bias) v in float32, and store the result at the rows
`dst` (each copy's tokens back in place). This replaces the gather of q, k, v for every copy, the attention call with
its expanded bias and the inverse gather. The q scale is folded into the projection. torch.library op
dbis_shuffleformer::win_attn, so torch.compile and CUDA graphs keep it as one call."""
import torch
import triton
import triton.language as tl


@triton.jit
def _win_attn_kernel(qkv_ptr, idx_ptr, dst_ptr, bias_ptr, out_ptr, S, C, scale,
                     N: tl.constexpr, D: tl.constexpr, F32: tl.constexpr, ACC: tl.constexpr):
    w = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    p = tl.arange(0, N)
    d = tl.arange(0, D)
    src = tl.load(idx_ptr + w * N + p).to(tl.int64)
    base = qkv_ptr + src[:, None] * S + h * D + d[None, :]
    q = tl.load(base)
    k = tl.load(base + C)
    v = tl.load(base + 2 * C)
    if F32:
        s = tl.dot(q, tl.trans(k), input_precision="ieee")
    else:
        s = tl.dot(q, tl.trans(k))
    s += tl.load(bias_ptr + h * N * N + p[:, None] * N + p[None, :])
    m = tl.max(s, 1)
    e = tl.exp(s - m[:, None])
    l = tl.sum(e, 1)
    if F32:
        o = tl.dot(e, v, input_precision="ieee")
    else:
        o = tl.dot(e.to(v.dtype), v)
    o = o / l[:, None]
    dst = tl.load(dst_ptr + w * N + p).to(tl.int64)
    if ACC:
        tl.atomic_add(out_ptr + dst[:, None] * C + h * D + d[None, :], o * scale, sem="relaxed")
    else:
        tl.store(out_ptr + dst[:, None] * C + h * D + d[None, :], o.to(out_ptr.dtype.element_ty))


@torch.library.custom_op("dbis_shuffleformer::win_attn", mutates_args=())
def win_attn(qkv: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor, bias: torch.Tensor, heads: int,
             rows: int, acc: float = 0.0) -> torch.Tensor:
    """qkv (T, 3C) contiguous; idx, dst (W * N,) int32 (N = window tokens); bias (heads, N, N) float32 ->
    out (rows, C), out[dst[w * N + i]] = attention of token i of window w (dtype of qkv). acc > 0: out is float32 and
    acc * every result is added (atomically) to its row instead (the mean over copies when rows are shared)."""
    T, C3 = qkv.shape
    C = C3 // 3
    n = bias.shape[-1]
    if acc:
        out = torch.zeros(rows, C, dtype=torch.float32, device=qkv.device)
    else:
        out = torch.empty(rows, C, dtype=qkv.dtype, device=qkv.device)
    nw = idx.numel() // n
    _win_attn_kernel[(nw, heads)](qkv, idx, dst, bias, out, C3, C, acc, N=n, D=C // heads,
                                  F32=qkv.dtype == torch.float32, ACC=bool(acc), num_warps=4, num_stages=1)
    return out


@win_attn.register_fake
def _(qkv, idx, dst, bias, heads, rows, acc=0.0):
    return qkv.new_empty(rows, qkv.shape[1] // 3, dtype=torch.float32 if acc else qkv.dtype)

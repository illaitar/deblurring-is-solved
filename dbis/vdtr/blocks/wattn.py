"""Self-attention inside small windows (VDTR: 16 tokens, 8 heads of 32) as one Triton kernel for dbisf-VDTR.

FlashAttention works on blocks of 128 queries, so a 16-token window leaves most of each block empty (the local
attention took 21 of 47 ms per 720p frame). Here one program takes 4 windows (64 tokens) and one head straight from
the packed q k v of the in_proj linear layer (N*L, 3C), computes the 64 x 64 scores with tensor cores, masks the pairs
of different windows, softmax in float32, and writes the output in the (N*L, C) layout the out_proj layer reads (no
transposes). Float16 only; other dtypes go to scaled_dot_product_attention (fast.py)."""
import math
import os

import torch

FULL = os.environ.get("DBISF_VDTR_WFULL", "1") == "1"      # temporal attention (80 keys) with _wfull_kernel too

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
    OK = True
except Exception:  # noqa: BLE001
    OK = False

if OK:
    @triton.jit
    def _wattn_kernel(QKV, O, n_tok, scale, L: tl.constexpr, C: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
        pid = tl.program_id(0)
        h = tl.program_id(1)
        r = tl.arange(0, R)
        rows = pid * R + r
        valid = rows < n_tok
        dd = tl.arange(0, D)
        base = rows[:, None] * (3 * C) + h * D + dd[None, :]
        q = tl.load(QKV + base, mask=valid[:, None], other=0.0)
        k = tl.load(QKV + base + C, mask=valid[:, None], other=0.0)
        v = tl.load(QKV + base + 2 * C, mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        w = r // L
        s = tl.where(w[:, None] == w[None, :], s, float("-inf"))
        m = tl.max(s, 1)
        p = tl.exp(s - m[:, None])
        den = tl.sum(p, 1)
        o = tl.dot(p.to(v.dtype), v) / den[:, None]
        tl.store(O + rows[:, None] * C + h * D + dd[None, :], o.to(O.dtype.element_ty), mask=valid[:, None])

    @triton_op("dbisf_vdtr::wattn", mutates_args={})
    def wattn(qkv: torch.Tensor, L: int, heads: int) -> torch.Tensor:
        """qkv (N*L, 3C) float16, windows of L consecutive tokens -> attention output (N*L, C)."""
        n_tok, c3 = qkv.shape
        C = c3 // 3
        D = C // heads
        R = max(64, L)
        o = torch.empty((n_tok, C), device=qkv.device, dtype=qkv.dtype)
        grid = (triton.cdiv(n_tok, R), heads)
        wrap_triton(_wattn_kernel)[grid](qkv, o, n_tok, 1.0 / math.sqrt(D), L, C, D, R)
        return o


if OK:
    @triton.jit
    def _wfull_kernel(Q, K, V, O, sq, sk, so, scale, Lq: tl.constexpr, Lk: tl.constexpr, D: tl.constexpr,
                      RQ: tl.constexpr, RK: tl.constexpr):
        w = tl.program_id(0)
        h = tl.program_id(1)
        iq = tl.arange(0, RQ)
        ik = tl.arange(0, RK)
        dd = tl.arange(0, D)
        mq = iq < Lq
        mk = ik < Lk
        q = tl.load(Q + (w * Lq + iq)[:, None] * sq + h * D + dd[None, :], mask=mq[:, None], other=0.0)
        k = tl.load(K + (w * Lk + ik)[:, None] * sk + h * D + dd[None, :], mask=mk[:, None], other=0.0)
        v = tl.load(V + (w * Lk + ik)[:, None] * sk + h * D + dd[None, :], mask=mk[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(mk[None, :], s, float("-inf"))
        m = tl.max(s, 1)
        p = tl.exp(s - m[:, None])
        den = tl.sum(p, 1)
        o = tl.dot(p.to(v.dtype), v) / den[:, None]
        tl.store(O + (w * Lq + iq)[:, None] * so + h * D + dd[None, :], o.to(O.dtype.element_ty), mask=mq[:, None])

    @triton_op("dbisf_vdtr::wfull", mutates_args={})
    def wfull(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, Lq: int, Lk: int, heads: int) -> torch.Tensor:
        """Attention of every query of a window to every key of the same window (one window and head per program):
        q (N*Lq, C), k and v (N*Lk, C) float16 with unit stride along C (row strides free) -> (N*Lq, C)."""
        n, C = q.shape
        D = C // heads
        RQ, RK = max(16, triton.next_power_of_2(Lq)), max(16, triton.next_power_of_2(Lk))
        o = torch.empty((n, C), device=q.device, dtype=q.dtype)
        wrap_triton(_wfull_kernel)[(n // Lq, heads)](q, k, v, o, q.stride(0), k.stride(0), C, 1.0 / math.sqrt(D),
                                                     Lq, Lk, D, RQ, RK, num_warps=8 if RQ * RK >= 128 * 128 else 4)
        return o


def full_usable(C, heads, dtype, device):
    return (OK and FULL and device.type == "cuda" and dtype == torch.float16 and C % heads == 0
            and C // heads in (16, 32, 64, 128))


def usable(L, C, heads, dtype, device):
    D = C // heads
    return (OK and device.type == "cuda" and dtype == torch.float16 and 64 % L == 0 and D in (16, 32, 64, 128)
            and C % heads == 0)

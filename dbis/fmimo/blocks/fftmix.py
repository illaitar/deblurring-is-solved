"""The FFT branch of the Res-FFT-ReLU block for dbisf (blocks/fast.py): rfft2 -> complex channel matmul -> ReLU on the
real and imaginary parts -> complex channel matmul -> irfft2, as one torch custom op (opaque to torch.compile).

The two complex matmuls and the ReLU run in one Triton kernel (_spec_mlp) directly on cuFFT's interleaved output
[B, C, H, W/2+1, 2]: a block of BP pixels of all C channels is loaded once, mixed twice on tensor cores (float16
operands, float32 accumulation; the hidden channels in chunks of KC so that C = 128 fits in registers) and written
once, where the authors' code needs a permute copy, two complex GEMMs (CUDA cores: no tensor cores for complex
float32), four element-wise passes for the complex ReLU and a second permute.

The FFTs run in float32 (cuFFT half only takes power-of-two sizes), both unnormalised, and the kernel multiplies the
spectrum by 1/N as it loads it, where the authors divide the irfft by N: the branch (linear, ReLU, linear, no bias) is
positively homogeneous, so moving the 1/N in front is the same function, it costs no extra pass (torch's norm= is a
separate scaling kernel), and every scaled coefficient is at most the largest input value in magnitude, so the float16
operands of the kernel cannot overflow. Without Triton (or on the
CPU) the op runs the same arithmetic in torch (float32 complex).
"""
import torch

try:
    import triton
    import triton.language as tl
    AVAILABLE = True
except Exception:          # noqa: BLE001
    AVAILABLE = False

if AVAILABLE:
    @triton.autotune(configs=[triton.Config({"BP": bp, "KC": kc}, num_warps=nw, num_stages=1)
                              for bp in (16, 32, 64) for kc in (32, 64, 128) for nw in (4, 8)],
                     key=["C"], prune_configs_by={"early_config_prune": lambda cfgs, nargs, **kw: [
                         c for c in cfgs if c.kwargs["KC"] <= {**nargs, **kw}["C"]]})
    @triton.jit
    def _spec_mlp(v_ptr, o_ptr, w1r, w1i, w2r, w2i, P, scale, C: tl.constexpr, KC: tl.constexpr, BP: tl.constexpr):
        pid, b = tl.program_id(0), tl.program_id(1)
        c = tl.arange(0, C)
        base = b.to(tl.int64) * C * P * 2
        q = pid * (2 * BP) + tl.arange(0, 2 * BP)             # float offsets of BP complex values, contiguous
        off = base + c[:, None].to(tl.int64) * P * 2 + q[None, :]
        mask = (q < 2 * P)[None, :]
        re, im = tl.split(tl.reshape(tl.load(v_ptr + off, mask=mask, other=0.), (C, BP, 2)))
        re, im = (re * scale).to(tl.float16), (im * scale).to(tl.float16)
        yr = tl.zeros((C, BP), dtype=tl.float32)
        yi = tl.zeros((C, BP), dtype=tl.float32)
        k = tl.arange(0, KC)
        for k0 in tl.static_range(0, C, KC):
            w1o = (k0 + k)[:, None] * C + c[None, :]           # rows k0.. of W1^T [Cout, Cin]
            ar, ai = tl.load(w1r + w1o), tl.load(w1i + w1o)
            hr = tl.maximum(tl.dot(ar, re) - tl.dot(ai, im), 0.).to(tl.float16)
            hi = tl.maximum(tl.dot(ai, re) + tl.dot(ar, im), 0.).to(tl.float16)
            w2o = c[:, None] * C + (k0 + k)[None, :]           # columns k0.. of W2^T
            br, bi = tl.load(w2r + w2o), tl.load(w2i + w2o)
            yr += tl.dot(br, hr) - tl.dot(bi, hi)
            yi += tl.dot(bi, hr) + tl.dot(br, hi)
        tl.store(o_ptr + off, tl.reshape(tl.join(yr, yi), (C, 2 * BP)), mask=mask)


def _mix_torch(v, w1r, w1i, w2r, w2i):
    """Reference arithmetic (weights given transposed, [Cout, Cin]) on v [B, C, H, Wf, 2] float32."""
    w1r, w1i, w2r, w2i = (w.to(v.dtype) for w in (w1r, w1i, w2r, w2i))
    z = torch.view_as_complex(v).permute(0, 2, 3, 1)
    y = z @ torch.complex(w1r, w1i).t()
    y = torch.complex(torch.relu(y.real), torch.relu(y.imag))
    y = y @ torch.complex(w2r, w2i).t()
    return torch.view_as_real(y.permute(0, 3, 1, 2).contiguous())


@torch.library.custom_op("dbisf_fmimo::fft_branch", mutates_args=())
def fft_branch(x: torch.Tensor, w1r: torch.Tensor, w1i: torch.Tensor, w2r: torch.Tensor,
               w2i: torch.Tensor) -> torch.Tensor:
    """x [B, C, H, W] float32 -> the FFT branch output [B, C, H, W] float32, contiguous. The weights are the authors'
    complex_weight{1,2}_{real,imag} transposed ([Cout, Cin]), float16, contiguous."""
    b, c, h, w = x.shape
    v = torch.view_as_real(torch.fft.rfft2(x.contiguous()))                  # unnormalised; 1/N in the kernel
    if AVAILABLE and x.is_cuda and c in (32, 64, 128):
        out = torch.empty_like(v)
        p = h * (w // 2 + 1)
        _spec_mlp[lambda m: (triton.cdiv(p, m["BP"]), b)](v, out, w1r, w1i, w2r, w2i, p, 1.0 / (h * w), C=c)
    else:
        out = _mix_torch(v / (h * w), w1r, w1i, w2r, w2i)
    return torch.fft.irfft2(torch.view_as_complex(out), s=(h, w), norm="forward")       # no scaling


@fft_branch.register_fake
def _(x, w1r, w1i, w2r, w2i):
    return torch.empty(x.shape, dtype=torch.float32, device=x.device)

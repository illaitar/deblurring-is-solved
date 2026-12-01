"""dbisf: the spectral branch's two 1x1 convs (with the ReLU between them) as one Triton kernel on the complex spectrum.

spec_mlp(v, w1, w2, s): v float32 [B, C, N, 2] (the real view of the unnormalised rfft2 output, N = H (W/2+1)),
w1, w2 float16 [2C, 2C] in the authors' (re_0..re_C-1, im_0..im_C-1) channel order -> float32 [B, C, N, 2]:
    out = s * w2 @ relu(w1 @ (s * [re; im]))     (float16 operands, float32 accumulation)
With s = 1 / sqrt(HW) and an unnormalised inverse (irfft2 norm="forward") this is the authors' branch (rfft2 and irfft2
with norm="backward"), since the branch is positively homogeneous: out = branch(spectrum) / HW. The values in float16
are those of the orthonormal spectrum (the size of the features); torch's own normalisation would cost two more
passes over the spectrum.
The torch path (cat of real and imaginary parts, two matmuls, the complex tensor back) writes and reads the spectrum
four more times; the kernel reads it once and writes it once. Registered as a custom op so torch.compile keeps it."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:            # pragma: no cover
    triton = None


if triton is not None:
    @triton.jit
    def _spec_mlp_kernel(v_ptr, w1_ptr, w2_ptr, o_ptr, N, scale, C: tl.constexpr, BN: tl.constexpr):
        """One program: BN frequencies (rows) x C channels of batch item b; real and imaginary parts as two strided
        loads (the second hits the cache lines of the first)."""
        pid, b = tl.program_id(0), tl.program_id(1)
        c = tl.arange(0, C)
        n = pid * BN + tl.arange(0, BN)
        off = b * C * N * 2 + c[None, :] * (N * 2) + n[:, None] * 2
        mask = (n < N)[:, None]
        re = (tl.load(v_ptr + off, mask=mask, other=0.0) * scale).to(tl.float16)        # [BN, C]
        im = (tl.load(v_ptr + off + 1, mask=mask, other=0.0) * scale).to(tl.float16)
        r2 = tl.arange(0, 2 * C)
        w1rT = tl.load(w1_ptr + r2[None, :] * (2 * C) + c[:, None])                      # [C, 2C] = w1[:, :C]^T
        w1iT = tl.load(w1_ptr + r2[None, :] * (2 * C) + C + c[:, None])                  # w1[:, C:]^T
        h = tl.dot(re, w1rT) + tl.dot(im, w1iT)                                          # [BN, 2C] float32
        h = tl.maximum(h, 0.0).to(tl.float16)
        w2rT = tl.load(w2_ptr + c[None, :] * (2 * C) + r2[:, None])                      # [2C, C] = w2[:C]^T
        w2iT = tl.load(w2_ptr + (C + c[None, :]) * (2 * C) + r2[:, None])                # w2[C:]^T
        tl.store(o_ptr + off, tl.dot(h, w2rT) * scale, mask=mask)
        tl.store(o_ptr + off + 1, tl.dot(h, w2iT) * scale, mask=mask)


def _launch(v, w1, w2, scale):
    B, C, N, _ = v.shape
    out = torch.empty_like(v)
    BN = 32
    _spec_mlp_kernel[(triton.cdiv(N, BN), B)](v, w1, w2, out, N, scale, C=C, BN=BN, num_warps=4)
    return out


@torch.library.custom_op("dbis_deeprft::spec_mlp", mutates_args=())
def spec_mlp(v: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, scale: float) -> torch.Tensor:
    return _launch(v.contiguous(), w1.contiguous(), w2.contiguous(), scale)


@spec_mlp.register_fake
def _(v, w1, w2, scale):
    return torch.empty_like(v)


def available(x):
    return triton is not None and x.is_cuda

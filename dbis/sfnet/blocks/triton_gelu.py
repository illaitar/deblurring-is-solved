"""GELU for the epilogues of the Triton kernels of dbisf-ChaIR: x * Phi(x) with erf by Abramowitz and Stegun 7.1.26
(|error of erf| <= 1.5e-7, far below the float16 rounding of the outputs), about 15 instructions against about 30 of
libdevice's erff; at 32 channels and full resolution the GELUs are ALU-bound (bench_dw2.py: dw + GELU 0.18 -> 0.16 ms)."""
try:
    import triton
    import triton.language as tl

    @triton.jit
    def gelu(x):
        z = tl.abs(x) * 0.7071067811865476
        t = 1.0 / (1.0 + 0.3275911 * z)
        p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
        e = 1.0 - p * tl.exp(-z * z)
        e = tl.where(x < 0, -e, e)
        return 0.5 * x * (1.0 + e)
except ImportError:            # pragma: no cover
    pass

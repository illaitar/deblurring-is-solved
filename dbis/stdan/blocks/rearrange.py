"""The axis permutations STDANet++ writes with einops (Rearrange('n d c h w -> n c d h w') and the like): every pattern
it uses names single axes on both sides, so each is one permute."""
import torch.nn as nn


def _perm(pattern):
    src, dst = (s.split() for s in pattern.split("->"))
    if sorted(src) != sorted(dst) or len(set(src)) != len(src):
        raise ValueError(f"only pure permutations are supported, not {pattern!r}")
    return tuple(src.index(a) for a in dst)


def rearrange(x, pattern):
    return x.permute(*_perm(pattern))


class Rearrange(nn.Module):
    def __init__(self, pattern):
        super().__init__()
        self.pattern, self.perm = pattern, _perm(pattern)

    def forward(self, x):
        return x.permute(*self.perm)

    def extra_repr(self):
        return repr(self.pattern)

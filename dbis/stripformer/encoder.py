"""The encoder of Stripformer: the convolutional Embeddings and the twelve strip-attention blocks at 1/4 (the authors'
encoder and Trans_block_1..12). The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.embeddings import Embeddings
from .blocks.inter_sa import Inter_SA
from .blocks.intra_sa import Intra_SA


def pad_replicate(x, mult):
    """Replicate-pad H, W up to a multiple of mult at the bottom and right (the benchmark adapter's pad_to)."""
    h, w = x.shape[-2:]
    ph, pw = -h % mult, -w % mult
    return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x


class StripformerEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (64 ch), 1/2 (128 ch), 1/4 (320 ch, after the strip blocks)], for the
    input shifted by -0.5 and replicate-padded to a multiple of 4 as the network does it."""
    mult = 4

    def __init__(self, dim=320, head_num=5, depth=12, **_):
        super().__init__()
        self.encoder = Embeddings()
        for i in range(1, depth + 1):
            setattr(self, f"Trans_block_{i}", (Intra_SA if i % 2 else Inter_SA)(dim, head_num))
        self.depth = depth
        self.feature_info = [{"num_chs": 64, "reduction": 1, "module": "encoder.en_layer1_4"},
                             {"num_chs": 128, "reduction": 2, "module": "encoder.en_layer2_4"},
                             {"num_chs": dim, "reduction": 4, "module": f"Trans_block_{depth}"}]

    def encode(self, x):
        """x already shifted and padded."""
        hx, r1, r2 = self.encoder(x)
        for i in range(1, self.depth + 1):
            hx = getattr(self, f"Trans_block_{i}")(hx)
        return [r1, r2, hx]

    def forward(self, x):
        return self.encode(pad_replicate(x - 0.5, self.mult))

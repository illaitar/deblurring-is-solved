"""The encoder of DeMoE: the NAFNet encoder of dbis.nafnet (intro conv, four encoder stages, middle blocks) with DeMoE's
sizes (width 32, 2, 2, 2, 2 blocks, 2 middle blocks). The full network (net.py, DeMoE) subclasses it, so its modules
keep their names (intro, encoders, downs, middle_blks) in the weights."""
from ..nafnet.encoder import NAFNetEncoder


class DeMoEEncoder(NAFNetEncoder):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (32 ch), 1/2 (64), 1/4 (128), 1/8 (256), 1/16 (512 ch, after the
    middle blocks, before the bottleneck's experts)] for the input zero-padded to a multiple of 16 as the network pads it.
    feature_info lists channels and reduction of each."""

    def __init__(self, width=32, enc=(2, 2, 2, 2), middle=2, **_):
        super().__init__(width, tuple(enc), middle)

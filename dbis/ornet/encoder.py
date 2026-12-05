"""The encoder of NAFNet+ORNet: the encoder of its base network, NAFNet-64 GoPro (dbis.nafnet: intro conv, four encoder
stages 1, 1, 1, 28, middle block). In the full network (net.py) it is the first half of `base`, so its weights are
base.* in the state dict (ENCODER_PREFIX)."""
from ..nafnet.encoder import NAFNetEncoder


class NAFNetPlusORNetEncoder(NAFNetEncoder):
    """forward(x [B, 3, H, W] in [0, 1]) -> the five feature maps of NAFNet-64 (1/1 to 1/16 of the frame size, the input
    zero-padded to a multiple of 16), feature_info their channels and reduction."""

    def __init__(self, **_):
        super().__init__(64, (1, 1, 1, 28), 1)

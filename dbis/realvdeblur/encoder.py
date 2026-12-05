"""The encoder of RealVDeblur: the Wan2.1 VAE encoder (blocks/vae.py Encoder3d), which RealVDeblur runs on every blurry
frame alone. In the full network (net.py) it is vae.model.encoder, so its weights are vae.model.encoder.* in the state
dict (ENCODER_PREFIX)."""
import torch.nn.functional as F

from .blocks.vae import Encoder3d


class RealVDeblurEncoder(Encoder3d):
    """forward(x [B, 3, H, W] in [0, 1], H and W multiples of 8) -> [1/1 (96 ch), 1/2 (192), 1/4 (384), 1/8 (384,
    after the middle blocks), 1/8 (32: the latent mean and log-variance before the VAE's conv1)], each [B, C, h, w], in
    the dtype of the weights. feature_info lists channels and reduction of each."""

    def __init__(self, **_):
        super().__init__(96, 32, (1, 2, 4, 4), 2, (), (False, True, True))
        self.feature_info = [{"num_chs": 96, "reduction": 1, "module": "downsamples.1"},
                             {"num_chs": 192, "reduction": 2, "module": "downsamples.4"},
                             {"num_chs": 384, "reduction": 4, "module": "downsamples.7"},
                             {"num_chs": 384, "reduction": 8, "module": "middle"},
                             {"num_chs": 32, "reduction": 8, "module": "head"}]

    def features(self, x):
        dt = self.conv1.weight.dtype
        x = (x.to(dt) * 2 - 1).unsqueeze(2)
        feats = []
        x = self.conv1(x)
        for i, layer in enumerate(self.downsamples):
            x = layer(x)
            if i in (1, 4, 7):
                feats.append(x[:, :, 0])
        for layer in self.middle:
            x = layer(x)
        feats.append(x[:, :, 0])
        for layer in self.head:
            x = layer(x)
        feats.append(x[:, :, 0])
        return feats

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.features(F.pad(x, (0, -w % 8, 0, -h % 8), mode="replicate"))

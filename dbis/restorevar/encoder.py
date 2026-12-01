"""The encoder of RestoreVAR: the multi-scale VQ-VAE (its encoder reads the degraded frame; the decoder, codebook and
phi convs are used by the VAR loop of net.py). The full network subclasses this class, so its weights keep the prefix
"vae." in the state dict."""
import torch.nn as nn

from .blocks.vqvae import VQVAE


class RestoreVAREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1], H and W multiples of 16) -> the VQ-VAE encoder features at 1, 1/2, 1/4, 1/8,
    1/16 (after the last stage), 1/16 (after the middle blocks) and the 32-channel latent at 1/16. RestoreVAR itself
    runs it on the frame resized to 512 x 512."""

    def __init__(self, V=4096, Cvae=32, ch=160, share_quant_resi=4, patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32), **_):
        super().__init__()
        self.vae = VQVAE(vocab_size=V, z_channels=Cvae, ch=ch, share_quant_resi=share_quant_resi,
                         v_patch_nums=patch_nums)
        mult = (1, 1, 2, 2, 4)
        info = [{"num_chs": ch * m, "reduction": 2 ** i, "module": f"vae.encoder.down.{i}"} for i, m in enumerate(mult)]
        info.append({"num_chs": ch * mult[-1], "reduction": 16, "module": "vae.encoder.mid"})
        info.append({"num_chs": Cvae, "reduction": 16, "module": "vae.encoder.conv_out"})
        self.feature_info = info

    def forward(self, x):
        return self.vae.encoder(x * 2.0 - 1.0)

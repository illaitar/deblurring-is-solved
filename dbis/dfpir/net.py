"""The full network of DFPIR (ChannelShuffle_skip_textguaid of the authors' net/model.py) and fold(). See
dbis/dfpir/__init__.py."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.perturbation import ch_shuffle_high_text
from .blocks.restormer import TransformerBlock, Upsample
from .encoder import DFPIREncoder

TEXT_CODE_FILE = os.path.join(os.path.dirname(__file__), "text_code_deblur.pt")


class DFPIR(Restorer, DFPIREncoder):
    """Restormer U-Net with text-guided perturbation blocks on the skips and the latent. The text condition (CLIP
    ViT-B/32 embedding of "Blur degradation with motion blur", as test_5D_DFPIR.py uses for deblurring) is a fixed
    buffer `text_code` [1, 512] in the weights. forward(x [B, 3, H, W] in [0, 1]): replicate-padded to 16 inside
    (as the benchmark adapter), no clamp. Defaults of restore: whole frame, fp32."""
    kind = "image"
    train_checkpoint = ("TransformerBlock", "ch_shuffle_high_text")

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66):
        super().__init__(dim, num_blocks, heads, ffn_expansion_factor)
        e = ffn_expansion_factor
        self.encoder_shuffle_channel1 = ch_shuffle_high_text(dim, heads[0], e)
        self.encoder_shuffle_channel2 = ch_shuffle_high_text(dim * 2, heads[1], e)
        self.encoder_shuffle_channel3 = ch_shuffle_high_text(dim * 4, heads[2], e)
        self.latent_shuffle_channel = ch_shuffle_high_text(dim * 8, heads[3], e)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim * 4, heads[2], e) for _ in range(num_blocks[2])])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim * 2, heads[1], e) for _ in range(num_blocks[1])])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim * 2, heads[0], e) for _ in range(num_blocks[0])])
        self.refinement = nn.Sequential(*[TransformerBlock(dim * 2, heads[0], e) for _ in range(num_refinement_blocks)])
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=False)
        self.register_buffer("text_code", torch.empty(1, 512))

    def forward(self, inp, text_code=None):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        t = self.text_code if text_code is None else text_code
        e1, e2, e3, lat = self.encode(inp)
        lat = self.latent_shuffle_channel(lat, t)
        d3 = self.reduce_chan_level3(torch.cat([self.up4_3(lat), self.encoder_shuffle_channel3(e3, t)], 1))
        d3 = self.decoder_level3(d3)
        d2 = self.reduce_chan_level2(torch.cat([self.up3_2(d3), self.encoder_shuffle_channel2(e2, t)], 1))
        d2 = self.decoder_level2(d2)
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), self.encoder_shuffle_channel1(e1, t)], 1))
        return (self.output(self.refinement(d1)) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd, text_code=None):
    """The authors' checkpoint (key "state_dict" of DFPIR-5D-*.pth.tar) -> the state dict of DFPIR. Drops the 12
    select_attn.attn1..attn3 tensors the released code does not use (as the authors' non-strict loader does) and adds
    the text code buffer (default: text_code_deblur.pt next to this file, the CLIP embedding computed as the authors
    do, fp16 CLIP on CUDA, then .float())."""
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    out = {k: v.float().contiguous() for k, v in sd.items()
           if not (".select_attn." in k and k.rsplit(".", 1)[-1] in ("attn1", "attn2", "attn3"))}
    if text_code is None:
        text_code = torch.load(TEXT_CODE_FILE, map_location="cpu", weights_only=True)
    out["text_code"] = text_code.float().reshape(1, 512).contiguous()
    return out

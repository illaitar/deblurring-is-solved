"""The full network of PromptIR: PromptIR (the encoder of encoder.py, the prompt blocks and the decoder; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> the state dict of PromptIR). See dbis/promptir/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.prompt import PromptGenBlock
from .blocks.resample import Upsample
from .blocks.transformer import TransformerBlock
from .encoder import PromptIREncoder, _level


def _cat(a, b):
    return torch.cat([a, b], 1)


class PromptIR(Restorer, PromptIREncoder):
    """PromptIR (Restormer U-Net with prompt blocks in the decoder), the configuration of DCPT's promptir_arch.py.
    forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W], any H, W (replicate-padded to 8 and cropped back, as the
    benchmark adapter does), no clamp. Defaults of restore: whole frame, batch 1, fp16 autocast (the leaderboard run).
    precision="fp32": dbis-PromptIR-UniMotionDeblur (the DeepRFTv3 fork's promptir_arch.py is DCPT's file byte for
    byte; its benchmark runs float32)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias", decoder=True,
                 precision="fp16"):
        super().__init__(inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        self.precision = precision
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.decoder = decoder
        if decoder:
            self.prompt1 = PromptGenBlock(prompt_dim=64, prompt_len=5, prompt_size=64, lin_dim=96)
            self.prompt2 = PromptGenBlock(prompt_dim=128, prompt_len=5, prompt_size=32, lin_dim=192)
            self.prompt3 = PromptGenBlock(prompt_dim=320, prompt_len=5, prompt_size=16, lin_dim=384)
        self.up4_3 = Upsample(dim * 4)          # as the authors: 4 dim in (after reduce_noise_level3), 2 dim out
        self.reduce_chan_level3 = nn.Conv2d(dim * 2 + 192, dim * 4, kernel_size=1, bias=bias)
        self.noise_level3 = TransformerBlock(dim * 4 + 512, heads[2], *a)
        self.reduce_noise_level3 = nn.Conv2d(dim * 4 + 512, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = _level(num_blocks[2], dim * 4, heads[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.noise_level2 = TransformerBlock(dim * 2 + 224, heads[2], *a)
        self.reduce_noise_level2 = nn.Conv2d(dim * 2 + 224, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level2 = _level(num_blocks[1], dim * 2, heads[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.noise_level1 = TransformerBlock(dim * 2 + 64, heads[2], *a)
        self.reduce_noise_level1 = nn.Conv2d(dim * 2 + 64, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level1 = _level(num_blocks[0], dim * 2, heads[0], *a)
        self.refinement = _level(num_refinement_blocks, dim * 2, heads[0], *a)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, padding=1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        e1, e2, e3, x = self.encode(inp)
        if self.decoder:
            x = self.reduce_noise_level3(self.noise_level3(_cat(x, self.prompt3(x))))
        x = self.decoder_level3(self.reduce_chan_level3(_cat(self.up4_3(x), e3)))
        if self.decoder:
            x = self.reduce_noise_level2(self.noise_level2(_cat(x, self.prompt2(x))))
        x = self.decoder_level2(self.reduce_chan_level2(_cat(self.up3_2(x), e2)))
        if self.decoder:
            x = self.reduce_noise_level1(self.noise_level1(_cat(x, self.prompt1(x))))
        x = self.refinement(self.decoder_level1(_cat(self.up2_1(x), e1)))
        return (self.output(x) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "params_ema" of dcpt_promptir_5d.pth) -> ours: the names are the same."""
    return {k: v.float().contiguous() for k, v in sd.items()}

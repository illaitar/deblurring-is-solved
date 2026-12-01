"""The full network of DATPRL-IR (DualPromptRestormerv3_only_task_prompt of the authors) and fold()."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.prompt import DegradationFeatureMapper, DegradationPromptPool, PromptEnhancedTransformerBlock
from .blocks.restormer import Upsample
from .encoder import DATPRLIREncoder


class DATPRLIR(Restorer, DATPRLIREncoder):
    """Restormer U-Net whose latent, decoder and refinement blocks are fused with a degradation prompt retrieved from a
    learned pool by the deepest encoder features (blind, task prompts only). Defaults: the Natural-AiOIR-5T release.
    forward(x [B, 3, H, W] in [0, 1]): replicate-pad to a multiple of 32 (the benchmark adapter), the network's own
    zero pad to 8 (then a no-op), crop back. Benchmark preset: whole frame, batch 1, fp16 autocast."""
    kind = "image"
    train_checkpoint = ("TransformerBlock", "PromptEnhancedTransformerBlock")
    pad = 32

    def __init__(self, dim=48, enc_blk_nums=(4, 6, 6), middle_blk_num=8, dec_blk_nums=(6, 6, 4), refine_blk_num=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False, degradation_pool_size=15,
                 degradation_prompt_dim=1024, degradation_top_k=3, value_num_tokens=2):
        super().__init__(dim, enc_blk_nums, heads, ffn_expansion_factor, bias)
        P = degradation_prompt_dim
        mk = lambda c, h, n: nn.ModuleList([PromptEnhancedTransformerBlock(c, h, ffn_expansion_factor, bias,
                                                                          prompt_dim=P) for _ in range(n)])
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=bias)
        self.latent_blocks = mk(dim * 8, heads[3], middle_blk_num)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = mk(dim * 4, heads[2], dec_blk_nums[2])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = mk(dim * 2, heads[1], dec_blk_nums[1])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = mk(dim * 2, heads[0], dec_blk_nums[0])
        self.refinement = mk(dim * 2, heads[0], refine_blk_num)
        self.degradation_prompt_pool = DegradationPromptPool(degradation_pool_size, P, degradation_top_k,
                                                             value_num_tokens)
        self.degradation_mapper = DegradationFeatureMapper(dim * 8, P)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x0 = F.pad(inp, (0, -w % self.pad, 0, -h % self.pad), mode="replicate") if (h % self.pad or w % self.pad) else inp
        hh, ww = x0.shape[-2:]
        x_in = F.pad(x0, (0, -ww % self.mult, 0, -hh % self.mult))
        out1, out2, out3, x = self.encode(x_in)
        p, _ = self.degradation_prompt_pool(self.degradation_mapper(x))
        for blk in self.latent_blocks:
            x = blk(x, p)
        x = self.reduce_chan_level3(torch.cat([self.up4_3(x), out3], 1))
        for blk in self.decoder_level3:
            x = blk(x, p)
        x = self.reduce_chan_level2(torch.cat([self.up3_2(x), out2], 1))
        for blk in self.decoder_level2:
            x = blk(x, p)
        x = torch.cat([self.up2_1(x), out1], 1)
        for blk in self.decoder_level1:
            x = blk(x, p)
        for blk in self.refinement:
            x = blk(x, p)
        out = self.output(x) + x_in
        return out[..., :hh, :ww][..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' Lightning checkpoint state dict ("state_dict", keys "net.*") or the bare network state dict ->
    the state dict of DATPRLIR (the same names, float32)."""
    if "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    return {k: v.float().contiguous() for k, v in sd.items()}

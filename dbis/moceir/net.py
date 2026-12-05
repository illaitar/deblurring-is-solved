"""The full network of MoCE-IR (encoder.py, then the expert decoder) and fold() (the authors' Lightning checkpoint ->
the state dict of MoCEIR). See dbis/moceir/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.experts import DecoderResidualGroup, FrequencyEmbedding, RoutingFunction
from .blocks.transformer import EncoderResidualGroup, Upsample
from .encoder import MoCEIREncoder


class MoCEIR(Restorer, MoCEIREncoder):
    """Restormer-style U-Net whose decoder blocks route through one of four FFT-attention experts of growing patch
    size (top-1, noisy gate). Defaults: MoCE-IR (dim 48); MoCE-IR-S is dim=32. forward(x): [B, 3, H, W] in [0, 1],
    replicate-padded to 16 and cropped back, no clamp. seed: the gate noise is drawn from a generator seeded with it
    at every forward call (0, as the benchmark seeds each frame); seed=None uses the global generator, noisy=False
    drops the noise. restore() defaults: whole frame, batch 1, float32 (the benchmark preset).
    heads=(1, 1, 1, 1), mult=8: dbis-MoCE-IR-UniMotionDeblur, the DeepRFTv3 fork's MoCEIR defaults (one attention head
    per level; its with_complexity=True changes only the training loss) as its benchmark adapter pads (8)."""
    kind = "image"
    train_checkpoint = ("EncoderBlock", "DecoderBlock")

    def __init__(self, inp_channels=3, out_channels=3, dim=48, levels=4, heads=(1, 2, 4, 8), num_blocks=(4, 6, 6, 8),
                 num_dec_blocks=(2, 4, 4), ffn_expansion_factor=2, num_refinement_blocks=4, LayerNorm_type="WithBias",
                 bias=False, rank=2, num_experts=4, depth_type="constant", stage_depth=(1, 1, 1), rank_type="spread",
                 topk=1, complexity_scale="max", seed=0, noisy=True, mult=16):
        super().__init__(inp_channels, dim, levels, heads, num_blocks, ffn_expansion_factor, LayerNorm_type, mult=mult)
        self.seed, self.noisy = seed, noisy
        dims = [dim * 2 ** i for i in range(levels)]
        self.freq_embed = FrequencyEmbedding(dims[-1])
        rd, hd, nd = dims[::-1], list(heads)[::-1], list(num_dec_blocks)[::-1]
        self.dec = nn.ModuleList([nn.ModuleList([
            Upsample(rd[i]),
            nn.Conv2d(rd[i], rd[i + 1], 1, bias=bias),
            DecoderResidualGroup(rd[i + 1], hd[i + 1], nd[i], ffn_expansion_factor, LayerNorm_type, bias,
                                 rank=rank, num_experts=num_experts, top_k=topk, depth_type=depth_type,
                                 rank_type=rank_type, stage_depth=stage_depth[i], freq_dim=rd[0],
                                 complexity_scale=complexity_scale)]) for i in range(levels - 1)])
        self.refinement = EncoderResidualGroup(dim, heads[0], num_refinement_blocks, ffn_expansion_factor,
                                               LayerNorm_type, True)
        self.output = nn.Conv2d(dim, out_channels, 3, 1, 1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp32"}

    def forward(self, x):
        h, w = x.shape[-2:]
        inp = self.pad(x)
        gen = None
        if self.noisy and self.seed is not None:
            gen = torch.Generator(device=inp.device)
            gen.manual_seed(self.seed)
        for m in self.modules():
            if isinstance(m, RoutingFunction):
                m.gen, m.noisy = gen, self.noisy
        *skips, feats = self.encode(inp)
        freq_emb = self.freq_embed(feats)
        for upsample, fusion, block in self.dec:
            feats = block(fusion(torch.cat([upsample(feats), skips.pop()], dim=1)), freq_emb)
        return (self.output(self.refinement(feats)) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (Lightning "state_dict" with the network under "net.", or that dict already unpacked)
    -> the state dict of MoCEIR: the same names, no arithmetic."""
    if "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    return {k: v.float().contiguous() for k, v in sd.items()}

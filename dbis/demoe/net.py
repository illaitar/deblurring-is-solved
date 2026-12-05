"""The full network of DeMoE: DeMoE (the encoder of encoder.py, the router, the decoder with a mixture-of-experts block
after the middle blocks and after every decoder stage; restore() of dbis/restore.py) and fold() (the authors' checkpoint
-> the state dict of DeMoE). See dbis/demoe/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nafnet.blocks.nafblock import Block
from ..nafnet.net import fold as nafnet_fold
from ..restore import Restorer
from .blocks.moe import MoEBlock
from .blocks.router import Router
from .encoder import DeMoEEncoder

# archs/DeMoE.py TASKS: the expert of each blur type (the one-hot routing weights of a forced task)
TASKS = {"defocus": 0, "global_motion": 1, "local_motion": 2, "synth_global_motion": 3, "low_light": 4}


class DeMoE(Restorer, DeMoEEncoder):
    """NAFNet-32 U-Net (its first half: DeMoEEncoder) with mixture-of-experts decoding. Defaults: the released DeMoE.pt
    (options/inference/DeMoE.yml: width 32, middle 2, enc / dec 2, 2, 2, 2, 5 experts, k_used 1).
    task: "auto" (the router picks the experts, the authors' '-t auto') or one of TASKS (that expert forced for every
    sample). restore(frames, ...) is the inference call (dbis/restore.py); forward(x) takes [B, 3, H, W] in [0, 1], any
    H, W (zero-padded to a multiple of 16 inside and cropped back, as the authors do). Defaults of restore: the whole
    frame, one frame per call, float32 (the benchmark preset: inference.py has no autocast)."""
    kind = "image"
    train_checkpoint = ("Block",)          # blocks recomputed in the backward pass with activation checkpointing (train.py)

    def __init__(self, width=32, enc=(2, 2, 2, 2), middle=2, dec=(2, 2, 2, 2), num_exp=5, k_used=1, task="auto"):
        super().__init__(width, enc, middle)        # intro, encoders, downs, middle_blks (encoder.py)
        if task != "auto" and task not in TASKS:
            raise ValueError(f"task: 'auto' or one of {sorted(TASKS)}, not {task!r}")
        self.task = task
        self.num_experts = num_exp
        c = width * 2 ** len(enc)
        self.mlp_branch = Router(c, num_exp)
        self.experts = nn.ModuleList([MoEBlock(c, num_exp, k_used)])
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[Block(c) for _ in range(n)]))
            self.experts.append(MoEBlock(c, num_exp, k_used))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)

    def routing(self, x, task):
        """The routing weights [B, n] from the bottleneck x (before the middle blocks): the router's softmax, or the
        one-hot weights of a forced task."""
        if task == "auto":
            return F.softmax(self.mlp_branch(x), dim=1)
        w = torch.zeros(x.shape[0], self.num_experts, device=x.device)
        w[:, TASKS[task]] = 1.0
        return w

    def forward(self, inp, task=None):
        task = self.task if task is None else task
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult))
        x = self.intro(inp)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        weights = self.routing(x, task)
        x = self.experts[0](self.middle_blks(x), weights)
        for up, dec, skip, expert in zip(self.ups, self.decoders, reversed(skips), self.experts[1:]):
            x = expert(dec(up(x) + skip), weights)
        return (self.ending(x) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "params" of DeMoE.pt, DDP prefix "module.") -> the state dict of DeMoE above: the
    CustomSequential's modules_list dropped from the names, every NAFBlock folded as in dbis.nafnet.fold (LayerNorm
    scale and shift into conv1 / conv4, beta / gamma into conv3 / conv5; float64, stored float32). The router's
    BatchNorm statistics are kept (num_batches_tracked as the integer it is)."""
    sd = {(k[len("module."):] if k.startswith("module.") else k).replace(".modules_list.", "."): v for k, v in sd.items()}
    ints = {k: v for k, v in sd.items() if not v.is_floating_point()}
    out = nafnet_fold({k: v for k, v in sd.items() if k not in ints})
    out.update(ints)
    return out

"""The full network of R2R (net/model_5D.py, R2R in test mode with train_mode="finetune") and fold() (the authors'
Lightning checkpoint and the ten prompt-bank files -> the state dict of R2R). See dbis/r2r/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.memory import TASKS, DegradationMemory
from .blocks.nafblock import NAFBlock
from .encoder import R2REncoder, tlc_window


class KeyProjection(nn.Module):
    def __init__(self, indim, keydim):
        super().__init__()
        self.key_proj = nn.Conv2d(indim, keydim, 3, padding=1)

    def forward(self, x):
        return self.key_proj(x)


class NAFDecoder(nn.Module):
    def __init__(self, chan, dec, tlc, train_crop):
        super().__init__()
        self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
        for i, n in enumerate(dec):
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan, tlc_window(tlc, train_crop, len(dec) - 1 - i))
                                                 for _ in range(n)]))

    def forward(self, x, encs):
        for dec, up, skip in zip(self.decoders, self.ups, encs[::-1]):
            x = dec(up(x) + skip)
        return x


class R2R(Restorer, R2REncoder):
    """R2R-5D (all-in-one, five tasks). forward(x [B, 3, H, W] in [0, 1]) -> restored, replicate-padded to a multiple
    of 16 as the benchmark adapter does. The query of the bottleneck retrieves a prompt from the degradation bank of
    `label` (default 3 = deblur, the authors' GoPro test; None = predicted from the bank similarities), which a
    learned per-channel gate mixes into the bottleneck. tlc=True: the authors' R2RLocal (TLC with a 224 training
    crop, window 1.5 x)."""
    kind = "image"
    train_checkpoint = ("NAFBlock",)

    def __init__(self, width=32, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), key_dim=64, value_dim=512,
                 n_prompts=53, tlc=False, train_crop=224, label=3):
        super().__init__(width, enc, middle, tlc, train_crop)
        c = width * 2 ** len(enc)
        self.decoder = NAFDecoder(c, dec, tlc, train_crop)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.key_proj = KeyProjection(c, key_dim)
        self.key_comp = nn.Conv2d(c, value_dim, 3, padding=1)
        self.dm = DegradationMemory(n_prompts, key_dim, value_dim)
        self.fuse_gate = nn.Conv2d(2 * value_dim, value_dim, 1, groups=value_dim)
        self.label = label

    def forward(self, inp, label="default"):
        label = self.label if label == "default" else label
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        *encs, x = self.encode(inp)
        qk = self.key_proj(x)
        qv = self.key_comp(x)
        if label is not None and not torch.is_tensor(label):
            label = torch.full((inp.shape[0],), int(label), dtype=torch.long, device=inp.device)
        ro = self.dm(F.interpolate(qk, size=(8, 8), mode="area"), label)
        ro = F.interpolate(ro, size=qv.shape[-2:], mode="area")
        gate = torch.sigmoid(self.fuse_gate(torch.stack([qv, ro], 2).flatten(1, 2)))   # channels qv0, ro0, qv1, ...
        x = qv * (1 - gate) + ro * gate
        x = self.ending(self.decoder(x, encs)) + inp
        return x[..., :h, :w]


_DROP = ("mem_encoder.", "value_proj.", "value_comp.", "dm.update_")      # training-only parts (bank building)


def fold(sd, *banks):
    """sd: the "state_dict" of train_ckpt_5D_f/last.ckpt (keys "net.*"); banks: the ten files of
    save_prompts_5D/last in the order denoise_key, denoise_value, derain_key, ..., lowlight_value (lists of
    [1, C, 8, 8] tensors). Keeps the authors' tensors; drops the training-only modules; each bank is cut to its first
    53 entries (load_prompts(drop_last=True))."""
    out = {k[4:]: v.float() for k, v in sd.items() if k.startswith("net.") and not k[4:].startswith(_DROP)}
    n = 64 - 64 // 5 + 1
    assert len(banks) == 2 * len(TASKS)
    out["dm.bank_key"] = torch.cat([torch.cat(list(b)[:n], 0) for b in banks[0::2]], 0).float().contiguous()
    out["dm.bank_value"] = torch.cat([torch.cat(list(b)[:n], 0) for b in banks[1::2]], 0).float().contiguous()
    return {k: v.contiguous() for k, v in out.items()}

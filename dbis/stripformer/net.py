"""The full network of Stripformer (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the
authors' checkpoint -> the state dict of Stripformer). See dbis/stripformer/__init__.py."""
from ..restore import Restorer
from .blocks.embeddings import Embeddings_output
from .encoder import StripformerEncoder, pad_replicate


class Stripformer(Restorer, StripformerEncoder):
    """Stripformer (one size, 19.7 M parameters). forward(x): [B, 3, H, W] in [0, 1] -> [B, 3, H, W]; inside x - 0.5
    (the authors' predict scripts), replicate pad to a multiple of 4 (the benchmark adapter; 1280x720 needs none),
    the network with its global residual, + 0.5, crop back. Defaults of restore: the whole frame, fp16 autocast (the benchmark preset)."""
    kind = "image"
    train_checkpoint = ("Intra_SA", "Inter_SA")

    def __init__(self, dim=320, head_num=5, depth=12):
        super().__init__(dim, head_num, depth)
        self.decoder = Embeddings_output()

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x = pad_replicate(inp - 0.5, self.mult)
        r1, r2, hx = self.encode(x)
        return (self.decoder(hx, r1, r2) + x + 0.5)[..., :h, :w]

    def _defaults(self):
        # the benchmark (fastbl.py / nb_special.py) chose fp16 autocast for both GoPro rows (equal PSNR on 20 frames)
        return dict(super()._defaults(), precision="fp16")

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (a plain state dict with "module." prefixes, or ID-Blau's {"model_state": ...}) -> our
    state dict: the names are unchanged and nothing is folded."""
    if "model_state" in sd:
        sd = sd["model_state"]
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}

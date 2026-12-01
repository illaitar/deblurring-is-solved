"""The full network of RestoreVAR: the VAR transformer with cross-attention to the degraded frame's latent, greedy
next-scale prediction, the latent refiner and the VQ-VAE decoder; fold() (the authors' two checkpoints -> our state
dict). See dbis/restorevar/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.pil_resize import resize_f32, resize_u8
from .blocks.refiner import Refiner
from .blocks.var_block import AdaLNSelfAttn
from .encoder import RestoreVAREncoder


class RestoreVAR(Restorer, RestoreVAREncoder):
    """forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W]. As the authors and the benchmark run it: the frame is rounded to
    8 bits and resized to 512 x 512 with PIL's Lanczos (fixed point), restored there (greedy argmax next-scale
    prediction over patch_nums, so no randomness; latent refiner; decoder), and the float output is resized back to
    H x W with PIL's Lanczos in float. Defaults of restore: the whole frame, one frame per call, float32."""
    kind = "image"
    train_checkpoint = ("AdaLNSelfAttn",)

    def __init__(self, V=4096, Cvae=32, ch=160, share_quant_resi=4, patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32),
                 depth=16, num_classes=1000):
        super().__init__(V, Cvae, ch, share_quant_resi, patch_nums)           # self.vae (encoder.py)
        C = depth * 64
        self.Cvae, self.V, self.C, self.num_classes = Cvae, V, C, num_classes
        self.patch_nums = tuple(patch_nums)
        self.L = sum(p * p for p in patch_nums)
        self.word_embed = nn.Linear(Cvae, C)
        self.class_emb = nn.Embedding(num_classes + 1, C)
        self.lvl_embed = nn.Embedding(len(patch_nums), C)
        self.blocks = nn.ModuleList([AdaLNSelfAttn(C, depth) for _ in range(depth)])
        self.head_nm = nn.LayerNorm(C, eps=1e-6, elementwise_affine=False)    # AdaLNBeforeHead (no AdaLN)
        self.head = nn.Linear(C, V)
        self.global_embed = nn.Linear(Cvae, C)
        self.global_embed_gain = nn.Parameter(torch.empty(()))
        self.cond_proj4 = nn.Linear(Cvae, Cvae)
        self.word_embed_cond = nn.Linear(Cvae, C)
        self.lvl_embed_cond = nn.Embedding(1, C)
        hd = C // depth
        self.register_buffer("freqs_cis", torch.empty(self.L, hd // 2, 2))           # complex64 as real pairs
        self.register_buffer("freqs_cis_cross", torch.empty(patch_nums[-1] ** 2, hd // 2, 2))
        self.vae_refiner = Refiner(seq_len=patch_nums[-1] ** 2, seq_len_cond=self.L, in_dim_cond=C, dim=384, heads=6,
                                   mlp_dim=768)
        self.reso = patch_nums[-1] * 16

    @torch.no_grad()
    def generate(self, cond_img):
        """cond_img [B, 3, 512, 512] in [-1, 1] -> [B, 3, 512, 512] in [0, 1] (autoregressive_infer_cfg)."""
        B = cond_img.shape[0]
        dev = cond_img.device
        fc, fcc = torch.view_as_complex(self.freqs_cis), torch.view_as_complex(self.freqs_cis_cross)
        cond = self.vae.img_to_cond(cond_img)
        label = torch.full((B,), self.num_classes, device=dev)
        sos = cond_BD = self.class_emb(label)
        proj = self.cond_proj4(cond.float())
        g = self.global_embed_gain * self.global_embed(proj.mean(dim=1, keepdim=True))
        cond_BD = cond_BD + g.squeeze(1)
        sos = sos.unsqueeze(1).expand(B, 1, -1) + g
        lvl = torch.cat([torch.full((p * p,), i, device=dev) for i, p in enumerate(self.patch_nums)])[None]
        lvl_pos = self.lvl_embed(lvl)
        x = sos + lvl_pos[:, :1]
        cond_BLC = self.word_embed_cond(proj.float())
        cond_BLC += self.lvl_embed_cond(torch.zeros(1, cond.shape[1], dtype=torch.long, device=dev).expand(B, -1))
        n = self.patch_nums[-1]
        f_hat = sos.new_zeros(B, self.Cvae, n, n)
        q = self.vae.quantize
        hidden = []
        for b in self.blocks:
            b.attn.kv_caching(True)
        cur = 0
        SN = len(self.patch_nums)
        try:
            for si, pn in enumerate(self.patch_nums):
                f = fc[cur:cur + pn * pn]
                cur += pn * pn
                for b in self.blocks:
                    x = b(x, attn_bias=None, condition=cond_BLC, freqs_cis=f, freqs_cis_cross=fcc)
                hidden.append(x)
                logits = self.head(self.head_nm(x.float()).float()).float()
                idx = logits.argmax(dim=-1)
                h = q.embedding(idx).transpose_(1, 2).reshape(B, self.Cvae, pn, pn)
                f_hat, nxt = q.get_next_autoregressive_input(si, SN, f_hat, h)
                if si != SN - 1:
                    nxt = nxt.view(B, self.Cvae, -1).transpose(1, 2)
                    x = self.word_embed(nxt) + lvl_pos[:, cur:cur + self.patch_nums[si + 1] ** 2]
        finally:
            for b in self.blocks:
                b.attn.kv_caching(False)
        Bf, Cf, H, W = f_hat.shape
        f_hat = self.vae_refiner(f_hat.view(Bf, Cf, -1).transpose(1, 2), torch.cat(hidden, dim=1))
        f_hat = f_hat.transpose(1, 2).reshape(Bf, Cf, H, W)
        return self.vae.fhat_to_img(f_hat).add_(1).mul_(0.5)

    def forward(self, x):
        h0, w0 = x.shape[-2:]
        outs = []
        for im in x:
            a = (im.float().clamp(0, 1) * 255.0 + 0.5).floor()                  # astype(uint8) of the adapter
            a = resize_u8(a, self.reso, self.reso).float() / 255.0
            y = self.generate((a * 2.0 - 1.0)[None])[0]
            outs.append(resize_f32(y, h0, w0))
        return torch.stack(outs)


def fold(var_sd, vae_sd):
    """restorevar.pth (the VAR + refiner state dict) and vae_restorevar.ckpt (the VQ-VAE) -> the state dict of
    RestoreVAR. Dropped: buffers our code recomputes (lvl_1L, lvl_1L_cond, zero_k_bias), the training-only causal mask
    attn_bias_for_masking, the VQ-VAE's training statistics (quantize.ema_vocab_hit_SV) and quant_conv (used only to
    tokenise clean images in training). The complex64 RoPE tables are stored as real pairs. No value changes."""
    drop = {"lvl_1L", "lvl_1L_cond", "attn_bias_for_masking"}
    out = {}
    for k, v in var_sd.items():
        if k in drop or k.endswith(".zero_k_bias"):
            continue
        out[k] = torch.view_as_real(v).clone() if v.is_complex() else v
    for k, v in vae_sd.items():
        if k == "quantize.ema_vocab_hit_SV" or k.startswith("quant_conv."):
            continue
        out["vae." + k] = v
    return {k: v.float().contiguous() for k, v in out.items()}

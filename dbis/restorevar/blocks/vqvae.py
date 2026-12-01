"""The multi-scale VQ-VAE of VAR (models/basic_vae.py, quant.py, vqvae.py of the authors; Stable Diffusion's VQ-f16
encoder/decoder): only the parts inference uses (encoder levels, codebook, shared phi convs, post-quant conv, decoder)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def Normalize(c):
    return nn.GroupNorm(num_groups=32, num_channels=c, eps=1e-6, affine=True)


class Upsample2x(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class Downsample2x(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 2, 0)

    def forward(self, x):
        return self.conv(F.pad(x, pad=(0, 1, 0, 1), mode="constant", value=0))


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = Normalize(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.norm2 = Normalize(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.nin_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.nin_shortcut(x) + h


class AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.C = c
        self.norm = Normalize(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.w_ratio = int(c) ** (-0.5)
        self.proj_out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        qkv = self.qkv(self.norm(x))
        B, _, H, W = qkv.shape
        C = self.C
        q, k, v = qkv.reshape(B, 3, C, H, W).unbind(1)
        q = q.reshape(B, C, H * W).permute(0, 2, 1).contiguous()
        k = k.reshape(B, C, H * W).contiguous()
        w = torch.bmm(q, k).mul_(self.w_ratio)
        w = F.softmax(w, dim=2)
        v = v.reshape(B, C, H * W).contiguous()
        w = w.permute(0, 2, 1).contiguous()
        h = torch.bmm(v, w).view(B, C, H, W)
        return x + self.proj_out(h)


class Encoder(nn.Module):
    def __init__(self, ch=160, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2, in_channels=3, z_channels=32):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.conv_in = nn.Conv2d(in_channels, ch, 3, 1, 1)
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        for i in range(self.num_resolutions):
            block, attn = nn.ModuleList(), nn.ModuleList()
            bi, bo = ch * in_ch_mult[i], ch * ch_mult[i]
            for _ in range(num_res_blocks):
                block.append(ResnetBlock(bi, bo))
                bi = bo
                if i == self.num_resolutions - 1:
                    attn.append(AttnBlock(bi))
            down = nn.Module()
            down.block, down.attn = block, attn
            if i != self.num_resolutions - 1:
                down.downsample = Downsample2x(bi)
            self.down.append(down)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(bi, bi)
        self.mid.attn_1 = AttnBlock(bi)
        self.mid.block_2 = ResnetBlock(bi, bi)
        self.norm_out = Normalize(bi)
        self.conv_out = nn.Conv2d(bi, z_channels, 3, 1, 1)

    def forward(self, x):
        """-> the authors' return_lvls list: one map per resolution, the middle output, the latent."""
        lvls = []
        h = self.conv_in(x)
        for i in range(self.num_resolutions):
            for j in range(self.num_res_blocks):
                h = self.down[i].block[j](h)
                if len(self.down[i].attn) > 0:
                    h = self.down[i].attn[j](h)
            lvls.append(h)
            if i != self.num_resolutions - 1:
                h = self.down[i].downsample(h)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        lvls.append(h)
        lvls.append(self.conv_out(F.silu(self.norm_out(h))))
        return lvls


class Decoder(nn.Module):
    def __init__(self, ch=160, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2, out_channels=3, z_channels=32):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        bi = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z_channels, bi, 3, 1, 1)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(bi, bi)
        self.mid.attn_1 = AttnBlock(bi)
        self.mid.block_2 = ResnetBlock(bi, bi)
        self.up = nn.ModuleList()
        for i in reversed(range(self.num_resolutions)):
            block, attn = nn.ModuleList(), nn.ModuleList()
            bo = ch * ch_mult[i]
            for _ in range(num_res_blocks + 1):
                block.append(ResnetBlock(bi, bo))
                bi = bo
                if i == self.num_resolutions - 1:
                    attn.append(AttnBlock(bi))
            up = nn.Module()
            up.block, up.attn = block, attn
            if i != 0:
                up.upsample = Upsample2x(bi)
            self.up.insert(0, up)
        self.norm_out = Normalize(bi)
        self.conv_out = nn.Conv2d(bi, out_channels, 3, 1, 1)

    def forward(self, z):
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(self.conv_in(z))))
        for i in reversed(range(self.num_resolutions)):
            for j in range(self.num_res_blocks + 1):
                h = self.up[i].block[j](h)
                if len(self.up[i].attn) > 0:
                    h = self.up[i].attn[j](h)
            if i != 0:
                h = self.up[i].upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class Phi(nn.Conv2d):
    """h -> (1 - r) h + r conv(h), r = 0.5."""
    def __init__(self, c, quant_resi=0.5):
        super().__init__(c, c, 3, 1, 1)
        self.resi_ratio = abs(quant_resi)

    def forward(self, h):
        return h.mul(1 - self.resi_ratio) + super().forward(h).mul_(self.resi_ratio)


class PhiPartiallyShared(nn.Module):
    def __init__(self, qresi_ls):
        super().__init__()
        self.qresi_ls = qresi_ls
        K = len(qresi_ls)
        a, b = (1 / 3 / K, 1 - 1 / 3 / K) if K == 4 else (1 / 2 / K, 1 - 1 / 2 / K)
        # numpy.linspace arithmetic (start + i * step, last = stop): at si / (SN - 1) = 7 / 9 two ticks are equally
        # near in exact arithmetic and the authors' float rounding picks one, so the ticks must match bit for bit
        step = (b - a) / (K - 1)
        self.ticks = [a + i * step for i in range(K - 1)] + [b]

    def __getitem__(self, at):
        d = [abs(t - at) for t in self.ticks]
        return self.qresi_ls[d.index(min(d))]


class VectorQuantizer2(nn.Module):
    """Codebook and the shared phi convs; inference only (next autoregressive input of VAR)."""
    def __init__(self, vocab_size=4096, Cvae=32, v_patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32), share_quant_resi=4):
        super().__init__()
        self.v_patch_nums = tuple(v_patch_nums)
        self.quant_resi = PhiPartiallyShared(nn.ModuleList([Phi(Cvae) for _ in range(share_quant_resi)]))
        self.embedding = nn.Embedding(vocab_size, Cvae)

    def get_next_autoregressive_input(self, si, SN, f_hat, h_BChw):
        HW = self.v_patch_nums[-1]
        if si != SN - 1:
            h = self.quant_resi[si / (SN - 1)](F.interpolate(h_BChw, size=(HW, HW), mode="bicubic"))
            f_hat.add_(h)
            return f_hat, F.interpolate(f_hat, size=(self.v_patch_nums[si + 1], self.v_patch_nums[si + 1]), mode="area")
        h = self.quant_resi[si / (SN - 1)](h_BChw)
        f_hat.add_(h)
        return f_hat, f_hat


class VQVAE(nn.Module):
    def __init__(self, vocab_size=4096, z_channels=32, ch=160, share_quant_resi=4,
                 v_patch_nums=(1, 2, 3, 4, 6, 9, 13, 18, 24, 32)):
        super().__init__()
        self.Cvae, self.vocab_size = z_channels, vocab_size
        self.encoder = Encoder(ch=ch, z_channels=z_channels)
        self.decoder = Decoder(ch=ch, z_channels=z_channels)
        self.quantize = VectorQuantizer2(vocab_size, z_channels, v_patch_nums, share_quant_resi)
        self.post_quant_conv = nn.Conv2d(z_channels, z_channels, 3, 1, 1)

    def img_to_cond(self, img):
        """img_to_fs(...)[3]: the latent, bicubic-resized to the last patch grid, as [B, L, C]."""
        f = self.encoder(img)[-1]
        n = self.quantize.v_patch_nums[-1]
        f = F.interpolate(f, size=(n, n), mode="bicubic")
        B, C = f.shape[:2]
        return f.view(B, C, -1).transpose(1, 2)

    def fhat_to_img(self, f_hat):
        return self.decoder(self.post_quant_conv(f_hat)).clamp_(-1, 1)

"""The U-Net of each DGUNet stage (proximal mapping module): UNetConvBlock (half instance norm, cross-stage feature
fusion csff), Encoder, UNetUpBlock, Decoder; the authors' code and weight names."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UNetConvBlock(nn.Module):
    def __init__(self, in_size, out_size, downsample, relu_slope, use_csff=False, use_HIN=False):   # noqa: N803
        super().__init__()
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, 0)
        self.use_csff = use_csff
        self.conv_1 = nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_2 = nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)
        if downsample and use_csff:
            self.csff_enc = nn.Conv2d(out_size, out_size, 3, 1, 1)
            self.csff_dec = nn.Conv2d(in_size, out_size, 3, 1, 1)
            self.phi = nn.Conv2d(out_size, out_size, 3, 1, 1)
            self.gamma = nn.Conv2d(out_size, out_size, 3, 1, 1)
        if use_HIN:
            self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)
        self.use_HIN = use_HIN
        self.downsample = nn.Conv2d(out_size, out_size, kernel_size=4, stride=2, padding=1, bias=False) if downsample \
            else None

    fast = False

    @torch.no_grad()
    def fast_setup(self):
        """dbisf: phi and gamma (both 3x3 on skip_) as one conv with twice the outputs."""
        if hasattr(self, "phi"):
            self.register_buffer("w_pg", torch.cat([self.phi.weight, self.gamma.weight]), persistent=False)
            self.register_buffer("b_pg", torch.cat([self.phi.bias, self.gamma.bias]), persistent=False)
        self.fast = True

    def _fast(self, x, enc=None, dec=None):
        out = self.conv_1(x)
        if self.use_HIN:                                       # instance norm statistics in float32
            c = out.shape[1] // 2
            n = F.instance_norm(out[:, :c].float(), weight=self.norm.weight, bias=self.norm.bias, eps=self.norm.eps)
            out = torch.cat([n.to(out.dtype), out[:, c:]], dim=1)
        out = self.relu_2(self.conv_2(self.relu_1(out))) + self.identity(x)
        if enc is not None and dec is not None:
            skip_ = F.leaky_relu(self.csff_enc(enc) + self.csff_dec(dec), 0.1)
            pg = F.conv2d(skip_, self.w_pg, self.b_pg, padding=1)
            c = out.shape[1]
            out = out * torch.sigmoid(pg[:, :c]) + pg[:, c:] + out
        if self.downsample is not None:
            return self.downsample(out), out
        return out

    def forward(self, x, enc=None, dec=None):
        if self.fast:
            return self._fast(x, enc, dec)
        out = self.conv_1(x)
        if self.use_HIN:
            out_1, out_2 = torch.chunk(out, 2, dim=1)
            out = torch.cat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_2(out))
        out += self.identity(x)
        if enc is not None and dec is not None:
            skip_ = F.leaky_relu(self.csff_enc(enc) + self.csff_dec(dec), 0.1, inplace=True)
            out = out * torch.sigmoid(self.phi(skip_)) + self.gamma(skip_) + out
        if self.downsample is not None:
            return self.downsample(out), out
        return out


class Encoder(nn.Module):
    def __init__(self, n_feat, scale_unetfeats, csff, depth=4):
        super().__init__()
        self.depth = depth
        self.body = nn.ModuleList()
        for i in range(depth - 1):
            self.body.append(UNetConvBlock(n_feat + scale_unetfeats * i, n_feat + scale_unetfeats * (i + 1), True, 0.2,
                                           use_csff=csff, use_HIN=True))
        c = n_feat + scale_unetfeats * (depth - 1)
        self.body.append(UNetConvBlock(c, c, False, 0.2, use_csff=csff, use_HIN=True))

    def forward(self, x, encoder_outs=None, decoder_outs=None):
        res = []
        for i, down in enumerate(self.body):
            if i + 1 < self.depth:
                if encoder_outs is not None and decoder_outs is not None:
                    x, x_up = down(x, encoder_outs[i], decoder_outs[-i - 1])
                else:
                    x, x_up = down(x)
                res.append(x_up)
            else:
                x = down(x)
        return res, x


class UNetUpBlock(nn.Module):
    def __init__(self, in_size, out_size, relu_slope):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, bias=True)
        self.conv_block = UNetConvBlock(out_size * 2, out_size, False, relu_slope)

    def forward(self, x, bridge):
        return self.conv_block(torch.cat([self.up(x), bridge], 1))


class Decoder(nn.Module):
    def __init__(self, n_feat, scale_unetfeats, depth=4):
        super().__init__()
        self.body, self.skip_conv = nn.ModuleList(), nn.ModuleList()
        for i in range(depth - 1):
            a, b = n_feat + scale_unetfeats * (depth - i - 1), n_feat + scale_unetfeats * (depth - i - 2)
            self.body.append(UNetUpBlock(a, b, 0.2))
            self.skip_conv.append(nn.Conv2d(a, b, 3, 1, 1))

    def forward(self, x, bridges):
        res = []
        for i, up in enumerate(self.body):
            x = up(x, self.skip_conv[i](bridges[-i - 1]))
            res.append(x)
        return res

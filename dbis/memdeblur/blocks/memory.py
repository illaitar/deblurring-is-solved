"""The memory branch of MemDeblur (model/memdeblur.py of the authors): key/value encoders (the ResNet-50 stem and
layer1 of STCN, model/modules/mod_resnet.py), key projection, decoders and the memory bank with top-20 read-out."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ResidualBlocksWithInputConv


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        residual = self.downsample(x) if self.downsample is not None else x
        out += residual
        return self.relu(out)


class ResNetStem(nn.Module):
    """conv1 (7x7 / 2), bn1, relu, maxpool and layer1 (3 bottlenecks) of a ResNet-50 with 3 + extra input channels."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        ds = nn.Sequential(nn.Conv2d(64, 256, kernel_size=1, stride=1), nn.BatchNorm2d(256))
        self.layer1 = nn.Sequential(Bottleneck(64, 64, ds), Bottleneck(256, 64), Bottleneck(256, 64))

    def stem(self, x):
        return self.layer1(self.maxpool(self.relu(self.bn1(self.conv1(x)))))


class KeyEncoder(ResNetStem):
    def __init__(self):
        super().__init__(48)
        self.forward_resblocks = ResidualBlocksWithInputConv(48, 48, 2)

    def forward(self, f):
        return self.stem(self.forward_resblocks(f))


class ValueEncoder(ResNetStem):
    def __init__(self, in_channels=96):
        super().__init__(32)
        self.forward_resblocks = ResidualBlocksWithInputConv(in_channels, 32, 2)

    def forward(self, image, gt):
        return self.stem(self.forward_resblocks(torch.cat([image, gt], 1)))


class KeyProjection(nn.Module):
    def __init__(self, indim, keydim):
        super().__init__()
        self.key_proj = nn.Conv2d(indim, keydim, kernel_size=3, padding=1)

    def forward(self, x):
        return self.key_proj(x)


class Decoder(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, scale_factor=4):
        super().__init__()
        self.scale_factor = scale_factor
        self.forward_resblocks = ResidualBlocksWithInputConv(in_channels, out_channels, 2)
        self.upsample = nn.Sequential(nn.Conv2d(out_channels, out_channels * 16, kernel_size=3, padding=1),
                                      nn.PixelShuffle(scale_factor))

    def forward(self, x):
        x = self.forward_resblocks(x)
        return self.upsample(x) + F.interpolate(x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False)


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.key_encoder = KeyEncoder()
        self.value_encoder_mem = ValueEncoder()
        self.value_encoder_feat = ValueEncoder(112)
        self.key_proj = KeyProjection(256, keydim=64)
        self.decoder_mem = Decoder(in_channels=256, out_channels=64)
        self.decoder_feat = Decoder(in_channels=256, out_channels=64)

    def encode_value_mem(self, frame, gts):
        return self.value_encoder_mem(frame, gts).unsqueeze(2)

    def encode_value_feat(self, frame, gts):
        return self.value_encoder_feat(frame, gts).unsqueeze(2)

    def encode_key(self, frame):
        return self.key_proj(self.key_encoder(frame))


def softmax_w_top(x, top):
    top = min(top, x.shape[1])
    values, indices = torch.topk(x, k=top, dim=1)
    x_exp = torch.softmax(values, dim=1)
    x.zero_().scatter_(1, indices, x_exp)
    return x


class MemoryBank:
    """The authors' MemoryBank: keys and values of the last `mem_length` memorised frames (test_mem_length; None =
    all), affinity -|k|^2 + 2 k.q over sqrt(CK), softmax over the top_k (eval) or over all entries (training)."""

    def __init__(self, num_values, mem_length=5, top_k=20, training=False):
        self.num_values, self.mem_length, self.top_k, self.training = num_values, mem_length, top_k, training
        self.mem_k, self.mem_vs, self.CV = None, None, None

    def match_memory(self, qk):
        b, _, h, w = qk.shape
        qk = qk.flatten(start_dim=2)
        mk = self.mem_k
        a = mk.pow(2).sum(1).unsqueeze(2)
        bb = 2 * (mk.transpose(1, 2) @ qk)
        affinity = (-a + bb) / math.sqrt(mk.shape[1])
        if self.training:
            affinity = torch.softmax(affinity, dim=1)
        else:
            affinity = softmax_w_top(affinity, top=self.top_k)
        return [torch.bmm(mv, affinity).view(b, self.CV, h, w) for mv in self.mem_vs]

    def add_memory(self, key, values):
        if not isinstance(values, list):
            values = [values]
        key = key.flatten(start_dim=2)
        values = [v.flatten(start_dim=2) for v in values]
        if self.mem_k is None:
            self.mem_k, self.mem_vs, self.CV = key, values, values[0].shape[1]
            return
        self.mem_k = torch.cat([self.mem_k, key], 2)
        self.mem_vs = [torch.cat([m, v], 2) for m, v in zip(self.mem_vs, values)]
        if not self.training and self.mem_length is not None:
            self.mem_k = self.mem_k[..., -key.shape[-1] * self.mem_length:]
            self.mem_vs = [m[..., -values[0].shape[-1] * self.mem_length:] for m in self.mem_vs]

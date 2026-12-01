"""Residual dense blocks of ESTRNN (model/ESTRNN.py of the authors): dense_layer, RDB, RDNet, RDB_DS, the convs;
FastRDB (dbisf): the same block with every input map convolved once."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv1x1(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 1, stride, 0, bias=True)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride, 1, bias=True)


def conv5x5(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 5, stride, 2, bias=True)


def act(name):
    return {"gelu": nn.GELU, "relu": nn.ReLU, "relu6": nn.ReLU6, "elu": nn.ELU, "selu": nn.SELU, "celu": nn.CELU,
            "tanh": nn.Tanh, "leakyrelu": lambda: nn.LeakyReLU(0.1)}[name.lower()]()


class dense_layer(nn.Module):  # noqa: N801  (the authors' name)
    def __init__(self, cin, growth, activation="gelu"):
        super().__init__()
        self.conv = conv3x3(cin, growth)
        self.act = act(activation)

    def forward(self, x):
        return torch.cat((x, self.act(self.conv(x))), 1)


class RDB(nn.Module):
    """Residual dense block: num_layer dense layers, a 1x1 conv back to cin, plus the input."""

    def __init__(self, cin, growth, num_layer, activation="gelu"):
        super().__init__()
        c, mods = cin, []
        for _ in range(num_layer):
            mods.append(dense_layer(c, growth, activation))
            c += growth
        self.dense_layers = nn.Sequential(*mods)
        self.conv1x1 = conv1x1(c, cin)

    def forward(self, x):
        return self.conv1x1(self.dense_layers(x)) + x


class RDNet(nn.Module):
    """num_blocks RDBs in a chain, their outputs concatenated, then a 1x1 and a 3x3 conv (no activation)."""

    def __init__(self, cin, growth, num_layer, num_blocks, activation="gelu"):
        super().__init__()
        self.RDBs = nn.ModuleList(RDB(cin, growth, num_layer, activation) for _ in range(num_blocks))
        self.conv1x1 = conv1x1(num_blocks * cin, cin)
        self.conv3x3 = conv3x3(cin, cin)

    def forward(self, x):
        out, h = [], x
        for blk in self.RDBs:
            h = blk(h)
            out.append(h)
        return self.conv3x3(self.conv1x1(torch.cat(out, 1)))


class RDB_DS(nn.Module):  # noqa: N801
    """RDB then a stride-2 5x5 conv that doubles the channels."""

    def __init__(self, cin, growth, num_layer, activation="gelu"):
        super().__init__()
        self.rdb = RDB(cin, growth, num_layer, activation)
        self.down_sampling = conv5x5(cin, 2 * cin, stride=2)

    def forward(self, x):
        return self.down_sampling(self.rdb(x))


class FastRDB(nn.Module):
    """dbisf: an RDB computed without the growing concatenations. Dense layer l convolves cat(x, a_1 .. a_{l-1});
    split by input, that is the sum of one conv per input map. Here each map is convolved once, for all the layers
    that read it (x: one 3x3 conv with the outputs of all layers, a_j: one conv with the outputs of the layers after
    it), the partial sums are added before each GELU, and only the 1x1 conv reads the concatenation. The same
    multiply-adds, in a different order; built from a loaded RDB (no state dict of its own)."""

    def __init__(self, rdb):
        super().__init__()
        convs = [m.conv for m in rdb.dense_layers]
        self.cin, self.g, self.n = convs[0].in_channels, convs[0].out_channels, len(convs)
        self.act = rdb.dense_layers[0].act
        cin, g = self.cin, self.g
        p = lambda t: nn.Parameter(t.detach().clone(), requires_grad=False)  # noqa: E731
        self.wx = p(torch.cat([c.weight[:, :cin] for c in convs], 0))
        self.bx = p(torch.cat([c.bias for c in convs], 0))
        self.wa = nn.ParameterList(p(torch.cat([convs[k].weight[:, cin + j * g:cin + (j + 1) * g]
                                                for k in range(j + 1, self.n)], 0)) for j in range(self.n - 1))
        self.conv1x1 = rdb.conv1x1

    def forward(self, x):
        acc = list(F.conv2d(x, self.wx, self.bx, padding=1).split(self.g, 1))
        feats = [x]
        for j in range(self.n):
            a = self.act(acc[j])
            feats.append(a)
            if j < self.n - 1:
                for k, part in enumerate(F.conv2d(a, self.wa[j], padding=1).split(self.g, 1)):
                    acc[j + 1 + k] = acc[j + 1 + k] + part
        return self.conv1x1(torch.cat(feats, 1)) + x


def fast_rdbs(module):
    """Every RDB inside `module` replaced by its FastRDB (in place); returns module."""
    for name, child in module.named_children():
        if isinstance(child, RDB):
            setattr(module, name, FastRDB(child))
        else:
            fast_rdbs(child)
    return module

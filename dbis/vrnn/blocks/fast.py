"""dbisf-VRNN: the residual dense block without growing concatenations (FastRDB) and the stream step.

FastRDB(rdb): the same function as RDB (3 dense 3x3 layers + 1x1 + input) with each map convolved once for all later
layers: the input x by one conv c -> 3g (the x-part of the three dense convs), y1 by one conv g -> 2g, y2 by one g -> g;
partial sums before each ReLU. The same products, summed in another order (float rounding only)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FastRDB(nn.Module):
    def __init__(self, rdb):
        super().__init__()
        convs = [d.conv for d in rdb.dense_layers]
        assert len(convs) == 3, "FastRDB is written for num_layer = 3"
        g = convs[0].out_channels
        c = convs[0].in_channels
        self.g = g
        w1, w2, w3 = (cv.weight.detach() for cv in convs)
        self.wx = nn.Parameter(torch.cat([w1, w2[:, :c], w3[:, :c]], 0).contiguous(), requires_grad=False)
        self.bx = nn.Parameter(torch.cat([cv.bias.detach() for cv in convs], 0).contiguous(), requires_grad=False)
        self.wy1 = nn.Parameter(torch.cat([w2[:, c:c + g], w3[:, c:c + g]], 0).contiguous(), requires_grad=False)
        self.wy2 = nn.Parameter(w3[:, c + g:c + 2 * g].contiguous(), requires_grad=False)
        self.w4 = nn.Parameter(rdb.conv1x1.weight.detach().clone(), requires_grad=False)
        self.b4 = nn.Parameter(rdb.conv1x1.bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        g = self.g
        a = F.conv2d(x, self.wx, self.bx, padding=1)
        y1 = F.relu(a[:, :g])
        b = F.conv2d(y1, self.wy1, None, padding=1)
        y2 = F.relu(a[:, g:2 * g] + b[:, :g])
        y3 = F.relu(a[:, 2 * g:] + b[:, g:] + F.conv2d(y2, self.wy2, None, padding=1))
        return F.conv2d(torch.cat([x, y1, y2, y3], 1), self.w4, self.b4) + x


def swap_rdbs(module):
    """Every RDB inside module -> FastRDB (in place, after the weights are loaded)."""
    from .rdb import RDB
    for name, child in list(module.named_children()):
        if isinstance(child, RDB):
            setattr(module, name, FastRDB(child))
        else:
            swap_rdbs(child)

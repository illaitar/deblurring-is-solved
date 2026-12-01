"""Normalisation of DeblurGAN-v2. The authors run the generator in train mode at test time (predict.py,
test_metrics.py: "use actual stats in norm layers"), so with batch 1 every norm uses the statistics of the input.
BatchNorm keeps its running buffers in the weights; `batch_stats` picks input statistics (the authors' inference)
or the running ones (plain eval mode, the fastbl DeblurGANv2-MobileNet row)."""
import torch.nn as nn
import torch.nn.functional as F


class BatchNorm(nn.BatchNorm2d):
    def __init__(self, c, eps=1e-5, batch_stats=True):
        super().__init__(c, eps=eps)
        self.batch_stats = batch_stats

    def forward(self, x):
        if self.batch_stats:
            return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)


def InstanceNorm(c):
    """The FPN norm (get_norm_layer('instance'): affine=False); input statistics as in the authors' inference."""
    return nn.InstanceNorm2d(c, affine=False, track_running_stats=False)

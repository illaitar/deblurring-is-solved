"""The degradation bank of R2R at test time (DegradationMemory.get_deg_prompt / comprehensive_attention_processing of
net/feature_bank_5D.py): five banks of key / value prompts (denoise, derain, dehaze, deblur, lowlight), each cut to
its first T_max - T_max // 5 + 1 = 53 entries as load_prompts(drop_last=True) does. The 3D convolutions that update
the banks during training are not part of inference and are not kept."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TASKS = ("denoise", "derain", "dehaze", "deblur", "lowlight")


class DegradationMemory(nn.Module):
    def __init__(self, n=53, key_dim=64, value_dim=512, size=8):
        super().__init__()
        self.n, self.value_dim = n, value_dim
        self.register_buffer("bank_key", torch.zeros(len(TASKS) * n, key_dim, size, size))
        self.register_buffer("bank_value", torch.zeros(len(TASKS) * n, value_dim, size, size))

    def forward(self, qk, label=None):
        """qk [B, key_dim, 8, 8] -> readout [B, value_dim, 8, 8]. label: the task index for every sample (3 = deblur,
        as the authors' test_5D.py --mode 3) or None (the task with the highest top-k mean similarity)."""
        mk, mv = self.bank_key, self.bank_value
        n_total, n = mk.shape[0], self.n
        b, ck, h, w = qk.shape
        mk_flat = F.normalize(mk.reshape(n_total, -1), dim=1)
        qk_flat = F.normalize(qk.reshape(b, -1), dim=1)
        mv_flat = mv.reshape(n_total, -1)
        sim = torch.matmul(qk_flat, mk_flat.t()) / math.sqrt(ck * h * w)
        if label is None:
            scores = torch.stack([torch.topk(sim[:, i * n:(i + 1) * n], n, dim=1).values.mean(dim=1)
                                  for i in range(len(TASKS))], dim=1)
            label = torch.argmax(scores, dim=1)
        masks = torch.zeros(len(TASKS), n_total, dtype=torch.bool, device=mk.device)
        for i in range(len(TASKS)):
            masks[i, i * n:(i + 1) * n] = True
        sim = sim.clone()
        sim[~masks[label]] = -1e6
        out = torch.matmul(torch.softmax(sim, dim=1), mv_flat)
        return out.view(b, self.value_dim, h, w)

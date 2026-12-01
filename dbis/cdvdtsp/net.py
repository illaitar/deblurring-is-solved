"""The full networks: CDVDTSP (5-frame window -> centre frame, two cascade stages) and CDVDTSPNL (whole clip, two
stages of propagation + non-local attention), with restore() of dbis/restore.py, and fold() (checkpoint -> state dict).
See dbis/cdvdtsp/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from . import fast as _fast
from .blocks.propagation import Propagation
from .blocks.spynet import flow_warp
from .blocks.unet import SRN
from .encoder import CDVDTSPEncoder, CDVDTSPNLEncoder, mean_filter


class CDVDTSP(Restorer, CDVDTSPEncoder):
    """CDVD_TSP(n_sequence=5, n_resblock=3, n_feat=32, is_mask_filter=True) of the authors' inference.py.
    forward(x (b, 5, 3, h, w) in [0, 1], h and w multiples of 4) -> (b, 3, h, w): the second stage's restoration of the
    centre frame (the authors' output). exact_corr: the PWC-Net cost volume rounded as the authors' CuPy kernel.
    restore(frames): every frame t from the window [t-2 .. t+2]; at the ends of the clip the window is completed as the
    authors' inference.py --border does (frames 0, 1 before the clip, t-2, t-1 after it). The benchmark ran without
    --border, so it has no output for the first and last two frames of a sequence; the other frames are the same.
    precision: the benchmark's preset is fp16 (autocast; the cost volume stays float32, as in the adapter).
    fast=True (dbisf-CDVD-TSP, dbis/cdvdtsp/fast.py): every stage-1 reconstruction and every PWC-Net pyramid computed
    once per clip instead of once per window, plain float32 cost volume, the U-Net in channels_last; compile=... in
    restore() compiles the two pieces (frame pyramid, cascade step)."""
    kind = "video"
    min_frames = 2
    train_checkpoint = ("ResBlock",)

    def __init__(self, n_resblock=3, n_feat=32, precision="fp16", exact_corr=True, fast=False):
        super().__init__(n_resblock, n_feat)
        self.precision, self.fast = precision, fast
        self.flow_net.moduleNetwork.exact = exact_corr and not fast

    # ---------------------------------------------------------------- dbisf
    def fast_setup(self):
        """After the weights are loaded (once): the U-Net's weights in channels_last, PWC-Net's decoder weights padded
        to multiples of 8 input channels (fast.tsp_setup)."""
        if not getattr(self, "_fast_ready", False):
            self.recons_net.to(memory_format=torch.channels_last)
            _fast.tsp_setup(self)
            object.__setattr__(self, "_fast_ready", True)

    def fast_feat(self, img):
        return _fast.tsp_feats(self, img)

    def fast_step(self, prev, cur, nxt, fp, fc, fn):
        return _fast.tsp_step(self, prev, cur, nxt, fp, fc, fn)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fc", None) is None:
            object.__setattr__(self, "_fc", tuple(torch.compile(f, mode=mode, dynamic=False)
                                                  for f in (self.fast_feat, self.fast_step)))

    def forward(self, x):
        f = [x[:, i] for i in range(5)]
        r1 = self.recons_net(self.stage_input(f[0], f[1], f[2]))
        r2 = self.recons_net(self.stage_input(f[1], f[2], f[3]))
        r3 = self.recons_net(self.stage_input(f[2], f[3], f[4]))
        return self.recons_net(self.stage_input(r1, r2, r3))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": 5, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None or o["window"] != 5:
            raise ValueError("CDVD-TSP runs on whole frames with 5-frame windows (tile=None, window=5)")

    def _pad(self, x):
        return 4, 1

    def _restore_video(self, x, y, o, prep, put):
        b, t, _, h, w = x.shape
        if t < self.min_frames:
            raise ValueError(f"CDVD-TSP needs at least {self.min_frames} frames, got {t}")
        mult, _ = self._pad(x)
        ph, pw = (-h) % mult, (-w) % mult
        idx = [0, 1] + list(range(t)) + [t - 2, t - 1]          # inference.py gene_seq with --border
        if self.fast:
            self.fast_setup()
            st = _fast.TSPStream(self, *(getattr(self, "_fc", None) or (self.fast_feat, self.fast_step)))
            for k, i in enumerate(idx):
                xi = prep(x[:, i])
                if ph or pw:
                    xi = F.pad(xi, (0, pw, 0, ph), mode="replicate")
                with torch.autocast(xi.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                    out = st.push(xi)
                if out is not None:                              # rounded to uint8 on the GPU, then copied
                    put(y[:, k - 4], out.float()[..., :h, :w])
            return
        fwd = getattr(self, "_compiled", None) or self.forward
        for c in range(t):
            xw = prep(x[:, idx[c:c + 5]])
            if ph or pw:
                xw = F.pad(xw.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(b, 5, 3, h + ph, w + pw)
            with torch.autocast(xw.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                out = fwd(xw).float()
            put(y[:, c], out[..., :h, :w].to(y.device))


class CDVDTSPNL(Restorer, CDVDTSPNLEncoder):
    """Deblur(num_feat=64, num_block=3) of the authors (basicsr/archs/deblur_arch.py): forward(lrs (b, t, 3, h, w) in
    [0, 1], h and w multiples of 16) -> (b, t, 3, h, w), one_stage applied twice. restore(frames): the authors' test
    clips (window 10, no overlap, the last clip moved back to end at the last frame and only its new frames kept), the
    frames replicate-padded to a multiple of 16 as the benchmark adapter; precision fp16 (the benchmark's preset).
    fast=True (dbisf-CDVD-TSPNL, dbis/cdvdtsp/fast.py): the same clips; 3-D convs as 2-D convs, the attention's
    patches as reshapes, the sharpness prior batched; compile=... in restore() compiles one stage (used twice). The
    benchmark stepper (factory) also reuses flows and features between its sliding windows and computes only the
    emitted frame in stage 2."""
    kind = "video"
    min_frames = 2
    train_checkpoint = ("ResidualBlockNoBN", "ResBlock")

    def __init__(self, num_feat=64, num_block=3, window=10, precision="fp16", fast=False):
        super().__init__(num_feat)
        self.num_feat = num_feat
        self.forward_propagation = Propagation(num_feat, num_block, backward=False)
        self.backward_propagation = Propagation(num_feat, num_block, backward=True)
        self.fusion = nn.Conv3d(num_feat * 2 + 1, num_feat, 1, 1, 0, bias=True)
        self.srn = SRN()
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.window, self.precision, self.fast = window, precision, fast

    # ---------------------------------------------------------------- dbisf (frames of one clip: (t, 3, h, w))
    fast_channels_last = False          # compiled: the same speed as NCHW (576 vs 575 ms), eager slower

    def fast_setup(self):
        """After the weights are loaded (once): 2-D forms of the 3-D conv weights, channels_last layouts."""
        if not getattr(self, "_fast_ready", False):
            _fast.nl_setup(self, self.fast_channels_last)
            object.__setattr__(self, "_fast_ready", True)

    def fast_stage(self, lrs):
        """one_stage on (t, 3, h, w)."""
        fb = _fast.nl_flows(self, lrs[:-1], lrs[1:])
        ff = _fast.nl_flows(self, lrs[1:], lrs[:-1])
        return _fast.nl_stage(self, lrs, _fast.nl_extract(self, lrs), ff, fb)

    def fast_extract(self, x):
        return _fast.nl_extract(self, x)

    def fast_pair(self, a, b):
        """Flows of the frame pair (a, b) = clip frames (i, i + 1): (backward flow, forward flow) of pair i."""
        fl = _fast.nl_flows(self, torch.cat([a, b]), torch.cat([b, a]))
        return fl[0:1], fl[1:2]

    def fast_emit0(self, lrs, f, ff, fb):
        return _fast.nl_emit0(self, lrs, f, ff, fb)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fc", None) is None:
            object.__setattr__(self, "_fc", torch.compile(self.fast_stage, mode=mode, dynamic=False))

    def get_flow(self, x):
        b, t, c, h, w = x.size()
        x_1 = x[:, :-1, :, :, :].reshape(-1, c, h, w)
        x_2 = x[:, 1:, :, :, :].reshape(-1, c, h, w)
        flows_backward = self.spynet(x_1, x_2).view(b, t - 1, 2, h, w)
        flows_forward = self.spynet(x_2, x_1).view(b, t - 1, 2, h, w)
        return flows_forward, flows_backward

    @staticmethod
    def get_tsp(ref, nbrs):
        with torch.no_grad():
            ref = mean_filter(ref, ref.size(1), 5)
            nbrs = [mean_filter(im, im.size(1), 5) for im in nbrs]
            diff = torch.zeros_like(ref)
            for nb in nbrs:
                diff = diff + (nb - ref).pow(2)
            diff = diff / (2 * 1.0 * 1.0)
            return torch.exp(-torch.sqrt(torch.sum(diff, dim=1, keepdim=True)))

    def one_stage(self, lrs):
        ff, fb = self.get_flow(lrs)
        b, t, c, h, w = lrs.size()
        _, _, feat = self.encode(lrs)
        bwd = self.backward_propagation(feat, fb)
        fwd = self.forward_propagation(feat, ff)
        tsp = []
        with torch.no_grad():
            for i in range(t):
                this_f = feat[:, i]
                if i == 0:
                    right = flow_warp(bwd[:, :, i + 1], fb[:, i].permute(0, 2, 3, 1))
                    tsp.append(self.get_tsp(this_f, [this_f, right]))
                elif i == t - 1:
                    left = flow_warp(fwd[:, :, i - 1], ff[:, i - 1].permute(0, 2, 3, 1))
                    tsp.append(self.get_tsp(this_f, [left, this_f]))
                else:
                    left = flow_warp(fwd[:, :, i - 1], ff[:, i - 1].permute(0, 2, 3, 1))
                    right = flow_warp(bwd[:, :, i + 1], fb[:, i].permute(0, 2, 3, 1))
                    tsp.append(self.get_tsp(this_f, [left, right]))
        tsp = torch.stack(tsp, dim=2)
        fused = self.lrelu(self.fusion(torch.cat([bwd, fwd, tsp], dim=1)))
        out = self.srn(fused.permute(0, 2, 1, 3, 4).reshape(b * t, self.num_feat, h, w)).reshape(b, t, 3, h, w)
        return out.contiguous() + lrs

    def forward(self, lrs):
        return self.one_stage(self.one_stage(lrs))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("CDVD-TSPNL runs on whole frames (tile=None)")

    def _pad(self, x):
        return 16, 1

    def _plan(self, t, n):
        if t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _restore_video(self, x, y, o, prep, put):
        if not self.fast:
            return super()._restore_video(x, y, o, prep, put)
        b, t, _, h, w = x.shape                                   # dbisf: as Restorer._restore_video, but the output
        if t < self.min_frames:                                   # is rounded to uint8 on the GPU before the copy
            raise ValueError(f"{type(self).__name__} needs at least {self.min_frames} frames, got {t}")
        mult, least = self._pad(x)
        ph, pw = max(least, -(-h // mult) * mult) - h, max(least, -(-w // mult) * mult) - w
        for s, e, lo, hi in self._plan(t, o["window"]):
            xw = prep(x[:, s:e])
            if ph or pw:
                xw = F.pad(xw.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(b, e - s, 3, h + ph, w + pw)
            out = self._window(xw, o)[..., :h, :w]
            put(y[:, lo:hi], out[:, lo - s:hi - s])

    def _window(self, x, o):
        if self.fast:
            self.fast_setup()
            stage = getattr(self, "_fc", None) or self.fast_stage
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return torch.stack([stage(stage(x[i])) for i in range(x.shape[0])]).float()
        fwd = getattr(self, "_compiled", None) or self.forward
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(x).float()


def fold(*sds):
    """The authors' checkpoint -> our state dict: CDVD_TSP_*.pt is already the state dict (210 tensors, same names);
    CDVD-TSPNL *.pth keeps it under "params" (154 tensors incl. SpyNet's mean / std buffers). "module." is dropped."""
    sd = sds[0]
    for k in ("params", "state_dict"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

"""The full network of MemDeblur (the authors' model/memdeblur.Model with config/memdeblur_gopro_ori.yml) and fold().
See dbis/memdeblur/__init__.py for the credits. dbisf (fast=True): blocks/fast.py, the methods under "dbisf" below."""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.common import ResidualBlocksWithInputConv, ResidualBlocksWithoutInputConv, conv5x5, lrelu
from .blocks.fast import FAST_KERNELS, FastBank, FastParts
from .blocks.memory import Memory, MemoryBank
from .encoder import MemDeblurEncoder


class MemDeblur(Restorer, MemDeblurEncoder):
    """forward(x (B, T, 3, H, W) RGB in [0, 1]) -> (B, T, 3, H, W) float, unclamped: the authors' bidirectional pass
    over the whole clip, output of the last (full) scale. As the benchmark adapter feeds it: replicate pad to a
    multiple of 4, channels flipped to BGR, x - 0.5 in, y + 0.5 out."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("ResidualBlockNoBN",)
    fast_exact_select = False      # dbisf: True selects the top 20 on the authors' float32 affinity (checks)

    def __init__(self, mid_channels=64, mem_every=(1, 2, 5), num_blocks_forward=30, num_blocks_backward=10,
                 scales=(4, 2, 1), test_mem_length=5, bgr=True, window=None, precision="fp16", fast=False):
        super().__init__()
        self.mid_channels, self.mem_every, self.scales = mid_channels, list(mem_every), list(scales)
        self.test_mem_length, self.bgr, self.window, self.precision = test_mem_length, bgr, window, precision
        self.fast = fast
        n_feats, c = 16, mid_channels
        self.upsampling = nn.Sequential(
            nn.ConvTranspose2d(c, 2 * n_feats, kernel_size=3, stride=2, padding=1, output_padding=1), lrelu(),
            nn.ConvTranspose2d(2 * n_feats, n_feats, kernel_size=3, stride=2, padding=1, output_padding=1), lrelu(),
            conv5x5(n_feats, 3, stride=1))
        self.forward_input_convs = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(c + 48 * k + 64 * 3, c, 3, 1, 1, bias=True), lrelu()) for k in (2, 3, 3)])
        self.forward_resblocks = ResidualBlocksWithoutInputConv(c, num_blocks_forward)
        self.backward_resblocks = ResidualBlocksWithInputConv(c * 2 + 48 * 2, c, num_blocks_backward)
        self.fusion = nn.Conv2d(c * 2, c, 1, 1, 0, bias=True)
        self.lrelu = lrelu()
        self.memory = Memory()

    # ---------------------------------------------------------------- restore()
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": self.window, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("MemDeblur runs on whole frames (tile=None)")

    def _plan(self, t, n):
        """None: the whole clip as one window (the authors' test_frames = -1). n: non-overlapping n-frame clips, the
        last one moved back to end at the last frame."""
        if n is None or t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _window(self, x, o):
        if self.fast:
            dtype = torch.float16 if o["precision"] == "fp16" else torch.float32
            with torch.autocast(x.device.type, enabled=False):
                return self.fast_forward(x, dtype).float()
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return self.forward(x).float()

    def _compile(self, mode):
        """restore(compile=...): dbisf compiles its per-frame blocks one by one (fixed shapes; the memory read-out, whose
        bank grows, stays eager); dbis the whole forward."""
        if not self.fast:
            return super()._compile(mode)
        if self.__dict__.get("_fk_mode") is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 256))
            self.__dict__["_fk_mode"] = mode

    # ---------------------------------------------------------------- dbisf (fast=True), blocks/fast.py
    def fast_parts(self, dtype=torch.float16):
        """The float16 / float32 channels_last copy of the modules (BatchNorms folded), made once per dtype."""
        cache = self.__dict__.setdefault("_fp", {})
        if dtype not in cache:
            cache[dtype] = FastParts(self, dtype)
        return cache[dtype]

    def kernels(self, dtype=torch.float16, compiler=None):
        """The per-frame blocks (down, key, bwd, fwd, dec_feat, dec_mem, val_feat, val_mem) of FastParts, eager or
        compiled (compiler: a function -> function; default torch.compile in the mode restore(compile=...) set)."""
        P = self.fast_parts(dtype)
        mode = self.__dict__.get("_fk_mode")
        if compiler is None and not mode:
            return P
        if compiler is not None:
            return types.SimpleNamespace(**{n: compiler(getattr(P, n)) for n in FAST_KERNELS})
        cache = self.__dict__.setdefault("_fk", {})
        if dtype not in cache:
            cache[dtype] = types.SimpleNamespace(
                **{n: torch.compile(getattr(P, n), mode=mode, dynamic=False) for n in FAST_KERNELS})
        return cache[dtype]

    def fast_prep(self, x):
        """(n, 3, H, W) RGB in [0, 1] -> the network's input: replicate pad to 4, BGR, x - 0.5, float32 channels_last."""
        H, W = x.shape[-2:]
        ph, pw = (4 - H % 4) % 4, (4 - W % 4) % 4
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        if self.bgr:
            x = x.flip(1)
        return (x.float() - 0.5).contiguous(memory_format=torch.channels_last)

    def fast_post(self, y, H, W):
        if self.bgr:
            y = y.flip(1)
        return (y + 0.5)[..., :H, :W]

    def fast_forward(self, x, dtype=torch.float16):
        """forward() on the fast path: (B, T, 3, H, W) RGB in [0, 1] -> (B, T, 3, H, W) in dtype."""
        H, W = x.shape[-2:]
        xs = [self.fast_prep(x[:, i]) for i in range(x.shape[1])]
        y = self.fast_net(xs, dtype)
        return torch.stack([self.fast_post(o, H, W) for o in y], 1)

    @staticmethod
    def _scale_hw(h_ori, w_ori, scale):
        if scale == 1:
            return h_ori, w_ori
        h, w = h_ori // scale, w_ori // scale
        return 4 * (h // 4) + (4 if h % 4 else 0), 4 * (w // 4) + (4 if w % 4 else 0)

    def fast_backward(self, K, down, keys, keep_all=True):
        """The backward recurrent pass over the window: (features of every frame or only of frame 0, bank_b)."""
        t, c = len(down), self.mid_channels
        bank_b = FastBank(self.test_mem_length, exact_select=self.fast_exact_select)
        store = set(range(2, t, self.mem_every[-1])) | {t - 1}
        feats, prev = [None] * t, None
        for i in range(t - 1, -1, -1):
            d = down[i]
            n, ch, h, w = d.shape
            if i == t - 1:
                z = torch.zeros(n, c * 2 + ch, h, w, dtype=d.dtype, device=d.device).to(memory_format=torch.channels_last)
                feat = K.bwd(d, z)
            else:
                m = K.dec_feat(bank_b.match(keys[i])[0])[..., :h, :w]
                feat = K.bwd(d, down[i + 1], m, prev)
            if i in store:
                bank_b.add(keys[i], [K.val_feat(d, feat)])
            if keep_all or i == 0:
                feats[i] = feat
            prev = feat
        return feats, bank_b

    def fast_frame(self, K, s, x, d, k, back, bank_b, bank_f, prev, out_prev, dtype):
        """Frame i at scale s of the forward pass: bank_f / prev None for i = 0 (zeros, as the authors), out_prev the
        frame's output at the previous scale. -> (out, feat, d, k) at this scale."""
        scale = self.scales[s]
        h_cur, w_cur = self._scale_hw(x.shape[-2], x.shape[-1], scale)
        h, w = h_cur // 4, w_cur // 4
        du = []
        if s != 0:
            du = [K.down(F.interpolate(out_prev, size=(h_cur, w_cur), mode="bilinear", align_corners=False))]
        if scale != 1:
            x = F.interpolate(x, size=(h_cur, w_cur), mode="bilinear", align_corners=False)
            d = K.down(x.to(dtype))
            k = K.key(d)
            back = F.interpolate(back, size=(h, w), mode="bilinear", align_corners=False)
        future = K.dec_feat(bank_b.match(k)[0])[..., :h, :w]
        if bank_f is None:
            z = torch.zeros(d.shape[0], self.mid_channels * 3 + 48, h, w, dtype=d.dtype, device=d.device)
            parts = [d, future, *du, z.to(memory_format=torch.channels_last)]
        else:
            m, f = bank_f.match(k)
            parts = [d, future, *du, prev[0], K.dec_feat(f)[..., :h, :w], prev[1], K.dec_mem(m)[..., :h, :w]]
        out, feat = K.fwd(s, x, back, *parts)
        return out, feat, d, k

    def fast_net(self, xs, dtype=torch.float16):
        """net() on the fast path: xs = [(n, 3, H, W)] centred BGR inputs (fast_prep) -> [(n, 3, H, W)] outputs of the
        full scale, centred, in dtype."""
        K = self.kernels(dtype)
        down = [K.down(x.to(dtype)) for x in xs]
        keys = [K.key(d) for d in down]
        feat_backs, bank_b = self.fast_backward(K, down, keys, True)
        bank_f = FastBank(self.test_mem_length, exact_select=self.fast_exact_select)
        outs = None
        for s in range(len(self.scales)):
            new, prev = [], None
            for i, x in enumerate(xs):
                out, feat, d, k = self.fast_frame(K, s, x, down[i], keys[i], feat_backs[i], bank_b, bank_f if i else None,
                                                  prev, outs[i] if s else None, dtype)
                if i % self.mem_every[s] == 0:
                    bank_f.add(k, [K.val_mem(d, K.down(out)), K.val_feat(d, feat)])
                prev = (d, feat)
                new.append(out)
            outs = new
        return outs

    def fast_first(self, K, x0, down, keys, dtype=torch.float16):
        """The output of the first frame of a window (what the benchmark's stream emits) on the fast path: the
        backward pass over the window, then the forward pass of frame 0 only (frame 0 reads no forward memory: the
        authors feed it zeros), at every scale. The same result as fast_net(window)[0]."""
        feats, bank_b = self.fast_backward(K, down, keys, False)
        out = None
        for s in range(len(self.scales)):
            out, _, _, _ = self.fast_frame(K, s, x0, down[0], keys[0], feats[0], bank_b, None, None, out, dtype)
        return out

    # ---------------------------------------------------------------- the network
    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (4 - H % 4) % 4, (4 - W % 4) % 4
        if ph or pw:
            b, t = x.shape[:2]
            x = F.pad(x.flatten(0, 1), (0, pw, 0, ph), mode="replicate").view(b, t, 3, H + ph, W + pw)
        if self.bgr:
            x = x.flip(2)
        y = self.net(x - 0.5)[-1]
        if self.bgr:
            y = y.flip(2)
        return (y + 0.5)[..., :H, :W]

    def net(self, inputs):
        """The authors' Model.forward on centred inputs; returns the outputs of every scale."""
        mem = self.memory
        training = self.training
        bank_f = MemoryBank(2, self.test_mem_length, training=training)
        bank_b = MemoryBank(1, self.test_mem_length, training=training)
        n, t, _, h_ori, w_ori = inputs.size()
        c = self.mid_channels
        outputs = [[] for _ in self.scales]
        down, keys = [], []
        for i in range(t):
            down.append(self.downsampling(inputs[:, i]))
            keys.append(mem.encode_key(down[-1]))

        # backward pass
        feat_backs = []
        h, w = h_ori // 4, w_ori // 4
        prev_feat = None
        store_b = (list(range(t - 1, -1, -self.mem_every[-1])) if training else list(range(2, t, self.mem_every[-1]))) + [t - 1]
        for i in range(t - 1, -1, -1):
            d = down[i]
            if i == t - 1:
                feat = torch.cat([d, d.new_zeros(n, c * 2 + d.shape[1], h, w)], dim=1)
            else:
                feat = mem.decoder_feat(bank_b.match_memory(keys[i])[0])[..., :h, :w]
                feat = torch.cat([d, down[i + 1], feat, prev_feat], dim=1)
            feat = self.backward_resblocks(feat)
            if i in store_b:
                bank_b.add_memory(keys[i], mem.encode_value_feat(d, feat))
            feat_backs.append(feat)
            prev_feat = feat
        feat_backs = feat_backs[::-1]

        # forward pass at every scale
        for s, scale in enumerate(self.scales):
            if scale != 1:
                h_cur, w_cur = h_ori // scale, w_ori // scale
                h_cur = 4 * (h_cur // 4) + (4 if h_cur % 4 != 0 else 0)
                w_cur = 4 * (w_cur // 4) + (4 if w_cur % 4 != 0 else 0)
            else:
                h_cur, w_cur = h_ori, w_ori
            h, w = h_cur // 4, w_cur // 4
            for i in range(t):
                if s != 0:
                    d_du = self.downsampling(F.interpolate(outputs[s - 1][i], size=(h_cur, w_cur), mode="bilinear",
                                                           align_corners=False))
                if scale != 1:
                    x_cur = F.interpolate(inputs[:, i], size=(h_cur, w_cur), mode="bilinear", align_corners=False)
                    d = self.downsampling(x_cur)
                    k = mem.encode_key(d)
                    back = F.interpolate(feat_backs[i], size=(h, w), mode="bilinear", align_corners=False)
                else:
                    x_cur, d, k, back = inputs[:, i], down[i], keys[i], feat_backs[i]
                future = mem.decoder_feat(bank_b.match_memory(k)[0])[..., :h, :w]
                if i == 0:
                    zeros = d.new_zeros(n, c * 3 + 48, h, w)
                    feat = torch.cat([d, future, zeros] if s == 0 else [d, future, d_du, zeros], dim=1)
                else:
                    m, f = bank_f.match_memory(k)
                    f = mem.decoder_feat(f)[..., :h, :w]
                    dm = mem.decoder_mem(m)[..., :h, :w]
                    feat = torch.cat([d, future, prev_d, f, prev_feat, dm] if s == 0 else
                                     [d, future, d_du, prev_d, f, prev_feat, dm], dim=1)
                feat = self.forward_resblocks(self.forward_input_convs[s](feat))
                out = self.lrelu(self.fusion(torch.cat([back, feat], dim=1)))
                out = self.upsampling(out)
                out += x_cur
                outputs[s].append(out)
                if i % self.mem_every[s] == 0:
                    bank_f.add_memory(k, [mem.encode_value_mem(d, self.downsampling(out)), mem.encode_value_feat(d, feat)])
                prev_d, prev_feat = d, feat
        return [torch.stack(o, dim=1) for o in outputs]


UNUSED = ("conv_hr.", "conv_last.")          # defined by the authors, never called in forward


def fold(sd):
    """The authors' checkpoint (key "state_dict" of memdeblur_gopro_ori.pth.tar, keys model.* of their wrapper Model)
    -> the state dict of MemDeblur: prefixes module. / model. stripped, the unused conv_hr / conv_last dropped,
    num_batches_tracked of the BatchNorms dropped (eval only)."""
    if "state_dict" in sd:
        sd = sd["state_dict"]
    out = {}
    for k, v in sd.items():
        for p in ("module.", "model."):
            if k.startswith(p):
                k = k[len(p):]
        if k.startswith(UNUSED) or k.endswith("num_batches_tracked"):
            continue
        out[k] = v
    return out

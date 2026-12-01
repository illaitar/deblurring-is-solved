"""The full networks of the family: STDAN (STDAN-Stack of the authors: the 3-frame network applied to frames (0,1,2), (1,2,3),
(2,3,4) of a 5-frame window and once more to the three results; restore() of dbis/restore.py) and fold() (the
authors' checkpoint -> the state dict), and STDANetPP (STDANet++, a bidirectional recurrent network over
clips). See dbis/stdan/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.attention import DeformableAttnBlock
from .blocks.common import ResBlock
from .encoder import STDANEncoder, STDANetPPEncoder


class STDAN(Restorer, STDANEncoder):
    """forward(x (b, 5, 3, h, w) in [0, 1]) -> the restored centre frame (b, 3, h, w) (the authors' 'out'); h and w are
    replicate-padded to a multiple of 4 inside, as the benchmark adapter does. net3(x (b, 3, 3, h, w)) is the authors'
    3-frame STDAN (models/model/STDAN.py), the module names of STDAN_Stack.recons_net.
    restore(frames): a 5-frame window per output frame, stride 1, the first / last two frames with a window padded by
    repeating the end frame (eval/adapters/stdan.py); precision fp16 by default (the benchmark's choice by its 0.05 dB
    rule; the deformable attention sampling always runs in fp32, as the authors' op)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("ResBlock", "DeformableAttnBlock")

    def __init__(self, in_channels=3, out_channels=3, n_feat=32, n_resblock=3, kernel_size=5, precision="fp16",
                 fast=False):
        super().__init__(in_channels, n_feat)
        c4 = 4 * n_feat
        self.precision, self.fast = precision, fast
        self.decoder_second = nn.Sequential(*[ResBlock(c4, kernel_size) for _ in range(n_resblock)], nn.Sequential(
            nn.ConvTranspose2d(c4, 2 * n_feat, 3, 2, 1, output_padding=1), nn.LeakyReLU(0.1, inplace=True)))
        self.decoder_first = nn.Sequential(*[ResBlock(2 * n_feat, kernel_size) for _ in range(n_resblock)], nn.Sequential(
            nn.ConvTranspose2d(2 * n_feat, n_feat, 3, 2, 1, output_padding=1), nn.LeakyReLU(0.1, inplace=True)))
        self.outBlock = nn.Sequential(*[ResBlock(n_feat, kernel_size) for _ in range(n_resblock)],
                                      nn.Conv2d(n_feat, out_channels, kernel_size, 1, kernel_size // 2))
        self.MMA = DeformableAttnBlock(n_heads=4, d_model=c4, n_levels=3, n_points=12, fusion=False)
        self.MSA = DeformableAttnBlock(n_heads=4, d_model=c4, n_levels=3, n_points=12, fusion=True)
        self.motion_branch = nn.Sequential(
            nn.Conv2d(2 * c4, 48, 3, 1, 8, dilation=8), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(48, 32, 3, 1, 16, dilation=16), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 16, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))
        self.motion_out = nn.Conv2d(16, 2, 3, 1, 1)
        if fast:
            self.MMA.defor_attn.fast = self.MSA.defor_attn.fast = True

    def estimate_flow(self, f1, f2):
        return self.motion_out(self.motion_branch(torch.cat([f1, f2], 1)))

    def net3(self, x):
        b, n, c, h, w = x.shape
        f1, f2, f4 = self.encode(x.reshape(b * n, c, h, w))
        f4 = f4.view(b, n, -1, h // 4, w // 4)
        a, z = f4[:, :-1].reshape(-1, *f4.shape[2:]), f4[:, 1:].reshape(-1, *f4.shape[2:])
        ff = self.estimate_flow(a, z).view(b, n - 1, 2, h // 4, w // 4)
        fb = self.estimate_flow(z, a).view(b, n - 1, 2, h // 4, w // 4)
        frame = self.MMA(f4, f4, ff, fb)
        y = self.decoder_second(self.MSA(frame, f4, ff, fb))
        y = self.decoder_first(y + f2.view(b, n, -1, h // 2, w // 2)[:, 1])
        return self.outBlock(y + f1.view(b, n, -1, h, w)[:, 1])

    def forward(self, x):
        b, t, c, h, w = x.shape
        ph, pw = -h % 4, -w % 4
        if ph or pw:
            x = F.pad(x.reshape(b * t, c, h, w), (0, pw, 0, ph), mode="replicate").view(b, t, c, h + ph, w + pw)
        r = [self.net3(x[:, i:i + 3]) for i in range(3)]
        return self.net3(torch.stack(r, 1))[..., :h, :w]

    # ------------------------------------------------------------ dbisf: the stream with shared work
    # A window of output frame i is E[i .. i + 4] of the clip with its ends repeated twice (E = x0 x0 x0 .. xT-1 xT-1
    # xT-1); its first-stage triples are centred at E[i+1], E[i+2], E[i+3], so the window of frame i + 1 shares two of
    # the three first-stage results with it, and every first- and second-stage triple shares two frame encodings and one
    # pair of flows with the triple before it. fast_step() computes only what is new for one pushed frame: one
    # encoding, one pair of flows (both directions) and one first-stage net3 head, then the same for the second stage.
    # The arithmetic of every part is that of forward(); only the batch sizes of the encoder and flow calls differ.
    def _enc(self, x):
        return self.encode(x)                                           # (b, 3, h, w) -> f1, f2, f4

    def _flows(self, a, z):
        """a, z (b, c, h/4, w/4) -> flow a -> z and z -> a, (b, 1, 2, h/4, w/4) each (net3's ff, fb of one pair)."""
        b = a.shape[0]
        fl = self.estimate_flow(torch.cat([a, z]), torch.cat([z, a]))
        return fl[:b, None], fl[b:, None]

    def _head(self, f4s, ff, fb, f2c, f1c):
        """net3 after the encoder and the flows: f4s (b, 3, c, h/4, w/4), ff / fb (b, 2, 2, h/4, w/4), the centre
        frame's f2 and f1 -> the restored centre frame."""
        y = self.decoder_second(self.MSA(self.MMA(f4s, f4s, ff, fb), f4s, ff, fb))
        return self.outBlock(self.decoder_first(y + f2c) + f1c)

    def fast_prefill(self, xs):
        """The first four frames of E (list of (b, 3, h, w)) -> the state of fast_step (see there)."""
        f = [self._enc(x) for x in xs]
        fl = [self._flows(f[i][2], f[i + 1][2]) for i in range(3)]
        r = [self._head(torch.stack([f[k - 1][2], f[k][2], f[k + 1][2]], 1), torch.cat([fl[k - 1][0], fl[k][0]], 1),
                        torch.cat([fl[k - 1][1], fl[k][1]], 1), f[k][1], f[k][0]) for k in (1, 2)]
        g = [self._enc(ri) for ri in r]
        gf, gb = self._flows(g[0][2], g[1][2])
        return (f[2][2], f[3][2], f[3][0], f[3][1], fl[2][0], fl[2][1], g[0][2], g[1][2], g[1][0], g[1][1], gf, gb)

    def fast_step(self, x, a4, b4, b1, b2, fab, bab, g4a, g4b, g1b, g2b, gfab, gbab):
        """Push E[e] (x): the state holds the encodings of E[e-2] (f4) and E[e-1] (f1, f2, f4) and the flows between
        them, and the same for the first-stage results r[e-3], r[e-2]. Returns the output of the window E[e-4 .. e]
        (sequence frame e - 4) and the new state."""
        f1, f2, f4 = self._enc(x)
        ff, fb = self._flows(b4, f4)
        r = self._head(torch.stack([a4, b4, f4], 1), torch.cat([fab, ff], 1), torch.cat([bab, fb], 1), b2, b1)
        g1, g2, g4 = self._enc(r)
        gf, gb = self._flows(g4b, g4)
        out = self._head(torch.stack([g4a, g4b, g4], 1), torch.cat([gfab, gf], 1), torch.cat([gbab, gb], 1), g2b, g1b)
        return out, (b4, f4, f1, f2, ff, fb, g4b, g4, g1, g2, gf, gb)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_compiled_step", None) is None:
            object.__setattr__(self, "_compiled_step", torch.compile(self.fast_step, mode=mode, dynamic=False))
            object.__setattr__(self, "_compiled_mode", mode)

    def _restore_fast(self, x, y, o, prep, put):
        b, t, _, h, w = x.shape
        ph, pw = -h % 4, -w % 4
        step = getattr(self, "_compiled_step", None) or self.fast_step
        graphs = getattr(self, "_compiled_mode", "") in ("reduce-overhead", "max-autotune")    # CUDA graphs
        E = [0, 0] + list(range(t)) + [t - 1, t - 1]

        def frame(i, j):
            f = prep(x[i, j:j + 1])
            return F.pad(f, (0, pw, 0, ph), mode="replicate") if ph or pw else f
        for i in range(b):
            with torch.autocast(x.device.type if x.is_cuda else "cuda", dtype=torch.float16,
                                enabled=o["precision"] == "fp16"):
                s = self.fast_prefill([frame(i, j) for j in E[:4]])
                for k in range(t):
                    if graphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    out, s = step(frame(i, E[k + 4]), *s)
                    if graphs:                   # graph outputs are overwritten by the next replay: keep copies
                        s = tuple(v.clone() for v in s)
                    put(y[i, k], out[0, :, :h, :w].float().to(y.device))

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": 5, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("STDAN runs on whole frames (tile=None)")
        if o["window"] != 5:
            raise ValueError("STDAN: window is 5 (STDAN-Stack takes 5 frames)")

    def _restore_video(self, x, y, o, prep, put):
        """One 5-frame window per output frame (stride 1), indices clamped to the clip (eval/adapters/stdan.py).
        fast (dbisf): the same windows as one stream with the shared work done once (fast_step)."""
        if self.fast:
            return self._restore_fast(x, y, o, prep, put)
        b, t = x.shape[:2]
        fwd = getattr(self, "_compiled", None) or self.forward
        idx = [[min(max(j, 0), t - 1) for j in range(i - 2, i + 3)] for i in range(t)]
        for s in range(0, t, o["batch"]):
            chunk = range(s, min(t, s + o["batch"]))
            for i in range(b):
                xw = torch.stack([prep(x[i, idx[k]]) for k in chunk])
                with torch.autocast(xw.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                    out = fwd(xw).float()
                put(y[i, s:s + len(chunk)], out.to(y.device))


# ==================================================================================================== STDANet++
class STDANetPP(Restorer, STDANetPPEncoder):
    """STDANet++ (TCSVT 2025; options/test/STDANetPP_gopro.yml: mid_channels 144, num_blocks 3, full-resolution
    input). forward(lqs (b, t, 3, h, w) in [0, 1]) -> (b, t, 3, h, w): one clip, mirror-extended in time to an even
    length as the authors' test (test_by_patch), the extra outputs dropped; whole frames are replicate-padded to a
    multiple of 16. The reconstruction head runs as the benchmark's exact memory-lean evaluation (upsample() below:
    features copied one by one instead of stack + cat, the upsampler 4 frames at a time; the same arithmetic).
    restore(frames): window = clip length (the authors: 100), clips start at range(0, T - 100, 100) plus one ending at
    the last frame, whose outputs overwrite the earlier ones (test_by_clip). tile=None: whole frames (dbis-STDANetPP);
    tile=256, tile_overlap=20: the authors' test_by_patch (dbis-STDANetPP-tiled: inner tile borders of overlap / 2 px
    dropped, the rest averaged). Precision fp16 by default (the benchmark's choice; deformable sampling in fp32)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("STL",)

    def __init__(self, mid_channels=144, num_blocks=3, window=100, tile=None, tile_overlap=20, precision="fp16",
                 up_chunk=4, fast=False, tile_batch=9):
        super().__init__(mid_channels=mid_channels, num_blocks=num_blocks, is_low_res_input=False, spynet_path=None)
        self.window, self.tile, self.tile_overlap, self.precision, self.up_chunk = (window, tile, tile_overlap,
                                                                                    precision, up_chunk)
        self.fast, self.tile_batch = fast, tile_batch
        if fast:                                  # dbisf: Triton deformable sampling, SDPA window attention
            from .blocks.swin import WindowAttention
            for m in self.deform_align.values():
                m.pad_layer1.fast = True
            for m in self.ltff.values():
                m.fast = True
            for m in self.modules():
                if isinstance(m, WindowAttention):
                    m.fast = True

    # ------------------------------------------------------------ dbisf
    def _compile(self, mode):
        """dbisf: the heavy blocks compiled one by one (in place; the recurrence and its lists stay in Python), in
        torch's default mode whatever mode is asked (env DBISF_BLOCK_MODE overrides): max-autotune of the 28 block
        graphs does not finish within 20 minutes, and CUDA graphs are left out because the propagated features are
        kept across calls of the same block."""
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_blocks_compiled", False):
            return
        import os
        mode = os.environ.get("DBISF_BLOCK_MODE") or "default"
        mods = [self.feat_extract, self.spynet, self.reconstruction, self.conv_before_upsampler, self.upsampler,
                self.conv_last]
        for k in self.deform_align:
            mods += [self.deform_align[k], self.ltff[k], self.backbone_res[k]]
        for m in mods:
            m.compile(mode=mode, dynamic=False)
        object.__setattr__(self, "_blocks_compiled", True)

    def fast_frame(self, x):
        """One frame (or its patches) x (n, 3, h, w), h and w multiples of 16 -> its spatial feature (n, c, h/4, w/4)
        and its bicubic quarter-size copy for SpyNet (both per frame in the authors' forward)."""
        return self.feat_extract(x[:, None])[:, 0], F.interpolate(x, scale_factor=0.25, mode="bicubic")

    def fast_pair(self, a, b):
        """Quarter-size frames a, b -> spynet(a, b), spynet(b, a): compute_flow's backward and forward flow of the pair."""
        n = a.shape[0]
        fl = self.spynet(torch.cat([a, b]), torch.cat([b, a]))
        return fl[:n], fl[n:]

    def fast_first(self, spatial, fb, ff, lq0):
        """The output of the first frame of a clip, as forward() computes it: spatial (list of t features), fb / ff
        (n, t - 1, 2, h, w) the flows of compute_flow, lq0 (n, 3, H, W) the first frame. The first three propagations
        run over the clip; the last (forward_2) only over frames 0..3 and the reconstruction on frames 0..3: its
        temporal windows are 2 frames, (0, 1) (2, 3) and, shifted, (1, 2) with frame 0 masked off frame T-1, so after
        its two groups of two blocks frame 0 depends on frames 0..3 only (and the masks are the same in a 4-frame
        clip); the upsampler runs on frame 0."""
        self.cpu_cache = False
        feats = {"spatial": spatial}
        for module, flows, flip in (("backward_1", fb, ff), ("forward_1", ff, fb), ("backward_2", fb, ff)):
            feats[module] = []
            feats = self.propagate(feats, flows, module, flip)
        feats["forward_2"] = []
        feats = self.propagate(feats, ff[:, :3], "forward_2", fb[:, :3])
        hr = torch.stack([torch.cat([feats[k][i] for k in ("spatial", "backward_1", "forward_1", "backward_2",
                                                           "forward_2")], 1) for i in range(4)], 1)
        y = self.reconstruction(hr)[:, :1].transpose(1, 2)
        return self.conv_last(self.upsampler(self.conv_before_upsampler(y))).transpose(1, 2)[:, 0] + lq0

    def upsample(self, lqs, feats):
        keys = list(feats)                    # spatial, backward_1, forward_1, backward_2, forward_2
        t = len(feats[keys[0]])
        n, c, h, w = feats[keys[0]][0].shape
        hr = feats[keys[0]][0].new_empty(n, t, c * len(keys), h, w)
        for j, k in enumerate(keys):
            for i in range(t):
                hr[:, i, j * c:(j + 1) * c] = feats[k][i]
            feats[k] = None
        y = self.reconstruction(hr)
        del hr
        out = torch.empty_like(lqs)
        for a in range(0, t, self.up_chunk):
            z = y[:, a:a + self.up_chunk].transpose(1, 2)
            z = self.conv_last(self.upsampler(self.conv_before_upsampler(z))).transpose(1, 2)
            out[:, a:a + self.up_chunk] = z + lqs[:, a:a + self.up_chunk]
        return out

    @staticmethod
    def mirror(lq):
        d = lq.size(1)
        d_pad = (d // 2 + 1) * 2 - d
        return torch.cat([lq, torch.flip(lq[:, -d_pad:], [1])], 1), d

    def forward(self, lqs):
        x, d = self.mirror(lqs)
        b, t, c, h, w = x.shape
        ph, pw = -h % 16, -w % 16
        if ph or pw:
            x = F.pad(x.reshape(b * t, c, h, w), (0, pw, 0, ph), mode="replicate").view(b, t, c, h + ph, w + pw)
        return super().forward(x)[:, :d, :, :h, :w]

    def tiled(self, lqs, patch, overlap):
        """test_by_patch of the authors (basicsr/models/image_rvrt_model.py), accumulated on the GPU."""
        pad_lq, d = self.mirror(lqs)
        b, t, c, h, w = pad_lq.shape
        stride = patch - overlap
        hs = list(range(0, h - patch, stride)) + [max(0, h - patch)]
        ws = list(range(0, w - patch, stride)) + [max(0, w - patch)]
        E = pad_lq.new_zeros(b, t, c, h, w, dtype=torch.float32)
        Wt = torch.zeros_like(E)
        o2 = overlap // 2
        boxes = [(hi, wi) for hi in hs for wi in ws]
        # dbisf: tile_batch patches per network call (every patch the same computation, a larger batch)
        k = self.tile_batch if self.fast else 1
        for s in range(0, len(boxes), k):
            chunk = boxes[s:s + k]
            pb = super().forward(torch.cat([pad_lq[..., hi:hi + patch, wi:wi + patch] for hi, wi in chunk]))
            for j, (hi, wi) in enumerate(chunk):
                p = pb[j * b:(j + 1) * b].float().reshape(b, t, c, patch, patch)
                m = torch.ones_like(p)
                if hi < hs[-1]:
                    p[..., -o2:, :] *= 0
                    m[..., -o2:, :] *= 0
                if wi < ws[-1]:
                    p[..., :, -o2:] *= 0
                    m[..., :, -o2:] *= 0
                if hi > hs[0]:
                    p[..., :o2, :] *= 0
                    m[..., :o2, :] *= 0
                if wi > ws[0]:
                    p[..., :, :o2] *= 0
                    m[..., :, :o2] *= 0
                E[..., hi:hi + patch, wi:wi + patch].add_(p)
                Wt[..., hi:hi + patch, wi:wi + patch].add_(m)
        return E.div_(Wt)[:, :d]

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": self.tile, "tile_overlap": self.tile_overlap, "window": self.window, "batch": 1,
                "precision": self.precision}

    def _check(self, o):
        if o["tile"] is not None and not isinstance(o["tile"], int):
            raise ValueError(f"STDANet++: tile is one int (square patches, as the authors), not {o['tile']!r}")
        if not isinstance(o["tile_overlap"], int):
            raise ValueError(f"STDANet++: tile_overlap is one int, not {o['tile_overlap']!r}")

    def _restore_video(self, x, y, o, prep, put):
        b, t = x.shape[:2]
        n = o["window"] or t
        starts = list(range(0, t - n, n)) + [max(0, t - n)]
        for s in starts:
            xw = prep(x[:, s:s + n])
            with torch.autocast(xw.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                out = (self.tiled(xw, o["tile"], o["tile_overlap"]) if o["tile"] else self.forward(xw)).float()
            put(y[:, s:s + out.shape[1]], out.to(y.device))


def fold(sd):
    """The authors' checkpoint -> our state dict. STDAN (GOPRO_release.pth etc.: a state dict, or one under
    'deblurnet_state_dict'): as core/build.py loads it for testing (flow_net keys dropped, 'module.' stripped,
    Defattn1 -> MMA, Defattn3 -> MSA), with the 'recons_net.' prefix removed. STDANet++ (GOPRO.pth etc., key
    'params', or that dict itself): the same names (the SpyNet weights are in it)."""
    if "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]
    sd = sd.get("deblurnet_state_dict", sd)
    out = {}
    for k, v in sd.items():
        if "flow_net" in k:
            continue
        k = k[len("module."):] if k.startswith("module.") else k     # (STDANet++ has inner "basic_module." names)
        k = k.replace("Defattn1.", "MMA.").replace("Defattn3.", "MSA.")
        out[k[len("recons_net."):] if k.startswith("recons_net.") else k] = v.float().contiguous()
    return out

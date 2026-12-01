"""dbisf-BasicVSRPlusPlus (BasicVSRPlusPlus(fast=True)): the same network and weights, run faster.

The maths of every output is the network's own; what changes is how it is run:
  - every recurrent step of a propagation branch (the two flow warps, the second-order deformable alignment, the
    residual backbone and the state update) is one function, compiled once per branch and frame size
    (restore(compile=...), the stepper); the first step of a branch (no alignment) is another
  - the second-order flows (flow_n1 + flow_n1-warped flow_n2) depend only on the flows: composed for all frames of a
    clip in one batched call, outside the recurrence
  - the deformable conv (torchvision's kernel runs in float32 with casts around it: 60 % of the time of a step) is a
    Triton im2col (blocks/deform_triton.py: bilinear samples at float32 positions, times the mask) and one float16
    matrix product; the two flow warps of a step are one Triton kernel each (the authors' float16 grid rounding kept)
  - the first conv of the offset branch takes 196 channels: padded to 200 with zero weights (no cuDNN padding kernel)
  - under autocast the parameters are a float16 copy (fast_dtype): no weight cast in every call
  - channels_last feature maps (the network's convs are 3x3 with 64 to 320 channels)
  - restore(): frames encoded and reconstructed one at a time by compiled functions
dcn="gs" keeps everything in plain PyTorch (gathers instead of the Triton kernels; slower), dcn="tv" uses torchvision.
  - WindowStepper: the benchmark's sliding window (30 frames, stride 1, the oldest frame emitted). A frame is encoded,
    and its SPyNet flows to the previous frame computed and composed, once when it arrives (not in each of the 30
    windows it belongs to). For each window only what the oldest frame's output depends on is run: backward_1,
    forward_1 and backward_2 over the whole window, the first step of forward_2 and one reconstruction: 91 recurrent
    steps and 1 reconstruction instead of 120 steps and 30 reconstructions. With CUDA graphs, one graph per ring
    position replays a whole step.
"""
import collections

import torch
import torch.nn.functional as F


def base_grid(h, w, device, dtype):
    gy, gx = torch.meshgrid(torch.arange(0, h, device=device), torch.arange(0, w, device=device), indexing="ij")
    return torch.stack((gx, gy), 2).to(dtype)[None]                       # (1, h, w, 2), as flow_warp builds it


def bilinear(x, py, px):
    """Bilinear samples of x (B, C, h, w) at float32 positions py, px (B, P) in pixels, zero outside the map (each of
    the four neighbours on its own, as grid_sample with zeros padding and torchvision's deformable conv) -> (B, C, P)
    float32. Written as gathers so that torch.compile fuses it with what comes before and after."""
    b, c, h, w = x.shape
    xf = x.reshape(b, c, h * w)
    y0, x0 = torch.floor(py), torch.floor(px)
    ly, lx = py - y0, px - x0
    y0, x0 = y0.long(), x0.long()
    out = None
    for dy, wy in ((0, 1 - ly), (1, ly)):
        for dx, wx in ((0, 1 - lx), (1, lx)):
            yy, xx = y0 + dy, x0 + dx
            valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            idx = yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)
            v = torch.gather(xf, 2, idx[:, None, :].expand(b, c, idx.shape[-1])).float() * (wy * wx * valid)[:, None]
            out = v if out is None else out + v
    return out


def warp(x, flow, grid):
    """blocks/flow_warp.flow_warp(x, flow.permute(0, 2, 3, 1)) with its grid precomputed; flow (n, 2, h, w). The
    normalised grid is rounded to the dtype of x as the authors' code makes it (float16 under autocast), then
    sampled as grid_sample(align_corners=True) unnormalises it."""
    n, c, h, w = x.shape
    gx = (2.0 * (grid[..., 0] + flow[:, 0]) / max(w - 1, 1) - 1.0).to(x.dtype).float()
    gy = (2.0 * (grid[..., 1] + flow[:, 1]) / max(h - 1, 1) - 1.0).to(x.dtype).float()
    px, py = (gx + 1) * 0.5 * (w - 1), (gy + 1) * 0.5 * (h - 1)
    return bilinear(x, py.reshape(n, h * w), px.reshape(n, h * w)).view(n, c, h, w).to(x.dtype)


def deform_conv3x3(x, offset, mask, weight, bias, dg):
    """torchvision.ops.deform_conv2d(x, offset, weight, bias, padding=1, mask=mask) for a 3x3 kernel, stride 1,
    dilation 1, one group (DCNv2, offset layout [group][tap][dy, dx]): the bilinear samples (zero outside the map)
    taken at float32 positions (bilinear()), times the mask, then one matrix product in the dtype of x (float16
    under autocast; torchvision's own kernel runs in float32 and its output is cast back to float16)."""
    n, c, h, w = x.shape
    cg, o = c // dg, weight.shape[0]
    off = offset.float().view(n, dg, 9, 2, h, w)
    k = torch.arange(9, device=x.device, dtype=torch.float32)
    ky = (torch.div(k, 3, rounding_mode="floor") - 1).view(1, 1, 9, 1, 1)          # taps in row-major order
    kx = (k - 3 * torch.div(k, 3, rounding_mode="floor") - 1).view(1, 1, 9, 1, 1)
    py = torch.arange(h, device=x.device, dtype=torch.float32).view(1, 1, 1, h, 1) + ky + off[:, :, :, 0]
    px = torch.arange(w, device=x.device, dtype=torch.float32).view(1, 1, 1, 1, w) + kx + off[:, :, :, 1]
    s = bilinear(x.reshape(n * dg, cg, h, w), py.reshape(n * dg, 9 * h * w), px.reshape(n * dg, 9 * h * w))
    s = s.view(n, dg, cg, 9, h, w) * mask.float().view(n, dg, 1, 9, h, w)
    cols = s.permute(0, 4, 5, 1, 2, 3).reshape(n, h * w, c * 9).to(x.dtype)                    # [c_in][tap] last
    y = torch.matmul(cols, weight.reshape(o, c * 9).to(x.dtype).t()) + bias.to(x.dtype)
    return y.view(n, h, w, o).permute(0, 3, 1, 2)                                              # channels_last view


def align(mod, x, extra_feat, flow_1, flow_2, dcn="gs", wcols=None, pad0=None):
    """blocks/alignment.SecondOrderDeformableAlignment.forward, with deform_conv3x3 for torchvision's kernel."""
    if pad0 is None:
        out = mod.conv_offset(torch.cat([extra_feat, flow_1, flow_2], dim=1))
    else:                    # 196 input channels padded to 200 (zero weights): no cuDNN padding kernel, the same sums
        w0, b0 = pad0[extra_feat.dtype]
        z = flow_1.new_zeros(flow_1.shape[0], w0.shape[1] - extra_feat.shape[1] - 4, *flow_1.shape[2:])
        out = F.leaky_relu(F.conv2d(torch.cat([extra_feat, flow_1, flow_2, z], dim=1), w0, b0, padding=1), 0.1)
        out = mod.conv_offset[2:](out)
    o1, o2, m = torch.chunk(out, 3, dim=1)
    offset = mod.max_residue_magnitude * torch.tanh(torch.cat((o1, o2), dim=1))
    offset_1, offset_2 = torch.chunk(offset, 2, dim=1)
    offset_1 = offset_1 + flow_1.flip(1).repeat(1, offset_1.size(1) // 2, 1, 1)
    offset_2 = offset_2 + flow_2.flip(1).repeat(1, offset_2.size(1) // 2, 1, 1)
    offset = torch.cat([offset_1, offset_2], dim=1)
    m = torch.sigmoid(m)
    if dcn == "tv":
        from torchvision.ops import deform_conv2d
        return deform_conv2d(x, offset, mod.weight, mod.bias, stride=1, padding=mod.padding, dilation=1, mask=m)
    if dcn == "triton":
        from .blocks.deform_triton import deform_cols
        n, c, h, w = x.shape
        cols = deform_cols(x.contiguous(memory_format=torch.channels_last), offset.contiguous(), m.contiguous(),
                           mod.deform_groups)                                    # (n, h w, 9 c), [group][tap][ch]
        wc = wcols[x.dtype]
        y = torch.matmul(cols, wc.t()) + mod.bias.to(x.dtype)
        return y.view(n, h, w, wc.shape[0]).permute(0, 3, 1, 2)                  # channels_last view
    return deform_conv3x3(x, offset, m, mod.weight, mod.bias, mod.deform_groups)


class Branch:
    """One propagation branch (backward_1, forward_1, backward_2, forward_2) as two functions: first (no alignment,
    the state starts at zero) and step. Not an nn.Module: it only refers to the network's modules."""

    def __init__(self, net, name):
        self.name = name
        self.align_mod, self.backbone, self.dcn = net.deform_align[name], net.backbone[name], net.dcn
        self.wcols = None
        if self.dcn == "triton":                  # the alignment's weights in the column order of deform_cols
            from .blocks.deform_triton import weight_cols
            wc = weight_cols(self.align_mod.weight.detach(), self.align_mod.deform_groups)
            self.wcols = {torch.float32: wc.float(), torch.float16: wc.half(), torch.bfloat16: wc.bfloat16()}
        c0 = self.align_mod.conv_offset[0]
        w0 = F.pad(c0.weight.detach().float(), (0, 0, 0, 0, 0, (-c0.weight.shape[1]) % 8))
        w0 = w0.contiguous(memory_format=torch.channels_last) if net.channels_last else w0
        self.pad0 = {d: (w0.to(d), c0.bias.detach().to(d)) for d in (torch.float32, torch.float16, torch.bfloat16)}
        self.first_fn, self.step_fn = self.first, self.step

    def first(self, cur, *others):
        return self.backbone(torch.cat([cur, *others, torch.zeros_like(cur)], 1))

    def step(self, grid, feat_prop, feat_n2, flow_n1, flow_n2, cur, *others):
        if self.dcn == "triton":
            from .blocks.deform_triton import warp_cl
            cl = torch.channels_last
            cond_n1 = warp_cl(feat_prop.contiguous(memory_format=cl), flow_n1)
            cond_n2 = warp_cl(feat_n2.contiguous(memory_format=cl), flow_n2)
        else:
            cond_n1 = warp(feat_prop, flow_n1, grid)
            cond_n2 = warp(feat_n2, flow_n2, grid)
        fp = align(self.align_mod, torch.cat([feat_prop, feat_n2], 1), torch.cat([cond_n1, cur, cond_n2], 1), flow_n1,
                   flow_n2, self.dcn, self.wcols, self.pad0)
        return fp + self.backbone(torch.cat([cur, *others, fp], 1))

    def compile(self, comp):
        self.first_fn, self.step_fn = comp(self.first), comp(self.step)

    def run(self, grid, cur, others, order, fl1, fl2, steps=None):
        """cur, others[j]: feature of frame k at [k]; order: frames in processing order; fl1[i], fl2[i]: the flows of
        step i >= 1 (fl2[i] None: zeros, the authors' second step). -> {frame: new state}."""
        out = {}
        k = order[0]
        fp = self.first_fn(cur[k], *[o[k] for o in others])
        out[k], prev2 = fp, None
        for i in range(1, steps or len(order)):
            k = order[i]
            f1 = fl1[i]
            f2 = torch.zeros_like(f1) if fl2[i] is None else fl2[i]
            n2 = torch.zeros_like(fp) if prev2 is None else prev2
            fp, prev2 = self.step_fn(grid, fp, n2, f1, f2, cur[k], *[o[k] for o in others]), fp
            out[k] = fp
        return out


class FastMixin:
    """Methods of BasicVSRPlusPlus used when fast=True."""

    def fast_setup(self):
        if getattr(self, "_fast_ready", False):
            return
        if self.channels_last:
            self.to(memory_format=torch.channels_last)
        object.__setattr__(self, "_branches", {m: Branch(self, m) for m in
                                               ["backward_1", "forward_1", "backward_2", "forward_2"]})
        object.__setattr__(self, "_grids", {})
        object.__setattr__(self, "_enc_fn", self.fast_encode)
        object.__setattr__(self, "_rec_fn", self.fast_recon)
        object.__setattr__(self, "_flow_fn", self.fast_flows)
        object.__setattr__(self, "_fast_ready", True)

    def fast_dtype(self, dtype):
        """The parameters as float16 (or back to float32) for autocast runs: autocast casts every conv weight in
        every call otherwise (the same values). The buffers (SPyNet's mean and std) stay float32."""
        if getattr(self, "_w32", None) is None:
            object.__setattr__(self, "_w32", {n: p.data for n, p in self.named_parameters()})
        if getattr(self, "_wdtype", torch.float32) == dtype:
            return
        for n, p in self.named_parameters():
            p.data = self._w32[n] if dtype == torch.float32 else self._w32[n].to(dtype)
        object.__setattr__(self, "_wdtype", dtype)

    def fast_compile(self, comp):
        """comp(fn) -> compiled fn (a torch.compile mode, or the harness's compiler)."""
        self.fast_setup()
        if getattr(self, "_fast_compiled", None) is not None:
            return
        cfg = torch._dynamo.config
        key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
        setattr(cfg, key, max(getattr(cfg, key), 32))
        for b in self._branches.values():
            b.compile(comp)
        object.__setattr__(self, "_enc_fn", comp(self.fast_encode))
        object.__setattr__(self, "_rec_fn", comp(self.fast_recon))
        object.__setattr__(self, "_flow_fn", comp(self.fast_flows))
        object.__setattr__(self, "_fast_compiled", comp)

    def grid(self, h, w, device, dtype):
        k = (h, w, str(device), dtype)
        if k not in self._grids:
            self._grids[k] = base_grid(h, w, device, dtype)
        return self._grids[k]

    def _cl(self, x):
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x

    # --------------------------------------------------------------- per-frame parts
    def fast_encode(self, x):
        """x (n, 3, H, W) -> (x at 1/4 (bicubic, for the flows), features (n, 64, H/4, W/4))."""
        lqd = F.interpolate(x, scale_factor=0.25, mode="bicubic")
        return lqd, self.feat_extract(self._cl(x))

    def fast_flows(self, a, b):
        """SPyNet both ways between frames a and b (1/4 size): (flow a->b (backward), flow b->a (forward))."""
        f = self.spynet(torch.cat([a, b]), torch.cat([b, a]))
        return f[: a.shape[0]], f[a.shape[0]:]

    def fast_recon(self, sp, b1, f1, b2, f2, lq):
        hr = self.reconstruction(torch.cat([sp, b1, f1, b2, f2], 1))
        hr = self.lrelu(self.upsample1(hr))
        hr = self.lrelu(self.upsample2(hr))
        hr = self.lrelu(self.conv_hr(hr))
        return self.conv_last(hr).float() + lq

    def compose(self, f1, f2, grid):
        """The authors' second-order flow flow_n1 + flow_warp(flow_n2, flow_n1), for a batch of pairs."""
        return f1 + warp(f2, f1, grid)

    # --------------------------------------------------------------- the whole clip (restore)
    def fast_forward(self, lqs):
        """forward(lqs) of the network, run as above. lqs (n, t, 3, h, w)."""
        self.fast_setup()
        self.fast_dtype(torch.float16 if torch.is_autocast_enabled() else torch.float32)
        n, t, c, h, w = lqs.shape
        mirror = False
        if t % 2 == 0:
            a, b = torch.chunk(lqs, 2, dim=1)
            mirror = bool(torch.norm(a - b.flip(1)) == 0)
        lqd, sp = [], []
        for i in range(t):
            d, s = self._enc_fn(lqs[:, i])
            lqd.append(d)
            sp.append(s)
        hh, ww = sp[0].shape[-2:]
        assert hh >= 64 and ww >= 64, f"The height and width of low-res inputs must be at least 64, got {hh} and {ww}."
        fb, ff = [], []
        for i in range(t - 1):
            x, y = self._flow_fn(lqd[i], lqd[i + 1])
            fb.append(x)
            ff.append(y)
        if mirror:
            ff = fb[::-1]
        g = self.grid(hh, ww, lqs.device, fb[0].dtype)
        gs = self.grid(hh, ww, lqs.device, sp[0].dtype)
        FB, FF = torch.cat(fb), torch.cat(ff)                              # (n (t - 1), 2, h, w), frame-major
        FB, FF = FB.view(t - 1, n, 2, hh, ww), FF.view(t - 1, n, 2, hh, ww)
        cb = cf = None
        if t > 2:
            cb = self.compose(FB[:-1].flatten(0, 1), FB[1:].flatten(0, 1), g).view(t - 2, n, 2, hh, ww)
            cf = self.compose(FF[1:].flatten(0, 1), FF[:-1].flatten(0, 1), g).view(t - 2, n, 2, hh, ww)
        # backward: step i at frame k = t-1-i, flow fb[k], second-order cb[k] (= fb[k] + warp(fb[k+1], fb[k]))
        b_order = list(range(t - 1, -1, -1))
        b_fl1 = [None] + [FB[t - 1 - i] for i in range(1, t)]
        b_fl2 = [None, None] + [cb[t - 1 - i] for i in range(2, t)]
        # forward: step i at frame i, flow ff[i-1], second-order cf[i-2] (= ff[i-1] + warp(ff[i-2], ff[i-1]))
        f_order = list(range(t))
        f_fl1 = [None] + [FF[i - 1] for i in range(1, t)]
        f_fl2 = [None, None] + [cf[i - 2] for i in range(2, t)]
        br = self._branches
        b1 = br["backward_1"].run(gs, sp, [], b_order, b_fl1, b_fl2)
        f1 = br["forward_1"].run(gs, sp, [b1], f_order, f_fl1, f_fl2)
        b2 = br["backward_2"].run(gs, sp, [b1, f1], b_order, b_fl1, b_fl2)
        f2 = br["forward_2"].run(gs, sp, [b1, f1, b2], f_order, f_fl1, f_fl2)
        out = torch.empty(n, t, c, h, w, device=lqs.device)
        for i in range(t):
            out[:, i] = self._rec_fn(sp[i], b1[i], f1[i], b2[i], f2[i], lqs[:, i])
            b1[i] = f1[i] = b2[i] = f2[i] = sp[i] = None
        return out


class WindowStepper:
    """The benchmark's stream (eval/adapters/basicvsrpp.py bench): a sliding window of `window` frames, stride 1, the
    oldest frame of the window emitted (look-ahead window - 1), the same output as net(window)[:, 0] (fast=True).
    Harness interface: lookahead, first_output, prefill; reset(frames); step(x) -> (1, 3, H, W).
    graphs=True: one CUDA graph per ring position, captured after two eager steps, replays a whole step (the compiled
    functions inside must be compiled without CUDA graphs). Assumes the window is not a mirror sequence (the authors'
    check for x = x[::-1], never true for a real stream, is not made)."""

    def __init__(self, net, window=30, amp=True, graphs=False):
        net.fast_setup()
        net.fast_dtype(torch.float16 if amp else torch.float32)
        self.net, self.W, self.amp, self.graphs = net, window, amp, graphs
        self.lookahead, self.first_output, self.prefill = window - 1, 0, window - 1
        self.rings, self.graph, self.pool = None, {}, None

    def _alloc(self, x):
        _, c, h, w = x.shape
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            d, s = self.net._enc_fn(x)
        W, dev = self.W, x.device
        fdt = torch.float16 if self.amp else torch.float32
        mk = lambda *s_, dt=fdt: torch.zeros(W, *s_, device=dev, dtype=dt)  # noqa: E731
        hh, ww = s.shape[-2:]
        self.rings = dict(lq=mk(1, c, h, w, dt=torch.float32), lqd=mk(*d.shape, dt=d.dtype),
                          fb=mk(1, 2, hh, ww), ff=mk(1, 2, hh, ww), cb=mk(1, 2, hh, ww), cf=mk(1, 2, hh, ww))
        self._sp = [torch.zeros_like(s) for _ in range(W)]           # keeps the memory format of the features
        self.shape = (h, w, hh, ww)
        self.out = torch.zeros(1, c, h, w, device=dev)

    def _push(self, slot, x, have):
        """Frame x into ring slot `slot`; `have` = frames already in the ring before it."""
        r, net = self.rings, self.net
        if x is not None:
            r["lq"][slot].copy_(x)
        d, s = net._enc_fn(r["lq"][slot])               # from the ring: the same kind of tensor in every call
        r["lqd"][slot].copy_(d)
        self._sp[slot].copy_(s)
        if have >= 1:
            p = (slot - 1) % self.W
            fb, ff = net._flow_fn(r["lqd"][p], d)
            r["fb"][slot].copy_(fb)
            r["ff"][slot].copy_(ff)
            hh, ww = self.shape[2:]
            g = net.grid(hh, ww, d.device, fb.dtype)
            if have >= 2:                         # the pair before exists: compose both ways
                r["cf"][slot].copy_(net.compose(ff, r["ff"][p], g))
                r["cb"][p].copy_(net.compose(r["fb"][p], fb, g))

    def _window(self, p):
        """The window whose oldest frame is in slot p -> its output into self.out."""
        r, net, W = self.rings, self.net, self.W
        sl = [(p + i) % W for i in range(W)]                      # window position -> slot
        hh, ww = self.shape[2:]
        gs = net.grid(hh, ww, self._sp[0].device, self._sp[0].dtype)
        sp = [self._sp[s] for s in sl]
        b_order = list(range(W - 1, -1, -1))
        b_fl1 = [None] + [r["fb"][sl[W - i]] for i in range(1, W)]          # pair (u, u+1) at slot of u+1
        b_fl2 = [None, None] + [r["cb"][sl[W - i]] for i in range(2, W)]
        f_order = list(range(W))
        f_fl1 = [None] + [r["ff"][sl[i]] for i in range(1, W)]
        f_fl2 = [None, None] + [r["cf"][sl[i]] for i in range(2, W)]
        br = net._branches
        b1 = br["backward_1"].run(gs, sp, [], b_order, b_fl1, b_fl2)
        f1 = br["forward_1"].run(gs, sp, [b1], f_order, f_fl1, f_fl2)
        b2 = br["backward_2"].run(gs, sp, [b1, f1], b_order, b_fl1, b_fl2)
        f2 = br["forward_2"].run(gs, sp, [b1, f1, b2], f_order, f_fl1, f_fl2, steps=1)
        self.out.copy_(net._rec_fn(sp[0], b1[0], f1[0], b2[0], f2[0], r["lq"][sl[0]]))

    def _ctx(self):
        """Normal (not inference) tensors throughout, whatever the caller's mode: the compiled functions then see the
        same kind of tensor in every call (no recompilation inside a CUDA graph capture)."""
        return torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                                            enabled=self.amp)

    def reset(self, frames):
        """Called by the harness outside its no-grad / autocast context: the prefill gets the mode's own."""
        i, g, a = self._ctx()
        with i, g, a:
            xs = [self._pad(f) for f in frames]
            if self.rings is None or self.shape[:2] != tuple(xs[0].shape[-2:]):
                self._alloc(xs[0])
                self.graph = {}
            for k, x in enumerate(xs):
                self._push(k, x, k)
        self.p, self.n, self.steps = 0, len(xs), 0

    def _pad(self, x):
        h, w = x.shape[-2:]
        self.hw = (h, w)
        ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def step(self, x):
        i, g, a = self._ctx()
        with i, g, a:
            return self._step(x)

    def _step(self, x):
        x = self._pad(x)
        p, W = self.p, self.W
        slot = (p + W - 1) % W
        assert self.n >= W - 1
        if self.graphs and self.steps >= 2:
            self.rings["lq"][slot].copy_(x)
            if p not in self.graph:
                if self.pool is None:
                    self.pool = torch.cuda.graph_pool_handle()
                gr = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(gr, pool=self.pool):
                    self._push(slot, None, W - 1)
                    self._window(p)
                self.graph[p] = gr
            self.graph[p].replay()
        else:
            self._push(slot, x, W - 1)
            self._window(p)
        self.p, self.steps = (p + 1) % W, self.steps + 1
        h, w = self.hw
        return self.out[..., :h, :w].clone()


def stream_reference(net, frames, window=30):
    """net.forward over every sliding window (the adapter's stepper), the oldest output of each: for checks."""
    ring = collections.deque(maxlen=window)
    outs = []
    for f in frames:
        ring.append(f)
        if len(ring) == window:
            outs.append(net(torch.cat(list(ring), 0).unsqueeze(0))[0, :1])
    return outs

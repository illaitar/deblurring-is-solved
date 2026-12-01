"""dbisf of TSRN-RTVD (TSRNRTVD(fast=True)): the same network and streaming protocol as dbis, run as one function per
streamed frame (net.fast_step) on float16 weights.

What differs from dbis (net.py), none of it changing the network:
  * the trajectory net's per-frame part (resize to 108x192, derivative preprocessing, FrameEncoder -> a 128-d
    descriptor) is computed once per frame and cached: dbis encodes the three frames of every triplet (3 encoder passes
    per step), dbisf one (traj_feat); the temporal mixer and head then run on the three cached descriptors
    (traj_from_feats, the rest of TinyDelta3D.forward). The trajectory net stays float32, as in dbis;
  * the restoration network runs on a float16 copy of its weights (fast_setup) instead of float16 autocast, the same
    values; ShiftWarp's rounded shift stays float32 and its MLP float16, as dbis under autocast;
  * the pose maps (PoseEmbed -> 1x1 conv on a spatially constant map) are vectors: CP = LReLU(W [e_neg; e_pos] + b),
    and their share of update8_in / update4_in (3x3 conv over [F, CN, CH, CP]) is conv(ones, sum_i CP_i W_i), a
    one-channel conv that keeps the zero-padded borders exact (fold_pose);
  * channels_last tensors, the first/last-frame rules as multipliers (no recompilation), everything of a step in one
    function for torch.compile (CUDA graphs in the harness)."""
import torch
import torch.nn.functional as F

from .common import pad_dp
from .shift import MAX_SHIFT, translate

CL = torch.channels_last
LR = 0.1


def lrelu(x):
    return F.leaky_relu(x, LR)


# ------------------------------------------------------------ trajectory net with a per-frame cache
def traj_feat(tr, x):
    """x (B, 3, H, W) float32 in [0, 1] (the unpadded frame, as dbis) -> descriptor (B, 128) float32."""
    r = F.interpolate(x, size=tr.size, mode="bilinear", align_corners=False)
    p = tr.preprocess(r[:, None])[:, 0]
    if p.is_cuda:
        p = p.contiguous(memory_format=CL)
    return tr.net.encoder(p)


def traj_from_feats(tr, fp, fc, fn):
    """Descriptors of frames t-1, t, t+1 -> (dp_{t-1->t}, dp_{t+1->t}) (B, 2): TinyDelta3D.forward after its encoder,
    then Trajectory.project."""
    net = tr.net
    f = torch.stack([fp, fc, fn], 1)
    B, K = f.shape[:2]
    c = f[:, net.center:net.center + 1, :]
    r = torch.linspace(-1.0, 1.0, steps=K, device=f.device).view(1, K, 1).to(dtype=f.dtype).expand(B, -1, -1)
    t = net.temporal(net.temporal_in(torch.cat([f, f - c, r], dim=-1)))
    center_rep = t[:, net.center:net.center + 1, :].expand(-1, K - 1, -1)
    neigh = t[:, net.neighbor_indices, :]
    out = net.head(torch.cat([center_rep, neigh, neigh - center_rep, r[:, net.neighbor_indices, :]], dim=-1))
    d = out[..., :3]
    return tr.project(d[:, 0, :3]), tr.project(d[:, 1, :3])


# ------------------------------------------------------------ restoration network on float16 weights
def shift_warp(sw, feat, dp):
    """ShiftWarp.forward: dp (B, 4) float32; rounded shift in float32, sub-pixel MLP in the weights' dtype."""
    s = (dp[:, :2] / float(sw.scale)).clamp(-MAX_SHIFT, MAX_SHIFT)
    s = s + (torch.round(s) - s)
    delta = 0.5 * torch.tanh(sw.subpix(dp.to(sw.subpix[0].weight.dtype)))
    return translate(feat, s + delta)


def pose_vec(pe_neg, pe_pos, cp, dn, dpos):
    """CP = LReLU(conv1x1([PoseEmbed(dn) map, PoseEmbed(dpos) map])) as (B, C) vectors (the map is constant)."""
    dt = cp[0].weight.dtype
    e = torch.cat([pe_neg(dn.to(dt)), pe_pos(dpos.to(dt))], 1)
    w = cp[0].weight
    return lrelu(F.linear(e, w.reshape(w.shape[0], -1), cp[0].bias))


def conv_const(conv, xs, v, hw):
    """conv (3x3, padding 1) over cat(xs + [v as a constant map]): the variable part as one conv, the constant part as
    conv(ones, sum_i v_i W_i) (exact borders)."""
    w = conv.weight
    cv = w.shape[1] - v.shape[1]
    y = F.conv2d(torch.cat(xs, 1), w[:, :cv], conv.bias, padding=1)
    B, O = v.shape[0], w.shape[0]
    wc = torch.einsum("bi,oikl->bokl", v, w[:, cv:]).reshape(B * O, 1, 3, 3)
    ones = torch.ones(1, B, *hw, device=v.device, dtype=v.dtype)
    return y + F.conv2d(ones, wc, padding=1, groups=B).view(B, O, *hw)


def fuse8(net, F8, N8n, N8p, A8_1, A8_2, dn, dpos, fold):
    CN8 = net.cn8(torch.cat([N8n, N8p], 1))
    CH8 = net.ch8(torch.cat([A8_1, A8_2], 1))
    if fold:
        v = pose_vec(net.pe8_neg, net.pe8_pos, net.cp8, dn, dpos)
        x = lrelu(conv_const(net.update8_in[0], [F8, CN8, CH8], v, F8.shape[-2:]))
    else:
        dt = F8.dtype
        CP8 = net.cp8(torch.cat([net.pe8_neg.as_map(dn.to(dt), F8), net.pe8_pos.as_map(dpos.to(dt), F8)], 1))
        x = net.update8_in(torch.cat([F8, CN8, CH8, CP8], 1))
    return net.update8_rbs(x)


def fuse4(net, F4, U, N4n, N4p, A4_1, A4_2, dn, dpos, fold):
    CN4 = net.cn4(torch.cat([N4n, N4p], 1))
    CH4 = net.ch4(torch.cat([A4_1, A4_2], 1))
    if fold:
        v = pose_vec(net.pe4_neg, net.pe4_pos, net.cp4, dn, dpos)
        x = lrelu(conv_const(net.update4_in[0], [F4, U, CN4, CH4], v, F4.shape[-2:]))
    else:
        dt = F4.dtype
        CP4 = net.cp4(torch.cat([net.pe4_neg.as_map(dn.to(dt), F4), net.pe4_pos.as_map(dpos.to(dt), F4)], 1))
        x = net.update4_in(torch.cat([F4, U, CN4, CH4, CP4], 1))
    return net.update4_rbs(x)


def restore_step(net, X2_c, F4_c, F8_c, F4_n, F8_n, F4_p, F8_p, B_cur, h4, h4p, h8, h8p, dn, dpos, dcum, fold):
    """TSRNRTVD._step_from_feats on float16 features; B_cur float32 (the residual is added in float32, as dbis)."""
    sw8, sw4 = net.sw8, net.sw4
    H8 = fuse8(net, F8_c, shift_warp(sw8, F8_p, dn), shift_warp(sw8, F8_n, dpos), shift_warp(sw8, h8, dn),
               shift_warp(sw8, h8p, dcum), dn, dpos, fold)
    U = net.lift8to4(F.interpolate(H8, scale_factor=2, mode="bilinear", align_corners=False))
    H4 = fuse4(net, F4_c, U, shift_warp(sw4, F4_p, dn), shift_warp(sw4, F4_n, dpos), shift_warp(sw4, h4, dn),
               shift_warp(sw4, h4p, dcum), dn, dpos, fold)
    D2 = F.interpolate(net.up_d2(H4, X2_c), scale_factor=2, mode="bilinear", align_corners=False)
    pred = B_cur + net.head(net.dec_d1(net.up_d1(D2)))[:, :3]
    return pred, H4, H8


def to_half(x, channels_last):
    """The network input in float16; with channels_last as 8 channels (RGB + zeros: the stem conv has 8 inputs, see
    widen())."""
    x = x.half()
    if not channels_last:
        return x
    return torch.cat([x, x.new_zeros(x.shape[0], 5, *x.shape[2:])], 1).contiguous(memory_format=CL)


@torch.no_grad()
def widen(net):
    """channels_last: the stem conv takes 8 input channels (zero weights for 5 zero channels) and the output conv
    gives 8 channels (zero filters; 3 are kept): cuDNN then needs no padding / transform kernels. Exact."""
    c0 = net.encoder.stem[0]
    c8 = torch.nn.Conv2d(8, c0.out_channels, 3, 2, 1, device=c0.weight.device, dtype=c0.weight.dtype)
    c8.weight.copy_(torch.cat([c0.weight, c0.weight.new_zeros(c0.weight.shape[0], 5, 3, 3)], 1))
    c8.bias.copy_(c0.bias)
    net.encoder.stem[0] = c8
    h = net.head
    h8 = torch.nn.Conv2d(h.in_channels, 8, 3, 1, 1, device=h.weight.device, dtype=h.weight.dtype)
    h8.weight.copy_(torch.cat([h.weight, h.weight.new_zeros(5, *h.weight.shape[1:])], 0))
    h8.bias.copy_(torch.cat([h.bias, h.bias.new_zeros(5)]))
    net.head = h8


class GraphStep:
    """A CUDA graph of one streamed frame (fast_step) together with the state update, on static buffers (the state is
    moved in place inside the graph: no copies of inputs or clones of outputs per step, as torch.compile's CUDA graph
    trees need). fn: fast_step or its compiled version (without CUDA graphs); st: the state of net.fast_start."""

    KEYS = ("f_prev", "f_cur", "dp_prev", "h4", "h4_prev", "h8", "h8_prev", "X2", "F4", "F8", "F4_prev", "F8_prev", "B")

    def __init__(self, fn, st, x):
        self.fn = fn
        self.S = {k: st[k].clone() for k in self.KEYS}
        self.x, self.mn, self.mp = x.clone(), st["one"].clone(), st["one"].clone()
        with torch.inference_mode():
            for _ in range(3):                             # compile / autotune / cudnn.benchmark before the capture
                self.fn(self.x, *[self.S[k] for k in self.KEYS], self.mn, self.mp)
            torch.cuda.synchronize()
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self.out = self._body()
        self.load(st)

    def _body(self):
        S = self.S
        out, f_n, dn, X2, F4, F8, H4, H8, xp = self.fn(self.x, *[S[k] for k in self.KEYS], self.mn, self.mp)
        S["f_prev"].copy_(S["f_cur"])
        S["f_cur"].copy_(f_n)
        S["dp_prev"].copy_(dn)
        S["h4_prev"].copy_(S["h4"])
        S["h4"].copy_(H4)
        S["h8_prev"].copy_(S["h8"])
        S["h8"].copy_(H8)
        S["F4_prev"].copy_(S["F4"])
        S["F8_prev"].copy_(S["F8"])
        S["F4"].copy_(F4)
        S["F8"].copy_(F8)
        S["X2"].copy_(X2)
        S["B"].copy_(xp)
        return out

    @torch.inference_mode()
    def load(self, st):
        for k in self.KEYS:
            self.S[k].copy_(st[k])

    @torch.inference_mode()
    def step(self, x, first=False, last=False):
        """x frame t+1 -> restored frame t (a static buffer: overwritten by the next step)."""
        self.x.copy_(x)
        self.mn.fill_(0.0 if first else 1.0)
        self.mp.fill_(0.0 if last else 1.0)
        self.g.replay()
        return self.out


def pad8(x, mult=8):
    h, w = x.shape[-2:]
    return F.pad(x, (0, -w % mult, 0, -h % mult), mode="replicate") if (h % mult or w % mult) else x


def fast_step(net, nxt, f_prev, f_cur, dp_prev, h4, h4p, h8, h8p, X2_c, F4_c, F8_c, F4_p, F8_p, B_cur, m_neg, m_pos):
    """One streamed frame: nxt (B, 3, H, W) float32 frame t+1 (unpadded) and the state -> (restored frame t float32
    (B, 3, H, W), and the new state tensors f_next, dp (B, 4), X2_n, F4_n, F8_n, H4, H8, B_next). m_neg / m_pos (B, 1)
    multiply the displacements (0 at the first / last frame, as dbis sets them to zero)."""
    h, w = nxt.shape[-2:]
    with torch.autocast(nxt.device.type, enabled=False):
        f_n = traj_feat(net.traj, nxt)
        dn, dpos = traj_from_feats(net.traj, f_prev, f_cur, f_n)
        dn, dpos = pad_dp(dn * m_neg, 4), pad_dp(dpos * m_pos, 4)
        dcum = dp_prev + dn
        xp = pad8(nxt)
        X2_n, F4_n, F8_n = net.encoder(to_half(xp, net.channels_last))
        pred, H4, H8 = restore_step(net, X2_c, F4_c, F8_c, F4_n, F8_n, F4_p, F8_p, B_cur, h4, h4p, h8, h8p, dn, dpos,
                                    dcum, net.fold_pose)
    return pred[:, :, :h, :w].float(), f_n, dn, X2_n, F4_n, F8_n, H4, H8, xp

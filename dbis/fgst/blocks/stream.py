"""dbisf-FGST: the network run as a stream, one frame in and (after a delay) one frame out.

FGST is six recurrent flow-guided attention blocks (FGAB) in a U-Net: encoder_1, encoder_2 and the first bottleneck
block run forward in time, the second bottleneck block, decoder_1 and decoder_2 backward. The authors' test runs the
whole video in one pass. Here:
  * the forward blocks run once per frame with their state carried from the first frame of the video, which is exactly
    the whole-video pass (each step needs its input one frame ahead, so they lag 1, 2 and 3 frames behind the input);
  * for every output frame c the backward blocks run from frame hi = c + future (the last frame near the end) down to
    c, with a zero state at hi, as at the end of the authors' video or of their benchmark's 13-frame window (6 frames
    ahead). The second bottleneck block also runs at c - 2 and decoder_1 at c - 1, since the block below takes their
    output at the previous frame as a key. With future >= T - 1 - c this is the whole-video pass.
  * SPyNet flows and the embedding are computed once per frame (the authors: once per frame and window).
Output c is ready when frame c + lookahead has arrived (or at the end of the video); lookahead = future + 3 keeps the
forward blocks exact, a smaller one runs their newest frames as if the video ended at the newest frame (the authors'
13-frame window: future = lookahead = 6). future=None: the whole-video pass (the backward blocks once over the whole
video at finish(), every block once per frame), the authors' test.
guard=True: a step whose float16 output is not finite is redone in float32 without autocast (the authors' float32
features reach 1e7 on some videos, beyond the float16 range); its output stays float32."""
import torch
import torch.nn.functional as F

FWD = ("A", "B", "C")            # encoder_1, encoder_2, bottle_neck.layers[0]
LV = {"A": 1, "B": 2, "C": 4, "D": 4, "E": 2, "F": 1}


def stream_functions(net):
    """The per-frame functions of the stream (eager); FGST._compile replaces them by compiled ones."""
    A, B = net.encoder_1.layers[0], net.encoder_2.layers[0]
    C, D = net.bottle_neck.layers
    E, Fl = net.decoder_1.layers[0], net.decoder_2.layers[0]
    lrelu = net.lrelu

    def flows(a, b):                    # pair (i, i+1): backward = spynet(i, i+1), forward = spynet(i+1, i)
        with torch.autocast(a.device.type, dtype=torch.float16, enabled=net.flow_precision == "fp16"
                            and torch.is_autocast_enabled(a.device.type)):
            f = net.spynet(torch.cat((a, b)), torch.cat((b, a))).float()
        out = {1: (f[1:], f[:1])}
        for lv in (2, 4):
            f = F.avg_pool2d(f, kernel_size=2, stride=2) / 2.0
            out[lv] = (f[1:], f[:1])
        return out                      # lv -> (forward, backward)

    def emb(x):
        return net.embedding(x)

    def fa(*a):
        e1 = A.step(*a)
        return e1, net.parchmerge_1(e1)

    def fb(*a):
        e2 = B.step(*a)
        return e2, net.parchmerge_2(e2)

    def fc(*a):
        return C.step(*a)

    def fd(*a):                         # bottleneck backward at j, then decoder_1's input at j
        *a, e2 = a
        bd = D.step(*a)
        return bd, lrelu(net.fution_1(torch.cat((e2, net.patchexpand_1(bd)), dim=1)))

    def fe(*a):
        *a, e1 = a
        d1 = E.step(*a)
        return d1, lrelu(net.fution_2(torch.cat((e1, net.patchexpand_2(d1)), dim=1)))

    def ff(*a):
        return Fl.step(*a)

    def tail(d2, lq):
        return net.tail(d2) + lq

    return {"flows": flows, "emb": emb, "A": fa, "B": fb, "C": fc, "D": fd, "E": fe, "F": ff, "tail": tail}


class Stream:
    """push(frame (1, 3, H, W), H and W multiples of 12) -> [(c, output c)] of the outputs that became ready;
    finish() -> the rest. Autocast is the caller's (FGST.restore sets it from its precision option)."""

    def __init__(self, net, fns=None, guard=False, future="net", lookahead="net"):
        future = net.future if future == "net" else future
        lookahead = net.lookahead if lookahead == "net" else lookahead
        self.net, self.future, self.guard, self.redone, self.fp32 = net, future, guard, 0, False
        self.lookahead = None if future is None else lookahead if lookahead is not None else future + 3
        fn = fns or getattr(net, "_fc", None) or stream_functions(net)
        if guard:
            eager = stream_functions(net)
            fn = {k: self._guarded(f, eager[k]) for k, f in fn.items()}
        self.fn = fn
        self.n, self.T, self.c = 0, None, 0
        self.lq, self.fw, self.bw = {}, {1: {}, 2: {}, 4: {}}, {1: {}, 2: {}, 4: {}}
        self.X = {k: {} for k in "ABCD"}        # inputs of the blocks: A embedding, B / C patch-merged, D = C's output
        self.O = {k: {} for k in FWD}           # outputs of the forward blocks (e1, e2, b1)
        self.nxt = dict.fromkeys(FWD, 0)
        self._z = {}

    def _guarded(self, f, eager):
        """f, checked: when a float16 output is not finite, this step and every later one of the stream run eager in
        float32 without autocast (their inputs then hold float32 values beyond the float16 range)."""
        def g(*a):
            if self.fp32:
                with torch.autocast("cuda", enabled=False):
                    return eager(*[t.float() if t.is_floating_point() else t for t in a])
            r = f(*a)
            rs = r if isinstance(r, tuple) else tuple(r.values()) if isinstance(r, dict) else (r,)
            rs = [t for x in rs for t in (x if isinstance(x, tuple) else (x,))]
            if all(bool(torch.isfinite(t).all()) for t in rs):
                return r
            self.redone += 1
            self.fp32 = True
            return g(*a)
        return g

    def _zeros(self, like):
        key = (tuple(like.shape), like.dtype)
        if key not in self._z:
            self._z[key] = torch.zeros_like(like)
        return self._z[key]

    def _flags(self, dev):
        if "flags" not in self._z:
            self._z["flags"] = (torch.tensor(True, device=dev), torch.tensor(False, device=dev))
        return self._z["flags"]

    def _args(self, X, O, lv, j, lo, hi, forward):
        """The arguments of FGAB.step at frame j of a block whose input is X and output O; frames lo .. hi exist."""
        t, f = self._flags(X[j].device)
        if forward:
            hf, hb = j > lo, j < hi
            fl_f, fl_b = (self.fw[lv][j - 1] if hf else None), (self.bw[lv][j] if hb else None)
            kf, kb = (X[j - 1] if hf else X[j]), (X[j + 1] if hb else X[j])
            prev = O[j - 1] if hf else None
        else:
            hf, hb = j < hi, j > lo
            fl_f, fl_b = (self.bw[lv][j] if hf else None), (self.fw[lv][j - 1] if hb else None)
            kf, kb = (X[j + 1] if hf else X[j]), (X[j - 1] if hb else X[j])
            prev = O[j + 1] if hf else None
        fl_f = fl_f if fl_f is not None else self._zf[lv]
        fl_b = fl_b if fl_b is not None else self._zf[lv]
        prev = prev if prev is not None else self._zeros(X[j])
        return (prev, fl_f, kf, X[j], kb, fl_b, t if hf else f, t if hb else f)

    def push(self, x):
        i = self.n
        if i == 0:
            hgt, wid = x.shape[-2:]
            self._zf = {lv: x.new_zeros(1, 2, hgt // lv, wid // lv, dtype=torch.float32) for lv in (1, 2, 4)}
        self.lq[i] = x
        self.n += 1
        if i > 0:
            for lv, (fw, bw) in self.fn["flows"](self.lq[i - 1], x).items():
                self.fw[lv][i - 1], self.bw[lv][i - 1] = fw, bw
        self.X["A"][i] = self.fn["emb"](x)
        return self._advance()

    def finish(self):
        self.T = self.n
        return self._advance()

    def _fwd_step(self, k, X, O, Xn, j, last):
        """Forward block k at frame j (its input X, output O, the next block's input Xn); frame `last` is the end."""
        r = self.fn[k](*self._args(X, O, LV[k], j, 0, min(j + 1, last), True))
        if k == "C":
            O[j] = Xn[j] = r
        else:
            O[j], Xn[j] = r

    def _forward_blocks(self):
        """The exact steps: every frame whose next input exists (or the last frame of the video)."""
        for k, nk in (("A", "B"), ("B", "C"), ("C", "D")):
            X, O = self.X[k], self.O[k]
            while True:
                j = self.nxt[k]
                if j not in X:
                    break
                last = self.T is not None and j == self.T - 1
                if not (j + 1 in X or last):
                    break
                self._fwd_step(k, X, O, self.X[nk], j, j if last else j + 1)
                self.nxt[k] = j + 1
                X.pop(j - 1, None)                    # only this block reads its input

    def _advance(self):
        self._forward_blocks()
        if self.future is None:
            return self._whole() if self.T is not None else []
        outs = []
        while self.T is None or self.c < self.T:
            c = self.c
            if self.T is None and self.n - 1 < c + self.lookahead:
                break
            vend = self.n - 1                         # the newest frame: the end of the video as far as c sees it
            hi = min(c + self.future, vend)
            outs.append((c, self._output(c, hi, vend)))
            self.c += 1
            self._prune(c - 2)
        return outs

    def _output(self, c, hi, vend):
        X, O = self.X, self.O
        if self.nxt["C"] <= hi:                       # lookahead < future + 3: the forward blocks' newest frames as
            X = {k: dict(v) for k, v in X.items()}    # if the video ended at vend (provisional, not kept)
            O = {k: dict(v) for k, v in O.items()}
            for k, nk, need in (("A", "B", hi + 2), ("B", "C", hi + 1), ("C", "D", hi)):
                for j in range(self.nxt[k], min(need, vend) + 1):
                    self._fwd_step(k, X[k], O[k], X[nk], j, vend)
        e1, e2, b1 = O["A"], O["B"], X["D"]
        bd, xe = {}, {}
        for j in range(hi, max(c - 2, 0) - 1, -1):
            bd[j], xe[j] = self.fn["D"](*self._args(b1, bd, 4, j, 0, hi, False), e2[j])
        d1, xf = {}, {}
        for j in range(hi, max(c - 1, 0) - 1, -1):
            d1[j], xf[j] = self.fn["E"](*self._args(xe, d1, 2, j, 0, hi, False), e1[j])
        d2 = {}
        for j in range(hi, c - 1, -1):
            d2[j] = self.fn["F"](*self._args(xf, d2, 1, j, 0, hi, False))
        return self.fn["tail"](d2[c], self.lq[c])

    def _whole(self):
        """The backward blocks over the whole video, the last frame first (the authors' test)."""
        e1, e2, b1, hi = self.O["A"], self.O["B"], self.X["D"], self.T - 1
        bd, xe = {}, {}
        for j in range(hi, -1, -1):
            bd[j], xe[j] = self.fn["D"](*self._args(b1, bd, 4, j, 0, hi, False), e2[j])
            bd.pop(j + 2, None)
        del bd
        d1, xf = {}, {}
        for j in range(hi, -1, -1):
            d1[j], xf[j] = self.fn["E"](*self._args(xe, d1, 2, j, 0, hi, False), e1[j])
            d1.pop(j + 2, None)
            xe.pop(j + 2, None)
        del d1, xe
        d2, outs = {}, []
        for j in range(hi, -1, -1):
            d2[j] = self.fn["F"](*self._args(xf, d2, 1, j, 0, hi, False))
            d2.pop(j + 2, None)
            xf.pop(j + 2, None)
            outs.append((j, self.fn["tail"](d2[j], self.lq[j])))
        self.c = self.T
        return outs[::-1]

    def _prune(self, keep_from):
        for d in (self.lq, *self.fw.values(), *self.bw.values(), *self.X.values(), *self.O.values()):
            for k in [k for k in d if k < keep_from]:
                del d[k]
        for k in [k for k in self.lq if k <= self.c - 1]:
            del self.lq[k]

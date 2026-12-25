"""NRef v2: Bit-exact integer shared Image + Video prediction network with per-folder LoRA.

Key architectural upgrades over train1's NRef v1 (which lost to base_best by -0.06..-0.20 dB
on video and gained only +0.017 dB on pictures):
  1. Time-aware integer baseline w0(dA, dB, up) in [0..64]:
       - Picture upscale mode or same-side extrapolation (dA*dB > 0): w0 = 64 (starts at A)
       - Bidirectional interpolation (dA*dB < 0): w0 = clip(round(64 * (1 - dA/(dA-dB))), 0, 64)
     Head is zero-initialized so step-0 output equals the optimal linear baseline exactly.
  2. Explicit integer difference input D = (A - B + 256) >> 1 in [0..255]:
     gives the first layer immediate access to motion edges and occlusions without fighting
     clamped non-negative ReLUs.
  3. Space-to-depth 2x (instead of 4x) with a 4-scale U-Net (/2 -> /4 -> /8 -> /16):
     preserves fine 1-2 px detail for anime line art & 2x picture super-resolution while
     maintaining wide receptive field for video motion.
  4. Exact integer residual connections inside every scale:
     signed conv residual added to skip input then clamped to [0, 255] (value * 32),
     preventing dead-ReLU / QAT gradient vanishing across deep stacks.
  5. Strict 2^24 accumulator bound on every conv layer:
     sum(|W_int|) * 255 + |b_int| < 2^24 guarantees identical integer outputs on int64,
     float64 NumPy, float32 PyTorch (MIOpen/oneDNN off), and future C/Android decoders.
"""
import hashlib
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACT = 32.0
WMAX = 127
HEAD_GAIN = 4.0
L1MAX = 65000  # 65000 * 255 + |b| < 2^24

# (w0 @ /2, w1 @ /4, w2 @ /8, w3 @ /16), residual blocks per scale
SIZES = {
    "S": ((24, 32, 48, 64), 1),
    "M": ((32, 48, 64, 96), 2),
    "L": ((48, 64, 96, 128), 2),
    "XL": ((64, 96, 128, 192), 3),
}


def base_weight_int(dA, dB, up=False):
    """Deterministic whole-number prior blend weight w0 in [0..64] for A (and 64-w0 for B)."""
    if up or dA == dB:
        return 64
    if (dA > 0 and dB > 0) or (dA < 0 and dB < 0):
        # Extrapolation: A is the nearer reference -> start at pure A
        return 64
    tau = dA / float(dA - dB)  # in (0, 1) when bracketing
    return int(min(64, max(0, round(64.0 * (1.0 - tau)))))


def cond_of(dA, dB, up=False):
    """Four whole-number condition values in [0..255]: (c_tau, c_dist, c_mode, w0)."""
    w0 = base_weight_int(dA, dB, up=up)
    if up:
        return (128, 0, 255, w0)
    tau = dA / float(dA - dB)
    return (
        int(min(255, max(0, 128 + round(64.0 * tau)))),
        int(min(255, round(32.0 * math.log2(1.0 + abs(dA))))),
        0,
        w0,
    )


def updown_np(T):
    """Bit-exact 2x box-down, 2x bilinear-up picture-mode input: uint8 [H, W, 3] -> uint8."""
    x = T.astype(np.int64)
    d = (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2] + 2) >> 2

    def up(a, ax):
        n = a.shape[ax]
        prev = np.concatenate([np.take(a, [0], ax), np.take(a, range(n - 1), ax)], ax)
        nxt = np.concatenate([np.take(a, range(1, n), ax), np.take(a, [n - 1], ax)], ax)
        e = (3 * a + prev + 2) >> 2
        o = (3 * a + nxt + 2) >> 2
        s = list(a.shape)
        s[ax] *= 2
        return np.stack([e, o], ax + 1).reshape(s)

    return up(up(d, 0), 1).astype(np.uint8)


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def rnd(x):
    return RoundSTE.apply(x)


class QConv(nn.Module):
    """3x3 integer-exact QAT conv with optional per-folder LoRA adapter."""

    def __init__(self, cin, cout, stride=1, in_scale=1.0 / ACT, out="act", zero_init=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride, 1)
        self.in_scale = float(in_scale)
        self.out = out  # "act" -> [0..255]/32; "res" -> signed residual in ACT units; "lin" -> signed grey levels
        self.stride = stride
        if zero_init:
            nn.init.zeros_(self.conv.weight)
        else:
            nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
            if out == "res":
                self.conv.weight.data *= 0.25
        self.gain = 1.0
        if in_scale >= 1.0:
            self.gain /= 128.0
        if out == "lin":
            self.gain *= HEAD_GAIN
        nn.init.zeros_(self.conv.bias)
        self.bgain = HEAD_GAIN if out == "lin" else 1.0
        self.q = False

    def weff(self):
        W = self.conv.weight
        if hasattr(self, "la"):
            W = W + (self.lb @ self.la).view_as(W)
        return W * self.gain, self.conv.bias * self.bgain

    def wscale(self):
        W = self.weff()[0] * self.in_scale
        a = W.abs().flatten(1)
        return torch.maximum(a.amax(1) / WMAX, a.sum(1) / L1MAX).clamp_min(1e-12)

    def add_lora(self, rank=4):
        o, i = self.conv.out_channels, self.conv.in_channels * 9
        scale = max(float(self.conv.weight.detach().abs().mean()), 1e-3)
        self.la = nn.Parameter(torch.randn(rank, i, device=self.conv.weight.device) * (scale / math.sqrt(i)))
        self.lb = nn.Parameter(torch.zeros(o, rank, device=self.conv.weight.device))

    def forward(self, x):
        W, b = self.weff()
        if self.q:
            s = self.wscale().detach()
            Wi = rnd(W * self.in_scale / s[:, None, None, None])
            W = Wi * s[:, None, None, None] / self.in_scale
            b = rnd(b / s) * s
        y = F.conv2d(x, W, b, self.stride, 1)
        if self.out == "act":
            if self.q:
                return rnd((y * ACT).clamp(0.0, 255.0)) / ACT
            return y.clamp(0.0, 255.0 / ACT)
        if self.out == "res":
            if self.q:
                return rnd(y * ACT) / ACT
            return y
        return rnd(y) if self.q else y


class QResBlock(nn.Module):
    """Two-conv integer-exact residual block: out = clamp(x + c2(c1(x)), 0, 255/ACT)."""

    def __init__(self, ch):
        super().__init__()
        self.c1 = QConv(ch, ch, 1, 1.0 / ACT, out="act")
        self.c2 = QConv(ch, ch, 1, 1.0 / ACT, out="res")

    def forward(self, x):
        y = x + self.c2(self.c1(x))
        if self.c2.q:
            return rnd((y * ACT).clamp(0.0, 255.0)) / ACT
        return y.clamp(0.0, 255.0 / ACT)


class NRefV2(nn.Module):
    """Shared Image + Video integer-exact U-Net predictor (s2d=2, residual blocks, time-aware prior)."""

    def __init__(self, size="M"):
        super().__init__()
        (w0, w1, w2, w3), nres = SIZES[size]
        self.size = size
        self.widths = (w0, w1, w2, w3)
        self.nres = nres

        # Inputs at /2: s2d(2) of [A(3), B(3), D(3)] = 36 channels + 3 cond planes = 39 channels
        self.e0_in = QConv(39, w0, 1, 1.0, out="act")
        self.e0_res = nn.ModuleList([QResBlock(w0) for _ in range(nres)])

        self.e1_in = QConv(w0, w1, 2, 1.0 / ACT, out="act")
        self.e1_res = nn.ModuleList([QResBlock(w1) for _ in range(nres)])

        self.e2_in = QConv(w1, w2, 2, 1.0 / ACT, out="act")
        self.e2_res = nn.ModuleList([QResBlock(w2) for _ in range(nres)])

        self.e3_in = QConv(w2, w3, 2, 1.0 / ACT, out="act")
        self.e3_res = nn.ModuleList([QResBlock(w3) for _ in range(nres)])

        self.d2_in = QConv(w3 + w2, w2, 1, 1.0 / ACT, out="act")
        self.d2_res = nn.ModuleList([QResBlock(w2) for _ in range(nres)])

        self.d1_in = QConv(w2 + w1, w1, 1, 1.0 / ACT, out="act")
        self.d1_res = nn.ModuleList([QResBlock(w1) for _ in range(nres)])

        self.d0_in = QConv(w1 + w0, w0, 1, 1.0 / ACT, out="act")
        self.d0_res = nn.ModuleList([QResBlock(w0) for _ in range(nres)])

        # Zero-init head: 4 * 2^2 = 16 channels -> d2s(2) -> (rR, rG, rB, dw) at full res
        self.head = QConv(w0, 16, 1, 1.0 / ACT, out="lin", zero_init=True)

    def set_quant(self, on=True):
        for m in self.modules():
            if isinstance(m, QConv):
                m.q = on

    def add_lora(self, rank=4):
        for m in self.modules():
            if isinstance(m, QConv):
                m.add_lora(rank)

    @staticmethod
    def _run_res(blocks, x):
        for b in blocks:
            x = b(x)
        return x

    def forward(self, A, B, cond):
        """A, B: float [N, 3, H, W] in 0..255 (whole numbers, H/W multiple of 16);
        cond: [N, 4] whole numbers (c_tau, c_dist, c_mode, w0). -> P float [N, 3, H, W] in 0..255."""
        N, _, H, W = A.shape
        D = torch.floor((A - B + 256.0) / 2.0).clamp(0.0, 255.0)
        x = F.pixel_unshuffle(torch.cat([A, B, D], dim=1), 2)
        c = cond[:, :3].to(x.dtype)[:, :, None, None].expand(N, 3, x.shape[2], x.shape[3])
        x = torch.cat([x, c], dim=1)

        e0 = self._run_res(self.e0_res, self.e0_in(x))
        e1 = self._run_res(self.e1_res, self.e1_in(e0))
        e2 = self._run_res(self.e2_res, self.e2_in(e1))
        e3 = self._run_res(self.e3_res, self.e3_in(e2))

        d2 = self._run_res(self.d2_res, self.d2_in(torch.cat([F.interpolate(e3, scale_factor=2, mode="nearest"), e2], dim=1)))
        d1 = self._run_res(self.d1_res, self.d1_in(torch.cat([F.interpolate(d2, scale_factor=2, mode="nearest"), e1], dim=1)))
        d0 = self._run_res(self.d0_res, self.d0_in(torch.cat([F.interpolate(d1, scale_factor=2, mode="nearest"), e0], dim=1)))

        z = F.pixel_shuffle(self.head(d0), 2)
        r = z[:, :3]
        dw = z[:, 3:4]
        w0 = cond[:, 3:4].to(A.dtype)[:, :, None, None]
        wg = (w0 + dw).clamp(0.0, 64.0)
        v = wg * A + (64.0 - wg) * B
        if self.head.q:
            base = v / 64.0 + (torch.floor((v + 32.0) / 64.0) - v / 64.0).detach()
        else:
            base = v / 64.0
        return (base + r.clamp(-128.0, 127.0)).clamp(0.0, 255.0)


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def _ordered_convs(model):
    convs = []
    for stage in ("e0", "e1", "e2", "e3", "d2", "d1", "d0"):
        convs.append((getattr(model, f"{stage}_in"), "act"))
        for rb in getattr(model, f"{stage}_res"):
            convs.append((rb.c1, "act"))
            convs.append((rb.c2, "res"))
    convs.append((model.head, "lin"))
    return convs


def export_int(model):
    """Export trained NRefV2 (with any LoRA folded in) to bit-exact integer npz dictionary."""
    out = {}
    convs = _ordered_convs(model)
    kind_id = {"act": 0, "lin": 1, "res": 2}
    for k, (m, kname) in enumerate(convs):
        W, b = m.weff()
        W = W.detach().double().cpu()
        b = b.detach().double().cpu()
        s = m.wscale().detach().double().cpu()
        Wi = torch.round(W * m.in_scale / s[:, None, None, None]).clamp(-WMAX, WMAX)
        bi = torch.round(b / s)
        ratio = s * ACT if kname in ("act", "res") else s
        S = 40
        mm = torch.round(ratio * (2 ** S))
        while mm.max() >= (2 ** 15) and S > 0:
            S -= 1
            mm = torch.round(ratio * (2 ** S))
        assert mm.max() < (2 ** 15) and mm.min() >= 0
        l1 = Wi.abs().flatten(1).sum(1) * 255 + bi.abs()
        if l1.max() >= (2 ** 24):
            lim = (2 ** 24) - 1 - Wi.abs().flatten(1).sum(1) * 255
            bi = torch.maximum(torch.minimum(bi, lim), -lim)
        out[f"W{k}"] = Wi.numpy().astype(np.int16)
        out[f"b{k}"] = bi.numpy().astype(np.int64)
        out[f"m{k}"] = mm.numpy().astype(np.int64)
        out[f"S{k}"] = np.int64(S)
        out[f"stride{k}"] = np.int64(m.stride)
        out[f"kind{k}"] = np.int64(kind_id[kname])
    arch = dict(size=model.size, widths=list(model.widths), nres=model.nres, n=len(convs), act=ACT, version=2)
    out["arch"] = np.frombuffer(json.dumps(arch).encode("utf-8"), np.uint8).copy()
    return out


class IntNetV2:
    """Bit-exact integer decoder for exported NRefV2 npz files (int64 / numpy / torch)."""

    def __init__(self, path_or_dict):
        z = np.load(path_or_dict) if isinstance(path_or_dict, (str, os.PathLike)) else path_or_dict
        self.arch = json.loads(bytes(z["arch"]).decode("utf-8"))
        assert self.arch.get("version") == 2, f"expected NRef v2, got {self.arch}"
        n = self.arch["n"]
        self.nres = int(self.arch["nres"])
        self.L = []
        for k in range(n):
            W = z[f"W{k}"].astype(np.int64)
            b = z[f"b{k}"].astype(np.int64)
            m = z[f"m{k}"].astype(np.int64)
            S = int(z[f"S{k}"])
            if np.abs(W).max() > WMAX or (m < 0).any() or (m >= (2 ** 15)).any() or not (0 <= S <= 62):
                raise ValueError(f"nref_v2: layer {k} out of range")
            bound = np.abs(W).reshape(W.shape[0], -1).sum(1) * 255 + np.abs(b)
            if bound.max() >= (2 ** 24):
                raise ValueError(f"nref_v2: layer {k} breaks 2^24 exactness bound")
            self.L.append(dict(W=W, b=b, m=m, S=S, stride=int(z[f"stride{k}"]), kind=int(z[f"kind{k}"])))
        self._torch_cache = None

    @staticmethod
    def _requant(acc, L):
        S = L["S"]
        y = (acc * L["m"][:, None, None] + ((1 << (S - 1)) if S > 0 else 0)) >> S
        return np.clip(y, 0, 255) if L["kind"] == 0 else y

    @staticmethod
    def _conv_np(x, L, exact_int=False):
        C, H, W = x.shape
        s = L["stride"]
        p = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        Ho, Wo = (H + 2 - 3) // s + 1, (W + 2 - 3) // s + 1
        cols = np.empty((C, 3, 3, Ho, Wo), np.int64 if exact_int else np.float64)
        for dy in range(3):
            for dx in range(3):
                cols[:, dy, dx] = p[:, dy : dy + s * (Ho - 1) + 1 : s, dx : dx + s * (Wo - 1) + 1 : s]
        Wm = L["W"].reshape(L["W"].shape[0], -1)
        if exact_int:
            acc = Wm @ cols.reshape(-1, Ho * Wo)
        else:
            acc = np.rint(Wm.astype(np.float64) @ cols.reshape(-1, Ho * Wo)).astype(np.int64)
        return acc.reshape(-1, Ho, Wo) + L["b"][:, None, None]

    def _trunk_np(self, x, exact_int=False):
        it = iter(self.L)

        def step_conv(t):
            L = next(it)
            return self._requant(self._conv_np(t, L, exact_int), L)

        def stage(t):
            h = step_conv(t)
            for _ in range(self.nres):
                r = step_conv(step_conv(h))
                h = np.clip(h + r, 0, 255)
            return h

        up = lambda a: a.repeat(2, 1).repeat(2, 2)
        e0 = stage(x)
        e1 = stage(e0)
        e2 = stage(e1)
        e3 = stage(e2)
        d2 = stage(np.concatenate([up(e3), e2], axis=0))
        d1 = stage(np.concatenate([up(d2), e1], axis=0))
        d0 = stage(np.concatenate([up(d1), e0], axis=0))
        return step_conv(d0)

    def _ensure_torch_cache(self):
        if self._torch_cache is None:
            dev = os.environ.get("NREF_DEVICE", "cpu")
            self._torch_cache = (
                dev,
                [(torch.tensor(L["W"], dtype=torch.float32, device=dev),
                  torch.tensor(L["b"], dtype=torch.int64, device=dev),
                  torch.tensor(L["m"], dtype=torch.int64, device=dev),
                  int(L["stride"]), int(L["S"]), int(L["kind"])) for L in self.L],
            )
        return self._torch_cache

    def _trunk_torch(self, x):
        dev, P = self._ensure_torch_cache()
        use_cudnn = (dev != "cpu") and (os.environ.get("NREF_CUDNN", "1") != "0")
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=use_cudnn), torch.backends.mkldnn.flags(enabled=False):
            torch.backends.cuda.matmul.allow_tf32 = False
            it = iter(P)

            def step_conv(t):
                Wt, bt, mt, stride, S, kind = next(it)
                acc = F.conv2d(t, Wt, None, stride, 1).round().to(torch.int64) + bt[:, None, None]
                y = (acc * mt[:, None, None] + ((1 << (S - 1)) if S > 0 else 0)) >> S
                return y.clamp_(0, 255).float() if kind == 0 else y

            def stage(t):
                h = step_conv(t)
                for _ in range(self.nres):
                    r = step_conv(step_conv(h))
                    h = (h + r).clamp_(0, 255)
                return h

            up = lambda a: a.repeat_interleave(2, 2).repeat_interleave(2, 3)
            xt = torch.tensor(x, dtype=torch.float32, device=dev)[None] if not isinstance(x, torch.Tensor) else x
            e0 = stage(xt)
            e1 = stage(e0)
            e2 = stage(e1)
            e3 = stage(e2)
            d2 = stage(torch.cat([up(e3), e2], dim=1))
            d1 = stage(torch.cat([up(d2), e1], dim=1))
            d0 = stage(torch.cat([up(d1), e0], dim=1))
            out = step_conv(d0)[0]
            return out if isinstance(x, torch.Tensor) else out.cpu().numpy()

    def predict(self, A, B, cond, backend="numpy"):
        """A, B uint8 [H, W, 3]; cond = (c_tau, c_dist, c_mode, w0) -> uint8 [H, W, 3]."""
        H, W = A.shape[:2]
        ph, pw = -(-H // 16) * 16, -(-W // 16) * 16
        if backend == "torch":
            dev, _ = self._ensure_torch_cache()
            with torch.no_grad():
                At = torch.from_numpy(np.ascontiguousarray(A)).to(dev, non_blocking=True).to(torch.int32)
                Bt = torch.from_numpy(np.ascontiguousarray(B)).to(dev, non_blocking=True).to(torch.int32)
                if ph != H or pw != W:
                    At = F.pad(At.permute(2, 0, 1)[None].float(), (0, pw - W, 0, ph - H), mode="replicate")[0].to(torch.int32).permute(1, 2, 0)
                    Bt = F.pad(Bt.permute(2, 0, 1)[None].float(), (0, pw - W, 0, ph - H), mode="replicate")[0].to(torch.int32).permute(1, 2, 0)
                Dt = ((At - Bt + 256) >> 1).clamp_(0, 255)
                X = torch.cat([At, Bt, Dt], dim=2).permute(2, 0, 1)  # [9, ph, pw]
                x = X.reshape(9, ph // 2, 2, pw // 2, 2).permute(0, 2, 4, 1, 3).reshape(36, ph // 2, pw // 2)
                c = torch.tensor(cond[:3], dtype=torch.int32, device=dev)[:, None, None].expand(3, ph // 2, pw // 2)
                xt = torch.cat([x, c], dim=0)[None].float()
                z = self._trunk_torch(xt)  # int64 [16, ph//2, pw//2] on dev
                z = z.reshape(4, 2, 2, ph // 2, pw // 2).permute(0, 3, 1, 4, 2).reshape(4, ph, pw)
                r = z[:3].clamp(-128, 127).permute(1, 2, 0).to(torch.int32)
                wg = (int(cond[3]) + z[3]).clamp(0, 64)[:, :, None].to(torch.int32)
                P_out = (((wg * At + (64 - wg) * Bt + 32) >> 6) + r).clamp_(0, 255)[:H, :W].to(torch.uint8)
                return P_out.cpu().numpy()
        Ap = np.pad(A, ((0, ph - H), (0, pw - W), (0, 0)), mode="edge").astype(np.int64)
        Bp = np.pad(B, ((0, ph - H), (0, pw - W), (0, 0)), mode="edge").astype(np.int64)
        Dp = np.clip((Ap - Bp + 256) >> 1, 0, 255)
        X = np.concatenate([Ap, Bp, Dp], axis=2).transpose(2, 0, 1)  # [9, ph, pw]
        x = X.reshape(9, ph // 2, 2, pw // 2, 2).transpose(0, 2, 4, 1, 3).reshape(36, ph // 2, pw // 2)
        c = np.broadcast_to(np.array(cond[:3], np.int64)[:, None, None], (3, ph // 2, pw // 2))
        x = np.concatenate([x, c], axis=0)
        z = self._trunk_np(x, exact_int=(backend == "int"))
        z = z.reshape(4, 2, 2, ph // 2, pw // 2).transpose(0, 3, 1, 4, 2).reshape(4, ph, pw)
        r = np.clip(z[:3], -128, 127).transpose(1, 2, 0)
        w0 = int(cond[3])
        wg = np.clip(w0 + z[3], 0, 64)[:, :, None]
        P = ((wg * Ap + (64 - wg) * Bp + 32) >> 6) + r
        return np.clip(P, 0, 255).astype(np.uint8)[:H, :W]

    def self_check(self):
        rng = np.random.default_rng(1234)
        A = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        B = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        cond = cond_of(1, -1)
        ref = self.predict(A, B, cond, "int")
        for b in ("numpy", "torch"):
            out = self.predict(A, B, cond, b)
            if not np.array_equal(out, ref):
                raise ValueError(f"nref_v2 backend {b} differs from exact int64 reference")
        return hashlib.sha256(ref.tobytes()).hexdigest()

import numpy as np
import torch

QUANTILE_MAX = 4_000_000


def valid(x):
    return torch.isfinite(x) & (x > 0)


def quantile(x, q):
    x = x.reshape(-1)
    if x.numel() > QUANTILE_MAX:
        x = x[:: (x.numel() + QUANTILE_MAX - 1) // QUANTILE_MAX]
    return torch.quantile(x.float(), q)


def fit_affine_quantile(src, ref, num_quantiles=25, q_lo=0.02, q_hi=0.98, min_samples=256):
    src = src.reshape(-1).float()
    ref = ref.reshape(-1).float()
    m = torch.isfinite(src) & torch.isfinite(ref) & (src > 0) & (ref > 0)
    n = int(m.sum())
    if n < min_samples:
        return 1.0, 0.0, n
    qs = torch.linspace(q_lo, q_hi, num_quantiles, device=src.device, dtype=torch.float32)
    sq = quantile(src[m], qs)
    rq = quantile(ref[m], qs)
    A = torch.stack([sq, torch.ones_like(sq)], dim=1)
    sol = torch.linalg.lstsq(A, rq[:, None]).solution[:, 0]
    a, b = float(sol[0]), float(sol[1])
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 1e-6:
        return 1.0, 0.0, n
    return a, b, n


def normalize_clip_depth(disparity, fits=None, samples=None, p_lo=1.0, p_hi=99.0):
    x = disparity.float()
    T = x.shape[0]
    stats = {}
    if fits is None and samples is not None:
        fits = [fit_affine_quantile(s[0], s[1]) for s in samples]
    if fits is not None:
        fits = [tuple(f) for f in fits]
        good = [f for f in fits if f[2] >= 256]
        if good:
            med_a = float(np.median([f[0] for f in good]))
            med_b = float(np.median([f[1] for f in good]))
            fits = [f if f[2] >= 256 else (med_a, med_b, f[2]) for f in fits]
        x = torch.stack([torch.where(valid(x[t]), fits[t][0] * x[t] + fits[t][1], torch.zeros_like(x[t]))
                         for t in range(T)])
        stats["affine"] = [[float(a), float(b), int(n)] for a, b, n in fits]
    v = valid(x)
    if int(v.sum()) < 64:
        return torch.zeros_like(x), stats
    values = x[v].float()
    lo = quantile(values, p_lo / 100.0)
    hi = quantile(values, p_hi / 100.0)
    if float(hi - lo) < 1e-6:
        hi = lo + 1e-6
    out = torch.where(v, ((x - lo) / (hi - lo)).clamp(0, 1), torch.zeros_like(x))
    stats["lo"], stats["hi"] = float(lo), float(hi)
    return out, stats

def sample_window(total, num_frames, rng, stride=1):
    span = (num_frames - 1) * stride + 1
    if span > total:
        raise ValueError(f"scene has {total} frames, a clip needs {span}")
    start = rng.randint(0, total - span)
    return [start + i * stride for i in range(num_frames)]


def anchor_pool(total, window, dilate_frac=0.5):
    lo, hi = window[0], window[-1]
    pad = int(round((hi - lo + 1) * float(dilate_frac)))
    return list(range(max(0, lo - pad), min(total - 1, hi + pad) + 1))


def sample_num_anchors(cfg, pool_size, rng):
    bins = cfg["bins"]
    total = sum(b["probability"] for b in bins)
    r = rng.random() * total
    acc = 0.0
    chosen = bins[-1]
    for b in bins:
        acc += b["probability"]
        if r <= acc:
            chosen = b
            break
    lo, hi = chosen["range"]
    n = rng.randint(int(lo), int(hi))
    n = max(cfg.get("min_anchors", 1), min(n, cfg.get("max_anchors", 9)))
    return max(1, min(n, pool_size - 1))


def sample_anchors(total, window, cfg, rng):
    pool = anchor_pool(total, window, cfg.get("dilate_frac", 0.5))
    n = sample_num_anchors(cfg, len(pool), rng)
    n = max(1, min(int(n), len(pool), int(cfg.get("max_anchors", 9))))
    local = sorted(rng.sample(range(len(pool)), n))
    return sorted(pool[i] for i in local)

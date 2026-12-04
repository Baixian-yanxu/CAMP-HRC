import hashlib
from pathlib import Path
import numpy as np
import torch

SEEDS = tuple(range(57, 72))
ARMS = (
    'M0_RAW', 'M1_FP16', 'M2_ROLE_ONLY', 'M3_NOX_ROLE_4BIN',
    'M4_FACTOR_G_ROLE', 'M5_FULL', 'M6_SHUFFLED_ROLE',
    'M7_SHUFFLED16', 'M3_MATCHED_16BIN'
)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()

def factorized_lift(env):
    factor = np.zeros_like(env['fp_lift'])
    qbar, pos, active = env['qbar'], env['fp_pos'], env['active']
    for rr in np.flatnonzero(active):
        qg = qbar[rr].sum(axis=0) / qbar[rr].sum()
        pg = (pos[rr].sum(axis=0) + 128. * qg) / (pos[rr].sum() + 128.)
        factor[rr] = np.log(pg / qg).clip(-2., 2.)[None, :]
    assert np.isfinite(factor).all()
    return factor

def shuffle16(env, shuffle_seed):
    old_grid = env['stats']['cell16']
    shuffled = old_grid.copy()
    for rr in np.flatnonzero(env['active']):
        old = old_grid[rr]
        for j in range(4):
            inds = np.flatnonzero(old // 4 == j)
            before = old[inds] % 4
            after = before[
                np.random.default_rng(
                    shuffle_seed + 97 * int(rr) + 7919 * j
                ).permutation(len(inds))
            ]
            shuffled[rr, inds] = 4 * j + after
            assert np.array_equal(
                np.bincount(before, minlength=4),
                np.bincount(after, minlength=4)
            )
    assert np.array_equal(shuffled // 4, old_grid // 4)
    return shuffled

def normalized_within(base, relation, grouping, delta, n):
    cells = grouping[relation]
    p = base.to(torch.float64).softmax(-1)
    u = delta[relation].to(torch.float64)
    pw = p * u.exp()
    mass = torch.zeros(
        (len(relation), n), dtype=p.dtype, device=p.device
    ).scatter_add_(1, cells, p)
    alt = torch.zeros_like(mass).scatter_add_(1, cells, pw)
    correction = (alt.clamp_min(1e-30) / mass.clamp_min(1e-30)).log()
    return base.to(torch.float64) + u - correction.gather(1, cells)

def max_mass_error(base, alt, relations, grouping, n):
    cells = grouping[relations]
    p = base.to(torch.float64).softmax(-1)
    q = alt.to(torch.float64).softmax(-1)
    a = torch.zeros((len(relations), n), device=p.device, dtype=p.dtype)
    b = torch.zeros_like(a)
    a.scatter_add_(1, cells, p)
    b.scatter_add_(1, cells, q)
    return float((a-b).abs().max())

def metrics(ranks):
    r = np.asarray(ranks, dtype=np.float64)
    assert len(r) > 0 and np.isfinite(r).all()
    assert r.min() >= 1 and r.max() <= 40943
    return {
        'MRR': float(np.mean(1. / r)),
        'Hits@1': float(np.mean(r <= 1)),
        'Hits@3': float(np.mean(r <= 3)),
        'Hits@10': float(np.mean(r <= 10))
    }


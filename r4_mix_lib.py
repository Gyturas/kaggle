import json, time
import itertools
import numpy as np
import polars as pl
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
import s3kit

# Shared code for the r4_mix_* experiments: count cache, Poisson mixture EM, posteriors, LR harness, bootstrap.
# Row sets: "all" = full train_feats_s1 (37 cuts), "h" = harness rows (cut <= 11-06, the s3kit.load() order),
# "te" = test_feats rows, "fit" = one row per train user at 11-20.
T0 = time.time()
D = np.load('scratch/s4/mix_counts.npz', allow_pickle=True)
names = list(D['names'])
bp, bf, hv = D['bp'], D['bf'], D['hv']
cut_all = D['cut']
h = cut_all <= np.datetime64(s3kit.LAST)
O_all, sp_all, sf_all = D['O'].astype(np.float64), D['sp'].astype(np.float64), D['sf'].astype(np.float64)
paid_all = D['paid'].astype(np.float64)
uid_all = D['uid']
O_te, sp_te, sf_te = D['O_te'].astype(np.float64), D['sp_te'].astype(np.float64), D['sf_te'].astype(np.float64)
paid_te = D['paid_te'].astype(np.float64)
O20, sp20, sf20 = D['O20'].astype(np.float64), D['sp20'].astype(np.float64), D['sf20'].astype(np.float64)
uid20, cancel20 = D['uid20'], D['cancel20'].astype(np.float64)
fo20 = uid20 % 5


def E_of(sp, sf):
    return np.outer(sp, bp) + np.outer(sf, bf)


E_all, E_te, E20 = E_of(sp_all, sf_all), E_of(sp_te, sf_te), E_of(sp20, sf20)
S_all, S_te, S20 = O_all @ hv, O_te @ hv, O20 @ hv     # cancel-trigger exposure (sum of per-visit cancel chances)
L4 = json.load(open('scratch/s3/latent_l4_params.json'))
assert L4['names'] == names


def em(O, E, K, w=None, seeds=4, iters=400, a=0.0, init=None):
    """Poisson mixture O ~ Poisson(E * r[class]) by EM (same scheme as r3_latent_build2.py).
    w: row weights, a: pseudo-counts pulling every rate towards 1 (MAP), init: optional (pi, r) start.
    returns pi, r (classes sorted by size, largest first) and the weighted log-likelihood"""
    n, d = O.shape
    w = np.ones(n) if w is None else w
    best = None
    starts = [init] if init is not None else [None] * seeds
    for s, st in enumerate(starts):
        if st is None:
            rng = np.random.default_rng(s)
            r = np.exp(rng.normal(0, 0.3, (K, d)))
            pi = np.ones(K) / K
        else:
            pi, r = st[0].copy(), st[1].copy()
        for it in range(iters):
            ll = O @ np.log(r).T - E @ r.T + np.log(pi)[None, :]
            lz = logsumexp(ll, 1)
            g = np.exp(ll - lz[:, None]) * w[:, None]
            pi = np.clip(g.sum(0) / w.sum(), 1e-4, None)
            pi /= pi.sum()
            r = np.clip((g.T @ O + a) / (g.T @ E + a + 1e-9), 1e-3, None)
        L = float((w * lz).sum())
        if best is None or L > best[0]:
            best = (L, pi, r)
    L, pi, r = best
    o = np.argsort(-pi)
    return pi[o], r[o], L


def align(r, r_ref, d=28):
    """permutation of the classes of r that best matches r_ref (log-rate distance on the first d columns)"""
    K = len(r)
    best = min(itertools.permutations(range(K)),
               key=lambda p: sum(np.abs(np.log(r[p[j], :d]) - np.log(r_ref[j, :d])).sum() for j in range(K)))
    return np.array(best)


def logpost(O, E, pi, r, S=None, m=None):
    """log posterior of the classes; S, m add the survival term -m_c * S (still subscribed at the cut)"""
    ll = O @ np.log(r[:, :O.shape[1]]).T - E @ r[:, :E.shape[1]].T + np.log(pi)[None, :]
    if S is not None:
        ll = ll - np.outer(S, m)
    return ll - logsumexp(ll, 1)[:, None]


def feats_from(lg, paid, tag):
    """pp / llr of classes 1..K-1 (class 0 = the big normal class) and pp x paid, like the l4x group"""
    out, fn = [], []
    for c in range(1, lg.shape[1]):
        out += [np.exp(lg[:, c]), lg[:, c] - np.log(np.clip(-np.expm1(lg[:, c]), 1e-300, None)), np.exp(lg[:, c]) * paid]
        fn += [f'pp_{tag}_{c}', f'llr_{tag}_{c}', f'pp_{tag}xp_{c}']
    return np.column_stack(out), fn


# ---------------- LR harness (LR C=0.01 on the round-2 top-30 + new features, label y14, cuts <= 11-06)
rank30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=rank30)
k = s3kit.Kit(tr)
assert (tr['userId'].cast(pl.Int64).to_numpy() == uid_all[h]).all()
assert (te['userId'].cast(pl.Int64).to_numpy() == D['uid_te']).all()
Xb = tr.select(rank30).to_numpy().astype(np.float64)
Xbt = te.select(rank30).to_numpy().astype(np.float64)
del tr
ref_oof = np.load('scratch/s3/latent_lr30_l4x_oof.npy')
ref_te = np.load('scratch/s3/latent_lr30_l4x_te.npy')
base_oof = np.load('scratch/s3/base_r2blend_oof.npy')
base_te = np.load('scratch/s3/base_r2blend_te.npy')


def lr_cv(feat_fn, fnames, tag, C=0.01, use_base=True):
    """feat_fn(f) -> (features on the harness rows, features on the test rows) for fold f.
    returns OOF on the harness rows, test prediction (mean of the 5 fold models), metrics"""
    oof, pt = np.full(k.n, np.nan), np.zeros(len(Xbt))
    for f in range(5):
        Fh, Ft = feat_fn(f)
        X = np.hstack([Xb, Fh]) if use_base else Fh
        Xt = np.hstack([Xbt, Ft]) if use_base else Ft
        nm = (rank30 if use_base else []) + fnames
        a, b = k.fo != f, k.fo == f
        A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), nm)
        p = LogisticRegression(C=C, max_iter=3000).fit(A, k.y14[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    r = k.report(oof, tag)
    bl = k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base_oof), '   + 0.5 base blend')
    r['blend_auc_s3'], r['blend_acc_s3'] = bl['auc_s3'], bl['acc_s3']
    print(f'   {time.time() - T0:.0f}s', flush=True)
    return oof, pt, r


# ---------------- user-cluster bootstrap of metric differences (resample users, rows of a user move together)
_, inv = np.unique(uid_all[h], return_inverse=True)
m3 = k.ev & k.s3
m1 = k.ev & ~np.isnan(k.y14)


def _prep(s):
    out = []
    for c in k.ev_cuts:
        i3 = np.where(m3 & (k.cut == c))[0]
        i1 = np.where(m1 & (k.cut == c))[0]
        out.append((i3[np.argsort(s[i3], kind='stable')], i1[np.argsort(s[i1], kind='stable')]))
    return out


def _wauc(idx, w):
    y = k.y14[idx]
    ww = w[idx]
    neg, pos = ww * (y == 0), ww * (y == 1)
    return (pos * (np.cumsum(neg) - neg)).sum() / (pos.sum() * neg.sum())


def _wacc(idx_asc, w, pi):
    idx = idx_asc[::-1]
    ys = k.y14[idx]
    wb = w[idx]
    p1 = (wb * (ys == 1)).sum() / wb.sum()
    ww = wb * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(ww) / ww.sum()
    tp = np.cumsum(ww * (ys == 1)) / ww.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def _metrics(pr, w):
    a3 = np.mean([_wauc(i3, w) for i3, i1 in pr])
    a1 = np.mean([_wauc(i1, w) for i3, i1 in pr])
    ac = np.mean([_wacc(i3, w, pi) for i3, i1 in pr for pi in (.35, .40, .45)])
    return np.array([a3, a1, ac])


def boot(new, ref=None, B=200, seed=0, label='vs l4x'):
    """mean and 95% CI of (new - ref) for AUC S3, AUC S1, acc S3 over a user-cluster Poisson bootstrap"""
    ref = ref_oof if ref is None else ref
    pn, pr = _prep(new), _prep(ref)
    rng = np.random.default_rng(seed)
    one = np.ones(k.n)
    d0 = _metrics(pn, one) - _metrics(pr, one)
    Dd = np.zeros((B, 3))
    for b in range(B):
        w = rng.poisson(1.0, inv.max() + 1).astype(float)[inv]
        Dd[b] = _metrics(pn, w) - _metrics(pr, w)
    txt = []
    for j, n in enumerate(['AUC S3', 'AUC S1', 'acc S3']):
        lo, hi = np.quantile(Dd[:, j], [.025, .975])
        txt.append(f'{n} {d0[j]:+.4f} (boot mean {Dd[:, j].mean():+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], P>0 {np.mean(Dd[:, j] > 0):.2f})')
    print(f'   bootstrap {label}: ' + ' | '.join(txt), flush=True)
    return Dd, d0

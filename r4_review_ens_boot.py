import sys
import numpy as np
import polars as pl
from datetime import datetime
from sklearn.metrics import roc_auc_score
import s3kit

# review of the 'ens' claim: my own user-cluster bootstrap (users drawn with replacement, multinomial counts)
# of ens_blend against the round-2 blend (base) and the round-3 best (0.5 latent_lr30_l4x + 0.5 base).
# Done on the 7 eval cuts (10-31..11-06, where the blend was chosen) and, as a check that the gain is not tied
# to those cuts, on the 14 earlier cuts 10-17..10-30 (not used to choose anything in round 4).
# usage: r4_review_ens_boot.py [B]
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
uid = meta['userId'].cast(pl.Int64).to_numpy()
users, ui = np.unique(uid, return_inverse=True)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')

base = k.rk(L('base_r2blend'))
S = {'base': base,
     'r3best': 0.5 * k.rk(L('latent_lr30_l4x')) + 0.5 * base,
     'ens': k.rk(L('ens_blend')),
     'ens+base': 0.5 * k.rk(L('ens_blend')) + 0.5 * base}
s3 = k.s3
s1 = ~np.isnan(k.y14)
y = k.y14
PIS = (0.35, 0.40, 0.45)


def prep(cuts):
    """per score, population and cut: row index, tie groups (sorted ascending) and the descending order"""
    P = {}
    for n, s in S.items():
        for pop, m in (('S3', s3), ('S1', s1)):
            for c in cuts:
                ii = np.where(m & (k.cut == c))[0]
                _, inv = np.unique(s[ii], return_inverse=True)
                P[(n, pop, c)] = (ii, inv, inv.max() + 1, ii[np.argsort(-s[ii], kind='stable')])
    return P


def auc_w(P, n, pop, c, w):
    ii, inv, ng, _ = P[(n, pop, c)]
    pos = np.bincount(inv, weights=w[ii] * y[ii], minlength=ng)
    neg = np.bincount(inv, weights=w[ii] * (1 - y[ii]), minlength=ng)
    return (pos * (np.cumsum(neg) - 0.5 * neg)).sum() / (pos.sum() * neg.sum())


def acc_w(P, n, c, w, pi):
    # Kit.acc with row weights: reweight to a churner share pi, label the top share q = pi as 1
    o = P[(n, 'S3', c)][3]
    ys, ws = y[o], w[o]
    p1 = (ws * ys).sum() / ws.sum()
    ww = ws * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(ww) / ww.sum()
    tp = np.cumsum(ww * ys) / ww.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def stats(P, cuts, n, w):
    return np.array([np.mean([auc_w(P, n, 'S3', c, w) for c in cuts]),
                     np.mean([auc_w(P, n, 'S1', c, w) for c in cuts]),
                     np.mean([acc_w(P, n, c, w, pi) for c in cuts for pi in PIS])])


ev_cuts = k.ev_cuts
early = np.unique(k.cut[(k.cut >= np.datetime64(datetime(2018, 10, 17))) & (k.cut < np.datetime64(datetime(2018, 10, 31)))])
for label, cuts in (('eval cuts 10-31..11-06', ev_cuts), ('earlier cuts 10-17..10-30', early)):
    P = prep(cuts)
    one = np.ones(k.n)
    full = {n: stats(P, cuts, n, one) for n in S}
    # sanity: the unweighted AUC equals sklearn on the eval cuts
    if label.startswith('eval'):
        m = s3 & (k.cut == cuts[0])
        assert abs(auc_w(P, 'ens', 'S3', cuts[0], one) - roc_auc_score(y[m], S['ens'][m])) < 1e-9
        assert abs(full['ens'][0] - k.auc(S['ens'], 'S3')) < 1e-9 and abs(full['ens'][2] - k.report(S['ens'], 'ens (check)')['acc_s3']) < 1e-9
    print(f'\n== {label}: {len(cuts)} cuts, B = {B} user-bootstrap reps (multinomial)')
    for n in S:
        print(f'  {n:10s} AUC S3 {full[n][0]:.4f} S1 {full[n][1]:.4f} acc S3 {full[n][2]:.4f}')
    rng = np.random.default_rng(2024)
    bs = {n: [] for n in S}
    for b in range(B):
        w = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float)[ui]
        for n in S:
            bs[n].append(stats(P, cuts, n, w))
    bs = {n: np.array(v) for n, v in bs.items()}
    for a, r in (('ens', 'base'), ('ens', 'r3best'), ('r3best', 'base'), ('ens+base', 'base'), ('ens+base', 'r3best')):
        d = bs[a] - bs[r]
        lo, hi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
        print(f'  {a:8s} - {r:7s} ' + ' | '.join(
            f'{lab} {full[a][j] - full[r][j]:+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}] P(<=0) {np.mean(d[:, j] <= 0):.3f}'
            for j, lab in enumerate(['AUC S3', 'AUC S1', 'acc S3'])), flush=True)
    # per-cut differences (not independent: the cuts share users)
    for a, r in (('ens', 'base'), ('ens', 'r3best')):
        d3 = [auc_w(P, a, 'S3', c, one) - auc_w(P, r, 'S3', c, one) for c in cuts]
        d1 = [auc_w(P, a, 'S1', c, one) - auc_w(P, r, 'S1', c, one) for c in cuts]
        print(f'  per cut {a} - {r}: S3 wins {sum(x > 0 for x in d3)}/{len(cuts)} {np.round(d3, 4)} | S1 wins {sum(x > 0 for x in d1)}/{len(cuts)}')

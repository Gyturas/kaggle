# audit: user-cluster (Poisson) bootstrap of AUC S3 / acc S3 / AUC S1 deltas between saved OOFs
# usage: uv run python r4_audit_boot.py new:ref new2:ref2 ...   (names of scratch/s3/<name>_oof.npy)
import sys, time
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
import s3kit

t0 = time.time()
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
uid = tr['userId'].cast(pl.Int64).to_numpy()
pairs = [a.split(':') for a in sys.argv[1:]]
S = {n: np.load(f'scratch/s3/{n}_oof.npy') for p in pairs for n in p}
m3, m1 = k.ev & k.s3, k.ev & k.pop('S1')
users = np.unique(uid[m1])
pos = np.clip(np.searchsorted(users, uid), 0, len(users) - 1)
idx = {(pop, c): np.where(m & (k.cut == c))[0] for pop, m in [('S3', m3), ('S1', m1)] for c in k.ev_cuts}
srt = {(n, c): idx[('S3', c)][np.argsort(-S[n][idx[('S3', c)]], kind='stable')] for n in S for c in k.ev_cuts}


def stats(n, wu):
    """mean AUC S3, AUC S1 and acc S3 (pi = q = .35/.40/.45) over the 7 cuts with user weights wu"""
    a3, a1, acc = [], [], []
    for c in k.ev_cuts:
        for pop, out in [('S3', a3), ('S1', a1)]:
            ix = idx[(pop, c)]
            w = wu[pos[ix]]
            out.append(roc_auc_score(k.y14[ix], S[n][ix], sample_weight=w))
        ix = srt[(n, c)]
        ys, b = k.y14[ix], wu[pos[ix]]
        yb = (b * ys).sum() / b.sum()
        for pi in (0.35, 0.40, 0.45):
            w = b * np.where(ys == 1, pi / yb, (1 - pi) / (1 - yb))
            cw = np.cumsum(w) / w.sum()
            tp = np.cumsum(w * (ys == 1)) / w.sum()
            i = min(np.searchsorted(cw, pi), len(cw) - 1)
            acc.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.array([np.mean(a3), np.mean(a1), np.mean(acc)])


one = np.ones(len(users))
full = {n: stats(n, one) for n in S}
rng = np.random.default_rng(0)
B = 200
bs = {tuple(p): [] for p in pairs}
for r in range(B):
    wu = rng.poisson(1.0, len(users)).astype(float)
    st = {n: stats(n, wu) for n in S}
    for p in pairs:
        bs[tuple(p)].append(st[p[0]] - st[p[1]])
for p in pairs:
    v = np.array(bs[tuple(p)])
    d = full[p[0]] - full[p[1]]
    print(f'{p[0]} - {p[1]}:')
    for j, lab in enumerate(['AUC S3', 'AUC S1', 'acc S3']):
        print(f'   {lab}: full {d[j]:+.4f} | boot mean {v[:, j].mean():+.4f} sd {v[:, j].std():.4f} '
              f'95% CI [{np.percentile(v[:, j], 2.5):+.4f}, {np.percentile(v[:, j], 97.5):+.4f}] P(<=0) {np.mean(v[:, j] <= 0):.3f}')
print(round(time.time() - t0), 's')

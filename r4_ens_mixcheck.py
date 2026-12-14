import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import s3kit
import r3_design_pick_q as dq

# round 4 (tag ens), information only: how the chosen ensemble (ens_blend = lin_heavy) combines with the
# sessionId-band mixture LR of the 'mix' agent (mixsid3k4, NOT reviewed here). Nothing is saved.
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
uid = meta['userId'].cast(pl.Int64).to_numpy()
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
T = lambda n: np.load(f'scratch/s3/{n}_te.npy')
ens, mix, base = k.rk(L('ens_blend')), k.rk(L('mixsid3k4')), k.rk(L('base_r2blend'))
S = {'base': base, 'ens_blend': ens, 'mixsid3k4': mix, '0.5 mix + 0.5 ens': 0.5 * mix + 0.5 * ens,
     '0.75 mix + 0.25 ens': 0.75 * mix + 0.25 * ens}
for n, s in S.items():
    k.report(s, n)
    E, Ea = dq.expected(s)
    j = list(dq.QS).index(0.40)
    print(f'{"":40s} E acc q=.40 {Ea[j]:.4f} | best {Ea.max():.4f} at q={dq.QS[Ea.argmax()]:.2f}', flush=True)
te = {n: rankdata(T(n)) / 2903 for n in ['ens_blend', 'mixsid3k4', 'base_r2blend']}
print('test Spearman: ens vs mix %.4f | mix vs base %.4f | ens vs base %.4f' % (
    np.corrcoef(te['ens_blend'], te['mixsid3k4'])[0, 1], np.corrcoef(te['mixsid3k4'], te['base_r2blend'])[0, 1],
    np.corrcoef(te['ens_blend'], te['base_r2blend'])[0, 1]))

# user-cluster bootstrap of AUC S3 / S1: 0.5 mix + 0.5 ens minus mix alone
m3, m1 = k.ev & k.s3, k.ev & ~np.isnan(k.y14)
users, ui = np.unique(uid, return_inverse=True)


def wauc(s, m, w):
    out = []
    for c in k.ev_cuts:
        ii = np.where(m & (k.cut == c))[0]
        _, inv = np.unique(s[ii], return_inverse=True)
        y, ww = k.y14[ii], w[ii]
        P = np.bincount(inv, weights=ww * y)
        N = np.bincount(inv, weights=ww * (1 - y))
        out.append((P * (np.cumsum(N) - 0.5 * N)).sum() / (P.sum() * N.sum()))
    return np.mean(out)


rng = np.random.default_rng(0)
d = []
for b in range(100):
    w = rng.poisson(1.0, len(users)).astype(float)[ui]
    d.append([wauc(S['0.5 mix + 0.5 ens'], m, w) - wauc(mix, m, w) for m in (m3, m1)])
d = np.array(d)
print('0.5 mix + 0.5 ens minus mix alone (100 user-bootstrap reps): AUC S3 mean %+.4f [%+.4f, %+.4f], AUC S1 mean %+.4f [%+.4f, %+.4f]'
      % (d[:, 0].mean(), *np.percentile(d[:, 0], [2.5, 97.5]), d[:, 1].mean(), *np.percentile(d[:, 1], [2.5, 97.5])))

# q-curve uncertainty for audit_blend_lr7_lgb3: user-level Poisson bootstrap of the pseudo-test, plus a version reweighted
# to the block x paid x class make-up the cell fit predicts for the real 11-20 test
import numpy as np
import polars as pl
from datetime import datetime
from r5_skeptic_metric import k, labels, metr, NAMES, tr
from r5_skeptic_qcurve import SCEN, QS
from r5_skeptic_fit import build, make_cells
from r5_skeptic_lib import poisson_fit

NAME = 'audit_blend_lr7_lgb3'
s = np.load(f'scratch/s3/{NAME}_oof.npy')
U = pl.read_parquet('scratch/s5/sk_users.parquet').select('userId', 'block')
blk = tr.select('userId').join(U, on='userId', how='left')['block'].to_numpy()
paid = tr['paid'].to_numpy().astype(int)
uid = tr['userId'].cast(pl.Int64).to_numpy()
uniq, inv = np.unique(uid, return_inverse=True)

# target make-up of the real test by block x paid x class (coarse-cell fit, 11-09 W11, cancel label, S3)
T, N, comps, cells = build(datetime(2018, 11, 9), 11, make_cells('coarse'))
r = poisson_fit(T, [comps[0], comps[1] + comps[2], comps[3]], ['C', 'DA', 'I'])
pos_t = np.zeros(8); neg_t = np.zeros(8)
for i, c in enumerate(cells):
    g = (c // 10) * 2 + (c % 10) // 5
    pos_t[g] += r['s']['C'] * comps[0][i]
    neg_t[g] += r['lam'][i] - r['s']['C'] * comps[0][i]
print('predicted real-test make-up (block x paid): positives ' + ' '.join(f'{x:.0f}' for x in pos_t) + ' | negatives ' + ' '.join(f'{x:.0f}' for x in neg_t))


def curves(W, design, pi, mult=None, match=False):
    y, a = labels(W)
    out = np.zeros((len(NAMES), len(QS)))
    for c in k.ev_cuts:
        m = k.ev & (k.cut == c) & ~np.isnan(y)
        if design == 'S3':
            m &= (y == 1) | ((a == 1) & (y == 0))
        yy = y[m]
        g = blk[m] * 2 + paid[m]
        base = np.ones(m.sum()) if mult is None else mult[inv[m]]
        if match:   # reweight each block x paid x class to the predicted real-test make-up
            w = np.zeros(m.sum())
            for cls, tgt in ((1, pos_t), (0, neg_t)):
                for gg in range(8):
                    mm = (yy == cls) & (g == gg)
                    if mm.any() and base[mm].sum() > 0:
                        w[mm] = base[mm] * tgt[gg] / base[mm].sum()
            w = np.where(yy == 1, w * pi / w[yy == 1].sum(), w * (1 - pi) / w[yy == 0].sum())
        else:
            p1 = (base * yy).sum() / base.sum()
            w = base * np.where(yy == 1, pi / p1, (1 - pi) / (1 - p1))
        w = w / w.sum()
        o = np.argsort(-s[m], kind='stable')
        ys, ws = yy[o], w[o]
        cw = np.cumsum(ws); tpc = np.cumsum(ws * ys); P = ws @ ys
        for j, q in enumerate(QS):
            i = min(np.searchsorted(cw, q), len(cw) - 1)
            tp = tpc[i]; fp = cw[i] - tp; fn = P - tp; tn = 1 - P - fp
            out[:, j] += metr(tp, fp, fn, tn) / len(k.ev_cuts)
    return out


def posterior(mult=None, match=False):
    cache = {}; post = np.zeros(len(QS))
    for met, W, d, pi, wt in SCEN:
        if (W, d, pi) not in cache:
            cache[(W, d, pi)] = curves(W, d, pi, mult, match)
        post += wt * cache[(W, d, pi)][NAMES.index(met)]
    return post, cache


p0, c0 = posterior()
pm, cm = posterior(match=True)
print('posterior curve, plain pseudo-test:   ' + ' '.join(f'{q:.2f}:{v:.4f}' for q, v in zip(QS, p0)) + f' | best {QS[np.argmax(p0)]:.2f}')
print('posterior curve, make-up matched:     ' + ' '.join(f'{q:.2f}:{v:.4f}' for q, v in zip(QS, pm)) + f' | best {QS[np.argmax(pm)]:.2f}')
bm = cm[(11, 'S3', 0.25)][NAMES.index('bacc')]
print('  matched bacc W11 S3 pi .25:         ' + ' '.join(f'{q:.2f}:{v:.4f}' for q, v in zip(QS, bm)) + f' | best {QS[np.argmax(bm)]:.2f}')
rng = np.random.default_rng(1)
best = []; regret = {q: [] for q in (0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.42)}
curves_b = []
for b in range(150):
    mult = rng.poisson(1.0, len(uniq)).astype(float)
    pb, _ = posterior(mult, match=True)
    curves_b.append(pb)
    best.append(QS[np.argmax(pb)])
    for q in regret:
        regret[q].append(pb.max() - pb[QS == q][0])
best = np.array(best); cb = np.array(curves_b)
print(f'bootstrap (150, make-up matched): best q mean {best.mean():.3f} sd {best.std():.3f}, quantiles 10/50/90 '
      f'{np.quantile(best, .1):.2f}/{np.quantile(best, .5):.2f}/{np.quantile(best, .9):.2f}')
print('  share of replicates with best q in [.34,.36] / [.37,.39] / [.40,.42] / other: '
      f'{np.mean((best >= .34) & (best <= .36)):.2f} / {np.mean((best >= .37) & (best <= .39)):.2f} / {np.mean((best >= .40) & (best <= .42)):.2f} / '
      f'{np.mean((best < .34) | (best > .42)):.2f}')
print('  mean bootstrap curve: ' + ' '.join(f'{q:.2f}:{v:.4f}' for q, v in zip(QS, cb.mean(0))) + f' | best {QS[np.argmax(cb.mean(0))]:.2f}')
print('  expected regret vs per-replicate best: ' + ' '.join(f'q {q:.2f}: {np.mean(v):.4f}' for q, v in regret.items()))
np.save('scratch/s5/sk_qboot_curves.npy', cb)

# round 5b, lens "test composition": candidate vs current vs a few other per-block share vectors (block 0 kept at 651),
# expected BA difference vs the current file under this lens's pi_b posterior, over
#   (i) empirical within-block ROCs (eval / held-out / 10-22..10-30 cut groups) with a user bootstrap, and
#  (ii) smooth binormal ROCs (eval and held-out fits of the 11-day blend) with a within-block AUC shift of 0 or +0.02
import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import norm

T_b = np.array([2077, 243, 300, 283])
CUR = np.array([651, 243, 195, 14])
VECS = {'candidate (238,225,6)': np.array([651, 238, 225, 6]),
        'cand, block 1 kept (243,225,6)': np.array([651, 243, 225, 6]),
        'b1 kept, b2 .72, b3 .021 (243,216,6)': np.array([651, 243, 216, 6]),
        'b1 kept, b2 .70, b3 .025 (243,210,7)': np.array([651, 243, 210, 7]),
        'b3 only .021 (243,195,6)': np.array([651, 243, 195, 6]),
        'b2 only .75 (243,225,14)': np.array([651, 243, 225, 14])}
POST_MEAN = np.array([451.0, 137.0, 114.0, 21.5])
POST_SD = np.array([22.0, 10.5, 10.5, 6.5])

full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).filter(pl.col('cut') <= datetime(2018, 11, 9))
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet').filter(pl.col('cut') <= datetime(2018, 11, 9))
assert (full['userId'] == lab['userId']).all() and (full['cut'] == lab['cut']).all()
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = full.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
y, a = lab['y11'].to_numpy(), lab['a11'].to_numpy()
pop = ~np.isnan(y) & ((y == 1) | ((a == 1) & (y == 0)))
cut = full['cut'].to_numpy()
uid = full['userId'].cast(pl.Int64).to_numpy()
uu, uinv = np.unique(uid, return_inverse=True)
H = int((cut <= np.datetime64('2018-11-06')).sum())
s_aud = np.full(len(cut), np.nan); s_aud[:H] = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
s_s3m = np.load('scratch/s5/r5_s3m_blend_b11_lgbym11_ns_oof9.npy')
D = np.datetime64


class ROC:
    def __init__(self, s, lo, hi):
        self.parts = {b: [] for b in range(4)}
        for c in np.unique(cut[(cut >= lo) & (cut <= hi)]):
            for b in range(4):
                idx = np.where(pop & (cut == c) & (ch == b))[0]
                self.parts[b].append(idx[np.argsort(-s[idx], kind='stable')])

    def tf(self, b, pi, q, w=None):
        tp, fp = [], []
        for idx in self.parts[b]:
            ww = np.ones(len(idx)) if w is None else w[idx]
            yy = y[idx]
            cp = np.concatenate([[0], np.cumsum(ww * yy)]); cn = np.concatenate([[0], np.cumsum(ww * (1 - yy))])
            tpr, fpr = cp / cp[-1], cn / cn[-1]
            sh = pi * tpr + (1 - pi) * fpr
            tp.append(np.interp(q, sh, tpr)); fp.append(np.interp(q, sh, fpr))
        return np.mean(tp), np.mean(fp)


class Binormal:
    def __init__(self, s, lo, hi, dauc=0.0):
        self.p = {}
        for b in range(4):
            A_, B_ = [], []
            for c in np.unique(cut[(cut >= lo) & (cut <= hi)]):
                m = pop & (cut == c) & (ch == b)
                ss, yy = s[m], y[m]
                th = np.quantile(ss, np.linspace(0.03, 0.97, 40))
                tpr = np.array([(ss[yy == 1] > t).mean() for t in th]); fpr = np.array([(ss[yy == 0] > t).mean() for t in th])
                ok = (tpr > 0.005) & (tpr < 0.995) & (fpr > 0.005) & (fpr < 0.995)
                Bb, Aa = np.polyfit(norm.ppf(fpr[ok]), norm.ppf(tpr[ok]), 1)
                A_.append(Aa); B_.append(Bb)
            A, B = np.mean(A_), np.mean(B_)
            auc = norm.cdf(A / np.sqrt(1 + B ** 2)) + dauc
            self.p[b] = (norm.ppf(auc) * np.sqrt(1 + B ** 2), B)
        self.f = np.linspace(1e-6, 1 - 1e-6, 100001)
        self.t = {b: norm.cdf(self.p[b][0] + self.p[b][1] * norm.ppf(self.f)) for b in range(4)}

    def tf(self, b, pi, q, w=None):
        sh = pi * self.t[b] + (1 - pi) * self.f
        return np.interp(q, sh, self.t[b]), np.interp(q, sh, self.f)


def ba(roc, counts, pi, w=None):
    C = pi * T_b; P = C.sum(); N = (T_b - C).sum()
    g = 0.5
    for b in range(4):
        tpr, fpr = roc.tf(b, pi[b], counts[b] / T_b[b], w)
        g += 0.5 * (C[b] * tpr / P - (T_b[b] - C[b]) * fpr / N)
    return g


SRC = {
    'emp eval 10-31..11-06 (final blend)': ROC(s_aud, D('2018-10-31'), D('2018-11-06')),
    'emp held-out 11-07..11-09 (11d blend)': ROC(s_s3m, D('2018-11-07'), D('2018-11-09')),
    'emp 10-22..10-30 (final blend)': ROC(s_aud, D('2018-10-22'), D('2018-10-30')),
    'binormal eval fit, dAUC 0': Binormal(s_s3m, D('2018-10-31'), D('2018-11-06')),
    'binormal eval fit, dAUC +.02': Binormal(s_s3m, D('2018-10-31'), D('2018-11-06'), 0.02),
    'binormal held-out fit, dAUC 0': Binormal(s_s3m, D('2018-11-07'), D('2018-11-09')),
    'binormal held-out fit, dAUC +.02': Binormal(s_s3m, D('2018-11-07'), D('2018-11-09'), 0.02),
}
rng = np.random.default_rng(11)
NDRAW = 250
summary = {k: [] for k in VECS}
print('expected BA difference vs the current file (mean, sd, P>0) under the pi_b posterior'
      ' (C_b ~ N(' + ', '.join(f'{m:.0f}+-{s:.1f}' for m, s in zip(POST_MEAN, POST_SD)) + '))', flush=True)
for sn, roc in SRC.items():
    emp = sn.startswith('emp')
    res = {k: [] for k in VECS}
    for r in range(NDRAW):
        pv = np.maximum(rng.normal(POST_MEAN, POST_SD), [50, 30, 30, 2]) / T_b
        w = rng.poisson(1.0, len(uu)).astype(float)[uinv] if emp else None
        base = ba(roc, CUR, pv, w)
        for kn, v in VECS.items():
            res[kn].append(ba(roc, v, pv, w) - base)
    print(f'  {sn}')
    for kn, L in res.items():
        L = np.array(L)
        summary[kn].append(L.mean())
        print(f'     {kn:38s} mean {L.mean():+.4f} sd {L.std():.4f} 90% [{np.percentile(L, 5):+.4f}, {np.percentile(L, 95):+.4f}] P>0 {np.mean(L > 0):.2f}', flush=True)
print('\naverage of the means over the 7 ROC sources (equal weight) / over the 6 sources other than the in-sample eval empirical ROC:')
for kn, L in summary.items():
    print(f'  {kn:38s} {np.mean(L):+.4f} / {np.mean(L[1:]):+.4f}')

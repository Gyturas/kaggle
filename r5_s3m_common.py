# round 5, 11-day S3 modeller: shared rows, labels and the 'S3-11' evaluation
# rows = train_feats_s1 rows with cut <= 11-09 (file order); the first H rows are exactly the s3kit.load() rows (cut <= 11-06)
# S3-11 population: y11 == 1 or (a11 == 1 and y11 == 0)  (users still subscribed at the cut who cancel or are active
#   in the next 11 days); eval cuts 10-31 .. 11-06, held-out cuts 11-07 .. 11-09 (y11 / a11 known up to cut 11-09)
# metrics per cut on a pseudo-test reweighted to a churner share PI, then averaged over cuts:
#   AUC, balanced accuracy when the top q (of the reweighted pseudo-test) is labelled 1, at q = .38 and best q on .30-.46
import time
import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import rankdata

T0 = time.time()
LAST6 = np.datetime64(datetime(2018, 11, 6))
LAST9 = datetime(2018, 11, 9)
PI = 0.26
QFIX = 0.38
QGRID = np.round(np.arange(0.30, 0.4601, 0.01), 2)
IQ = int(np.where(np.isclose(QGRID, QFIX))[0][0])

_m = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y14', 'a14']).filter(pl.col('cut') <= LAST9)
_l = pl.read_parquet('scratch/s5/s3m_labels.parquet').filter(pl.col('cut') <= LAST9)
assert (_m['userId'] == _l['userId']).all() and (_m['cut'] == _l['cut']).all()
uid_str = _m['userId']
cut = _m['cut'].to_numpy()
uid = uid_str.cast(pl.Int64).to_numpy()
fo = uid % 5
y11, a11 = _l['y11'].to_numpy(), _l['a11'].to_numpy()
y10, a10 = _l['y10'].to_numpy(), _l['a10'].to_numpy()
y14 = _m['y14'].cast(pl.Float64).to_numpy()
a14 = _m['a14'].cast(pl.Float64).to_numpy()
N9 = len(cut)
H = int((cut <= LAST6).sum())
assert (cut[:H] <= LAST6).all() and (cut[H:] > LAST6).all()
pop11 = (y11 == 1) | ((a11 == 1) & (y11 == 0))
pop14 = (y14 == 1) | ((a14 == 1) & (y14 == 0))
ucut = np.unique(cut)
EV_CUTS = ucut[(ucut >= np.datetime64(datetime(2018, 10, 31))) & (ucut <= LAST6)]
HO_CUTS = ucut[ucut > LAST6]
assert len(EV_CUTS) == 7 and len(HO_CUTS) == 3
_, uinv = np.unique(uid, return_inverse=True)
NU = uinv.max() + 1


def rk(p):
    """rank within cut scaled to (0, 1] (as s3kit.Kit.rk), for arrays of length N9 or H"""
    c = cut[:len(p)]
    r = np.zeros(len(p))
    for cc in np.unique(c):
        m = c == cc
        r[m] = rankdata(p[m]) / m.sum()
    return r


def rk_te(t):
    return rankdata(t) / len(t)


class Prepared:
    """per-cut sort orders of one score (so a bootstrap only redoes cumulative sums)"""

    def __init__(self, score, groups, y):
        self.parts = []
        for idx in groups:
            s = score[idx]
            assert not np.isnan(s).any()
            oa = np.argsort(s, kind='mergesort')
            _, st = np.unique(s[oa], return_index=True)
            od = np.argsort(-s, kind='stable')
            self.parts.append((idx[oa], st, idx[od]))


class S3Eval:
    def __init__(self, cuts, pop=pop11, y=y11):
        self.y = y
        self.groups = [np.where((cut == c) & pop)[0] for c in cuts]
        self.cuts = cuts

    def prepare(self, score):
        return Prepared(score, self.groups, self.y)

    def stats(self, pr, w=None, pi=PI):
        """mean over cuts of (AUC, balanced accuracy on QGRID) with optional row weights w (length N9)"""
        aucs, baccs = [], []
        for ia, st, idd in pr.parts:
            ya = self.y[ia]
            wa = np.ones(len(ia)) if w is None else w[ia]
            gp = np.add.reduceat(wa * ya, st)
            gn = np.add.reduceat(wa * (1 - ya), st)
            P, N = gp.sum(), gn.sum()
            below = np.cumsum(gn) - gn
            aucs.append((gp * (below + 0.5 * gn)).sum() / (P * N))
            yd = self.y[idd]
            wd = np.ones(len(idd)) if w is None else w[idd]
            wp, wn = wd * yd, wd * (1 - yd)
            cw = np.cumsum(wp * (pi / P) + wn * ((1 - pi) / N))
            i = np.minimum(np.searchsorted(cw, QGRID), len(cw) - 1)
            tpr = np.cumsum(wp)[i] / P
            fpr = np.cumsum(wn)[i] / N
            baccs.append((tpr + 1 - fpr) / 2)
        return float(np.mean(aucs)), np.mean(baccs, 0)

    def summary(self, score, w=None, pi=PI):
        a, b = self.stats(self.prepare(score), w, pi)
        return {'auc': a, 'bacc38': float(b[IQ]), 'bacc_best': float(b.max()), 'q_best': float(QGRID[b.argmax()])}


EV11 = S3Eval(EV_CUTS)
HO11 = S3Eval(HO_CUTS)
EV14 = S3Eval(EV_CUTS, pop14, y14)


def show(score, tag, ref=None):
    """S3-11 metrics on the eval cuts (and on the held-out cuts if score covers them), S3-14 bacc for comparison"""
    e = EV11.summary(score)
    out = {f'ev_{k}': v for k, v in e.items()}
    s = f'{tag:34s} S3-11 eval: AUC {e["auc"]:.4f} bacc@.38 {e["bacc38"]:.4f} best {e["bacc_best"]:.4f} (q {e["q_best"]:.2f})'
    if len(score) == N9:
        h = HO11.summary(score)
        out.update({f'ho_{k}': v for k, v in h.items()})
        s += f' | held-out: AUC {h["auc"]:.4f} bacc@.38 {h["bacc38"]:.4f} best {h["bacc_best"]:.4f} (q {h["q_best"]:.2f})'
    f = EV14.summary(score)
    out.update({f's14_{k}': v for k, v in f.items()})
    s += f' | S3-14: AUC {f["auc"]:.4f} bacc@.38 {f["bacc38"]:.4f}'
    print(s + f' | {time.time() - T0:.0f}s', flush=True)
    return out


def boot(scores, ref_name, B=200, seed=0, evals=(('ev', EV11), ('ho', HO11))):
    """user-cluster bootstrap (resample users with replacement, all their rows go along) of the metric differences
    variant - reference.  scores: name -> score array (length N9 to include the held-out cuts).
    returns {name: {metric: (point diff, boot mean, lo95, hi95, P(diff > 0))}}"""
    rng = np.random.default_rng(seed)
    prep = {(n, e): ev.prepare(s) for n, s in scores.items() for e, ev in evals if len(s) == N9 or e == 'ev'}
    keys = ['auc', 'bacc38', 'bacc_best']

    def one(w):
        r = {}
        for (n, e), pr in prep.items():
            a, b = dict(evals)[e].stats(pr, w)
            r[(n, e)] = np.array([a, b[IQ], b.max()])
        return r

    point = one(None)
    D = {k: [] for k in prep if k[0] != ref_name}
    for _ in range(B):
        w = np.bincount(rng.integers(0, NU, NU), minlength=NU).astype(np.float64)[uinv]
        r = one(w)
        for (n, e) in D:
            D[(n, e)].append(r[(n, e)] - r[(ref_name, e)])
    out = {}
    for (n, e), L in D.items():
        L = np.array(L)
        pd = point[(n, e)] - point[(ref_name, e)]
        out.setdefault(n, {})
        for j, k in enumerate(keys):
            out[n][f'{e}_{k}'] = (float(pd[j]), float(L[:, j].mean()), float(np.quantile(L[:, j], 0.025)),
                                  float(np.quantile(L[:, j], 0.975)), float(np.mean(L[:, j] > 0)))
    return out


def fmt_boot(d):
    return '\n'.join(f'    {k:14s} diff {v[0]:+.4f} | boot mean {v[1]:+.4f} [{v[2]:+.4f}, {v[3]:+.4f}] P>0 {v[4]:.2f}'
                     for k, v in d.items())

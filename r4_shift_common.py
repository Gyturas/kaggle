import json, time
import numpy as np
import polars as pl
from datetime import datetime
from scipy.special import logsumexp, expit
from sklearn.linear_model import LogisticRegression
import s3kit

# shared helpers for the r4_shift_* scripts (history-length shift between train cuts and the 50-day test)
# rows = all 37 train cuts (10-08 .. 11-13) of scratch/s4/shift_train.parquet, same order as train_feats_s1
# CV designs (folds = userId % 5 always):
#   'N'  normal:            train on cuts <= 11-06 (other folds), label y14
#   'T'  time-extrapolation: train on cuts <= 10-24 only (history 7-23 days), label y14
#   'C'  size control:       random subset of the 'N' training rows with the same size as 'T' (no shift)
#   'U'  stronger time-extrapolation: train on cuts <= 10-17 only
# every fit predicts the held-out fold on ALL cuts, so one fit gives
#   eval  = cuts 10-31 .. 11-06, label y14 (history 30-36 days; the usual s3kit numbers)
#   late  = cuts 11-07 .. 11-13, label y7  (history 37-43 days; nearer the 50-day test, never trained on)
T0 = time.time()
LAST = np.datetime64(datetime(2018, 11, 6))
TX_LAST = np.datetime64(datetime(2018, 10, 24))
START = np.datetime64(datetime(2018, 10, 1))

tr = pl.read_parquet('scratch/s4/shift_train.parquet')
te = pl.read_parquet('scratch/s4/shift_test.parquet')
top30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
cut = tr['cut'].to_numpy()
fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
uid = tr['userId'].cast(pl.Int64).to_numpy()
y7 = tr['y7'].cast(pl.Float64).to_numpy()
y14 = tr['y14'].cast(pl.Float64).to_numpy()
a7 = tr['a7'].to_numpy() == 1
h = cut <= LAST
hidx = np.where(h)[0]
k = s3kit.Kit(tr.filter(pl.col('cut') <= LAST))     # s3kit harness on the rows with cut <= 11-06
late = (cut > LAST)
late_cuts = np.unique(cut[late])
s3_7 = (y7 == 1) | (a7 & (y7 == 0))
paid, paid_t = tr['paid'].to_numpy().astype(np.float64), te['paid'].to_numpy().astype(np.float64)
song, song_t = tr['song_all'].to_numpy().astype(np.float64), te['song_all'].to_numpy().astype(np.float64)
span, span_t = tr['span'].to_numpy().astype(np.float64), te['span'].to_numpy().astype(np.float64)
js = json.load(open('scratch/s3/latent_l4_params.json'))
pi4 = np.array(js['pi'])
prior2 = json.load(open('scratch/s4/shift_r2_priors.json'))
rng0 = np.random.default_rng(0)
ctl_keep = rng0.random(len(cut))       # fixed random numbers for the size-control design

# test-like weights: each eval / late cut reweighted so that song_all follows the test distribution (test deciles)
edges = np.quantile(song_t, np.linspace(0, 1, 11))[1:-1]
share_te = np.bincount(np.digitize(song_t, edges), minlength=10) / len(song_t)
_b = np.digitize(song, edges)
wtest = np.zeros(len(cut))
for c in np.unique(cut):
    m = cut == c
    sh = np.bincount(_b[m], minlength=10) / m.sum()
    wtest[m] = share_te[_b[m]] / np.maximum(sh[_b[m]], 1e-9)


def wauc(y, s, w=None):
    """weighted AUC (ties counted half); w=None -> plain AUC"""
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(s, kind='mergesort')
    y, s, w = y[o], s[o], w[o]
    # group ties
    _, start = np.unique(s, return_index=True)
    wn = np.where(y == 0, w, 0.0)
    wp = np.where(y == 1, w, 0.0)
    gn = np.add.reduceat(wn, start)
    gp = np.add.reduceat(wp, start)
    below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (wp.sum() * wn.sum()))


def late_auc(score, pop='S3', w=None):
    m0 = late & (s3_7 if pop == 'S3' else ~np.isnan(y7))
    return float(np.mean([wauc(y7[m0 & (cut == c)], score[m0 & (cut == c)], None if w is None else w[m0 & (cut == c)])
                          for c in late_cuts]))


def ev_auc_w(score, w):
    """AUC S3 on the eval cuts with row weights (score / w on all 37-cut rows)"""
    m0 = np.zeros(len(cut), bool)
    m0[hidx] = k.ev & k.s3
    return float(np.mean([wauc(y14[m0 & (cut == c)], score[m0 & (cut == c)], w[m0 & (cut == c)]) for c in k.ev_cuts]))


def metrics(score, tag='', quiet=False):
    """score on all 37-cut rows (NaN allowed outside eval / late rows)"""
    sh = score[hidx]
    r = {'auc_s3': k.auc(sh, 'S3'), 'auc_s1': k.auc(sh, 'S1')}
    r['acc_s3'] = float(np.mean([k.acc(sh, pi, pi, 'S3') for pi in (0.35, 0.40, 0.45)]))
    r['auc_s3_tw'] = ev_auc_w(score, wtest)
    r['late_s3'] = late_auc(score, 'S3')
    r['late_s1'] = late_auc(score, 'S1')
    r['late_s3_tw'] = late_auc(score, 'S3', wtest)
    if not quiet:
        print(f'{tag:34s} eval AUC S3 {r["auc_s3"]:.4f} S1 {r["auc_s1"]:.4f} acc {r["acc_s3"]:.4f} tw {r["auc_s3_tw"]:.4f}'
              f' | late(y7) S3 {r["late_s3"]:.4f} S1 {r["late_s1"]:.4f} tw {r["late_s3_tw"]:.4f} | {time.time() - T0:.0f}s', flush=True)
    return r


def train_mask(design, f):
    if design == 'N':
        return h & (fo != f)
    if design == 'T':
        return (cut <= TX_LAST) & (fo != f)
    if design == 'U':   # stronger time-extrapolation: train on cuts <= 10-17 only (history 7-16 days)
        return (cut <= np.datetime64(datetime(2018, 10, 17))) & (fo != f)
    if design == 'C':   # same expected size as 'T', drawn from all 'N' rows
        frac = ((cut <= TX_LAST) & (fo != f)).sum() / (h & (fo != f)).sum()
        return h & (fo != f) & (ctl_keep < frac)
    raise ValueError(design)


def cv(fit_predict, X, Xt=None, designs=('N', 'T'), y=None):
    """fit_predict(A_rows, B_rows_list) -> list of predictions; returns {design: (oof on all rows, test pred or None)}"""
    y = y14 if y is None else y
    out = {}
    for d in designs:
        oof = np.full(len(cut), np.nan)
        pt = None if Xt is None else np.zeros(len(Xt))
        for f in range(5):
            a = train_mask(d, f)
            b = fo == f
            preds = fit_predict(X, a, b, Xt, y)
            oof[b] = preds[0]
            if Xt is not None:
                pt += preds[1] / 5
        out[d] = (oof, pt)
    return out


def lr_fit_predict(names, C=0.01, transform=None):
    """LR with s3kit.prep_lr; transform(A, B_list, names) can change the matrices after prep (e.g. fold-wise clipping)"""
    def fp(X, a, b, Xt, y):
        Xa, Xb = X[a], X[b]
        BB = Xb if Xt is None else np.vstack([Xb, Xt])
        if transform is not None:
            Xa, BB = transform(Xa, BB)
        A, B = s3kit.prep_lr(Xa, BB, names)
        m = LogisticRegression(C=C, max_iter=3000).fit(A, y[a])
        p = m.predict_proba(B)[:, 1]
        return [p[:b.sum()], None if Xt is None else p[b.sum():]]
    return fp


def boot_diff(s_new, s_ref, B=200, seed=0):
    """user-cluster Poisson bootstrap of the AUC S3 differences (eval cuts y14, late cuts y7, eval test-weighted)
    returns dict name -> (mean, lo95, hi95, P(>0))"""
    _, inv = np.unique(uid, return_inverse=True)
    rng = np.random.default_rng(seed)
    m_ev = np.zeros(len(cut), bool)
    m_ev[hidx] = k.ev & k.s3
    m_la = late & s3_7
    D = np.zeros((B, 3))
    for bi in range(B):
        w = rng.poisson(1.0, inv.max() + 1).astype(float)[inv]
        e = np.mean([wauc(y14[m_ev & (cut == c)], s_new[m_ev & (cut == c)], w[m_ev & (cut == c)]) -
                     wauc(y14[m_ev & (cut == c)], s_ref[m_ev & (cut == c)], w[m_ev & (cut == c)]) for c in k.ev_cuts])
        l = np.mean([wauc(y7[m_la & (cut == c)], s_new[m_la & (cut == c)], w[m_la & (cut == c)]) -
                     wauc(y7[m_la & (cut == c)], s_ref[m_la & (cut == c)], w[m_la & (cut == c)]) for c in late_cuts])
        wt = w * wtest
        t = np.mean([wauc(y14[m_ev & (cut == c)], s_new[m_ev & (cut == c)], wt[m_ev & (cut == c)]) -
                     wauc(y14[m_ev & (cut == c)], s_ref[m_ev & (cut == c)], wt[m_ev & (cut == c)]) for c in k.ev_cuts])
        D[bi] = [e, l, t]
    return {n: (D[:, j].mean(), np.quantile(D[:, j], .025), np.quantile(D[:, j], .975), np.mean(D[:, j] > 0))
            for j, n in enumerate(['eval', 'late', 'eval_tw'])}


def fmt_boot(r):
    return ' | '.join(f'{n} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] P>0 {v[3]:.2f}' for n, v in r.items())


# ---------- feature representations (each returns train matrix on all 37-cut rows, test matrix, names)
L4P = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3']
L4L = ['llr_l4_1', 'llr_l4_2', 'llr_l4_3']
L4X = ['pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
R2L = ['llr_happy', 'llr_adh', 'llr_angry']           # round-2 llr in the top-30
DL4 = [f'D_l4_{j}' for j in range(4)]


def cols(frame, names):
    return frame.select(names).to_numpy().astype(np.float64)


def l4_logpost(frame, s):
    """log posteriors of the 4 l4 classes with the data part scaled by s (per row)"""
    D = cols(frame, DL4)
    ll = np.log(pi4)[None, :] + D * s[:, None]
    return ll - logsumexp(ll, 1)[:, None]


def window_fix(frame, X, names):
    """28 / 14-day window features are truncated when the user has fewer days of history: rescale to the full window"""
    sp = frame['span'].to_numpy().astype(np.float64)
    X = X.copy()
    for j, n in enumerate(names):
        for w in (28, 14):
            if n.endswith(f'_{w}'):
                X[:, j] = X[:, j] * w / np.clip(np.minimum(w, sp), 1, None)
    return X

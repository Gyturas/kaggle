import json, time
import numpy as np
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
import cv2

# LR is the best single model; try giving it smooth non-linear shapes (splines per feature)
# and paid x feature interactions, still additive and easy to explain
X, Y, fo, cut, cols = cv2.X, cv2.Y, cv2.fo, cv2.cut, cv2.cols
y = Y[7]
lab = ~np.isnan(y)
rank = json.load(open('scratch/feat_rank_s1.json'))
t0 = time.time()


def prep(A, B, names):
    raw = np.array([c.startswith(('llr_', 'z_', 'pp_')) for c in names])
    t = lambda x: np.sign(x) * np.log1p(np.abs(x))
    A, B = A.astype(np.float64), B.astype(np.float64)
    A[:, ~raw], B[:, ~raw] = t(A[:, ~raw]), t(B[:, ~raw])
    A[:, raw], B[:, raw] = np.clip(A[:, raw], -30, 30), np.clip(B[:, raw], -30, 30)
    med = np.nanmedian(A, 0)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)
    sc = StandardScaler().fit(A)
    return np.clip(sc.transform(A), -5, 5), np.clip(sc.transform(B), -5, 5)


def rk(p):
    r = np.zeros(len(p))
    for c in np.unique(cut):
        m = cut == c
        r[m] = rankdata(p[m]) / m.sum()
    return r


def acc_at(pred, W, pi=0.42, q=0.45):
    out = []
    mk = cv2.ev_mask(W)
    for c in np.unique(cut[mk]):
        m = mk & (cut == c)
        ys = Y[W][m][np.argsort(-pred[m])]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = np.searchsorted(cw, q)
        out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)


def show(pred, tag):
    cv2.report(pred, tag)
    print(f'{"":34s} acc@pi.42,q.45  y7 {acc_at(pred, 7):.4f}  y14 {acc_at(pred, 14):.4f}', flush=True)


g7 = rk(np.load('scratch/oof4_lgb7.npy'))
k = 30
names = rank[:k]
idx = [cols.index(c) for c in names]
ip = names.index('paid') if 'paid' in names else None
for mode, C in [('spline', 0.003), ('spline', 0.01), ('spline+paid', 0.01)]:
    oof = np.full(len(X), np.nan)
    for f in range(5):
        a, b = (fo != f) & lab, fo == f
        A, B = prep(X[a][:, idx], X[b][:, idx], names)
        sp = SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='linear').fit(A[::10])
        SA, SB = sp.transform(A), sp.transform(B)
        if mode == 'spline+paid':
            pa, pb = (A[:, [ip]] > 0), (B[:, [ip]] > 0)
            SA, SB = np.hstack([SA, A * pa]), np.hstack([SB, B * pb])
        sc = StandardScaler().fit(SA)
        oof[b] = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(SA), y[a]).predict_proba(sc.transform(SB))[:, 1]
    np.save(f'scratch/oof6_{mode}_{C}.npy', oof)
    show(oof, f'LR{k} {mode} C={C}')
    show(0.5 * rk(oof) + 0.5 * g7, f'  0.5 that + 0.5 lgb7')
    print(round(time.time() - t0), 's', flush=True)

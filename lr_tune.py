import json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, QuantileTransformer, SplineTransformer
from sklearn.metrics import roc_auc_score
import cv

rank = json.load(open('scratch/feat_rank.json'))
y = cv.Y[7]
lab = ~np.isnan(y)


def score(pred):
    out = []
    for W in [7, 10, 14]:
        mk = cv.ev_mask(W)
        out.append(np.mean([roc_auc_score(cv.Y[W][mk & (cv.cut == c)], pred[mk & (cv.cut == c)]) for c in np.unique(cv.cut[mk])]))
    return out


def prep(Xa, Xb, names, mode, nspl):
    keep_raw = np.array([n.startswith(('llr_', 'z_', 'pp_')) for n in names])
    t = lambda x: np.sign(x) * np.log1p(np.abs(x))
    A, B = Xa.copy(), Xb.copy()
    if mode == 'log':
        A, B = t(A), t(B)
    elif mode == 'log_keepraw':
        A[:, ~keep_raw], B[:, ~keep_raw] = t(A[:, ~keep_raw]), t(B[:, ~keep_raw])
        A[:, keep_raw], B[:, keep_raw] = np.clip(A[:, keep_raw], -30, 30), np.clip(B[:, keep_raw], -30, 30)
    med = np.nanmedian(A, 0)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)
    if mode == 'quantile':
        q = QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200000, random_state=0).fit(A)
        A, B = q.transform(A), q.transform(B)
    s = StandardScaler().fit(A)
    A, B = np.clip(s.transform(A), -5, 5), np.clip(s.transform(B), -5, 5)
    if nspl:
        sp = SplineTransformer(n_knots=5, degree=3).fit(A[:, :nspl])
        A = np.hstack([A, sp.transform(A[:, :nspl])])
        B = np.hstack([B, sp.transform(B[:, :nspl])])
    return A, B


def run(nfeat, C, mode, nspl=0):
    names = rank[:nfeat]
    X = cv.X[:, [cv.cols.index(c) for c in names]]
    pred = np.full(len(X), np.nan)
    for k in range(5):
        a = (cv.fo != k) & lab
        b = cv.fo == k
        A, B = prep(X[a], X[b], names, mode, nspl)
        pred[b] = LogisticRegression(C=C, max_iter=3000).fit(A, y[a]).predict_proba(B)[:, 1]
    s = score(pred)
    print(f'nfeat {nfeat:3d} C {C:<5} {mode:12s} spl {nspl:2d} | y7 {s[0]:.4f} y10 {s[1]:.4f} y14 {s[2]:.4f} mean {np.mean(s):.4f}', flush=True)
    return pred, np.mean(s)


if __name__ == '__main__':
    for C in [0.01, 0.05, 0.3]:
        run(60, C, 'log')
    for nf in [30, 100, 160, len(rank)]:
        run(nf, 0.05, 'log')
    run(60, 0.05, 'log_keepraw')
    run(60, 0.05, 'quantile')
    run(60, 0.05, 'log', nspl=15)

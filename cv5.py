import json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
import cv2
from sklearn.preprocessing import StandardScaler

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
    # accuracy on a test with pi churners when the top q is labelled 1 (the planned final setting)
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


base_lr = rk(np.load('scratch/oof3_lr20.npy'))
base_g7 = rk(np.load('scratch/oof4_lgb7.npy'))
show(0.5 * base_lr + 0.5 * base_g7, 'current: 0.5 lr20 + 0.5 lgb7')

# LR with balanced class weights
idx = [cols.index(c) for c in rank[:20]]
oof = np.full(len(X), np.nan)
for k in range(5):
    a, b = (fo != k) & lab, fo == k
    A, B = prep(X[a][:, idx], X[b][:, idx], rank[:20])
    oof[b] = LogisticRegression(C=0.01, max_iter=3000, class_weight='balanced').fit(A, y[a]).predict_proba(B)[:, 1]
np.save('scratch/oof5_lr20bal.npy', oof)
show(oof, 'LR top20 balanced')
show(0.5 * rk(oof) + 0.5 * base_g7, '0.5 lr20bal + 0.5 lgb7')

variants = {
    'lgb600': (dict(cv2.base), 600),
    'lgb31': (dict(cv2.base, num_leaves=31, learning_rate=0.02, min_child_samples=500), 700),
}
for name, (params, rounds) in variants.items():
    oof = np.full(len(X), np.nan)
    for k in range(5):
        a = (fo != k) & lab
        m = lgb.train(params, lgb.Dataset(X[a], y[a]), rounds)
        oof[fo == k] = m.predict(X[fo == k])
    np.save(f'scratch/oof5_{name}.npy', oof)
    show(oof, name)
    show(0.5 * base_lr + 0.5 * rk(oof), f'0.5 lr20 + 0.5 {name}')
    print(round(time.time() - t0), 's', flush=True)

# CatBoost on the top 60
idx = [cols.index(c) for c in rank[:60]]
oof = np.full(len(X), np.nan)
for k in range(5):
    a = (fo != k) & lab
    m = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, verbose=0, thread_count=8, random_seed=0)
    m.fit(X[a][:, idx], y[a])
    oof[fo == k] = m.predict_proba(X[fo == k][:, idx])[:, 1]
np.save('scratch/oof5_cat60.npy', oof)
show(oof, 'cat60')
rc = rk(oof)
for wl, wg, wc in [(0.4, 0.4, 0.2), (0.5, 0.3, 0.2), (0.4, 0.3, 0.3)]:
    show(wl * base_lr + wg * base_g7 + wc * rc, f'{wl} lr20 + {wg} lgb7 + {wc} cat60')
print(round(time.time() - t0), 's')

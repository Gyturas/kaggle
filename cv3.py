import json
import numpy as np
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import cv2

X, Y, fo, cut, cols = cv2.X, cv2.Y, cv2.fo, cv2.cut, cv2.cols
y = Y[7]
lab = ~np.isnan(y)

# feature ranking on the new rows (7-day label)
imp = np.zeros(len(cols))
for s in range(2):
    m = lgb.train(dict(cv2.base, seed=s), lgb.Dataset(X[lab], y[lab]), 300)
    imp += m.feature_importance('gain')
rank = [cols[i] for i in np.argsort(-imp)]
json.dump(rank, open('scratch/feat_rank_s1.json', 'w'))
print('top 25:', rank[:25], flush=True)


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


oof = {}
for k in [20, 30, 45, 60]:
    idx = [cols.index(c) for c in rank[:k]]
    pred = np.full(len(X), np.nan)
    for f in range(5):
        a = (fo != f) & lab
        b = fo == f
        A, B = prep(X[a][:, idx], X[b][:, idx], rank[:k])
        pred[b] = LogisticRegression(C=0.01, max_iter=3000).fit(A, y[a]).predict_proba(B)[:, 1]
    oof[f'lr{k}'] = pred
    np.save(f'scratch/oof3_lr{k}.npy', pred)
    cv2.report(pred, f'LR top{k}')

g7 = np.load('scratch/oof2_s1_y7.npy')
g14 = np.load('scratch/oof2_s1_y14.npy')


def rk(p):
    r = np.zeros(len(p))
    for c in np.unique(cut):
        m = cut == c
        r[m] = rankdata(p[m]) / m.sum()
    return r


R = {n: rk(p) for n, p in {'g7': g7, 'g14': g14, **oof}.items()}
best_lr = max(oof, key=lambda n: 0)
for n in oof:
    for w in [0.3, 0.5, 0.7]:
        cv2.report(w * R[n] + (1 - w) * R['g7'], f'{w:.1f}*{n} + {1 - w:.1f}*lgb7')
    cv2.report(0.5 * R[n] + 0.25 * R['g7'] + 0.25 * R['g14'], f'0.5*{n} + .25 lgb7 + .25 lgb14')

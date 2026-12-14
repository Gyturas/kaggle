import json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import cv2

# same CV as cv2/cv3 but on the rebuilt table (with the overdue features),
# and every fold model also predicts the test set so the test scores match the OOF scores
X, Y, fo, cut, cols = cv2.X, cv2.Y, cv2.fo, cv2.cut, cv2.cols
te = pl.read_parquet('test_feats.parquet')
Xt = te.select(cols).to_numpy().astype(np.float32)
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


imp = np.zeros(len(cols))
for W in [7, 14]:
    y = Y[W]
    oof, pt = np.full(len(X), np.nan), np.zeros(len(Xt))
    for k in range(5):
        a = (fo != k) & ~np.isnan(y)
        m = lgb.train(cv2.base, lgb.Dataset(X[a], y[a]), 300)
        oof[fo == k] = m.predict(X[fo == k])
        pt += m.predict(Xt) / 5
        if W == 7:
            imp += m.feature_importance('gain')
    np.save(f'scratch/oof4_lgb{W}.npy', oof)
    np.save(f'scratch/te4_lgb{W}.npy', pt)
    cv2.report(oof, f'LGB y{W} (+overdue)')

rank = [cols[i] for i in np.argsort(-imp)]
json.dump(rank, open('scratch/feat_rank_s1b.json', 'w'))
print('top 30:', rank[:30], flush=True)
print('overdue ranks:', {c: rank.index(c) for c in cols if c.startswith(('overdue', 'missed', 'rate_ratio'))}, flush=True)

y = Y[7]
lab = ~np.isnan(y)
for n in [20, 25, 30, 45]:
    idx = [cols.index(c) for c in rank[:n]]
    oof, pt = np.full(len(X), np.nan), np.zeros(len(Xt))
    for k in range(5):
        a = (fo != k) & lab
        b = fo == k
        A, B = prep(X[a][:, idx], np.vstack([X[b][:, idx], Xt[:, idx]]), rank[:n])
        p = LogisticRegression(C=0.01, max_iter=3000).fit(A, y[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    np.save(f'scratch/oof4_lr{n}.npy', oof)
    np.save(f'scratch/te4_lr{n}.npy', pt)
    cv2.report(oof, f'LR top{n} (+overdue)')


def rk(p):
    r = np.zeros(len(p))
    for c in np.unique(cut):
        m = cut == c
        r[m] = rankdata(p[m]) / m.sum()
    return r


g7, g14 = rk(np.load('scratch/oof4_lgb7.npy')), rk(np.load('scratch/oof4_lgb14.npy'))
for n in [20, 25, 30, 45]:
    r = rk(np.load(f'scratch/oof4_lr{n}.npy'))
    for w in [0.4, 0.5, 0.6]:
        cv2.report(w * r + (1 - w) * g7, f'{w:.1f}*lr{n} + {1 - w:.1f}*lgb7')
    cv2.report(0.5 * r + 0.25 * g7 + 0.25 * g14, f'0.5*lr{n} + .25 lgb7 + .25 lgb14')
print(round(time.time() - t0), 's')

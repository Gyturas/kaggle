import sys, json, time
import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import cv

# out-of-fold predictions (user-disjoint folds) for a few model types, saved for blending
rank = json.load(open('scratch/feat_rank.json'))
top = rank[:60]
X = cv.X[:, [cv.cols.index(c) for c in top]]
y = cv.Y[7]
lab = ~np.isnan(y)


def fit_lgb(Xa, ya, Xb, seed=0):
    p = dict(cv.base, learning_rate=0.015, seed=seed)
    m = lgb.train(p, lgb.Dataset(Xa, ya), 600)
    return m.predict(Xb)


def fit_cat(Xa, ya, Xb, seed=0):
    m = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, random_seed=seed,
                           thread_count=8, verbose=0)
    m.fit(Xa, ya)
    return m.predict_proba(Xb)[:, 1]


def prep_lr(Xa, Xb):
    t = lambda x: np.sign(x) * np.log1p(np.abs(x))
    A, B = t(Xa), t(Xb)
    med = np.nanmedian(A, 0)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)
    s = StandardScaler().fit(A)
    return np.clip(s.transform(A), -5, 5), np.clip(s.transform(B), -5, 5)


def fit_lr(Xa, ya, Xb, seed=0):
    A, B = prep_lr(Xa, Xb)
    m = LogisticRegression(C=0.05, max_iter=2000)
    m.fit(A, ya)
    return m.predict_proba(B)[:, 1]


models = {'lgb': fit_lgb, 'cat': fit_cat, 'lr': fit_lr}

if __name__ == '__main__':
    for name in sys.argv[1:]:
        t0 = time.time()
        pred = np.full(len(X), np.nan)
        for k in range(5):
            a = (cv.fo != k) & lab
            b = cv.fo == k
            pred[b] = models[name](X[a], y[a], X[b])
        np.save(f'scratch/oof_{name}.npy', pred)
        out = []
        for W in [7, 10, 14]:
            mk = cv.ev_mask(W)
            out.append(np.mean([roc_auc_score(cv.Y[W][mk & (cv.cut == c)], pred[mk & (cv.cut == c)]) for c in np.unique(cv.cut[mk])]))
        print(f'{name:6s} eval y7 {out[0]:.4f}  y10 {out[1]:.4f}  y14 {out[2]:.4f}  mean {np.mean(out):.4f}  ({time.time() - t0:.0f}s)', flush=True)

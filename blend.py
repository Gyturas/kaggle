import sys
import numpy as np
from itertools import product
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import cv

names = sys.argv[1:]
P = {n: np.load(f'scratch/oof_{n}.npy') for n in names}


def score(pred):
    out = []
    for W in [7, 10, 14]:
        mk = cv.ev_mask(W)
        out.append(np.mean([roc_auc_score(cv.Y[W][mk & (cv.cut == c)], pred[mk & (cv.cut == c)]) for c in np.unique(cv.cut[mk])]))
    return out


# rank within each cut so different models are on the same scale
R = {}
for n, p in P.items():
    r = np.zeros(len(p))
    for c in np.unique(cv.cut):
        m = cv.cut == c
        r[m] = rankdata(p[m]) / m.sum()
    R[n] = r
for n in names:
    s = score(R[n])
    print(f'{n:20s} y7 {s[0]:.4f} y10 {s[1]:.4f} y14 {s[2]:.4f} mean {np.mean(s):.4f}')
best = None
for w in product(*[np.arange(0, 1.01, 0.1)] * len(names)):
    if abs(sum(w) - 1) > 1e-6:
        continue
    s = score(sum(wi * R[n] for wi, n in zip(w, names)))
    if best is None or np.mean(s) > best[0]:
        best = (np.mean(s), w, s)
print('best blend', dict(zip(names, np.round(best[1], 2))), 'y7 %.4f y10 %.4f y14 %.4f mean %.4f' % (*best[2], best[0]))

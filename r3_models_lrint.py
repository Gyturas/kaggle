import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from r3_models_common import *

# LR on the top 20 + pairwise products of the top-m features (smooth interactions), label ym14
y = lab['ym14']
rows = train_rows(y)
names = rank[:20]
fi = [cols.index(c) for c in names]


def add_pairs(A, m):
    extra = [A[:, i] * A[:, j] for i in range(m) for j in range(i + 1, m)]
    return np.hstack([A, np.column_stack(extra)])


for m, C in [(8, 0.01), (12, 0.003), (20, 0.003)]:
    oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Xt))
    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        b = fo[hidx] == f
        A, B = s3kit.prep_lr(X[a][:, fi], np.vstack([X[hidx[b]][:, fi], Xt[:, fi]]), names)
        A, B = add_pairs(A, m), add_pairs(B, m)
        sc = StandardScaler().fit(A)
        p = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(A), y[a]).predict_proba(sc.transform(B))[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    r = show(oof, f'LR20 + pairs of top {m} C{C}')
    s3kit.save(f'models_lrint{m}', oof, pt, r)

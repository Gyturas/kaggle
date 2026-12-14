import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from r3_models_common import *

# spline LR (a smooth curve per feature, still additive), label ym14 on all 37 cuts
# (every 2nd cut for the bigger feature sets, to keep memory under ~3 GB)
day = ((cut - cut.min()) // np.timedelta64(1, 'D')).astype(int)


def cv_spline(names, y, rows, C, knots=5):
    fi = [cols.index(c) for c in names]
    oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Xt))
    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        b = fo[hidx] == f
        A, B = s3kit.prep_lr(X[a][:, fi], np.vstack([X[hidx[b]][:, fi], Xt[:, fi]]), names)
        sp = SplineTransformer(n_knots=knots, degree=3, knots='quantile', extrapolation='linear').fit(A[::10])
        sc = StandardScaler().fit(sp.transform(A[::5]))
        SA = sc.transform(sp.transform(A)).astype(np.float32)
        SB = sc.transform(sp.transform(B))
        del A, B
        p = LogisticRegression(C=C, max_iter=3000).fit(SA, y[a]).predict_proba(SB)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    return oof, pt


y = lab['ym14']
for n, C, every2 in [(30, 0.01, False), (45, 0.003, True), (20, 0.01, False)]:
    rows = train_rows(y) & ((day % 2 == 0) if every2 else True)
    oof, pt = cv_spline(rank[:n], y, rows, C)
    r = show(oof, f'spline{n} C{C} ym14' + (' every 2nd cut' if every2 else ''))
    s3kit.save(f'models_spline{n}_C{C}', oof, pt, r)

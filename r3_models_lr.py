import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from r3_models_common import *

# logistic regression on the top-k features (s3kit.prep_lr): label choice, then k x C
def cv_lr(names, y, rows, C):
    fi = [cols.index(c) for c in names]
    oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Xt))
    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        b = fo[hidx] == f
        A, B = s3kit.prep_lr(X[a][:, fi], np.vstack([X[hidx[b]][:, fi], Xt[:, fi]]), names)
        p = LogisticRegression(C=C, max_iter=3000).fit(A, y[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    return oof, pt


part = sys.argv[1] if len(sys.argv) > 1 else 'labels'
if part == 'labels':
    for name, extra in [('y14', h), ('ym14', None), ('ym21', None), ('ym28', None), ('y7', None)]:
        y = lab[name]
        oof, pt = cv_lr(rank[:20], y, train_rows(y, extra), 0.01)
        show(oof, f'LR20 C.01 {name}')
else:
    # grid for one label given on the command line
    name = part
    extra = h if name == 'y14' else None
    y = lab[name]
    best = None
    for n in [20, 30, 45, 60]:
        for C in [0.003, 0.01, 0.03]:
            oof, pt = cv_lr(rank[:n], y, train_rows(y, extra), C)
            r = show(oof, f'LR{n} C{C} {name}')
            if best is None or r['auc_s3'] > best[0]['auc_s3']:
                best = (r, oof, pt, n, C)
    r, oof, pt, n, C = best
    print('best', n, C, flush=True)
    s3kit.save(f'models_lr{n}_{name}', oof, pt, r)

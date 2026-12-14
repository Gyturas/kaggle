import sys
import numpy as np
from catboost import CatBoostClassifier
from r3_models_common import *

# CatBoost on the top-60 features, label ym14 on all 37 cuts; depth from the command line (default 4)
depth = int(sys.argv[1]) if len(sys.argv) > 1 else 4
names = rank[:60]
fi = [cols.index(c) for c in names]
y = lab['ym14']
rows = train_rows(y)
rl = [600, 900, 1200]
out = {r: (np.full(len(hidx), np.nan), np.zeros(len(Xt))) for r in rl}
for f in range(5):
    a = np.where((fo != f) & rows)[0]
    b = fo[hidx] == f
    m = CatBoostClassifier(iterations=max(rl), learning_rate=0.05, depth=depth, l2_leaf_reg=10, verbose=0,
                           thread_count=2, random_seed=0)
    m.fit(X[a][:, fi], y[a])
    for r in rl:
        out[r][0][b] = m.predict_proba(X[hidx[b]][:, fi], ntree_end=r)[:, 1]
        out[r][1][:] += m.predict_proba(Xt[:, fi], ntree_end=r)[:, 1] / 5
    print('fold', f, 'done', flush=True)
best = None
for r, (oof, pt) in out.items():
    res = show(oof, f'cat60 depth {depth} {r} its')
    if best is None or res['auc_s3'] > best[0]['auc_s3']:
        best = (res, oof, pt)
s3kit.save(f'models_cat60_d{depth}', best[1], best[2], best[0])

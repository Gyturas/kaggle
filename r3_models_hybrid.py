import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from r3_models_common import *

# hybrid: LR (top 20) gives the starting score, LightGBM (top 60) learns small non-linear corrections on top of it
# (init_score = LR logit), label ym14 on all 37 cuts
y = lab['ym14']
rows = train_rows(y)
lr_names, gb_names = rank[:20], rank[:60]
li, gi = [cols.index(c) for c in lr_names], [cols.index(c) for c in gb_names]
params = dict(BASE, num_leaves=7, min_child_samples=500, learning_rate=0.03, feature_fraction=0.5, lambda_l2=10)
rl = [100, 200, 300]
out = {r: (np.full(len(hidx), np.nan), np.zeros(len(Xt))) for r in rl}
lr_oof = np.full(len(hidx), np.nan)
for f in range(5):
    a = np.where((fo != f) & rows)[0]
    b = fo[hidx] == f
    nb = b.sum()
    A, B = s3kit.prep_lr(X[a][:, li], np.vstack([X[hidx[b]][:, li], Xt[:, li]]), lr_names)
    lr = LogisticRegression(C=0.01, max_iter=3000).fit(A, y[a])
    za, zb = lr.decision_function(A), lr.decision_function(B)
    lr_oof[b] = zb[:nb]
    ds = lgb.Dataset(X[a][:, gi], y[a], init_score=za)
    m = lgb.train(params, ds, max(rl))
    del ds
    Gb = np.vstack([X[hidx[b]][:, gi], Xt[:, gi]])
    for r in rl:
        z = zb + m.predict(Gb, num_iteration=r, raw_score=True)
        out[r][0][b] = z[:nb]
        out[r][1][:] += z[nb:] / 5
    print('fold', f, 'done', flush=True)
show(lr_oof, 'LR20 alone (same folds)')
for r in rl:
    oof, pt = out[r]
    res = show(oof, f'hybrid LR20 + lgb60 {r} rounds', ref=lr_oof)
    if r == 200:
        s3kit.save('models_hybrid', oof, pt, res)

import numpy as np
import polars as pl
import lightgbm as lgb
from r4_mix_lib import *

# Does a tree model on the same inputs add to the LR? LightGBM (round-3 BASE params, 2 threads) on top-30 + mixsid3
# group, cuts <= 11-06, label y14, fixed folds; then the 50/50 rank blend with the LR (mixsid3k4), bootstrap.
P = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, seed=0)
ft = pl.read_parquet('scratch/s4/mix_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST)
fte = pl.read_parquet('scratch/s4/mix_feats_test.parquet')
fn = [c for c in ft.columns if c.startswith(('pp_mixsid3', 'llr_mixsid3'))]
X = np.hstack([Xb, ft.select(fn).to_numpy()]).astype(np.float32)
Xt = np.hstack([Xbt, fte.select(fn).to_numpy()]).astype(np.float32)
R = [300, 500]
oof = {r: np.full(k.n, np.nan) for r in R}
pt = {r: np.zeros(len(Xt)) for r in R}
for f in range(5):
    a, b = k.fo != f, k.fo == f
    m = lgb.train(P, lgb.Dataset(X[a], k.y14[a]), max(R))
    for r in R:
        oof[r][b] = m.predict(X[b], num_iteration=r)
        pt[r] += m.predict(Xt, num_iteration=r) / 5
    print('fold', f, flush=True)
lr = np.load('scratch/s3/mixsid3k4_oof.npy')
lr_te = np.load('scratch/s3/mixsid3k4_te.npy')
for r in R:
    met = k.report(oof[r], f'lgb top-30 + mixsid3, {r} rounds')
    s3kit.save(f'mixsid3_lgb{r}', oof[r], pt[r], met)
    bl = 0.5 * k.rk(oof[r]) + 0.5 * k.rk(lr)
    k.report(bl, '   0.5 rk LR mixsid3k4 + 0.5 rk this')
    boot(bl, ref=lr, label='blend vs LR mixsid3k4')

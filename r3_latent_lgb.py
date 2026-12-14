import sys, time
import numpy as np
import polars as pl
import lightgbm as lgb
import s3kit

# LightGBM baseline (cuts <= 11-06, label y14, all alive rows) with and without the latent features
t0 = time.time()
tr, te, cols = s3kit.load()
k = s3kit.Kit(tr)
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet')
lt = lt.filter(pl.col('cut') <= s3kit.LAST)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet')
assert (lte['userId'] == te['userId']).all()
# latent_feats_* is the merged file (r3_latent_merge.py); l4 = level-split joint K=4 model, the best new group
# trees do not need both pp_ and llr_ (same order), keep the llr_ versions
lcols = [c for c in lt.columns if c not in ('userId', 'cut') and not c.startswith('pp_')]
X = np.hstack([tr.select(cols).to_numpy().astype(np.float32), lt.select(lcols).to_numpy().astype(np.float32)])
Xt = np.hstack([te.select(cols).to_numpy().astype(np.float32), lte.select(lcols).to_numpy().astype(np.float32)])
names = cols + lcols
del tr, lt
base_oof = np.load('scratch/s3/base_r2blend_oof.npy')
params = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=int(sys.argv[2]) if len(sys.argv) > 2 else 1, seed=0)
import json
r60 = [names.index(c) for c in json.load(open('scratch/feat_rank_s1.json'))[:60]]
il4 = [names.index(c) for c in names if c.startswith('llr_l4_')]
configs = {'base': list(range(len(cols))), 'lat': list(range(len(names))), 'r60': r60, 'r60l4': r60 + il4,
           'alll4': list(range(len(cols))) + il4}
for name in sys.argv[1].split(','):
    idx = configs[name]
    full = lgb.Dataset(X[:, idx], k.y14, feature_name=[names[i] for i in idx], free_raw_data=False).construct()
    oof, pt = np.full(k.n, np.nan), np.zeros(len(Xt))
    imp = np.zeros(len(idx))
    for f in range(5):
        m = lgb.train(params, full.subset(np.where(k.fo != f)[0]), 300)
        oof[k.fo == f] = m.predict(X[k.fo == f][:, idx])
        pt += m.predict(Xt[:, idx]) / 5
        imp += m.feature_importance('gain')
    r = k.report(oof, f'lgb {name}')
    s3kit.save(f'latent_lgb_{name}', oof, pt, r)
    k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base_oof), f'  0.5 rk + 0.5 base blend')
    top = np.argsort(-imp)[:30]
    print('  top gain:', [names[idx[i]] for i in top], flush=True)
    print(round(time.time() - t0), 's', flush=True)

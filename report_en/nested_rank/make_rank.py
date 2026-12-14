# feature ranking without the users of one fold: the cv3.py recipe (LightGBM gain, 7-day label, 328 columns,
# 2 seeds x 300 rounds, cv2.base parameters) on the rows of the other four folds.
# the five rank_fold_*.json files in this folder were made this way on 2026-12-09 (about 8 minutes per fold with 2 threads).
# run from the project folder: PYTHONPATH=. uv run python report_en/nested_rank/make_rank.py 0,1,2,3,4
import sys, json, time
import numpy as np, polars as pl, lightgbm as lgb
OUT = 'report_en/nested_rank'
t0 = time.time()
X = np.load('scratch/s3/models_X.npy', mmap_mode='r')
meta = pl.read_parquet('scratch/s3/models_meta.parquet')
cols = pl.read_parquet('scratch/s3/models_cols.parquet')['col'].to_list()
LATE = ['overdue_med', 'overdue_mean', 'missed_sess', 'rate_ratio_7', 'rate_ratio_14']
tcols = [c for c in pl.read_parquet_schema('train_feats_s1.parquet') if c not in
         ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser'] and c not in LATE]
assert len(tcols) == 328
fi = [cols.index(c) for c in tcols]
y = meta['y7'].cast(pl.Float64).to_numpy()
fo = meta['userId'].cast(pl.Int64).to_numpy() % 5
base = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=2)
for f in sys.argv[1].split(','):
    a = np.where((~np.isnan(y)) & (fo != int(f)))[0]
    Xa = np.asarray(X[a])[:, fi]
    imp = np.zeros(len(tcols))
    for s in range(2):
        m = lgb.train(dict(base, seed=s), lgb.Dataset(Xa, y[a]), 300)
        imp += m.feature_importance('gain')
    del Xa
    rank = [tcols[i] for i in np.argsort(-imp)]
    json.dump(rank, open(f'{OUT}/rank_fold_{f}.json', 'w'))
    print('fold', f, 'rows', len(a), 'pos', int(y[a].sum()), 'done', round(time.time() - t0), 's', flush=True)

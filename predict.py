import sys
import numpy as np
import polars as pl
import lightgbm as lgb

W = 7
out = sys.argv[1] if len(sys.argv) > 1 else 'submission.csv'
tr = pl.read_parquet('train_feats.parquet').filter(pl.col(f'y{W}').is_not_null())
te = pl.read_parquet('test_feats.parquet')
drop = ['userId', 'cut', 'y7', 'y10', 'y14', 'state', 'plat', 'browser']
cols = [c for c in te.columns if c not in drop]
X, y = tr.select(cols).to_numpy().astype(np.float32), tr[f'y{W}'].to_numpy()
Xt = te.select(cols).to_numpy().astype(np.float32)

p = np.zeros(len(Xt))
for seed in range(3):
    params = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200,
                  feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                  verbose=-1, n_jobs=8, seed=seed)
    m = lgb.train(params, lgb.Dataset(X, y), 300)
    p += m.predict(Xt) / 3

sub = pl.read_csv('example_submission.csv').select('id')
pred = pl.DataFrame({'id': te['userId'].cast(pl.Int64), 'target': p})
sub = sub.join(pred, on='id', how='left')
# 1261737 is not a real user: it collects all logged-out / guest rows, it can never cancel
sub = sub.with_columns(pl.col('target').fill_null(0.0))
print(sub.describe())
assert sub.height == 2904 and sub['target'].null_count() == 0
sub.write_csv(out)
print('wrote', out)

import sys, time
import numpy as np
import polars as pl
import lightgbm as lgb
import s3kit
from datetime import timedelta
from r3_fbeh_build import day_tables, TRAIN_CUTS

# "hazard exposure" model: Cancel is a fixed small chance per visit of Downgrade / Settings / Roll Advert / Thumbs Down,
# so instead of the rare 0/1 cancel label we regress the realised future exposure
#   H = sum over the user's events in [T, T + 14d) of the cancel chance of that page (paid / free)
# per day of observation (stops at the cancel, or at the end of the logs for late cuts), Poisson loss.
# the predicted exposure rate is the risk score (rank it, or blend it with the 0/1 models)
# usage: r3_fbeh_expo.py [base|new] [W]
which = sys.argv[1] if len(sys.argv) > 1 else 'base'
W = int(sys.argv[2]) if len(sys.argv) > 2 else 14
t0 = time.time()
ev = pl.read_parquet('scratch/s3/fbeh_ev_train.parquet')
end = ev['time'].max()
day, _ = day_tables(ev)
del ev
day = day.select('uid', 'date', 'hz').with_columns(pl.col('uid').cast(pl.String).alias('userId'))
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
print('logs end', end, round(time.time() - t0), 's', flush=True)

# target rows = every row of the train table (all 37 cuts, users alive at the cut)
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
parts = []
for T in TRAIN_CUTS:
    stop = min(T + timedelta(days=W), end)
    h = day.filter(pl.col('date') >= T.date(), pl.col('date') < (T + timedelta(days=W)).date()) \
           .group_by('userId').agg(pl.col('hz').sum().alias('H'))
    parts.append(h.with_columns(pl.lit(T).alias('cut'), pl.lit(stop).alias('stop')))
H = pl.concat(parts)
tab = keys.join(H, on=['userId', 'cut'], how='left').join(ct, on='userId', how='left')
tab = tab.with_columns(pl.col('H').fill_null(0.0),
                       pl.min_horizontal(pl.col('cut') + pl.duration(days=W), pl.lit(end)).alias('stop'))
tab = tab.with_columns(pl.when(pl.col('ct').is_not_null() & (pl.col('ct') < pl.col('stop'))).then(pl.col('ct')).otherwise(pl.col('stop')).alias('stop'))
tab = tab.with_columns(((pl.col('stop') - pl.col('cut')).dt.total_seconds() / 86400).clip(0.05, None).alias('tobs'))
Hf = tab['H'].to_numpy()
tobs = tab['tobs'].to_numpy()
cut_all = tab['cut'].to_numpy()
fo_all = tab['userId'].cast(pl.Int64).to_numpy() % 5
print('target: mean H', Hf.mean().round(4), 'mean tobs', tobs.mean().round(2), round(time.time() - t0), 's', flush=True)

cols = [c for c in pl.read_parquet_schema('test_feats.parquet') if c not in s3kit.DROP]
X = pl.scan_parquet('train_feats_s1.parquet').select([pl.col(c).cast(pl.Float32) for c in cols]).collect().to_numpy()
Xt = pl.read_parquet('test_feats.parquet').select([pl.col(c).cast(pl.Float32) for c in cols]).to_numpy()
names = list(cols)
if which == 'new':
    nn = [c for c in pl.read_parquet_schema('scratch/s3/fbeh_feats_train.parquet') if c.startswith('b_')]
    A = pl.read_parquet('scratch/s3/fbeh_feats_train.parquet').select([pl.col(c).cast(pl.Float32) for c in nn]).to_numpy()
    B = pl.read_parquet('scratch/s3/fbeh_feats_test.parquet').select([pl.col(c).cast(pl.Float32) for c in nn]).to_numpy()
    X, Xt, names = np.hstack([X, A]), np.hstack([Xt, B]), names + nn
    del A, B
print('X', X.shape, round(time.time() - t0), 's', flush=True)

params = dict(objective='poisson', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=2, seed=0)
full = lgb.Dataset(X, Hf / tobs, weight=tobs, feature_name=names, free_raw_data=False).construct()
pred, pt = np.full(len(Hf), np.nan), np.zeros(len(Xt))
for f in range(5):
    m = lgb.train(params, full.subset(np.where(fo_all != f)[0]), 400)
    pred[fo_all == f] = m.predict(X[fo_all == f])
    pt += m.predict(Xt) / 5
    print('fold', f, round(time.time() - t0), 's', flush=True)
del X, full
np.save(f'scratch/s3/fbeh_expo_{which}_W{W}_full.npy', pred)

# evaluate on the s3kit rows (cuts <= 11-06)
tr, te, _ = s3kit.load(feats=[])
k = s3kit.Kit(tr)
oof = pred[cut_all <= np.datetime64(s3kit.LAST)]
name = f'fbeh_expo_{which}_W{W}'
r = k.report(oof, name)
rb = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))
k.report(0.5 * k.rk(oof) + 0.5 * rb, '  0.5 rk(that) + 0.5 rk(base blend)')
k.report(0.3 * k.rk(oof) + 0.7 * rb, '  0.3 rk(that) + 0.7 rk(base blend)')
s3kit.save(name, oof, pt, r)
print('done', round(time.time() - t0), 's')

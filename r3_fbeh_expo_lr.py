import sys, json, time
import numpy as np
import polars as pl
from datetime import timedelta
from sklearn.linear_model import PoissonRegressor
import s3kit
from r3_fbeh_build import day_tables, TRAIN_CUTS

# linear version of the exposure model (see r3_fbeh_expo.py): Poisson regression of the realised 14-day
# cancel-hazard exposure per observed day on the round-2 top-30 features (+ optional new features), log link
# usage: r3_fbeh_expo_lr.py [extra feats comma list or none] [alpha]
extra = [] if len(sys.argv) < 2 or sys.argv[1] == 'none' else sys.argv[1].split(',')
alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
W = 14
t0 = time.time()
ev = pl.read_parquet('scratch/s3/fbeh_ev_train.parquet')
end = ev['time'].max()
day, _ = day_tables(ev)
del ev
day = day.select('uid', 'date', 'hz').with_columns(pl.col('uid').cast(pl.String).alias('userId'))
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
parts = []
for T in TRAIN_CUTS:
    h = day.filter(pl.col('date') >= T.date(), pl.col('date') < (T + timedelta(days=W)).date()) \
           .group_by('userId').agg(pl.col('hz').sum().alias('H'))
    parts.append(h.with_columns(pl.lit(T).alias('cut')))
tab = keys.join(pl.concat(parts), on=['userId', 'cut'], how='left').join(ct, on='userId', how='left')
tab = tab.with_columns(pl.col('H').fill_null(0.0), pl.min_horizontal(pl.col('cut') + pl.duration(days=W), pl.lit(end)).alias('stop'))
tab = tab.with_columns(pl.when(pl.col('ct').is_not_null() & (pl.col('ct') < pl.col('stop'))).then(pl.col('ct')).otherwise(pl.col('stop')).alias('stop'))
tab = tab.with_columns(((pl.col('stop') - pl.col('cut')).dt.total_seconds() / 86400).clip(0.05, None).alias('tobs'))
Hf, tobs = tab['H'].to_numpy(), tab['tobs'].to_numpy()
cut_all = tab['cut'].to_numpy()
fo_all = tab['userId'].cast(pl.Int64).to_numpy() % 5
np.save('scratch/s3/fbeh_expo_target.npy', np.column_stack([Hf, tobs]))

top = json.load(open('scratch/feat_rank_s1.json'))[:30]
X = pl.read_parquet('train_feats_s1.parquet', columns=top).select(top).to_numpy().astype(np.float64)
Xt = pl.read_parquet('test_feats.parquet', columns=top).select(top).to_numpy().astype(np.float64)
if extra:
    X = np.hstack([X, pl.read_parquet('scratch/s3/fbeh_feats_train.parquet', columns=extra).select(extra).to_numpy().astype(np.float64)])
    Xt = np.hstack([Xt, pl.read_parquet('scratch/s3/fbeh_feats_test.parquet', columns=extra).select(extra).to_numpy().astype(np.float64)])
names = top + extra
pred, pt = np.full(len(Hf), np.nan), np.zeros(len(Xt))
for f in range(5):
    a, b = fo_all != f, fo_all == f
    A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
    m = PoissonRegressor(alpha=alpha, max_iter=1000).fit(A, Hf[a] / tobs[a], sample_weight=tobs[a])
    p = m.predict(B)
    pred[b] = p[:b.sum()]
    pt += p[b.sum():] / 5
    print('fold', f, round(time.time() - t0), 's', flush=True)

tr, te, _ = s3kit.load(feats=[])
k = s3kit.Kit(tr)
oof = pred[cut_all <= np.datetime64(s3kit.LAST)]
name = 'fbeh_expolr' + ('_x' if extra else '') + f'_a{alpha:g}'
r = k.report(oof, name)
rb = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))
k.report(0.5 * k.rk(oof) + 0.5 * rb, '  0.5 rk(that) + 0.5 rk(base blend)')
s3kit.save(name, oof, pt, r)
print('done', round(time.time() - t0), 's')

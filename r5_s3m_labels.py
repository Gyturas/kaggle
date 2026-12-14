# round 5, 11-day S3 modeller, step 1: 11-day (and 10-day) labels for every train_feats_s1 row
#   yW = cancels in [cut, cut + W days), aW = any event in [cut, cut + W days) (the cancel is an event too)
#   known only when cut + W <= 11-20 (the logs end at 11-20 00:00); NaN otherwise
# same construction as build2.py (y from the first cancel time, a from the per-user-day cache)
import numpy as np
import polars as pl
from datetime import datetime, timedelta

END = datetime(2018, 11, 20)
tr = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14'])
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date'])
cuts = tr['cut'].unique().sort().to_list()
out = []
for T in cuts:
    f = tr.filter(pl.col('cut') == T).select('userId', 'cut').join(ct, on='userId', how='left')
    cols = []
    for W in (10, 11):
        known = T + timedelta(days=W) <= END
        act = day.filter(pl.col('date') >= T.date(), pl.col('date') < (T + timedelta(days=W)).date()).select('userId').unique()
        y = (pl.col('ct').is_not_null() & (pl.col('ct') < T + timedelta(days=W))).cast(pl.Float64)
        a = pl.col('userId').is_in(act['userId'].implode()).cast(pl.Float64)
        cols += [pl.when(known).then(y).otherwise(None).alias(f'y{W}'), pl.when(known).then(a).otherwise(None).alias(f'a{W}')]
    out.append(f.with_columns(cols).drop('ct'))
lab = pl.concat(out)
assert (lab['userId'] == tr['userId']).all() and (lab['cut'] == tr['cut']).all()
lab.write_parquet('scratch/s5/s3m_labels.parquet')

# consistency checks against the stored labels
m = tr.with_columns(lab.select('y10', 'a10', 'y11', 'a11'))
for lo, hi in [('y7', 'y10'), ('y10', 'y11'), ('y11', 'y14'), ('a7', 'a10'), ('a10', 'a11'), ('a11', 'a14')]:
    k = m.filter(pl.col(lo).is_not_null() & pl.col(hi).is_not_null())
    bad = (k[lo].cast(pl.Float64) > k[hi].cast(pl.Float64)).sum()
    print(f'{lo} <= {hi}: rows checked {k.height}, violations {bad}')
k = m.filter(pl.col('y11').is_not_null())
print('y11 == 1 but a11 == 0 (cancel without activity):', k.filter((pl.col('y11') == 1) & (pl.col('a11') == 0)).height)
print('rows with y11 known:', k.height, '| cuts', k['cut'].min(), '..', k['cut'].max())
g = m.filter(pl.col('cut') >= datetime(2018, 10, 29)).group_by('cut').agg(
    n=pl.len(), y7=pl.col('y7').cast(pl.Float64).mean(), y11=pl.col('y11').mean(), y14=pl.col('y14').cast(pl.Float64).mean(),
    a7=pl.col('a7').cast(pl.Float64).mean(), a11=pl.col('a11').mean(), a14=pl.col('a14').cast(pl.Float64).mean(),
    s3_11=((pl.col('y11') == 1) | ((pl.col('a11') == 1) & (pl.col('y11') == 0))).mean(),
    s3_14=((pl.col('y14') == 1) | ((pl.col('a14') == 1) & (pl.col('y14') == 0))).mean(),
    pi11=(pl.col('y11').sum() / ((pl.col('y11') == 1) | ((pl.col('a11') == 1) & (pl.col('y11') == 0))).sum()),
    pi14=(pl.col('y14').cast(pl.Float64).sum() / ((pl.col('y14') == 1) | ((pl.col('a14') == 1) & (pl.col('y14') == 0))).sum()),
).sort('cut')
with pl.Config(tbl_rows=30, tbl_cols=20):
    print(g)

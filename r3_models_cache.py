import numpy as np
import polars as pl
from datetime import datetime
import s3kit

# one-off: dump the full 37-cut feature table and the test table to float32 .npy files
# so the model scripts can memory-map them instead of re-reading the parquet every time
tr, te, cols = s3kit.load(max_cut=datetime(2018, 11, 13))
np.save('scratch/s3/models_X.npy', tr.select(cols).to_numpy().astype(np.float32))
np.save('scratch/s3/models_Xt.npy', te.select(cols).to_numpy().astype(np.float32))

# partial-window labels for the late cuts: cancel in [T, min(T + W, 11-20)) for W = 14 / 21
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
m = tr.select('userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14').join(ct, on='userId', how='left')
end = datetime(2018, 11, 20)
for W in [14, 21, 28]:
    stop = pl.min_horizontal(pl.col('cut') + pl.duration(days=W), pl.lit(end))
    m = m.with_columns((pl.col('ct').is_not_null() & (pl.col('ct') >= pl.col('cut')) & (pl.col('ct') < stop)).cast(pl.Int8).alias(f'ym{W}'))
# sanity: where y14 is known, ym14 must equal it
k = m.filter(pl.col('y14').is_not_null())
print('ym14 == y14 where known:', (k['ym14'] == k['y14']).all(), '| ym21 == y21:', (m.filter(pl.col('y21').is_not_null())['ym21'] == m.filter(pl.col('y21').is_not_null())['y21']).all())
m.drop('ct').write_parquet('scratch/s3/models_meta.parquet')
pl.DataFrame({'col': cols}).write_parquet('scratch/s3/models_cols.parquet')
print(len(cols), 'features', tr.height, 'rows', te.height, 'test rows')

import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta

# Finer session-timing counts for the r4_mix_* mixtures (extends r4_mix_hour_build.py):
#   h0..h23 = true session starts by hour, we = starts on Sat/Sun, ns = number of sessions (for a sessions-per-song
#   dimension), all counted by the date of the session start; a cut T uses starts on dates < T.
# Output: scratch/s4/mix_counts_hr2.npz
t0 = time.time()
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
cols = [f'h{b}' for b in range(24)] + ['we', 'ns']


def starts(name):
    s = pl.read_parquet(f'scratch/cache_sp_{name}.parquet', columns=['userId', 'sessionId', 's0'])
    s = s.group_by('userId', 'sessionId').agg(pl.col('s0').min())
    s = s.with_columns(pl.col('s0').dt.date().alias('date'), pl.col('s0').dt.hour().alias('b'),
                       (pl.col('s0').dt.weekday() >= 6).alias('wk'))
    a = [(pl.col('b') == b).sum().alias(f'h{b}') for b in range(24)]
    return s.group_by('userId', 'date').agg(a + [pl.col('wk').sum().alias('we'), pl.len().alias('ns')])


def counts(w, T):
    return w.filter(pl.col('date') < T.date()).group_by('userId').agg([pl.col(c).sum() for c in cols])


w_tr, w_te = starts('train'), starts('test')
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).with_row_index('i')
tr = keys.join(pl.concat([counts(w_tr, T).with_columns(pl.lit(T).alias('cut')) for T in CUTS]),
               on=['userId', 'cut'], how='left').sort('i')
print('train nulls', tr['ns'].null_count())
O = tr.select([pl.col(c).fill_null(0) for c in cols]).to_numpy().astype(np.float32)
te = pl.read_parquet('test_feats.parquet', columns=['userId']).join(counts(w_te, END), on='userId', how='left')
O_te = te.select([pl.col(c).fill_null(0) for c in cols]).to_numpy().astype(np.float32)
uid20 = np.load('scratch/s4/mix_counts.npz')['uid20']
c20 = pl.DataFrame({'userId': [str(x) for x in uid20]}).join(counts(w_tr, END), on='userId', how='left')
O20 = c20.select([pl.col(c).fill_null(0) for c in cols]).to_numpy().astype(np.float32)
print('test nulls', te['ns'].null_count(), 'fit nulls', c20['ns'].null_count())
np.savez('scratch/s4/mix_counts_hr2.npz', O=O, O_te=O_te, O20=O20, cols=np.array(cols))
print('saved', round(time.time() - t0), 's')

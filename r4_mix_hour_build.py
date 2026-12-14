import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta

# Session-start hour counts for the r4_mix_* mixtures. Personas (happy / angry / ad-heavy) start their sessions
# much more often in the afternoon (13-16h) than normal users, so the hour of the session start is extra evidence.
# True session start = earliest piece of a session in the day-split session cache (so the midnight pieces don't count).
# Bins: 8 bins of 3 hours. Counts by the date of the start; a cut T uses starts on dates < T.
# Output: scratch/s4/mix_counts_hr.npz (O for train rows / test rows / 11-20 fit set, base share per bin)
t0 = time.time()
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
NB = 8


def starts(name):
    s = pl.read_parquet(f'scratch/cache_sp_{name}.parquet', columns=['userId', 'sessionId', 's0'])
    s = s.group_by('userId', 'sessionId').agg(pl.col('s0').min())
    s = s.with_columns(pl.col('s0').dt.date().alias('date'), (pl.col('s0').dt.hour() // (24 // NB)).alias('b'))
    return s.group_by('userId', 'date').agg([(pl.col('b') == b).sum().alias(f'hb{b}') for b in range(NB)])


hcols = [f'hb{b}' for b in range(NB)]
w_tr, w_te = starts('train'), starts('test')
tot = w_tr.select(hcols).sum().to_numpy()[0].astype(float)
base = tot / tot.sum()
print('base share per 3-hour bin', base.round(4), round(time.time() - t0), 's', flush=True)


def counts(w, T):
    return w.filter(pl.col('date') < T.date()).group_by('userId').agg([pl.col(c).sum() for c in hcols])


keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).with_row_index('i')
tr = keys.join(pl.concat([counts(w_tr, T).with_columns(pl.lit(T).alias('cut')) for T in CUTS]),
               on=['userId', 'cut'], how='left').sort('i')
print('train nulls', tr['hb0'].null_count())
O = tr.select([pl.col(c).fill_null(0) for c in hcols]).to_numpy().astype(np.float32)
te = pl.read_parquet('test_feats.parquet', columns=['userId']).join(counts(w_te, END), on='userId', how='left')
print('test nulls', te['hb0'].null_count())
O_te = te.select([pl.col(c).fill_null(0) for c in hcols]).to_numpy().astype(np.float32)
uid20 = np.load('scratch/s4/mix_counts.npz')['uid20']
c20 = pl.DataFrame({'userId': [str(x) for x in uid20]}).join(counts(w_tr, END), on='userId', how='left')
print('fit nulls', c20['hb0'].null_count())
O20 = c20.select([pl.col(c).fill_null(0) for c in hcols]).to_numpy().astype(np.float32)
np.savez('scratch/s4/mix_counts_hr.npz', O=O, O_te=O_te, O20=O20, base=base)
print('saved', round(time.time() - t0), 's')

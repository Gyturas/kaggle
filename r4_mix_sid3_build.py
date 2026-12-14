import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta

# sessionId bands. The log looks like several simulator runs merged (one per persona), each with its own
# sessionId counter: on 11-10 normal users' sessions have ids ~145k-179k, happy ~26-32k, angry ~21-26k,
# ad-heavy ~15-17k. So q = sessionId / (largest sessionId started that day, train + test) tells the run.
# Counts of true session starts per q bin, by the date of the start (a cut T uses dates < T), plus the
# hour-bin counts. Output: scratch/s4/mix_counts_sid.npz
# Version 2 (r4_mix_sid2_build.py): finer bins in the persona range and separate bins for 3 periods
# (10-01..10-14, 10-15..10-28, 10-29..), because the persona bands drift against the normal counter.
# Output: scratch/s4/mix_counts_sid2.npz
# Version 3 (r4_mix_sid3_build.py): 7 weekly periods instead of 3. Output: scratch/s4/mix_counts_sid3.npz
t0 = time.time()
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
EDGES = [0, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.25, 0.4, 0.7, 0.9, 1.0001]
PER = [(datetime(2018, 10, 8) + timedelta(days=7 * i)).date() for i in range(6)]
NQ = (len(EDGES) - 1) * (len(PER) + 1)


def starts(name):
    s = pl.read_parquet(f'scratch/cache_sp_{name}.parquet', columns=['userId', 'sessionId', 's0'])
    return s.group_by('userId', 'sessionId').agg(pl.col('s0').min()).with_columns(pl.col('s0').dt.date().alias('date'))


s_tr, s_te = starts('train'), starts('test')
cmax = pl.concat([s_tr, s_te]).group_by('date').agg(pl.col('sessionId').max().alias('cmax'))


def per_day(s):
    s = s.join(cmax, on='date').with_columns((pl.col('sessionId') / pl.col('cmax')).alias('q'))
    per = pl.sum_horizontal([(pl.col('date') >= p).cast(pl.Int32) for p in PER])
    s = s.with_columns((pl.sum_horizontal([(pl.col('q') >= e).cast(pl.Int32) for e in EDGES[1:-1]]) + per * (len(EDGES) - 1)).alias('qb'))
    return s.group_by('userId', 'date').agg([(pl.col('qb') == b).sum().alias(f'q{b}') for b in range(NQ)]
                                            + [pl.col('q').log().sum().alias('lq_sum'), pl.len().alias('ns')])


qcols = [f'q{b}' for b in range(NQ)]
cols = qcols + ['lq_sum', 'ns']
w_tr, w_te = per_day(s_tr), per_day(s_te)
tot = w_tr.select(qcols).sum().to_numpy()[0].astype(float)
print('train session share per q bin', (tot / tot.sum()).round(4), round(time.time() - t0), 's', flush=True)


def counts(w, T):
    return w.filter(pl.col('date') < T.date()).group_by('userId').agg([pl.col(c).sum() for c in cols])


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
np.savez('scratch/s4/mix_counts_sid3.npz', O=O, O_te=O_te, O20=O20, cols=np.array(cols), edges=np.array(EDGES))
print('saved', round(time.time() - t0), 's')

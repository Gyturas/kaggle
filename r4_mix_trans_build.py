import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
import feats

# Transition version of the level-split counts (mixture of Markov chains, Poisson approximation):
# every non-song page count is split by the page before it in the session (song / home / other), and
#   O[d, level, src] ~ Poisson(N[src, level] * base(d | src, level) * r[class, dim])
# where N[src, level] = number of events whose previous page is in src.
# Output: scratch/s4/mix_counts_tr.npz with O / N for the train rows (37 cuts), test rows and the 11-20 fit set,
# plus src index and base rate per dimension (E = N[:, src] * base).
t0 = time.time()
P = [k for k in feats.pnames if k != 'song']
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
SRC = {'song': 'song', 'home': 'home'}      # everything else -> 'oth'


def wide(name):
    t = pl.read_parquet(f'scratch/s4/mix_trans_{name}.parquet')
    t = t.with_columns(pl.col('prev').replace_strict(SRC, default='oth').alias('src'),
                       pl.when(pl.col('paid')).then(pl.lit('p')).otherwise(pl.lit('f')).alias('lv'))
    a = []
    for s in ['song', 'home', 'oth']:
        for l in ['p', 'f']:
            m = (pl.col('src') == s) & (pl.col('lv') == l)
            a.append(pl.col('n').filter(m).sum().alias(f'N_{s}_{l}'))
            for d in P:
                a.append(pl.col('n').filter(m & (pl.col('p') == d)).sum().alias(f'{d}_{l}_{s}'))
    return t.group_by('userId', 'date').agg(a)


w_tr, w_te = wide('train'), wide('test')
print('wide tables', w_tr.shape, w_te.shape, round(time.time() - t0), 's', flush=True)
# dimensions with enough data: base rate > 1e-4 and at least 300 events in train
tot = w_tr.drop('userId', 'date').sum().row(0, named=True)
dims = []
for s in ['song', 'home', 'oth']:
    for l in ['p', 'f']:
        for d in P:
            c = f'{d}_{l}_{s}'
            b = tot[c] / max(tot[f'N_{s}_{l}'], 1)
            if tot[c] >= 300 and b > 1e-4:
                dims.append((c, f'N_{s}_{l}', b))
names = [c for c, _, _ in dims]
ncols = [f'N_{s}_{l}' for s in ['song', 'home', 'oth'] for l in ['p', 'f']]
src = np.array([ncols.index(n) for _, n, _ in dims])
base = np.array([b for _, _, b in dims])
print(len(names), 'dims')
for c, n, b in dims:
    print(f'  {c:22s} base {b:.5f} total {tot[c]}')


def counts(w, T):
    return w.filter(pl.col('date') < T.date()).group_by('userId').agg([pl.col(c).sum() for c in names + ncols])


def arrays(df):
    return df.select(names).to_numpy().astype(np.float32), df.select(ncols).to_numpy().astype(np.float32)


keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).with_columns(
    pl.col('userId').cast(pl.Int64)).with_row_index('i')
parts = [counts(w_tr, T).with_columns(pl.lit(T).alias('cut')) for T in CUTS]
tr = keys.join(pl.concat(parts), on=['userId', 'cut'], how='left').sort('i')
print('train rows', tr.height, 'nulls', tr[names[0]].null_count(), round(time.time() - t0), 's', flush=True)
tr = tr.with_columns([pl.col(c).fill_null(0) for c in names + ncols])
O, N = arrays(tr)
te = pl.read_parquet('test_feats.parquet', columns=['userId']).with_columns(pl.col('userId').cast(pl.Int64)).join(
    counts(w_te, END), on='userId', how='left')
print('test nulls', te[names[0]].null_count())
O_te, N_te = arrays(te)
c20 = pl.DataFrame({'userId': np.load('scratch/s4/mix_counts.npz')['uid20']}).join(counts(w_tr, END), on='userId', how='left')
print('fit nulls', c20[names[0]].null_count())
O20, N20 = arrays(c20)
np.savez('scratch/s4/mix_counts_tr.npz', names=np.array(names), src=src, base=base, O=O, N=N, O_te=O_te, N_te=N_te,
         O20=O20, N20=N20)
print('saved', round(time.time() - t0), 's')

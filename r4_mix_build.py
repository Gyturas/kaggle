import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
import feats

# Count cache for the r4_mix_* experiments (level-split page counts, the same 28 columns as the l4 mixture).
#   train rows : every row of train_feats_s1 (37 cuts), counts of events before the cut
#   test rows  : every row of test_feats, counts before 11-20
#   fit rows   : one row per train user at 11-20 (the set the l4 mixture was fitted on) + cancel flag
# E (expected counts) = paid songs * paid base rate + free songs * free base rate, so only sp / sf are stored.
# Output: scratch/s4/mix_counts.npz
t0 = time.time()
P = [k for k in feats.pnames if k != 'song']
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
# cancel chance per visit (paid, free), the same numbers as feats.py
HZ = {'ad': (0.0211, 0.0036), 'downgrade': (0.0144, 0.0), 'settings': (0.0067, 0.0080), 'down': (0.0022, 0.0048)}
cc = ['userId', 'date'] + [f'c_{k}' for k in feats.pnames] + [f'cp_{k}' for k in feats.pnames]
day_tr = pl.read_parquet('scratch/cache_day_train.parquet', columns=cc)
day_te = pl.read_parquet('scratch/cache_day_test.parquet', columns=cc)
base = feats.base_rates(day_tr)
cols = []
for k in P:
    if base[k][0] > 1e-4:
        cols.append((k, 'p'))
    if base[k][1] > 1e-4:
        cols.append((k, 'f'))
names = [f'{k}_{l}' for k, l in cols]
bp = np.array([base[k][0] if l == 'p' else 0.0 for k, l in cols])
bf = np.array([base[k][1] if l == 'f' else 0.0 for k, l in cols])
hv = np.array([HZ[k][0 if l == 'p' else 1] if k in HZ else 0.0 for k, l in cols])
print(len(names), 'columns:', names)


def counts(day, T):
    a = []
    for k in feats.pnames:
        a += [pl.col('c_' + k).sum().alias(f'o_{k}'), pl.col('cp_' + k).sum().alias(f'op_{k}')]
    c = day.filter(pl.col('date') < T.date()).group_by('userId').agg(a)
    out = [pl.col('userId'), pl.col('op_song').alias('sp'), (pl.col('o_song') - pl.col('op_song')).alias('sf')]
    for k, l in cols:
        out.append((pl.col(f'op_{k}') if l == 'p' else pl.col(f'o_{k}') - pl.col(f'op_{k}')).alias(f'{k}_{l}'))
    return c.select(out)


def arrays(df):
    O = df.select(names).to_numpy().astype(np.float32)
    return O, df['sp'].to_numpy().astype(np.float32), df['sf'].to_numpy().astype(np.float32)


keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'paid']).with_row_index('i')
parts = [counts(day_tr, T).with_columns(pl.lit(T).alias('cut')) for T in CUTS]
tr = keys.join(pl.concat(parts), on=['userId', 'cut'], how='left').sort('i')
print('train rows', tr.height, 'nulls', tr['sp'].null_count(), round(time.time() - t0), 's', flush=True)
O, sp, sf = arrays(tr)

te = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut', 'paid']).join(counts(day_te, END), on='userId', how='left')
print('test rows', te.height, 'nulls', te['sp'].null_count())
O_te, sp_te, sf_te = arrays(te)

# fit set: train users at 11-20, cancel flag = cancel before 11-20 00:00 (the counts stop at the same time)
c20 = counts(day_tr, END).sort('userId')
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
c20 = c20.join(ct, on='userId', how='left')
cancel20 = (c20['ct'].is_not_null() & (c20['ct'] < END)).to_numpy().astype(np.float32)
O20, sp20, sf20 = arrays(c20)
print('fit users', c20.height, 'cancel share %.3f' % cancel20.mean())
# test users as extra (unlabelled) fit rows: same counts as the test rows, one per user
np.savez('scratch/s4/mix_counts.npz', names=np.array(names), bp=bp, bf=bf, hv=hv,
         O=O, sp=sp, sf=sf, uid=tr['userId'].cast(pl.Int64).to_numpy(), cut=tr['cut'].to_numpy(),
         paid=tr['paid'].cast(pl.Float32).to_numpy(),
         O_te=O_te, sp_te=sp_te, sf_te=sf_te, uid_te=te['userId'].cast(pl.Int64).to_numpy(),
         paid_te=te['paid'].cast(pl.Float32).to_numpy(),
         O20=O20, sp20=sp20, sf20=sf20, uid20=c20['userId'].cast(pl.Int64).to_numpy(), cancel20=cancel20,
         ct20=c20['ct'].to_numpy())
print('saved', round(time.time() - t0), 's')

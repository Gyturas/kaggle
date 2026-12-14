# review of the audit agent: re-derive the "chunks" of __index_level_0__ from scratch (no STARTS given),
# check that they are time-sorted blocks, that every real user sits in one block, and compare with the audit's file
import numpy as np
import polars as pl
from datetime import datetime

CUT_MS = int(datetime(2018, 11, 20).timestamp() * 1000)   # local tz may differ, so check against the ts range too
parts = []
for src, f in enumerate(['train.parquet', 'test.parquet']):
    d = (pl.scan_parquet(f).select(pl.col('__index_level_0__').alias('idx'), 'ts', pl.col('userId').cast(pl.Int64).alias('uid'))
         .with_columns(pl.lit(src, dtype=pl.Int8).alias('src')).collect())
    parts.append(d)
d = pl.concat(parts).sort('idx')
del parts
idx = d['idx'].to_numpy()
ts = d['ts'].to_numpy()
print('rows', len(idx), '| idx unique', d['idx'].n_unique() == len(idx), '| idx min/max', idx.min(), idx.max())
print('ts max (utc)', datetime.utcfromtimestamp(ts.max() / 1000), ' ts min', datetime.utcfromtimestamp(ts.min() / 1000))

# 1) gaps in the index
di = np.diff(idx)
g = np.where(di != 1)[0]
print('index gaps (position, size, ts before, ts after):')
for i in g:
    print('   ', idx[i], '->', idx[i + 1], 'missing', di[i] - 1, '|', datetime.utcfromtimestamp(ts[i] / 1000), '->', datetime.utcfromtimestamp(ts[i + 1] / 1000))

# 2) time order: where does ts go backwards?
dt = np.diff(ts)
b = np.where(dt < 0)[0]
print('ts decreases in idx order:', len(b), '| largest jumps back (days):', np.round(np.sort(dt[b])[:6] / 86400000, 2))
big = b[dt[b] < -86400000]
print('jumps back of more than 1 day at idx:', [int(idx[i + 1]) for i in big])
starts = [0] + [int(idx[i + 1]) for i in big]
print('my block starts', starts, ' audit STARTS [0, 19878692, 21111305, 22859862]')
blk = np.searchsorted(np.array(starts), idx, side='right') - 1
d = d.with_columns(pl.Series('blk', blk))
# small backwards steps inside a block (not sorted exactly?)
small = b[dt[b] >= -86400000]
print('small backwards ts steps inside blocks:', len(small), ' max size (s)', (-dt[small].min() / 1000) if len(small) else 0)

# 3) per block: rows, users, ts range, last ts before the gap
print(d.group_by(['blk', 'src']).agg(pl.len().alias('rows'), pl.col('uid').n_unique().alias('users'),
                                      pl.col('ts').min().alias('ts_min'), pl.col('ts').max().alias('ts_max'),
                                      pl.col('idx').min().alias('idx_min'), pl.col('idx').max().alias('idx_max')).sort(['blk', 'src'])
      .with_columns(pl.from_epoch('ts_min', time_unit='ms'), pl.from_epoch('ts_max', time_unit='ms')))

# 4) users in more than one block (the guest pseudo-user 1261737 is expected)
ub = d.group_by('uid').agg(pl.col('blk').n_unique().alias('nb'), pl.col('blk').min().alias('blk'), pl.col('src').min().alias('src'),
                           pl.col('src').max().alias('src_max'), pl.len().alias('rows'))
print('users in >1 block:', ub.filter(pl.col('nb') > 1).select('uid', 'nb', 'rows').rows(), '| users in both files:', ub.filter(pl.col('src') != pl.col('src_max')).height)

# 5) compare with the audit's user -> chunk file
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select(pl.col('userId').cast(pl.Int64).alias('uid'), 'chunk', 'nch')
j = ub.join(uc, on='uid', how='full', coalesce=True)
print('users in my table', ub.height, ' in audit file', uc.height, ' mismatched chunk', j.filter(pl.col('blk') != pl.col('chunk')).height,
      ' missing either side', j.filter(pl.col('blk').is_null() | pl.col('chunk').is_null()).height)

# 6) churn in window by block (train), alive users at 11-20, test share of alive users
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
print('cache_ct_train', ct.schema, ct.height)
ct = ct.select(pl.col('userId').cast(pl.Int64).alias('uid')).unique().with_columns(pl.lit(1).alias('canc'))
ub = ub.filter(pl.col('nb') == 1).join(ct, on='uid', how='left').with_columns(pl.col('canc').fill_null(0))
s = ub.group_by('blk').agg((pl.col('src') == 0).sum().alias('n_train'), (pl.col('src') == 1).sum().alias('n_test'),
                           pl.col('canc').filter(pl.col('src') == 0).mean().alias('churn_in_window'),
                           ((pl.col('src') == 0) & (pl.col('canc') == 0)).sum().alias('train_alive'),
                           pl.col('canc').filter(pl.col('src') == 1).sum().alias('test_cancels')).sort('blk')
s = s.with_columns((pl.col('n_test') / (pl.col('n_test') + pl.col('train_alive'))).alias('test_share_of_alive'))
print(s)
ub.select('uid', 'blk', 'src', 'canc').write_parquet('/private/tmp/claude-501/s/887093804486/scratchpad/review_user_blk.parquet')

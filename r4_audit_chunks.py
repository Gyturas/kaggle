# audit: the raw files keep __index_level_0__ = row number in the organisers' full event table.
# That table is 4 time-sorted blocks ("chunks", probably separate eventsim runs). Map each user to its chunk.
import polars as pl
import numpy as np

# chunk starts found by the gap scan (first idx of each time-sorted block)
STARTS = [0, 19878692, 21111305, 22859862]
CUT_MS = 1542672000000  # 2018-11-20 00:00


def chunk_of(idx):
    return np.searchsorted(np.array(STARTS), idx, side='right') - 1


cols = ['userId', 'ts', 'sessionId', 'page', 'auth', 'level', '__index_level_0__']
tr = pl.read_parquet('train.parquet', columns=cols).with_columns(pl.lit(0).alias('src'))
te = pl.read_parquet('test.parquet', columns=cols).with_columns(pl.lit(1).alias('src'))
u = pl.concat([tr, te])
del tr, te
u = u.with_columns(pl.Series('chunk', chunk_of(u['__index_level_0__'].to_numpy())))

# rows / users per chunk and source
print(u.group_by(['chunk', 'src']).agg(pl.len().alias('rows'), pl.col('userId').n_unique().alias('users'),
                                        pl.col('sessionId').min().alias('sid_min'), pl.col('sessionId').max().alias('sid_max'))
      .sort(['chunk', 'src']))

# does any user appear in two chunks?
uc = u.group_by('userId').agg(pl.col('chunk').n_unique().alias('nch'), pl.col('chunk').min().alias('chunk'),
                               pl.col('src').max().alias('src'), pl.col('src').min().alias('src_min'),
                               (pl.col('page') == 'Cancellation Confirmation').any().alias('churn'),
                               pl.len().alias('rows'))
print('users in >1 chunk:', uc.filter(pl.col('nch') > 1).height, ' users in both files:', uc.filter(pl.col('src') != pl.col('src_min')).height)
print(uc.filter(pl.col('nch') > 1).head())
print(uc.group_by(['chunk', 'src']).agg(pl.len().alias('users'), pl.col('churn').mean().alias('churn_in_window'),
                                         pl.col('rows').mean().alias('rows_per_user')).sort(['chunk', 'src']))
uc.write_parquet('scratch/s4/audit_user_chunk.parquet')

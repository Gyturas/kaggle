# round-5 design skeptic: compact data extracts built from the raw logs (read-only on the raw files)
#   scratch/s5/sk_users.parquet : one row per real user (train + test): block, src, first/last event, cancel time, registration
#   scratch/s5/sk_bins.parquet  : one row per user x 12-hour bin with page counts and the level at the end of the bin
#   scratch/s5/sk_rate.parquet  : rows per block x hour (incl. guest rows) with min/max index, for the index-gap analysis
import numpy as np
import polars as pl
from datetime import datetime

STARTS = np.array([0, 19878692, 21111305, 22859862])
GUEST = '1261737'
T0 = datetime(2018, 10, 1)
COLS = ['userId', 'time', 'page', 'level', 'sessionId', '__index_level_0__', 'registration', 'auth']
lf = pl.concat([pl.scan_parquet('train.parquet').select(COLS).with_columns(te=pl.lit(True).not_()),
                pl.scan_parquet('test.parquet').select(COLS).with_columns(te=pl.lit(True))])
lf = lf.rename({'__index_level_0__': 'idx'}).with_columns(
    bin=((pl.col('time') - pl.lit(T0)).dt.total_seconds() // 43200).cast(pl.Int32),
    hr=((pl.col('time') - pl.lit(T0)).dt.total_seconds() // 3600).cast(pl.Int32),
    block=(pl.when(pl.col('idx') >= STARTS[3]).then(3).when(pl.col('idx') >= STARTS[2]).then(2)
           .when(pl.col('idx') >= STARTS[1]).then(1).otherwise(0)).cast(pl.Int8))

# rows per block x hour (all rows, guests included)
rate = lf.group_by('block', 'hr').agg(n=pl.len(), n_guest=(pl.col('userId') == GUEST).sum(),
                                      imin=pl.col('idx').min(), imax=pl.col('idx').max(),
                                      reg=(pl.col('page') == 'Submit Registration').sum()).collect()
rate.sort('block', 'hr').write_parquet('scratch/s5/sk_rate.parquet')
print('rate', rate.shape, flush=True)

real = lf.filter(pl.col('userId') != GUEST)
P = pl.col('page')
u = real.group_by('userId').agg(
    te=pl.col('te').first(), block=pl.col('block').min(), block_max=pl.col('block').max(),
    idx_min=pl.col('idx').min(), idx_max=pl.col('idx').max(),
    first=pl.col('time').min(), last=pl.col('time').max(), n=pl.len(),
    cancel=pl.col('time').filter(P == 'Cancellation Confirmation').min(),
    cancel_page=pl.col('time').filter(P == 'Cancel').min(),
    reg=pl.col('registration').min(),
    lev_first=pl.col('level').sort_by('time').first(), lev_last=pl.col('level').sort_by('time').last(),
).collect()
assert (u['block'] == u['block_max']).all()
u.write_parquet('scratch/s5/sk_users.parquet')
print('users', u.shape, u['te'].sum(), flush=True)

b = real.group_by('userId', 'bin').agg(
    n=pl.len(), songs=(P == 'NextSong').sum(), tu=(P == 'Thumbs Up').sum(), td=(P == 'Thumbs Down').sum(),
    ad=(P == 'Roll Advert').sum(), dgp=(P == 'Downgrade').sum(), sdg=(P == 'Submit Downgrade').sum(),
    upg=(P == 'Upgrade').sum(), sup=(P == 'Submit Upgrade').sum(), cxp=(P == 'Cancel').sum(),
    cc=(P == 'Cancellation Confirmation').sum(), sett=(P == 'Settings').sum(), err=(P == 'Error').sum(),
    hlp=(P == 'Help').sum(), lo=(P == 'Logout').sum(), home=(P == 'Home').sum(),
    nsess=pl.col('sessionId').n_unique(),
    paid_last=(pl.col('level').sort_by('time').last() == 'paid'),
    paid_first=(pl.col('level').sort_by('time').first() == 'paid'),
    t_first=pl.col('time').min(), t_last=pl.col('time').max(),
).collect()
b = b.sort('userId', 'bin')
b.write_parquet('scratch/s5/sk_bins.parquet')
print('bins', b.shape, flush=True)

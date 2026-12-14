# first appearances per day (users whose first event falls on that day), to check the external total of 22,277 users:
# 22,277 - 22,043 = 234 users should first appear after 11-20 if the data run to about 12-01
import numpy as np
import polars as pl
from datetime import datetime
U = pl.read_parquet('scratch/s5/sk_users.parquet')
U = U.with_columns(fday=pl.col('first').dt.date(), newreg=pl.col('reg') >= datetime(2018, 10, 1))
d = U.group_by('fday').agg(n=pl.len(), new=pl.col('newreg').sum()).sort('fday')
arr = d['n'].to_numpy(); new = d['new'].to_numpy()
print('first appearances per day, last 21 days:', arr[-21:].tolist())
print('   of which registered on/after 10-01:', new[-21:].tolist())
for k in (7, 14, 21):
    print(f'mean last {k} days: {arr[-k:].mean():.1f}/day (new registrations {new[-k:].mean():.1f}/day) -> 10.5-11 days: {10.5 * arr[-k:].mean():.0f}-{11 * arr[-k:].mean():.0f}')
# fit a decaying curve to existing-user first appearances (registered before 10-01) and a constant to new registrations
x = np.arange(len(arr)); old = arr - new
m = x >= 20
sl, ic = np.polyfit(x[m], np.log(np.maximum(old[m], 0.5)), 1)
fut = np.arange(len(arr), len(arr) + 11)
print(f'existing-user first appearances decay {100 * (np.exp(sl) - 1):+.1f}%/day -> next 11 days {np.exp(ic + sl * fut).sum():.0f};'
      f' new registrations at {new[-21:].mean():.1f}/day -> {11 * new[-21:].mean():.0f}')
print('cancels among users first appearing in the last 11 days before their 11th day:',
      U.filter((pl.col('first') >= datetime(2018, 10, 20)) & (pl.col('first') < datetime(2018, 11, 9))).select(
          n=pl.len(), c11=((pl.col('cancel') - pl.col('first')).dt.total_seconds() < 11 * 86400).sum()))

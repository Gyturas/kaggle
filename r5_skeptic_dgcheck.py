# corroborate the external full-dataset counts (22,277 users, 5,003 cancelled, 6,494 downgraded):
# users with a Submit Downgrade before 11-20 + users whose FIRST Submit Downgrade falls in the 11 days after 11-20
import numpy as np
import polars as pl
from datetime import datetime, timedelta
B = pl.read_parquet('scratch/s5/sk_bins.parquet')
T0 = datetime(2018, 10, 1)
first_dg = B.filter(pl.col('sdg') > 0).group_by('userId').agg(fb=pl.col('bin').min())
n_pre = first_dg.height
day = (first_dg['fb'].to_numpy() // 2)
per_day = np.bincount(day, minlength=50)
print(f'users with a Submit Downgrade before 11-20: {n_pre}')
print('first-time downgraders per day, last 21 days:', per_day[-21:].tolist())
for k in (7, 14, 21):
    print(f'  mean last {k} days {per_day[-k:].mean():.1f}/day -> 10.5-11 days after 11-20: {10.5 * per_day[-k:].mean():.0f}-{11 * per_day[-k:].mean():.0f}'
          f' -> total {n_pre + 10.5 * per_day[-k:].mean():.0f}-{n_pre + 11 * per_day[-k:].mean():.0f} (external: 6,494)')
cx = pl.read_parquet('scratch/s5/sk_users.parquet')
print('cancellers before 11-20:', cx['cancel'].is_not_null().sum(), '-> external 5,003 implies', 5003 - cx['cancel'].is_not_null().sum(), 'after 11-20')

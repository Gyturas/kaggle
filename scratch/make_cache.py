import time
import polars as pl
from feats import load, churn_times, daily, sess_parts, static
# cache the per-user-day and per-session tables so experiments do not need to re-read the raw logs
t0 = time.time()
for name in ['train', 'test']:
    d = load(f'{name}.parquet')
    if name == 'test':
        d = d.filter(pl.col('userId') != '1261737')
    daily(d).write_parquet(f'scratch/cache_day_{name}.parquet')
    sess_parts(d).write_parquet(f'scratch/cache_sp_{name}.parquet')
    static(d).write_parquet(f'scratch/cache_static_{name}.parquet')
    print(name, 'done', round(time.time() - t0), 's', flush=True)
churn_times('train.parquet').write_parquet('scratch/cache_ct_train.parquet')
print('all done', round(time.time() - t0), 's')

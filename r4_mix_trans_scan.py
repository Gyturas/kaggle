import time
import polars as pl
import feats

# Per user-day transition counts from the raw logs: previous page in the same session -> page, by level of the page.
# Logged-in rows only, Cancel / Cancellation Confirmation dropped (the test has none), guest user 1261737 dropped.
# Users are processed in 4 chunks (userId % 4) to keep memory low.
# Output: scratch/s4/mix_trans_{train,test}.parquet with columns userId (Int64), date, prev, p, paid, n
t0 = time.time()
for name in ['test', 'train']:
    parts = []
    for ch in range(4):
        d = pl.scan_parquet(f'{name}.parquet').select('userId', 'time', 'page', 'level', 'sessionId', 'auth', 'itemInSession')
        d = d.filter(pl.col('auth') == 'Logged In', ~pl.col('page').is_in(['Cancel', 'Cancellation Confirmation']),
                     pl.col('userId') != '1261737')
        d = d.with_columns(pl.col('userId').cast(pl.Int64)).filter(pl.col('userId') % 4 == ch)
        d = d.select('userId', 'sessionId', 'time', 'itemInSession',
                     pl.col('page').replace_strict(feats.pages, default='other').alias('p'),
                     (pl.col('level') == 'paid').alias('paid')).collect()
        d = d.sort('userId', 'sessionId', 'time', 'itemInSession')
        d = d.with_columns(pl.col('p').shift(1).over('userId', 'sessionId').fill_null('start').alias('prev'),
                           pl.col('time').dt.date().alias('date'))
        t = d.group_by('userId', 'date', 'prev', 'p', 'paid').agg(pl.len().alias('n'))
        parts.append(t)
        print(name, 'chunk', ch, 'rows', d.height, 'pairs', t.height, round(time.time() - t0), 's', flush=True)
        del d
    out = pl.concat(parts)
    out.write_parquet(f'scratch/s4/mix_trans_{name}.parquet')
    print(name, out.height, round(time.time() - t0), 's', flush=True)

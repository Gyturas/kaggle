# are pre-11-20 cancellers hidden in the test (cancel rows removed)?  A hidden canceller's last row would be the page
# that precedes 'Cancel' in eventsim.  Compare the last page of test users with that of train users alive at 11-20.
import polars as pl
from datetime import datetime
GUEST = '1261737'
cols = ['userId', 'time', 'page', '__index_level_0__']
tr = pl.scan_parquet('train.parquet').select(cols)
te = pl.scan_parquet('test.parquet').select(cols).filter(pl.col('userId') != GUEST)
# page right before 'Cancel' for train cancellers
w = tr.sort('userId', 'time', '__index_level_0__').with_columns(prev=pl.col('page').shift(1).over('userId'))
before = w.filter(pl.col('page') == 'Cancel').group_by('prev').len().sort('len', descending=True).collect()
print('page before Cancel (train cancellers):'); print(before.head(8))
def lastpage(lf):
    return lf.sort('userId', 'time', '__index_level_0__').group_by('userId').agg(last_page=pl.col('page').last(), t=pl.col('time').max()).collect()
lt = lastpage(tr)
alive = pl.read_parquet('scratch/s5/sk_users.parquet').filter(~pl.col('te') & pl.col('cancel').is_null()).select('userId')
lt = lt.join(alive, on='userId')
le = lastpage(te)
for nm, d in [('train alive', lt), ('test', le)]:
    d = d.with_columns(rec=(datetime(2018, 11, 20) - pl.col('t')).dt.total_seconds() / 86400)
    g = d.group_by('last_page').agg(n=pl.len()).with_columns(share=pl.col('n') / d.height).sort('n', descending=True)
    print(nm, d.height); print(g.head(10))
    for p in ['Downgrade', 'Settings', 'Roll Advert', 'Thumbs Down', 'Save Settings']:
        dd = d.filter(pl.col('last_page') == p)
        print(f'   last page {p:12s}: share {dd.height / d.height:.4f}, of them recency > 1 day {dd.filter(pl.col("rec") > 1).height}')

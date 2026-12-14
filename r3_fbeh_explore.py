import numpy as np
import polars as pl

# quick look at page transitions: what leads to Cancel, and which transitions differ for churners
PAGES = ['song', 'up', 'down', 'playlist', 'friend', 'ad', 'home', 'logout', 'downgrade', 'upgrade', 'settings',
         'save', 'help', 'about', 'error', 'sub_up', 'sub_down', 'cancel', 'confirm']
pl.Config.set_tbl_rows(60)
d = pl.read_parquet('scratch/s3/fbeh_ev_train.parquet')
ct = pl.read_parquet('scratch/cache_ct_train.parquet').with_columns(pl.col('userId').cast(pl.Int32).alias('uid'))
d = d.with_columns(pl.col('uid').is_in(ct['uid'].implode()).alias('churner'))
same = (pl.col('uid').shift(-1) == pl.col('uid')) & (pl.col('sid').shift(-1) == pl.col('sid'))
d = d.with_columns(pl.when(same).then(pl.col('pc').shift(-1)).otherwise(-1).alias('nx'))
# what precedes cancel
prev = d.filter(pl.col('nx') == 17).group_by('pc', 'paid').agg(pl.len()).sort('len', descending=True)
vis = d.group_by('pc', 'paid').agg(pl.len().alias('visits'))
prev = prev.join(vis, on=['pc', 'paid']).with_columns((pl.col('len') / pl.col('visits')).alias('p_cancel'))
print(prev.with_columns(pl.col('pc').map_elements(lambda i: PAGES[i], return_dtype=pl.String).alias('page')))
# transitions out of risk pages, churners vs not (exclude the cancel step itself)
for src in [8, 5, 10, 2, 9, 12, 14, 13, 6]:
    t = d.filter(pl.col('pc') == src, pl.col('nx') != 17).group_by('churner', 'paid', 'nx').agg(pl.len())
    t = t.with_columns((pl.col('len') / pl.col('len').sum().over('churner', 'paid')).round(3).alias('share'))
    t = t.with_columns(pl.col('nx').map_elements(lambda i: PAGES[i] if i >= 0 else 'END', return_dtype=pl.String).alias('to'))
    w = t.pivot(on=['churner', 'paid'], index='to', values='share').sort('to')
    print('FROM', PAGES[src]); print(w)

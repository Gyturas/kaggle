# review of the audit agent: how many days of rows were removed after 11-20 in each block (index gap / recent daily rows)
import numpy as np
import polars as pl

STARTS = [0, 19878692, 21111305, 22859862]
GAP = {0: 3407886, 1: 113289, 2: 247654, 3: 26259199 - 25661644}   # block 3: only if the source table has 26,259,199 rows
d = pl.concat([pl.scan_parquet(f).select('ts', '__index_level_0__').collect() for f in ['train.parquet', 'test.parquet']])
blk = np.searchsorted(np.array(STARTS), d['__index_level_0__'].to_numpy(), side='right') - 1
day = (d['ts'].to_numpy() // 1000 - 1538352000) // 86400   # 0 = 10-01 (UTC)
for b in range(4):
    x = np.bincount(day[(blk == b) & (day < 50)], minlength=50)
    last7, prev7 = x[43:50].mean(), x[36:43].mean()
    print(f'block {b}: rows/day last week {last7:.0f}, week before {prev7:.0f} | removed rows {GAP[b]} -> {GAP[b] / last7:.1f} days at last-week volume')

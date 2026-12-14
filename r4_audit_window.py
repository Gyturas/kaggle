# audit: how long did the simulation run after 11-20? The index gaps give the number of removed rows per chunk
# (chunks 0-2; chunk 3's removed rows sit after the last index and cannot be counted).
import numpy as np
import polars as pl

STARTS = [0, 19878692, 21111305, 22859862]
POST = {0: 3407886, 1: 113289, 2: 247654}   # gap sizes found by the gap scan
a = []
for f in ['train.parquet', 'test.parquet']:
    d = pl.read_parquet(f, columns=['ts', '__index_level_0__'])
    a.append(d)
d = pl.concat(a)
del a
d = d.with_columns(pl.Series('chunk', np.searchsorted(np.array(STARTS), d['__index_level_0__'].to_numpy(), side='right') - 1),
                   ((pl.col('ts') // 1000 - 1538352000) // 86400).alias('day'))
cnt = d.group_by(['chunk', 'day']).len().sort(['chunk', 'day'])
for c in range(4):
    x = cnt.filter(pl.col('chunk') == c)['len'].to_numpy()
    # day 0 = Mon 10-01; 11-20 = day 50 (Tue). Forecast each later day by the mean of the same weekday in the last 2 weeks,
    # times a weekly trend factor estimated from the last 4 weeks
    wk = np.array([x[i:i + 7].sum() for i in range(22, 50, 7)])   # weeks starting day 22, 29, 36, 43
    trend = (wk[-1] / wk[0]) ** (1 / 3)
    per = {}
    for dd in range(50, 75):
        same = [x[dd - 7 * j] for j in (1, 2) if dd - 7 * j < 50]
        if len(same) < 2:   # use the latest forecasts for days past 2 weeks
            same = [per[dd - 7] / trend, per[dd - 7] / trend] if dd - 7 >= 50 else same
        base = np.mean(same)
        per[dd] = base * trend ** ((dd - 49) / 7 + 0.5)
    cum = np.cumsum([per[dd] for dd in range(50, 75)])
    print(f'chunk {c}: last 4 weeks rows {wk.tolist()}, weekly trend x{trend:.3f}, day-49 rows {x[49]}')
    if c in POST:
        w = np.searchsorted(cum, POST[c])
        print(f'   removed rows after 11-20: {POST[c]}; forecast cumulative rows at W=7/11/14 days: '
              f'{int(cum[6])} / {int(cum[10])} / {int(cum[13])} -> matches about W = {w + (POST[c] - (cum[w - 1] if w else 0)) / per[50 + w]:.1f} days')

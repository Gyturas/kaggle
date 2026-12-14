# index-gap analysis: are there holes inside each block before 11-20, and how many days does each post-11-20 gap hold?
import numpy as np
import polars as pl
from datetime import datetime, timedelta

STARTS = [0, 19878692, 21111305, 22859862]
r = pl.read_parquet('scratch/s5/sk_rate.parquet')
T0 = datetime(2018, 10, 1)
nxt = STARTS[1:] + [None]
for b in range(4):
    d = r.filter(pl.col('block') == b).sort('hr')
    n, imin, imax = d['n'].sum(), d['imin'].min(), d['imax'].max()
    span = imax - imin + 1
    gap = (nxt[b] - imax - 1) if nxt[b] is not None else None
    hr = d['hr'].to_numpy(); cnt = d['n'].to_numpy()
    print(f'block {b}: rows {n:,} idx {imin:,}..{imax:,} span {span:,} holes {span - n:,} | first {T0 + timedelta(hours=int(hr.min()))} last {T0 + timedelta(hours=int(hr.max()))}'
          f' | gap after 11-20: {gap if gap is None else f"{gap:,}"}')
    # rows per day over the last 3 weeks
    day = hr // 24
    per_day = np.bincount(day, weights=cnt, minlength=50)
    print('   rows/day 10-01..11-19 every 5 days: ' + ' '.join(f'{int(x):,}' for x in per_day[::5]))
    last7 = per_day[43:50].mean(); last3 = per_day[47:50].mean()
    # weekly cycle: mean by weekday over the last 3 weeks
    if gap is not None:
        print(f'   last-7-day mean {last7:,.0f}/day, last-3 {last3:,.0f}/day -> gap = {gap / last7:.1f} days at the last-7 rate, {gap / last3:.1f} at last-3')
    # trend: fit a line to log rows/day over 10-20..11-19
    x = np.arange(19, 50); yv = np.log(per_day[19:50])
    sl, ic = np.polyfit(x, yv, 1)
    print(f'   log-linear trend over 10-20..11-19: {100 * (np.exp(sl) - 1):+.2f}% per day')
    if gap is not None:
        # days D such that the integral of exp(ic + sl*t) from 50 to 50+D equals the gap
        f = lambda D: np.sum(np.exp(ic + sl * (50 + np.arange(0, D, 0.01) + 0.005)) * 0.01)
        lo, hi = 0.0, 40.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < gap else (lo, mid)
        print(f'   with the trend extrapolated: gap = {lo:.2f} days -> ends {T0 + timedelta(days=50 + lo)}')
# within-block holes in index (rows removed before 11-20?)

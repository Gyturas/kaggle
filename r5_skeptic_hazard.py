# hazards over time by block: 11-day cancel / submit-downgrade / active rates among users alive at each cut,
# and the expected number of post-11-20 cancellers under several extrapolations
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from r5_skeptic_lib import snapshot, U

NOW = snapshot(datetime(2018, 11, 20))
nowN = NOW.group_by('block').agg(N=pl.len(), te=pl.col('te').sum()).sort('block')
print(nowN)
cuts = [datetime(2018, 10, 8) + timedelta(days=3 * i) for i in range(11)] + [datetime(2018, 11, 9)]
W = 11
rows = []
for c in cuts:
    e = snapshot(c, pre_days=(11,), post_days=W)
    g = e.group_by('block').agg(N=pl.len(), C=(pl.col('cc_f') > 0).sum(), D=((pl.col('sdg_f') > 0) & (pl.col('cc_f') == 0)).sum(),
                                act=(pl.col('n_f') > 0).mean(), paid=pl.col('paid').mean()).sort('block')
    for r in g.iter_rows(named=True):
        rows.append({'cut': c, **r})
h = pl.DataFrame(rows).with_columns(hC=pl.col('C') / pl.col('N'), hD=pl.col('D') / pl.col('N'))
with pl.Config(tbl_rows=60):
    print(h.pivot(on='block', index='cut', values='hC'))
    print(h.pivot(on='block', index='cut', values='hD'))
    print(h.pivot(on='block', index='cut', values='N'))
# extrapolate the 11-day cancel rate per block to the 11-20 cut (log-linear in time over the cuts >= 10-20)
tot = {}
for b in range(4):
    d = h.filter((pl.col('block') == b) & (pl.col('cut') >= datetime(2018, 10, 20)))
    t = np.array([(x - datetime(2018, 11, 20)).days for x in d['cut'].to_list()], float)
    y = d['hC'].to_numpy()
    sl, ic = np.polyfit(t, np.log(y), 1)
    last = h.filter((pl.col('block') == b) & (pl.col('cut') == datetime(2018, 11, 9)))['hC'][0]
    Nb = nowN.filter(pl.col('block') == b)['N'][0]
    tot[b] = (Nb * last, Nb * np.exp(ic), Nb * y.mean())
    print(f'block {b}: N(11-20) {Nb} | 11-day cancel rate at 11-09 {last:.4f}, trend {100 * (np.exp(sl) - 1):+.2f}%/day -> 11-20 {np.exp(ic):.4f}'
          f' | expected cancellers in 11 days: at 11-09 rate {Nb * last:.0f}, trend {Nb * np.exp(ic):.0f}, mean 10-20..11-09 {Nb * y.mean():.0f}')
s = np.array(list(tot.values())).sum(0)
print(f'total expected post-11-20 cancellers in 11 days: at 11-09 rates {s[0]:.0f}, trend-extrapolated {s[1]:.0f}, mean of recent cuts {s[2]:.0f}')
print(f'-> pi if every one of them is in the test (2903 users): {s[0] / 2903:.3f} / {s[1] / 2903:.3f} / {s[2] / 2903:.3f}')
# daily cancellations by block, last 3 weeks
cx = U.filter(pl.col('cancel').is_not_null()).with_columns(day=pl.col('cancel').dt.date())
dd = cx.group_by('block', 'day').len().sort('day')
with pl.Config(tbl_rows=60):
    print(dd.filter(pl.col('day') >= datetime(2018, 10, 25).date()).pivot(on='block', index='day', values='len').sort('day'))

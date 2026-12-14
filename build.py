import time
import polars as pl
from datetime import datetime, timedelta
from feats import load, churn_times, daily, sess_parts, static, make_feats, labels, base_rates, fit_mix, add_llr

t0 = time.time()
d = load('train.parquet')
day = daily(d)
sp = sess_parts(d)
st = static(d)
ct = churn_times('train.parquet')
base = base_rates(day)
print({k: (round(v[0], 4), round(v[1], 4)) for k, v in base.items()})
full = make_feats(day, sp, st, datetime(2018, 11, 20), base)
mix = fit_mix(full, base)
for k, v in mix.items():
    print(k, v[0], 'pi %.3f' % v[1], 'r0', v[2].round(3), 'r1', v[3].round(3))
print('prep train', round(time.time() - t0), 's', day.shape, sp.shape)

end = datetime(2018, 11, 20)
cuts = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(0, 37)]  # Oct 8 .. Nov 13
parts = []
for T in cuts:
    f = add_llr(make_feats(day, sp, st, T, base), base, mix)
    lab = None
    for W in [7, 10, 14]:
        if T + timedelta(days=W) > end:
            continue
        l = labels(day, ct, T, W).rename({'y': f'y{W}'})
        lab = l if lab is None else lab.join(l, on='userId', how='full', coalesce=True)
    f = f.join(lab, on='userId', how='inner')
    f = f.with_columns(pl.lit(T).alias('cut'))
    parts.append(f)
    if T.day % 5 == 0: print(T.date(), f.height, {c: (f[c].sum(), f[c].count()) for c in f.columns if c.startswith('y')}, round(time.time() - t0), 's')

tr = pl.concat(parts, how='diagonal_relaxed')
tr.write_parquet('train_feats.parquet')

d = load('test.parquet')
d = d.filter(pl.col('userId') != '1261737')
day = daily(d)
sp = sess_parts(d)
st = static(d)
te = add_llr(make_feats(day, sp, st, end, base), base, mix).with_columns(pl.lit(end).alias('cut'))
te.write_parquet('test_feats.parquet')
print('done', tr.shape, te.shape, round(time.time() - t0), 's')

import time
import polars as pl
from datetime import datetime, timedelta
from feats import load, churn_times, daily, sess_parts, static, make_feats, base_rates, fit_mix, add_llr

# all users still subscribed at the cut (no activity filter), labels for several window lengths
t0 = time.time()
d = load('train.parquet')
day = daily(d)
sp = sess_parts(d)
st = static(d)
ct = churn_times('train.parquet')
base = base_rates(day)
mix = fit_mix(make_feats(day, sp, st, datetime(2018, 11, 20), base), base)

end = datetime(2018, 11, 20)
cuts = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(0, 37)]
parts = []
for T in cuts:
    f = add_llr(make_feats(day, sp, st, T, base), base, mix)
    f = f.join(ct, on='userId', how='left').filter(pl.col('ct').is_null() | (pl.col('ct') >= T))
    lab = []
    for W in [7, 14, 21, 28]:
        if T + timedelta(days=W) <= end:
            lab.append((pl.col('ct').is_not_null() & (pl.col('ct') < T + timedelta(days=W))).cast(pl.Int8).alias(f'y{W}'))
        else:
            lab.append(pl.lit(None, dtype=pl.Int8).alias(f'y{W}'))
    for A in [7, 14]:
        act = day.filter(pl.col('date') >= T.date(), pl.col('date') < (T + timedelta(days=A)).date()).select('userId').unique()
        f = f.with_columns(pl.col('userId').is_in(act['userId'].implode()).cast(pl.Int8).alias(f'a{A}'))
    f = f.with_columns(lab).drop('ct').with_columns(pl.lit(T).alias('cut'))
    parts.append(f)
tr = pl.concat(parts, how='diagonal_relaxed')
tr.write_parquet('train_feats_s1.parquet')
print('done', tr.shape, round(time.time() - t0), 's')
print(tr.group_by('cut').agg(pl.len(), pl.col('y7').mean(), pl.col('y14').mean(), pl.col('y21').mean(), pl.col('y28').mean(), pl.col('a7').mean()).sort('cut').head(3))

# audit: which label/design explains the test composition? Compare cancel-only vs cancel-or-downgrade labels
# using two things the test shows us: users per chunk and paid share (level at the last event before 11-20).
import numpy as np
import polars as pl
from datetime import datetime, date

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').filter(pl.col('userId') != '1261737')
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down', 'lev_last'])
dayt = pl.read_parquet('scratch/cache_day_test.parquet', columns=['userId', 'date', 'lev_last'])
print('cancellations in the 11 days before 11-20 (all of them are train users):',
      ct.filter(pl.col('ct') >= datetime(2018, 11, 9)).height, '| in 11 days from 10-29:',
      ct.filter((pl.col('ct') >= datetime(2018, 10, 29)) & (pl.col('ct') < datetime(2018, 11, 9))).height)
print('users with Submit Downgrade in the 11 days before 11-20:',
      day.filter((pl.col('date') >= date(2018, 11, 9)) & (pl.col('c_sub_down') > 0))['userId'].n_unique())

# reference population: train users alive at 11-09 (+ level then), outcomes in [11-09, 11-20)
lev0 = day.filter(pl.col('date') < date(2018, 11, 9)).sort('date').group_by('userId').agg(pl.col('lev_last').last().alias('lev'))
alive = lev0.join(ct, on='userId', how='left').filter(pl.col('ct').is_null() | (pl.col('ct') >= datetime(2018, 11, 9)))
canc = ct.filter(pl.col('ct') >= datetime(2018, 11, 9)).select('userId').with_columns(pl.lit(1).alias('canc'))
dn = day.filter((pl.col('date') >= date(2018, 11, 9)) & (pl.col('c_sub_down') > 0)).select('userId').unique().with_columns(pl.lit(1).alias('dn'))
a = alive.join(canc, on='userId', how='left').join(dn, on='userId', how='left').fill_null(0).join(uc.select('userId', 'chunk'), on='userId')
a = a.with_columns(pl.max_horizontal('canc', 'dn').alias('either'), (pl.col('lev') == 1).cast(pl.Int32).alias('paid'))

# test: level at the last event before 11-20, and chunk
levt = dayt.sort('date').group_by('userId').agg(pl.col('lev_last').last().alias('lev'))
t = uc.filter(pl.col('src') == 1).select('userId', 'chunk').join(levt, on='userId', how='left')
t_paid = (t['lev'] == 1).mean()
T = np.array([t.filter(pl.col('chunk') == c).height for c in range(4)])
R = np.array([uc.filter((pl.col('chunk') == c) & (pl.col('src') == 0) & ~pl.col('churn')).height for c in range(4)])
N = T + R
# train survivors' level at 11-20
levr = day.sort('date').group_by('userId').agg(pl.col('lev_last').last().alias('lev'))
surv = uc.filter((pl.col('src') == 0) & ~pl.col('churn')).join(levr, on='userId', how='left')
print(f'paid share: test {t_paid:.3f} | train survivors at 11-20 {(surv['lev'] == 1).mean():.3f} | train alive at 11-09 {a["paid"].mean():.3f}')
print('test paid share by chunk', [round((t.filter(pl.col('chunk') == c)['lev'] == 1).mean(), 3) for c in range(4)],
      ' survivors', [round((surv.filter(pl.col('chunk') == c)['lev'] == 1).mean(), 3) for c in range(4)])

for lab in ('canc', 'dn', 'either'):
    f = np.array([a.filter(pl.col('chunk') == c)[lab].mean() for c in range(4)])
    pp = a.filter(pl.col(lab) == 1)['paid'].mean()
    pn = a.filter(pl.col(lab) == 0)['paid'].mean()
    # label-based sampling: T_c = s0 N_c (1 - f_c) + s1 N_c f_c
    Xd = np.column_stack([N * (1 - f), N * f])
    w = 1 / np.sqrt(T)
    (s0, s1), *_ = np.linalg.lstsq(Xd * w[:, None], T * w, rcond=None)
    pred = Xd @ np.array([s0, s1])
    chi2 = (((T - pred) ** 2) / pred).sum()
    pi = (s1 * N * f).sum() / T.sum()
    # paid share of the test implied by that pi (positives / negatives keep their paid shares)
    print(f'label {lab:6s}: 11-day rate by chunk {np.round(f, 4)} | paid share pos {pp:.3f} neg {pn:.3f} | chunk-count fit s0 {s0:.3f} '
          f's1 {s1:.3f} chi2 {chi2:.1f} -> pi {pi:.3f}, implied test paid share {pi * pp + (1 - pi) * pn:.3f} (obs {t_paid:.3f})')
    for p_ in (0.25, 0.30, 0.40, 0.45):
        print(f'      if pi = {p_:.2f}: test paid share {p_ * pp + (1 - p_) * pn:.3f}')

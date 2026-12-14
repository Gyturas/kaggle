# audit: churner-like share of the test by level (free / paid at 11-20) from a score-mixture fit, against the number of
# cancellations that can happen in 11 days (free users cannot downgrade, so a free-user excess cannot be downgrades)
import numpy as np
import polars as pl
from datetime import datetime, date
from scipy.optimize import minimize_scalar
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
oof = np.load('scratch/s3/audit_lr30_l4chxp_oof.npy')
pt = np.load('scratch/s3/audit_lr30_l4chxp_te.npy')
pd_, pdt = tr['paid'].to_numpy(), te['paid'].to_numpy()
for pop in ('S1', 'S3'):
    m = k.ev & k.pop(pop)
    out = []
    for lv in (0, 1):
        mc, tc = m & (pd_ == lv), pdt == lv
        edges = np.quantile(oof[mc], np.linspace(0, 1, 21))
        edges[0], edges[-1] = -np.inf, np.inf
        f1 = np.histogram(oof[mc & (k.y14 == 1)], edges)[0] + 0.5
        f0 = np.histogram(oof[mc & (k.y14 == 0)], edges)[0] + 0.5
        f1, f0 = f1 / f1.sum(), f0 / f0.sum()
        nt = np.histogram(pt[tc], edges)[0]
        r = minimize_scalar(lambda p: -(nt * np.log(p * f1 + (1 - p) * f0)).sum(), bounds=(0.001, 0.999), method='bounded')
        out.append((['free', 'paid'][lv], int(tc.sum()), round(r.x, 3), int(round(r.x * tc.sum()))))
    print(pop, 'test users / churner-like share / count by level:', out)
# cancellations in the 11 days before 11-20 by level on the cancel day (all train users)
ct = pl.read_parquet('scratch/cache_ct_train.parquet').with_columns(pl.col('ct').cast(pl.Date).alias('date'))
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'lev_last'])
c = ct.filter(pl.col('ct') >= datetime(2018, 11, 9)).join(day, on=['userId', 'date'], how='left')
print('cancellations [11-09, 11-20) by level on the cancel day (1 = paid):', c.group_by('lev_last').len().sort('lev_last').rows())

# audit: is the test-user count per chunk consistent with label-based sampling (churners at rate s1, others at s0)?
import numpy as np
import polars as pl
from datetime import datetime

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet')
uc = uc.filter(pl.col('userId') != '1261737')
T = np.array([uc.filter((pl.col('chunk') == c) & (pl.col('src') == 1)).height for c in range(4)])
R = np.array([uc.filter((pl.col('chunk') == c) & (pl.col('src') == 0) & ~pl.col('churn')).height for c in range(4)])
Ntr = np.array([uc.filter((pl.col('chunk') == c) & (pl.col('src') == 0)).height for c in range(4)])
N = T + R
print('test users', T, ' train users alive at 11-20', R, ' alive total', N, ' test/alive', np.round(T / N, 3))

# natural churn rates of alive users near the end of train, by chunk (S1 = all still subscribed at the cut)
meta = pl.read_parquet('scratch/s3/models_meta.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14'])
meta = meta.join(uc.select('userId', 'chunk'), on='userId', how='left')
for cut, lab in [(datetime(2018, 11, 6), 'y14'), (datetime(2018, 11, 13), 'y7'), (datetime(2018, 10, 30), 'y21')]:
    pass
cc = meta.filter(pl.col('cut') == datetime(2018, 11, 6))
f14 = np.array([cc.filter(pl.col('chunk') == c)['y14'].cast(pl.Float64).mean() for c in range(4)])
act = np.array([cc.filter((pl.col('chunk') == c) & (pl.col('y14') == 0))['a14'].cast(pl.Float64).mean() for c in range(4)])
cc7 = meta.filter(pl.col('cut') == datetime(2018, 11, 13))
f7 = np.array([cc7.filter(pl.col('chunk') == c)['y7'].cast(pl.Float64).mean() for c in range(4)])
print('cut 11-06 y14 by chunk', np.round(f14, 4), ' a14 of non-churners', np.round(act, 3), ' | cut 11-13 y7', np.round(f7, 4))

for name, f, a in [('S1 W14', f14, np.ones(4)), ('S3 W14', f14, act), ('S1 W~11 (0.8*f14)', 0.8 * f14, np.ones(4))]:
    # T_c = s0 * N_c * (1 - f_c) * a_c + s1 * N_c * f_c   (least squares, weights 1/T)
    Xd = np.column_stack([N * (1 - f) * a, N * f])
    w = 1 / np.sqrt(T)
    (s0, s1), *_ = np.linalg.lstsq(Xd * w[:, None], T * w, rcond=None)
    pred = Xd @ np.array([s0, s1])
    pi_c = s1 * N * f / pred
    pi = (s1 * N * f).sum() / T.sum()
    print(f'{name}: s0 {s0:.3f} s1 {s1:.3f} | pred T {np.round(pred)} obs {T} | z {np.round((T - pred) / np.sqrt(pred), 1)} '
          f'| churner share by chunk {np.round(pi_c, 3)} overall {pi:.3f}')

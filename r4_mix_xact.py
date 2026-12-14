import numpy as np
import polars as pl
from r4_mix_lib import *

# With the sessionId-band classes the class is nearly known, so test class-specific activity slopes:
# LR top-30 + sid3 group + pp_mixsid3_c x standardized log(sessions per day), c = 1..3
ft = pl.read_parquet('scratch/s4/mix_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST)
fte = pl.read_parquet('scratch/s4/mix_feats_test.parquet')
fn = [c for c in ft.columns if c.startswith(('pp_mixsid3', 'llr_mixsid3'))]
F, Ft = ft.select(fn).to_numpy().astype(np.float64), fte.select(fn).to_numpy().astype(np.float64)
j = rank30.index('sess_per_day')
la, lat = np.log1p(np.nan_to_num(Xb[:, j])), np.log1p(np.nan_to_num(Xbt[:, j]))
mu, sd = la.mean(), la.std()
la, lat = (la - mu) / sd, (lat - mu) / sd
X = np.column_stack([F] + [ft[f'pp_mixsid3_{c}'].to_numpy() * la for c in (1, 2, 3)])
Xt = np.column_stack([Ft] + [fte[f'pp_mixsid3_{c}'].to_numpy() * lat for c in (1, 2, 3)])
names_x = fn + [f'pp_mixsid3xa_{c}' for c in (1, 2, 3)]
oof, pt, met = lr_cv(lambda f: (X, Xt), names_x, 'lr30 + mixsid3 + class x activity')
boot(oof, ref=np.load('scratch/s3/mixsid3k4_oof.npy'), label='vs mixsid3k4')
s3kit.save('mixsid3xa', oof, pt, met)

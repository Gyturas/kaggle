import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
import s3kit

# incremental value check: AUC of each new feature for y14 INSIDE bins of the base blend score
# (S3 rows of the 7 eval cuts, 10 score bins per cut); 0.5 = no information beyond the blend
tr, te, _ = s3kit.load(feats=[])
k = s3kit.Kit(tr)
rb = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))
f = pl.scan_parquet('scratch/s3/fbeh_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST).collect()
m = k.ev & k.s3
grp = np.floor(rb * 10).astype(int) * 100 + np.searchsorted(k.ev_cuts, k.cut).clip(0, 99)
y = k.y14
out = []
for c in [c for c in f.columns if c.startswith('b_')]:
    x = f[c].cast(pl.Float64).to_numpy()
    num, den = 0.0, 0.0
    for g in np.unique(grp[m]):
        mm = m & (grp == g) & ~np.isnan(x)
        if y[mm].min() == y[mm].max() or np.nanstd(x[mm]) == 0:
            continue
        w = y[mm].sum() * (1 - y[mm]).sum()
        num += roc_auc_score(y[mm], x[mm]) * w
        den += w
    raw = roc_auc_score(y[m & ~np.isnan(x)], x[m & ~np.isnan(x)])
    out.append((c, num / den, raw))
out.sort(key=lambda t: -abs(t[1] - 0.5))
print(f'{"feature":24s} within-bin AUC   raw AUC')
for c, a, r in out:
    print(f'{c:24s} {a:.4f}          {r:.4f}')

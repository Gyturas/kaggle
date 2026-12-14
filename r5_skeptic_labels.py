# 10.5- and 11-day labels for the s3kit rows (eval cuts 10-31 .. 11-06): y = cancels in [cut, cut + W), a = any event in it.
# writes scratch/s5/sk_labels_w.npz with arrays aligned to s3kit.load() rows (NaN outside the eval cuts)
import numpy as np
import polars as pl
import s3kit
from r5_skeptic_lib import hbin
from datetime import datetime

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
U = pl.read_parquet('scratch/s5/sk_users.parquet').select('userId', 'cancel')
B = pl.read_parquet('scratch/s5/sk_bins.parquet', columns=['userId', 'bin'])
keys = tr.select('userId', 'cut').with_row_index('r').join(U, on='userId', how='left')
out = {}
for W in (7.0, 10.5, 11.0, 14.0):
    y = np.full(k.n, np.nan); a = np.full(k.n, np.nan)
    for c in k.ev_cuts:
        cd = datetime.fromisoformat(str(c.astype('datetime64[s]')))
        rows = keys.filter(pl.col('cut') == cd)
        cb = hbin(cd); nb = int(round(2 * W))
        act = B.filter((pl.col('bin') >= cb) & (pl.col('bin') < cb + nb))['userId'].unique()
        r = rows['r'].to_numpy()
        canc = rows['cancel'].to_numpy()
        lim = np.datetime64(cd) + np.timedelta64(int(W * 24 * 3600), 's')
        yy = (~np.isnat(canc)) & (canc >= np.datetime64(cd)) & (canc < lim)
        y[r] = yy.astype(float)
        a[r] = rows['userId'].is_in(act.implode()).to_numpy().astype(float)
    out[f'y{W}'] = y; out[f'a{W}'] = a
    m = k.ev
    print(f'W {W}: y mean {np.nanmean(y[m]):.4f} a mean {np.nanmean(a[m]):.4f}', flush=True)
# sanity: W = 14 must equal the kit's y14 / a14 on the eval rows
m = k.ev
print('y14 agrees with kit:', np.mean(out['y14.0'][m] == k.y14[m]), '| a14 agrees:', np.mean(out['a14.0'][m] == k.a14[m].astype(float)),
      '| y7 agrees:', np.mean(out['y7.0'][m] == k.y7[m]), '| a7 agrees:', np.mean(out['a7.0'][m] == k.a7[m].astype(float)))
np.savez('scratch/s5/sk_labels_w.npz', **out)

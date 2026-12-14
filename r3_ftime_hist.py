import json, time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from sklearn.linear_model import LogisticRegression
import feats, s3kit

# History length check. Test features use 50 days of history, the training cuts 7-43 days (mean ~25),
# and count / llr / z features grow with history. Analog inside train: fit LR top-30 on cuts 10-08..10-24
# (7-23 days of history), then score the eval cuts 10-31..11-06 (30-36 days) with
#   (i) the normal features, or (ii) features rebuilt from only the last D days (closer to the training cuts).
t0 = time.time()
names = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=names)
k = s3kit.Kit(tr)
X = np.column_stack([tr[c].cast(pl.Float64).to_numpy() for c in names])

day = pl.read_parquet('scratch/cache_day_train.parquet')
sp = pl.read_parquet('scratch/cache_sp_train.parquet')
st = pl.read_parquet('scratch/cache_static_train.parquet')
base = feats.base_rates(day)
mix = feats.fit_mix(feats.make_feats(day, sp, st, datetime(2018, 11, 20), base), base)
print('mix done', round(time.time() - t0), 's', flush=True)

keys = tr.select('userId', 'cut')
Xd = {}
for D in [16, 23]:
    parts = []
    for c in k.ev_cuts:
        T = c.astype('datetime64[us]').item()
        lo = (T - timedelta(days=D)).date()
        feats.START = T - timedelta(days=D)          # span = min(tenure, D days)
        f = feats.add_llr(feats.make_feats(day.filter(pl.col('date') >= lo), sp.filter(pl.col('date') >= lo), st, T, base),
                          base, mix)
        parts.append(f.select(['userId'] + names).with_columns(pl.lit(T).alias('cut')))
    g = keys.join(pl.concat(parts, how='vertical_relaxed'), on=['userId', 'cut'], how='left')
    Xd[D] = np.column_stack([g[c].cast(pl.Float64).to_numpy() for c in names])
    print('D', D, 'built', round(time.time() - t0), 's', flush=True)
feats.START = datetime(2018, 10, 1)

early = k.cut <= np.datetime64(datetime(2018, 10, 24))
lab = ~np.isnan(k.y14)
out = {'full': np.full(k.n, np.nan), 16: np.full(k.n, np.nan), 23: np.full(k.n, np.nan)}
for f in range(5):
    a, b = (k.fo != f) & lab & early, (k.fo == f) & k.ev
    nb = b.sum()
    A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xd[16][b], Xd[23][b]]), names)
    p = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a]).predict_proba(B)[:, 1]
    out['full'][b], out[16][b], out[23][b] = p[:nb], p[nb:2 * nb], p[2 * nb:]
for key, p in out.items():
    k.report(p, f'LR30 fit on 10-08..10-24, eval feats {key}')
print('done', round(time.time() - t0), 's')

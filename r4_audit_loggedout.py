# audit: the test file's pseudo-user 1261737 holds the logged-out events of ALL users (train and test). Link them to
# users by (chunk, sessionId) and check whether recent logged-out activity adds anything to the chunk model.
import numpy as np
import polars as pl
from datetime import timedelta
from sklearn.linear_model import LogisticRegression
import s3kit

chunk_expr = (pl.when(pl.col('__index_level_0__') >= 22859862).then(3).when(pl.col('__index_level_0__') >= 21111305).then(2)
              .when(pl.col('__index_level_0__') >= 19878692).then(1).otherwise(0)).alias('chunk')
lo = (pl.scan_parquet('test.parquet').filter(pl.col('userId') == '1261737').select('sessionId', 'time', '__index_level_0__', 'auth')
      .with_columns(chunk_expr).collect())
smap = pl.concat([pl.scan_parquet(f).filter(pl.col('userId') != '1261737').select('userId', 'sessionId', '__index_level_0__')
                  .with_columns(chunk_expr).group_by(['chunk', 'sessionId']).agg(pl.col('userId').first()).collect(engine='streaming')
                  for f in ['train.parquet', 'test.parquet']])
lo = lo.join(smap, on=['chunk', 'sessionId'], how='left')
print('logged-out/guest rows', lo.height, '| linked to a real user', lo['userId'].is_not_null().sum(), '| guest rows', (lo['auth'] == 'Guest').sum())
lod = lo.filter(pl.col('userId').is_not_null()).with_columns(pl.col('time').cast(pl.Date).alias('date')).group_by(['userId', 'date']).len()

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
keys = tr.select('userId', 'cut').with_row_index('r')
j = keys.join(lod, on='userId', how='inner').filter((pl.col('date') < pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') >= (pl.col('cut') - timedelta(days=14)).cast(pl.Date)))
g = j.group_by('r').agg(pl.col('len').sum().alias('lo14'))
lo14 = np.zeros(k.n)
lo14[g['r'].to_numpy()] = g['lo14'].to_numpy()
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'n'])
j2 = keys.join(day, on='userId', how='inner').filter((pl.col('date') < pl.col('cut').cast(pl.Date)) &
                                                     (pl.col('date') >= (pl.col('cut') - timedelta(days=14)).cast(pl.Date)))
g2 = j2.group_by('r').agg(pl.col('n').sum().alias('n14'))
n14 = np.zeros(k.n)
n14[g2['r'].to_numpy()] = g2['n14'].to_numpy()
print('eval rows: mean logged-out events in last 14 d', round(lo14[k.ev].mean(), 2), '| logged-in', round(n14[k.ev].mean(), 1))
oof = np.load('scratch/s3/audit_lr30_l4chxp_oof.npy')
base = k.report(oof, 'chunk model (reference)')
ok = ~np.isnan(k.y14)
for name, x in [('log1p lo14', np.log1p(lo14)), ('lo14 share', lo14 / (lo14 + n14 + 1)), ('both', None)]:
    X = np.column_stack([np.log1p(lo14), lo14 / (lo14 + n14 + 1)]) if x is None else x[:, None]
    X = (X - X.mean(0)) / X.std(0)
    D = np.column_stack([oof, X])
    new = np.zeros(k.n)
    for f in range(5):
        a, b = (k.fo != f) & ok, k.fo == f
        new[b] = LogisticRegression(C=100, max_iter=1000).fit(D[a], k.y14[a]).decision_function(D[b])
    r = k.report(new, f'  + {name}')
    print(f'      delta AUC S3 {r["auc_s3"] - base["auc_s3"]:+.4f}  acc S3 {r["acc_s3"] - base["acc_s3"]:+.4f}', flush=True)

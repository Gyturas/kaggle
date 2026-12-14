# audit: do static fields (gender, registration, state, platform, browser, userId, name lists) add anything on top
# of the chunk model? fold-wise LR stacker on [OOF logit of audit_lr30_l4chxp, field encoding]
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
st = pl.read_parquet('scratch/cache_static_train.parquet')
raw = (pl.scan_parquet('train.parquet').select('userId', 'firstName', 'lastName', 'location', 'userAgent')
       .group_by('userId').agg(pl.all().drop_nulls().first()).collect(engine='streaming'))
st = st.join(raw, on='userId', how='left')
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
d = tr.select('userId', 'cut').join(st, on='userId', how='left').join(uc, on='userId', how='left')
oof = np.load('scratch/s3/audit_lr30_l4chxp_oof.npy')
ok = ~np.isnan(k.y14)
base = k.report(oof, 'chunk model (reference)')


def target_enc(col):
    """fold-wise smoothed churn rate of a categorical column (y14 rows of the training folds only)"""
    v = d[col].fill_null('NA').cast(pl.Utf8).to_numpy()
    out = np.zeros(k.n)
    for f in range(5):
        a, b = (k.fo != f) & ok, k.fo == f
        g = pl.DataFrame({'v': v[a], 'y': k.y14[a]}).group_by('v').agg(pl.col('y').sum().alias('s'), pl.len().alias('n'))
        prior = k.y14[a].mean()
        g = g.with_columns(((pl.col('s') + 200 * prior) / (pl.col('n') + 200)).alias('r'))
        mp = dict(zip(g['v'].to_list(), g['r'].to_list()))
        out[b] = [mp.get(x, prior) for x in v[b]]
    return np.log(out / (1 - out))


days = lambda c: (d[c].cast(pl.Datetime('us')).dt.epoch('s').to_numpy() - 1538352000) / 86400
cands = {
    'male': d['male'].cast(pl.Float64).fill_null(0.5).to_numpy(),
    'registration day': days('registration'),
    'userId value': d['userId'].cast(pl.Int64).to_numpy() / 1e6,
    'state (enc)': target_enc('state'),
    'location (enc)': target_enc('location'),
    'plat (enc)': target_enc('plat'),
    'browser (enc)': target_enc('browser'),
    'userAgent (enc)': target_enc('userAgent'),
    'firstName (enc)': target_enc('firstName'),
    'lastName (enc)': target_enc('lastName'),
}
z = oof
for name, x in cands.items():
    x = np.where(np.isnan(x), np.nanmedian(x), x)
    xs = (x - x.mean()) / (x.std() + 1e-9)
    D = np.column_stack([z, xs, xs * (d['chunk'].to_numpy() == 0)])
    new = np.zeros(k.n)
    for f in range(5):
        a, b = (k.fo != f) & ok, k.fo == f
        new[b] = LogisticRegression(C=100, max_iter=1000).fit(D[a], k.y14[a]).decision_function(D[b])
    r = k.report(new, f'  + {name}')
    print(f'      delta AUC S3 {r["auc_s3"] - base["auc_s3"]:+.4f}  acc S3 {r["acc_s3"] - base["acc_s3"]:+.4f}', flush=True)

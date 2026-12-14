# review of the audit agent: is the chunk effect stable over the cuts (the test is at 11-20, later than every eval cut)?
# 1) raw y7 rate by chunk for all 37 cuts; 2) chunk effect on top of the no-chunk LR (offset) by cut group;
# 3) forward check: LR top-30 (+ chunk) trained only on early cuts, scored on the eval cuts (held-out users)
import json
import numpy as np
import polars as pl
from datetime import datetime
from sklearn.linear_model import LogisticRegression
import s3kit

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
meta = pl.read_parquet('scratch/s3/models_meta.parquet', columns=['userId', 'cut', 'y7', 'y14']).join(uc, on='userId', how='left')
assert meta['chunk'].null_count() == 0
g = meta.group_by(['cut', 'chunk']).agg(pl.col('y7').cast(pl.Float64).mean().alias('y7'), pl.len().alias('n')).sort(['cut', 'chunk'])
p = g.pivot(on='chunk', index='cut', values='y7').sort('cut')
print('y7 rate by chunk and cut (S1 rows), log-odds vs chunk 0:')
lo = lambda x: np.log(x / (1 - x))
for row in p.iter_rows():
    c, r = row[0], np.array(row[1:], dtype=float)
    print(f'  {c.date()}  rates {np.round(r, 4)}  logodds-diff {np.round(lo(r[1:]) - lo(r[0]), 2)}')

# 2) chunk effect beyond the no-chunk LR, by cut group (label y7, offset = OOF logit of audit_lr30_base)
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
z = np.load('scratch/s3/audit_lr30_base_oof.npy')
print('audit_lr30_base oof range', z.min().round(2), z.max().round(2))
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(float)
groups = [('10-08..10-14', datetime(2018, 10, 8), datetime(2018, 10, 14)), ('10-15..10-21', datetime(2018, 10, 15), datetime(2018, 10, 21)),
          ('10-22..10-30', datetime(2018, 10, 22), datetime(2018, 10, 30)), ('10-31..11-06', datetime(2018, 10, 31), datetime(2018, 11, 6))]
y7 = k.y7
for name, a, b in groups:
    m = (k.cut >= np.datetime64(a)) & (k.cut <= np.datetime64(b)) & ~np.isnan(y7)
    X = np.column_stack([z[m], D[m]])
    lr = LogisticRegression(C=1e4, max_iter=2000).fit(X, y7[m])
    print(f'  {name}: y7 ~ z + chunk dummies: coef z {lr.coef_[0][0]:.3f}, chunk 1/2/3 {np.round(lr.coef_[0][1:], 3)} (rows {m.sum()})')

# 3) forward check
rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr2, te2, _ = s3kit.load(feats=rank)
assert (tr2['userId'] == tr['userId']).all()
X = tr2.select(rank).to_numpy().astype(np.float64)
del tr2, te2


def fit(A, names, train_mask):
    oof = np.full(k.n, np.nan)
    coefs = []
    for f in range(5):
        a, b = (k.fo != f) & train_mask & ~np.isnan(k.y14), (k.fo == f) & k.ev
        P, Q = s3kit.prep_lr(A[a], A[b], names)
        m = LogisticRegression(C=0.01, max_iter=3000).fit(P, k.y14[a])
        oof[b] = m.decision_function(Q)
        coefs.append(m.coef_[0][-3:])
    return oof, np.mean(coefs, 0)


for lab, last in [('cuts <= 10-14', datetime(2018, 10, 14)), ('cuts <= 10-20', datetime(2018, 10, 20)), ('all cuts <= 11-06', datetime(2018, 11, 6))]:
    tm = k.cut <= np.datetime64(last)
    o0, _ = fit(X, rank, tm)
    o1, cf = fit(np.hstack([X, D]), rank + ['ch_1', 'ch_2', 'ch_3'], tm)
    r0 = k.report(o0, f'LR top30, train {lab}')
    r1 = k.report(o1, f'LR top30 + chunk, train {lab}')
    print(f'      chunk gain: AUC S3 {r1["auc_s3"] - r0["auc_s3"]:+.4f}  S1 {r1["auc_s1"] - r0["auc_s1"]:+.4f}  acc S3 {r1["acc_s3"] - r0["acc_s3"]:+.4f}'
          f' | std. chunk coefs {np.round(cf, 3)}', flush=True)

# review of the audit agent: does the chunk's added value shrink at later cuts (longer histories)?
# LR top-30 with / without the chunk dummies, label y7, all 37 cuts (10-08 .. 11-13), fixed user folds;
# per-cut AUC on S1 rows and on S3-like rows (y7 = 1 or active within 7 days)
import json
import numpy as np
import polars as pl
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import s3kit

rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(max_cut=datetime(2018, 11, 13), feats=rank)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cut = tr['cut'].to_numpy()
fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
y7 = tr['y7'].cast(pl.Float64).to_numpy()
a7 = tr['a7'].to_numpy() == 1
X = tr.select(rank).to_numpy().astype(np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(float)
del tr, te
ok = ~np.isnan(y7)
print('rows', len(y7), 'with y7', ok.sum())


def oof_lr(A, names):
    o = np.full(len(y7), np.nan)
    for f in range(5):
        a, b = (fo != f) & ok, fo == f
        P, Q = s3kit.prep_lr(A[a], A[b], names)
        o[b] = LogisticRegression(C=0.01, max_iter=3000).fit(P, y7[a]).decision_function(Q)
    return o


o0 = oof_lr(X, rank)
o1 = oof_lr(np.hstack([X, D]), rank + ['ch_1', 'ch_2', 'ch_3'])
s3 = (y7 == 1) | (a7 & (y7 == 0))
rows = []
for c in np.unique(cut):
    m = (cut == c) & ok
    m3 = m & s3
    r = [roc_auc_score(y7[m], o0[m]), roc_auc_score(y7[m], o1[m]), roc_auc_score(y7[m3], o0[m3]), roc_auc_score(y7[m3], o1[m3])]
    rows.append(r)
    print(f'{str(c)[:10]}  S1 {r[0]:.4f} -> {r[1]:.4f} ({r[1] - r[0]:+.4f})   S3 {r[2]:.4f} -> {r[3]:.4f} ({r[3] - r[2]:+.4f})', flush=True)
rows = np.array(rows)
g = rows[:, 3] - rows[:, 2]
x = np.arange(len(g))
b = np.polyfit(x, g, 1)
print('S3 gain: first 7 cuts mean', g[:7].mean().round(4), '| eval 10-31..11-06 mean', g[23:30].mean().round(4), '| last 7 cuts mean', g[30:].mean().round(4),
      '| linear trend per week', round(b[0] * 7, 4), '-> extrapolated to 11-20 (7 days after 11-13):', round(np.polyval(b, len(g) - 1 + 7), 4))
g1 = rows[:, 1] - rows[:, 0]
b1 = np.polyfit(x, g1, 1)
print('S1 gain: first 7 mean', g1[:7].mean().round(4), '| eval mean', g1[23:30].mean().round(4), '| last 7 mean', g1[30:].mean().round(4),
      '| trend per week', round(b1[0] * 7, 4), '-> extrapolated to 11-20:', round(np.polyval(b1, len(g1) - 1 + 7), 4))

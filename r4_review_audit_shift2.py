# review of the audit agent: LR top-30 with / without chunk on label y7 over all 37 cuts (10-08 .. 11-13);
# per-cut logit shift spread (chunk 1 minus chunk 3) vs the test, and the no-chunk logit by chunk (train late cuts vs test)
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
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cut = tr['cut'].to_numpy()
fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
y7 = tr['y7'].cast(pl.Float64).to_numpy()
X = tr.select(rank).to_numpy().astype(np.float64)
Xt = te.select(rank).to_numpy().astype(np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(float)
Dt = np.column_stack([(cht == c) for c in (1, 2, 3)]).astype(float)
del tr, te


def oof_lr(A, At, names):
    o, t = np.full(len(y7), np.nan), np.zeros(len(At))
    for f in range(5):
        a, b = fo != f, fo == f
        P, Q = s3kit.prep_lr(A[a], np.vstack([A[b], At]), names)
        p = LogisticRegression(C=0.01, max_iter=3000).fit(P, y7[a]).decision_function(Q)
        o[b], t = p[:b.sum()], t + p[b.sum():] / 5
    return o, t


o0, t0 = oof_lr(X, Xt, rank)
o1, t1 = oof_lr(np.hstack([X, D]), np.hstack([Xt, Dt]), rank + ['ch_1', 'ch_2', 'ch_3'])
d, dt = o1 - o0, t1 - t0
cuts = np.unique(cut)
print('cut        shift by chunk 0/1/2/3      spread | no-chunk logit by chunk          | y7 AUC S1 gain')
for c in cuts[::4].tolist() + cuts[-3:].tolist():
    m = cut == c
    s = [d[m & (ch == g)].mean() for g in range(4)]
    b = [o0[m & (ch == g)].mean() for g in range(4)]
    print(f'{str(c)[:10]}  {np.round(s, 2)}  {s[1] - s[3]:.2f} | {np.round(b, 2)} | {roc_auc_score(y7[m], o1[m]) - roc_auc_score(y7[m], o0[m]):+.4f}')
s = [dt[cht == g].mean() for g in range(4)]
b = [t0[cht == g].mean() for g in range(4)]
print(f'TEST 11-20  {np.round(s, 2)}  {s[1] - s[3]:.2f} | {np.round(b, 2)}')

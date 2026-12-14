# audit: label hypothesis "churn = Cancellation Confirmation OR Submit Downgrade" (y14e, 14 days after the cut).
# 1) how well do the current models rank y14e; 2) expected public accuracy of files A/B under it; 3) LR trained on y14e.
import json
import numpy as np
import polars as pl
from datetime import timedelta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import s3kit

rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=rank)
k = s3kit.Kit(tr)
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = tr.select('userId', 'cut').with_row_index('r')
# any Submit Downgrade in [cut, cut + 14 d)
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(k.n, bool)
dn[j['r'].unique().to_numpy()] = True
ye = np.where(np.isnan(k.y14), np.nan, np.maximum(np.nan_to_num(k.y14), dn))
print('eval rows S1: y14 rate', round(np.nanmean(k.y14[k.ev & k.pop('S1')]), 4), ' y14e rate', round(np.nanmean(ye[k.ev & k.pop('S1')]), 4))

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
s1e = k.ev & ~np.isnan(ye)
s3e = k.ev & ((ye == 1) | (k.a14 & (ye == 0)))


def auc_e(s, m):
    return np.mean([roc_auc_score(ye[m & (k.cut == c)], s[m & (k.cut == c)]) for c in k.ev_cuts])


def acc_e(s, pi, q, m0):
    out = []
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        ys = ye[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)


old = s3kit.old_oof('scratch/oof2_old.npy')
base = np.load('scratch/s3/base_r2blend_oof.npy')
new = np.load('scratch/s3/audit_lr30_l4chxp_oof.npy')
for nm, s in [('old model', old), ('round-2 blend', base), ('chunk LR (cancel label)', new)]:
    print(f'{nm:26s} AUC on y14e: S1 {auc_e(s, s1e):.4f} S3 {auc_e(s, s3e):.4f} | on y14: S1 {k.auc(s, "S1"):.4f}')
for pi in (0.35, 0.40, 0.45, 0.50):
    print(f'  y14e, pi {pi:.2f}: A(old, q=.50) S1 {acc_e(old, pi, 0.5, s1e):.3f} S3 {acc_e(old, pi, 0.5, s3e):.3f} | '
          f'B(blend, q=.42) S1 {acc_e(base, pi, 0.42, s1e):.3f} S3 {acc_e(base, pi, 0.42, s3e):.3f}')

# LR on y14e: top-30 + chunk dummies (+ chunk x paid), same recipe as r4_audit_lr.py
X = tr.select(rank).to_numpy().astype(np.float64)
Xt = te.select(rank).to_numpy().astype(np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(float)
Dt = np.column_stack([(cht == c) for c in (1, 2, 3)]).astype(float)
pd_, pdt = tr['paid'].to_numpy()[:, None], te['paid'].to_numpy()[:, None]
A = np.hstack([X, D, D * pd_])
At = np.hstack([Xt, Dt, Dt * pdt])
names = rank + ['ch_1', 'ch_2', 'ch_3', 'chp_1', 'chp_2', 'chp_3']
oof, pt = np.full(k.n, np.nan), np.zeros(len(At))
ok = ~np.isnan(ye)
for f in range(5):
    a, b = (k.fo != f) & ok, k.fo == f
    P, Q = s3kit.prep_lr(A[a], np.vstack([A[b], At]), names)
    m = LogisticRegression(C=0.01, max_iter=3000).fit(P, ye[a])
    p = m.decision_function(Q)
    oof[b] = p[:b.sum()]
    pt += p[b.sum():] / 5
print(f'LR top30+chunk trained on y14e: AUC on y14e S1 {auc_e(oof, s1e):.4f} S3 {auc_e(oof, s3e):.4f}')
r = k.report(oof, 'LR top30+chunk (y14e label), scored on y14')
s3kit.save('audit_lr30_chxp_either', oof, pt, r)
pc = np.load('scratch/s3/audit_lr30_l4chxp_te.npy')
print('test rank corr with the cancel-label chunk model', round(np.corrcoef(np.argsort(np.argsort(pt)), np.argsort(np.argsort(pc)))[0, 1], 4))
for pi in (0.40, 0.45):
    print(f'  y14e, pi {pi:.2f}, q=.42: cancel-label chunk model S1 {acc_e(new, pi, 0.42, s1e):.3f} | y14e model S1 {acc_e(oof, pi, 0.42, s1e):.3f}')

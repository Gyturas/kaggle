import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import s3kit

# quick screen of the ftime features: univariate AUC on the S3 eval rows, and the gain when each feature
# is stacked on top of the base blend OOF score (LR on [base score, feature], fixed folds, label y14)
tr, te, cols = s3kit.load(feats=['h_last', 'sess_per_day'])
ft = pl.read_parquet('scratch/s3/ftime_feats_train.parquet')
tr = tr.join(ft, on=['userId', 'cut'], how='left')
k = s3kit.Kit(tr)
names = [c for c in ft.columns if c.startswith('ft_')]
print('rows', k.n, 'missing ft rows', tr['ft_df28'].is_null().sum())

base = np.load('scratch/s3/base_r2blend_oof.npy')
r = k.rk(base)
x0 = np.log(r / (1 - r + 1e-6))
import sys
lab = k.s3.copy() if 'S3' in sys.argv else ~np.isnan(k.y14)
print('stack trained on', 'S3 rows' if 'S3' in sys.argv else 'all alive rows', lab.sum())


def stack(extra):
    X = np.column_stack([x0] + extra)
    p = np.full(k.n, np.nan)
    for f in range(5):
        a, b = (k.fo != f) & lab, k.fo == f
        p[b] = LogisticRegression(C=1.0, max_iter=500).fit(X[a], k.y14[a]).predict_proba(X[b])[:, 1]
    return p


def tf(v):
    v = np.sign(v) * np.log1p(np.abs(v))
    v = np.where(np.isnan(v), np.nanmedian(v), v)
    v = (v - v.mean()) / (v.std() + 1e-9)
    return np.clip(v, -5, 5)


p0 = stack([])
b0, b1 = k.auc(p0, 'S3'), k.auc(p0, 'S1')
print(f'stack base only: AUC S3 {b0:.4f} (raw base {k.auc(base, "S3"):.4f})')
m = k.ev & k.s3
res = []
for c in names:
    v = tr[c].to_numpy().astype(float)
    u = roc_auc_score(k.y14[m], np.nan_to_num(v[m], nan=np.nanmedian(v)))
    t = tf(v)
    ps = stack([t, t ** 2])
    g, g1 = k.auc(ps, 'S3') - b0, k.auc(ps, 'S1') - b1
    res.append((g, c, u, np.isnan(v).mean(), g1))
for g, c, u, nn, g1 in sorted(res, reverse=True):
    print(f'{c:16s} uniAUC {u:.4f}  stack gain S3 {g:+.4f}  S1 {g1:+.4f}  null {nn:.3f}', flush=True)
allx = []
for c in names:
    t = tf(tr[c].to_numpy().astype(float))
    allx += [t, t ** 2]
pa = stack(allx)
print(f'stack all ft: gain S3 {k.auc(pa, "S3") - b0:+.4f}  S1 {k.auc(pa, "S1") - b1:+.4f}')
k.report(p0, 'stack base only'); k.report(pa, 'stack base + all ft')

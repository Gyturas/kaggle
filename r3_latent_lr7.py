import sys, json
import numpy as np
import polars as pl
from datetime import datetime
from sklearn.linear_model import LogisticRegression
import s3kit

# like r3_latent_lr.py l4x, but trained as the round-2 LR parts: all 37 cuts (to 11-13), label y7
rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
lat = [f'pp_l4_{c}' for c in (1, 2, 3)] + [f'llr_l4_{c}' for c in (1, 2, 3)] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
tr, te, cols = s3kit.load(max_cut=datetime(2018, 11, 13), feats=rank)
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + lat)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=lat)
names = rank + lat
X = pl.concat([tr.select(rank), lt.select(lat)], how='horizontal').to_numpy().astype(np.float64)
Xt = pl.concat([te.select(rank), lte], how='horizontal').to_numpy().astype(np.float64)
fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
y7 = tr['y7'].cast(pl.Float64).to_numpy()
cut = tr['cut'].to_numpy()
C = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
oof, pt = np.full(len(X), np.nan), np.zeros(len(Xt))
for f in range(5):
    a, b = (fo != f) & ~np.isnan(y7), fo == f
    A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
    p = LogisticRegression(C=C, max_iter=3000).fit(A, y7[a]).predict_proba(B)[:, 1]
    oof[b] = p[:b.sum()]
    pt += p[b.sum():] / 5
keep = cut <= np.datetime64(s3kit.LAST)
k = s3kit.Kit(tr.filter(pl.col('cut') <= s3kit.LAST))
r = k.report(oof[keep], 'lr30 + l4x, y7, 37 cuts')
s3kit.save('latent_lr30y7_l4x', oof[keep], pt, r)
k.report(0.5 * k.rk(oof[keep]) + 0.5 * k.rk(np.load('scratch/s3/base_r2blend_oof.npy')), '  0.5 rk + 0.5 base blend')

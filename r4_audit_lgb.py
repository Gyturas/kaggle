# audit: LightGBM on the round-2 top-60 + chunk (categorical), label ym14 on all 37 cuts (as r3_models_lgb.py)
import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from r3_models_common import X, Xt, meta, cols, fo, hidx, k, lab, rank, BASE, show, train_rows
import s3kit

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
chf = meta.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy().astype(np.float32)
te_ids = pl.read_parquet('test_feats.parquet', columns=['userId'])
cht = te_ids.join(uc, on='userId', how='left')['chunk'].to_numpy().astype(np.float32)
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 60
fi = [cols.index(c) for c in rank[:NF]]
A = np.column_stack([X[:, fi], chf]).astype(np.float32)
At = np.column_stack([Xt[:, fi], cht]).astype(np.float32)
names = rank[:NF] + ['chunk']
y = lab['ym14']
rows = train_rows(y)
rl = [300, 450, 600]
out = {r: (np.full(len(hidx), np.nan), np.zeros(len(At))) for r in rl}
for f in range(5):
    a = np.where((fo != f) & rows)[0]
    ds = lgb.Dataset(A[a], y[a], feature_name=names, categorical_feature=['chunk'], free_raw_data=True)
    m = lgb.train(BASE, ds, max(rl))
    b = fo[hidx] == f
    for r in rl:
        out[r][0][b] = m.predict(A[hidx[b]], num_iteration=r)
        out[r][1][:] += m.predict(At, num_iteration=r) / 5
    print('fold', f, 'done', flush=True)
best = None
for r, (oof, pt) in out.items():
    res = show(oof, f'lgb top{NF}+chunk ym14 {r} rounds')
    if best is None or res['auc_s3'] > best[0]['auc_s3']:
        best = (res, oof, pt)
s3kit.save(f'audit_lgb{NF}_chunk', best[1], best[2], best[0])

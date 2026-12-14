# audit: sanity checks of the saved test scores (order, NaN) and how the top 40% changes vs the round-2 blend
import numpy as np
import polars as pl
from scipy.stats import spearmanr

te = pl.read_parquet('test_feats.parquet', columns=['userId', 'paid'])
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
paid = te['paid'].to_numpy()
names = ['base_r2blend', 'latent_lr30_l4x', 'audit_lr30_l4chxp', 'audit_blend_lr7_lgb3', 'audit_either_blend', 'audit_hedge_blend']
S = {n: np.load(f'scratch/s3/{n}_te.npy') for n in names}
q = int(round(0.40 * te.height))
top0 = set(np.argsort(-S['base_r2blend'])[:q])
print('test rows', te.height, '| top 40% =', q)
for n, s in S.items():
    top = np.argsort(-s)[:q]
    lab = np.zeros(te.height, bool)
    lab[top] = True
    print(f'{n:26s} len {len(s)} nan {np.isnan(s).sum()} | spearman vs base {spearmanr(s, S["base_r2blend"])[0]:.3f} | '
          f'top-40% changed vs base {len(set(top) - top0):4d} | share labelled 1 by chunk '
          f'{[round(lab[cht == c].mean(), 2) for c in range(4)]} | free/paid {round(lab[paid == 0].mean(), 2)}/{round(lab[paid == 1].mean(), 2)}')

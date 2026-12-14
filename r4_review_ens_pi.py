import numpy as np
import polars as pl
from scipy.stats import rankdata
import s3kit

# review of the 'ens' claim, part 5 (rough cross-checks for the q choice and the test ranking):
#  a) chunk shares of churners / non-churners on the late train cuts vs the chunk shares of the test users
#     -> which churner share pi makes the test chunk mix fit (test users = alive at 11-20, positives enriched)
#  b) chunk mix of the users labelled 1 (top q) by each candidate, OOF at the late cuts vs test
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
chmap = pl.read_parquet('scratch/s4/audit_user_chunk.parquet', columns=['userId', 'chunk'])
ch = meta.select('userId').join(chmap, on='userId', how='left')['chunk'].to_numpy()
te_ch = pl.read_parquet('test_feats.parquet', columns=['userId']).join(chmap, on='userId', how='left')['chunk'].to_numpy()
y = k.y14
share = lambda m: np.bincount(ch[m].astype(int), minlength=4) / m.sum()
tsh = np.bincount(te_ch, minlength=4) / len(te_ch)
print('test chunk shares', np.round(tsh, 3))
for pop in ('S1', 'S3'):
    for cs in (k.ev_cuts[4:], k.ev_cuts):
        mm = np.isin(k.cut, cs) & k.pop(pop)
        sp, sn = share(mm & (y == 1)), share(mm & (y == 0))
        grid = np.round(np.arange(0.05, 0.71, 0.01), 2)
        err = [np.sum((p * sp + (1 - p) * sn - tsh) ** 2) for p in grid]
        j = int(np.argmin(err))
        # pi from each chunk alone (where positives and negatives differ)
        one = (tsh - sn) / (sp - sn)
        print(f'{pop} cuts {str(cs[0])[5:10]}..{str(cs[-1])[5:10]}: chunk shares pos {np.round(sp, 3)} neg {np.round(sn, 3)} | '
              f'least-squares pi {grid[j]:.2f} (fit at .40: {np.round(0.4 * sp + 0.6 * sn, 3)}) | pi per chunk {np.round(one, 2)}')

# b)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
T = lambda n: np.load(f'scratch/s3/{n}_te.npy')
base, ens, lat = k.rk(L('base_r2blend')), k.rk(L('ens_blend')), k.rk(L('latent_lr30_l4x'))
S = {'base': base, 'r3best': 0.5 * lat + 0.5 * base, 'ens': ens}
rt = lambda n: rankdata(T(n)) / 2903
TS = {'base': rt('base_r2blend'), 'ens': rt('ens_blend')}
TS['r3best'] = 0.5 * rt('latent_lr30_l4x') + 0.5 * TS['base']
q = 0.37
print(f'\nchunk mix of the top {q:.2f} (S1 rows at cuts 11-04..11-06, OOF) and of the test top {q:.2f}')
for n in S:
    sh = []
    for c in k.ev_cuts[4:]:
        m = (k.cut == c) & ~np.isnan(y)
        idx = np.where(m)[0]
        top = idx[np.argsort(-S[n][idx], kind='stable')[:int(round(q * m.sum()))]]
        sh.append(np.bincount(ch[top].astype(int), minlength=4) / len(top))
    tt = np.argsort(-TS[n], kind='stable')[:int(round(q * 2903))]
    print(f'  {n:7s} OOF {np.round(np.mean(sh, 0), 3)} | test {np.round(np.bincount(te_ch[tt], minlength=4) / len(tt), 3)}')

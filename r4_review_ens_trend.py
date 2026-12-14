import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
import s3kit

# review of the 'ens' claim: AUC differences cut by cut over all 30 harness cuts (10-08..11-06).
# The test cut is 11-20, two weeks after the last eval cut, so a gain that shrinks over the cuts matters.
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
base = k.rk(L('base_r2blend'))
lat = k.rk(L('latent_lr30_l4x'))
fam = lambda ns: np.mean([k.rk(L(n)) for n in ns], 0)
S = {'base': base, 'r3best': 0.5 * lat + 0.5 * base, 'ens': k.rk(L('ens_blend')),
     'lat30': lat,
     'lrl_s1': fam(['ens_lr20_k_s1', 'ens_lr30_k_s1', 'ens_lr20_m_s1', 'ens_lr30_m_s1']),
     'lr_k': fam(['ens_lr20_k_s1', 'ens_lr30_k_s1']), 'lr_m': fam(['ens_lr20_m_s1', 'ens_lr30_m_s1']),
     'spl': fam(['ens_spll20_m_s1', 'ens_spll30_m_s1']),
     'gbm': fam(['ens_lgbbaser60300_m_s1', 'ens_cat_m_s1', 'ens_lgbbaseall300_m_s1_e2'])}
cuts = np.unique(k.cut)
s1 = ~np.isnan(k.y14)
A = {(n, p): np.array([roc_auc_score(k.y14[m & (k.cut == c)], s[m & (k.cut == c)]) for c in cuts])
     for n, s in S.items() for p, m in (('S3', k.s3), ('S1', s1))}
print('cut         nS3  pos%  | base S3  ens-base  r3-base  ens-r3 | lat30-base lrl-base lr_k-base lr_m-base spl-base gbm-base | S1: ens-base ens-r3')
for i, c in enumerate(cuts):
    m = k.s3 & (k.cut == c)
    d = lambda a, b, p='S3': A[(a, p)][i] - A[(b, p)][i]
    print(f'{str(c)[:10]} {m.sum():6d} {k.y14[m].mean() * 100:5.1f} | {A[("base", "S3")][i]:.4f} {d("ens", "base"):+.4f} {d("r3best", "base"):+.4f} '
          f'{d("ens", "r3best"):+.4f} | {d("lat30", "base"):+.4f} {d("lrl_s1", "base"):+.4f} {d("lr_k", "base"):+.4f} {d("lr_m", "base"):+.4f} '
          f'{d("spl", "base"):+.4f} {d("gbm", "base"):+.4f} | {d("ens", "base", "S1"):+.4f} {d("ens", "r3best", "S1"):+.4f}')
# linear trend of the gains over the last 14 cuts (10-24..11-06), extrapolated to 11-20 (index +14 after 11-06)
idx = np.arange(len(cuts))
sel = idx >= len(cuts) - 14
for a, b in (('ens', 'base'), ('r3best', 'base'), ('ens', 'r3best'), ('lat30', 'base')):
    for p in ('S3', 'S1'):
        g = A[(a, p)] - A[(b, p)]
        sl, ic = np.polyfit(idx[sel], g[sel], 1)
        print(f'trend {a}-{b} {p}: slope {sl * 7:+.4f} per week over 10-24..11-06, fitted at 11-06 {ic + sl * idx[-1]:+.4f}, '
              f'line at 11-20 {ic + sl * (idx[-1] + 14):+.4f}')

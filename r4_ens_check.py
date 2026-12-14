import numpy as np
import polars as pl
from scipy.stats import spearmanr
import s3kit

# round 4 (tag ens): sanity of the test scores. For each part, Spearman with the round-2 blend on the OOF rows
# (S1 rows of each eval cut, averaged) vs on the test; a much lower test value would point to drift.
# Also the l4 latent features: mean on the test vs the train rows of the last cuts.
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
base, base_te = np.load('scratch/s3/base_r2blend_oof.npy'), np.load('scratch/s3/base_r2blend_te.npy')
m1 = k.ev & ~np.isnan(k.y14)
names = ['ens_lr20_k_s1', 'ens_lr30_m_s1', 'ens_lr20_k_s3', 'ens_spll20_m_s1', 'ens_lgbbaser60300_m_s1', 'ens_cat_m_s1',
         'ens_lgbbaseall300_m_s1_e2', 'ens_lgbbigr60700_m_s1_e2', 'latent_lr30_l4x', 'ens_blend']
print(f'{"part":28s} Spearman with base: OOF eval S1 rows / test | mean score OOF eval S1 rows / test')
for n in names:
    try:
        p, pt = np.load(f'scratch/s3/{n}_oof.npy'), np.load(f'scratch/s3/{n}_te.npy')
    except FileNotFoundError:
        continue
    so = np.mean([spearmanr(p[m1 & (k.cut == c)], base[m1 & (k.cut == c)])[0] for c in k.ev_cuts])
    print(f'{n:28s} {so:.4f} / {spearmanr(pt, base_te)[0]:.4f} | {p[m1].mean():.4f} / {pt.mean():.4f}')
L4X = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3', 'pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['cut'] + L4X)
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=L4X)
late = lt.filter(pl.col('cut') >= pl.datetime(2018, 11, 7)).select(L4X).mean()
ev = lt.filter((pl.col('cut') >= pl.datetime(2018, 10, 31)) & (pl.col('cut') <= pl.datetime(2018, 11, 6))).select(L4X).mean()
print('l4 feature means: eval cuts 10-31..11-06 / cuts 11-07..11-13 / test (11-20)')
for c in L4X:
    print(f'  {c:10s} {ev[c][0]:8.4f} {late[c][0]:8.4f} {lte[c].mean():8.4f}')

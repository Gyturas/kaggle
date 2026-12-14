import numpy as np
import polars as pl

# merge all latent feature parts into scratch/s3/latent_feats_{train,test}.parquet (keys userId, cut)
#   build 1 (r3_latent_build.py): joint models over all levels (pp_/llr_j{K}), EW versions, EB rates (z_eb*), hazards
#   build 2 (r3_latent_build2.py): level-split joint models (pp_/llr_l{K}, ls{K}, s4); the best group is l4
#   plus pp_l4xp_c = pp_l4_c * paid (class x level), used by the best LR
for part in ['train', 'test']:
    a = pl.read_parquet(f'scratch/s3/latent_feats_{part}.parquet')
    a = a.select([c for c in a.columns if not c.startswith(('pp_l', 'llr_l', 'pp_s4', 'llr_s4'))])  # rerun-safe
    b = pl.read_parquet(f'scratch/s3/latent2_feats_{part}.parquet')
    c = pl.read_parquet(f'scratch/s3/latent3_feats_{part}.parquet')
    assert (a['userId'] == b['userId']).all() and (a['userId'] == c['userId']).all() and (a['cut'] == c['cut']).all()
    assert np.allclose(b['llr_l4_3'].to_numpy(), c['llr_l4_3'].to_numpy())   # same l4 fit in both runs
    src = 'train_feats_s1.parquet' if part == 'train' else 'test_feats.parquet'
    paid = pl.read_parquet(src, columns=['paid'])['paid'].cast(pl.Float32)
    m = pl.concat([a, b.drop('userId', 'cut'), c.select([x for x in c.columns if x not in b.columns])], how='horizontal')
    m = m.with_columns([(pl.col(f'pp_l4_{k}') * paid).alias(f'pp_l4xp_{k}') for k in (1, 2, 3)])
    m.write_parquet(f'scratch/s3/latent_feats_{part}.parquet')
    print(part, m.shape)

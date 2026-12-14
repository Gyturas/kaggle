import json
import numpy as np
import polars as pl

# shift agent: export the per-song llr features ("song" representation) for other scripts
#   llr_ps_<g>    = (llr_<g> - logit(pi_<g>)) / (1 + song_all / 100)      round-2 groups happy / adh / angry
#   llr_ps_l4_<k> = (D_l4_k - D_l4_0) / (1 + song_all / 100)             level-split K=4 classes k = 1..3
# rows: all 37 train cuts in train_feats_s1 order / test_feats order. Use them in place of llr_<g> / llr_l4_<k>,
# keep every pp_ feature (the name prefix llr_ makes s3kit.prep_lr treat them as raw, as in the CV)
prior = json.load(open('scratch/s4/shift_r2_priors.json'))
for part in ['train', 'test']:
    f = pl.read_parquet(f'scratch/s4/shift_{part}.parquet')
    n = 1 + f['song_all'].cast(pl.Float64) / 100
    out = f.select('userId', 'cut').with_columns(
        [((f[f'llr_{g}'].cast(pl.Float64) - prior[g]) / n).cast(pl.Float32).alias(f'llr_ps_{g}') for g in ['happy', 'adh', 'angry']] +
        [((f[f'D_l4_{j}'].cast(pl.Float64) - f['D_l4_0'].cast(pl.Float64)) / n).cast(pl.Float32).alias(f'llr_ps_l4_{j}') for j in (1, 2, 3)])
    out.write_parquet(f'scratch/s4/shift_song_feats_{part}.parquet')
    print(part, out.shape, out.select([pl.col(c).std() for c in out.columns if c.startswith('llr_ps')]).row(0))

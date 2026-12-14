import numpy as np
import polars as pl
from scipy.stats import spearmanr
import s3kit

# Review of the shift claim, part 4 (read-only): the two other saved models (shift_pp, shift_moeB) and the row keys of
# the exported song feature files (for other agents that join them by position)
tr, te, _ = s3kit.load(feats=[])
k = s3kit.Kit(tr)
D = 'scratch/s3/'
base, base_te = np.load(D + 'base_r2blend_oof.npy'), np.load(D + 'base_r2blend_te.npy')
l4x_te = np.load(D + 'latent_lr30_l4x_te.npy')
for n in ('shift_pp', 'shift_moeB'):
    o, t = np.load(D + n + '_oof.npy'), np.load(D + n + '_te.npy')
    print(n, 'oof len', len(o), 'nan', np.isnan(o).sum(), '| test len', len(t), 'nan', np.isnan(t).sum(), 'unique', len(np.unique(t)))
    k.report(o, n)
    k.report(0.5 * k.rk(o) + 0.5 * k.rk(base), n + ' + 0.5 base')
    a = t >= np.quantile(t, 0.6)
    print(f'   test Spearman vs base {spearmanr(t, base_te).correlation:.4f} vs l4x {spearmanr(t, l4x_te).correlation:.4f} | '
          f'q=.40 labels changed vs l4x {int((a != (l4x_te >= np.quantile(l4x_te, 0.6))).sum())}')
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
sf = pl.read_parquet('scratch/s4/shift_song_feats_train.parquet', columns=['userId', 'cut'])
sfe = pl.read_parquet('scratch/s4/shift_song_feats_test.parquet', columns=['userId'])
print('song feats train keys == train_feats_s1 keys:', bool((full['userId'] == sf['userId']).all() and (full['cut'] == sf['cut']).all()))
print('song feats test keys == test_feats keys:', bool((te['userId'] == sfe['userId']).all()))

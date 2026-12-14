import numpy as np
import polars as pl
from scipy.stats import rankdata
import sys
sys.path.insert(0, 'scratch')
from r5_metric import metrics, k  # noqa: E402

# fallback without the run (chunk) feature: round-3 best = 0.5 rank(latent_lr30_l4x) + 0.5 rank(base_r2blend)
SC = [('bacc', 0.23, 0.20), ('bacc', 0.26, 0.35), ('bacc', 0.29, 0.20), ('acc', 0.42, 0.125), ('acc', 0.46, 0.125)]
o = 0.5 * k.rk(np.load('scratch/s3/latent_lr30_l4x_oof.npy')) + 0.5 * k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))
k.report(o, 'r3best (no run feature)')
tab = {}
for q in np.round(np.arange(0.32, 0.48, 0.02), 2):
    tab[q] = sum(w * (metrics(o, pi, q, 'S3')[1] if met == 'bacc' else k.acc(o, pi, q, 'S3')) for met, pi, w in SC)
print(' '.join(f'{q:.2f}:{v:.4f}' for q, v in tab.items()), '| best', max(tab, key=tab.get))

import sys
import numpy as np
from sklearn.metrics import roc_auc_score
import s3kit

# per-cut check of saved OOFs against the LR30 baseline, and a few rank blends
tr, te, cols = s3kit.load(feats=[])
k = s3kit.Kit(tr)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
base = L('base_r2blend')
ref = L('latent_lr30_base')


def per_cut(s, r):
    m0 = k.ev & k.s3
    return [roc_auc_score(k.y14[m0 & (k.cut == c)], s[m0 & (k.cut == c)]) - roc_auc_score(k.y14[m0 & (k.cut == c)], r[m0 & (k.cut == c)])
            for c in k.ev_cuts]


for n in sys.argv[1].split(','):
    s = L(n)
    k.report(s, n)
    print('   AUC S3 diff vs LR30 base per cut:', np.round(per_cut(s, ref), 4))
    print('   AUC S3 diff vs base blend per cut:', np.round(per_cut(s, base), 4))
    b = 0.5 * k.rk(s) + 0.5 * k.rk(base)
    k.report(b, '   0.5 rk + 0.5 base blend')
    print('   blend diff vs base blend per cut:', np.round(per_cut(b, base), 4))

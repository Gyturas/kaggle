# audit: rank blends of the chunk models (fixed simple weights, no fitting), saved via s3kit.save
import sys
import numpy as np
from scipy.stats import rankdata
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
L = lambda n: (np.load(f'scratch/s3/{n}_oof.npy'), np.load(f'scratch/s3/{n}_te.npy'))
M = {n: L(n) for n in ['audit_lr30_l4chxp', 'audit_lr30_ch', 'audit_lgb60_chunk', 'base_r2blend', 'latent_lr30_l4x']}
R = {n: (k.rk(o), rankdata(t) / len(t)) for n, (o, t) in M.items()}
for n in M:
    k.report(M[n][0], n)
blends = {
    'audit_blend_lr_lgb': {'audit_lr30_l4chxp': 0.5, 'audit_lgb60_chunk': 0.5},
    'audit_blend_lr7_lgb3': {'audit_lr30_l4chxp': 0.7, 'audit_lgb60_chunk': 0.3},
    'audit_blend_lr_lgb_base': {'audit_lr30_l4chxp': 0.5, 'audit_lgb60_chunk': 0.25, 'base_r2blend': 0.25},
}
save = len(sys.argv) > 1
for name, w in blends.items():
    o = sum(v * R[n][0] for n, v in w.items())
    t = sum(v * R[n][1] for n, v in w.items())
    r = k.report(o, name)
    if save and name == sys.argv[1]:
        s3kit.save(name, o, t, r)
        print('saved', name)

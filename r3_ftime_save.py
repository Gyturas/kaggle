import numpy as np
import s3kit

# save the ftime models worth keeping (OOF on the load() rows, test = mean of the 5 fold models)
tr, te, _ = s3kit.load(feats=['hz_all'])
k = s3kit.Kit(tr)
R0 = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))
lr = np.load('scratch/s3/ftime_tmp_lr_oofs.npy', allow_pickle=True).item()
odds = np.load('scratch/s3/ftime_tmp_odds.npy', allow_pickle=True).item()
models = {
    'ftime_lr30_s3': lr['s3|top30'],                 # LR top-30, S3 rows, y14 (no new features)
    'ftime_lr30sel_s3': lr['s3|top30+ft_sel'],       # + 9 screened timing features
    'ftime_lr30odds_s3': odds['s3|top30+odds'],      # + S3 odds / expected-sessions features
}
for name, (oof, pt) in models.items():
    assert len(oof) == k.n and len(pt) == te.height and not np.isnan(pt).any()
    s3kit.save(name, oof, pt, k.report(oof, name))
    k.report(0.5 * k.rk(oof) + 0.5 * R0, '  0.5*rk(that) + 0.5*rk(base blend)')

# is the odds gain consistent over the 7 eval cuts?
from sklearn.metrics import roc_auc_score
m = k.ev & k.s3
a, b = models['ftime_lr30odds_s3'][0], models['ftime_lr30_s3'][0]
print('per-cut AUC S3, odds - plain:', ' '.join(f'{roc_auc_score(k.y14[m & (k.cut == c)], a[m & (k.cut == c)]) - roc_auc_score(k.y14[m & (k.cut == c)], b[m & (k.cut == c)]):+.4f}' for c in k.ev_cuts))
print('test corr (rank) odds vs base blend:', round(float(np.corrcoef(np.argsort(np.argsort(models['ftime_lr30odds_s3'][1])), np.argsort(np.argsort(np.load('scratch/s3/base_r2blend_te.npy'))))[0, 1]), 4))

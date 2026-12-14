import sys
import numpy as np
from scipy.stats import spearmanr
from r4_shift_common import *
from r4_shift_reps import build

# shift agent, final: fit the chosen LR representation on all usual rows (cuts <= 11-06, label y14, folds userId % 5),
# 5-fold OOF + 5-fold-average test predictions, save with s3kit.save('shift_<name>'), and compare the test ranking
# with the reference l4x model (latent_lr30_l4x).   argv: representation names (comma list)
base_oof = np.load('scratch/s3/base_r2blend_oof.npy')
ref_te = np.load('scratch/s3/latent_lr30_l4x_te.npy')
ref_oof = np.load('scratch/s3/latent_lr30_l4x_oof.npy')
for v in sys.argv[1].split(','):
    X, Xt, names, tf = build(v)
    res = cv(lr_fit_predict(names, transform=tf), X, Xt, ('N',))
    oof_all, pt = res['N']
    oof = oof_all[hidx]
    r = k.report(oof, f'shift_{v} ({len(names)} feats)')
    b = k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base_oof), '   + 0.5 base blend')
    r['blend_auc_s3'], r['blend_acc_s3'] = b['auc_s3'], b['acc_s3']
    m = metrics(oof_all, f'   shift metrics {v}')
    r.update({'auc_s3_tw': m['auc_s3_tw'], 'late_s3': m['late_s3'], 'late_s3_tw': m['late_s3_tw']})
    s3kit.save(f'shift_{v}', oof, pt, r)
    print(f'   test: Spearman with l4x {spearmanr(pt, ref_te).correlation:.4f} | OOF Spearman with l4x '
          f'{spearmanr(oof, ref_oof).correlation:.4f}', flush=True)
    for q in (0.35, 0.40, 0.45):
        a, c = pt >= np.quantile(pt, 1 - q), ref_te >= np.quantile(ref_te, 1 - q)
        print(f'   top {q:.2f}: test labels that change vs l4x {np.mean(a != c):.3f} ({int(np.sum(a != c))} users)')
    # where do the changes sit? test users by song_all tercile
    tq = np.quantile(song_t, [1 / 3, 2 / 3])
    a, c = pt >= np.quantile(pt, 0.6), ref_te >= np.quantile(ref_te, 0.6)
    for lo, hi, nm in [(0, tq[0], 'light'), (tq[0], tq[1], 'mid'), (tq[1], 1e9, 'heavy')]:
        g = (song_t >= lo) & (song_t < hi)
        print(f'   q=.40 {nm:5s} test users: share labelled 1 new {a[g].mean():.3f} ref {c[g].mean():.3f} | labels changed {np.mean(a[g] != c[g]):.3f}')

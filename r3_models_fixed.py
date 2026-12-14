import sys, json
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from r3_models_common import *

# evaluate a few hand-set blends (not fitted on the eval users): AUC / acc S3, per-cut and per-fold-of-users
# comparison with the round-2 blend; optionally save one of them. usage: r3_models_fixed.py [save <blend name>]
fs = pl.read_csv('scratch/final_scores.csv')
R, RT = {}, {}
for name, path, col in [('r2_lr', 'oof3_lr20', 'lr'), ('r2_spline', 'oof6_spline_0.01', 'spline'), ('r2_lgb', 'oof4_lgb7', 'lgb'),
                        ('r2_lgb31', 'oof5_lgb31', 'lgb31'), ('r2_cat', 'oof5_cat60', 'cat')]:
    R[name] = k.rk(s3kit.old_oof(f'scratch/{path}.npy'))
    RT[name] = rankdata(fs[col].to_numpy()) / fs.height


def get(name):
    if name not in R:
        R[name] = k.rk(np.load(f'scratch/s3/{name}_oof.npy'))
        RT[name] = rankdata(np.load(f'scratch/s3/{name}_te.npy')) / len(Xt)


blends = json.load(open('scratch/s3/models_fixed_blends.json'))
for w in blends.values():
    for n in w:
        get(n)
m_ev = k.ev & k.s3
fo_h = fo[hidx]


def auc_users(score, f):
    m = m_ev & (fo_h == f)
    return np.mean([roc_auc_score(k.y14[m & (k.cut == c)], score[m & (k.cut == c)]) for c in k.ev_cuts])


def score_of(w, test=False):
    D = RT if test else R
    return sum(v * D[n] for n, v in w.items()) / sum(w.values())


base = score_of(blends['r2'])
pc_base = percut(base)
fold_base = np.array([auc_users(base, f) for f in range(5)])
for name, w in blends.items():
    s = score_of(w)
    r = k.report(s, name)
    d_cut = percut(s) - pc_base
    d_fold = np.array([auc_users(s, f) for f in range(5)]) - fold_base
    print(f'{"":40s} vs r2: cuts better {int((d_cut > 0).sum())}/7, user folds better {int((d_fold > 0).sum())}/5, '
          f'fold diffs {np.round(d_fold, 4)}', flush=True)
if len(sys.argv) > 2 and sys.argv[1] == 'save':
    w = blends[sys.argv[2]]
    s, te = score_of(w), score_of(w, test=True)
    res = show(s, 'models_blend ' + sys.argv[2])
    q = int(round(0.42 * len(te)))
    print('test: top-42% labels that change vs base blend:', len(set(np.argsort(-te)[:q]) - set(np.argsort(-base_te)[:q])), 'of', q)
    s3kit.save('models_blend', s, te, res)

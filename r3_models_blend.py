import sys, glob
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from r3_models_common import *

# robust blend search: rank average with weights in steps of 1/20 (greedy forward selection with replacement),
# checked on per-cut wins, on acc at pi = .35/.40/.45 and on a split by users (pick weights on 40% of the users,
# score on the other 60%). usage: r3_models_blend.py [save] [model names ...]
save = len(sys.argv) > 1 and sys.argv[1] == 'save'
args = sys.argv[2:] if save else sys.argv[1:]
fs = pl.read_csv('scratch/final_scores.csv')
R, RT = {}, {}
# round-2 parts: OOF from the CV files, test scores from the full refits in final_scores.csv
for name, path, col in [('r2_lr', 'oof3_lr20', 'lr'), ('r2_spline', 'oof6_spline_0.01', 'spline'), ('r2_lgb', 'oof4_lgb7', 'lgb'),
                        ('r2_lgb31', 'oof5_lgb31', 'lgb31'), ('r2_cat', 'oof5_cat60', 'cat')]:
    R[name] = k.rk(s3kit.old_oof(f'scratch/{path}.npy'))
    RT[name] = rankdata(fs[col].to_numpy()) / fs.height
# two more round-2 models that have fold-averaged test scores (te4_*)
for name, f in [('r2_lgb14', 'lgb14'), ('r2_lr45', 'lr45')]:
    R[name] = k.rk(s3kit.old_oof(f'scratch/oof4_{f}.npy'))
    RT[name] = rankdata(np.load(f'scratch/te4_{f}.npy')) / len(Xt)
names = args if args else sorted(p.split('/')[-1][:-8] for p in glob.glob('scratch/s3/models_*_oof.npy') if 'blend' not in p)
for name in names:
    R[name] = k.rk(np.load(f'scratch/s3/{name}_oof.npy'))
    RT[name] = rankdata(np.load(f'scratch/s3/{name}_te.npy')) / len(Xt)
keys = list(R)
m_ev = k.ev & k.s3
fo_h = fo[hidx]
everyone = np.ones(k.n, bool)


def auc_on(score, users):
    m = m_ev & users
    return np.mean([roc_auc_score(k.y14[m & (k.cut == c)], score[m & (k.cut == c)]) for c in k.ev_cuts])


def greedy(users, steps=20):
    w = dict.fromkeys(keys, 0)
    cur = np.zeros(k.n)
    for s in range(steps):
        best = max(keys, key=lambda n: auc_on(cur + R[n], users))
        w[best] += 1
        cur = cur + R[best]
    return {n: v / steps for n, v in w.items() if v > 0}


def score_of(w, test=False):
    D = RT if test else R
    return sum(v * D[n] for n, v in w.items())


print('single models (AUC S3 / acc S3):')
for n in keys:
    print(f'  {n:30s} {auc_on(R[n], everyone):.4f} / {k.acc(R[n], 0.40, 0.40):.4f}')
r2w = {'r2_lr': .2, 'r2_spline': .3, 'r2_lgb': .2, 'r2_lgb31': .15, 'r2_cat': .15}
for A in [(0, 1), (2, 3), (4, 0), (1, 3), (2, 4)]:
    ua = np.isin(fo_h, A)
    w = greedy(ua)
    print(f'pick on folds {A}: ' + ', '.join(f'{n} {v:.2f}' for n, v in w.items()))
    print(f'   held-out users: greedy {auc_on(score_of(w), ~ua):.4f} | round-2 blend {auc_on(score_of(r2w), ~ua):.4f}', flush=True)
w = greedy(everyone)
print('weights on all users: ' + ', '.join(f'{n} {v:.2f}' for n, v in w.items()))
s = score_of(w)
r = k.report(s, 'greedy blend (all users)')
k.report(score_of(r2w), 'round-2 blend (rebuilt)')
print('per-cut AUC  blend:', np.round(percut(s), 4))
print('per-cut AUC  base :', np.round(percut(base_oof), 4))
te = score_of(w, test=True)
q = int(round(0.42 * len(te)))
top_new, top_old = set(np.argsort(-te)[:q]), set(np.argsort(-base_te)[:q])
print(f'test: rank corr with base blend {np.corrcoef(rankdata(te), rankdata(base_te))[0, 1]:.4f}, '
      f'top-42% labels that change {len(top_new - top_old)} of {q}')
if save:
    res = show(s, 'models_blend')
    s3kit.save('models_blend', s, te, res)

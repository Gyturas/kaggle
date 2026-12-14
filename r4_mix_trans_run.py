import sys
import itertools
import numpy as np
from r4_mix_lib import *

# Mixture of Markov chains (Poisson approximation) on the transition counts of r4_mix_trans_build.py,
# evaluated like l4x (LR C=0.01, top-30 + pp / llr / pp x paid). Classes are matched to the l4 classes
# by posterior agreement on the 11-20 fit set.
# usage: r4_mix_trans_run.py K [save]
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SAVE = 'save' in sys.argv
T = np.load('scratch/s4/mix_counts_tr.npz', allow_pickle=True)
tn, src, tb = list(T['names']), T['src'], T['base']
Et = lambda N: N.astype(np.float64)[:, src] * tb[None, :]
tO20, tE20 = T['O20'].astype(np.float64), Et(T['N20'])
tOh, tEh = T['O'][h].astype(np.float64), Et(T['N'][h])
tOte, tEte = T['O_te'].astype(np.float64), Et(T['N_te'])
print(len(tn), 'transition dims', flush=True)

# the l4 posteriors on the fit set, to name the new classes
g4 = np.exp(logpost(O20, E20, np.array(L4['pi']), np.array(L4['r'])))
pi, r, L = em(tO20, tE20, K)
g = np.exp(logpost(tO20, tE20, pi, r))
if K == 4:
    p = max(itertools.permutations(range(4)), key=lambda q: sum((g[:, q[j]] * g4[:, j]).sum() for j in range(4)))
    pi, r, g = pi[list(p)], r[list(p)], g[:, list(p)]
print('pi', pi.round(3), 'churn', ((g * cancel20[:, None]).sum(0) / g.sum(0)).round(3))
print('soft agreement with l4 classes (rows = new class):')
print(np.round((g.T @ g4) / g.sum(0)[:, None], 2))
for c in range(K):
    print(f'  class {c}: ' + ' '.join(f'{n}x{r[c, j]:.2f}' for j, n in enumerate(tn) if abs(np.log(r[c, j])) > np.log(1.4)))

tag = f'mixtr{K}'
F, fn = feats_from(logpost(tOh, tEh, pi, r), paid_all[h], tag)
Ft, _ = feats_from(logpost(tOte, tEte, pi, r), paid_te, tag)
oof, pt, met = lr_cv(lambda f: (F, Ft), fn, f'lr30 + {tag}')
boot(oof)
if SAVE:
    s3kit.save(tag, oof, pt, met)
# together with the l4 group
pi4, r4 = np.array(L4['pi']), np.array(L4['r'])
G, gn = feats_from(logpost(O_all[h], E_all[h], pi4, r4), paid_all[h], 'l4')
Gt, _ = feats_from(logpost(O_te, E_te, pi4, r4), paid_te, 'l4')
oof2, pt2, met2 = lr_cv(lambda f: (np.hstack([G, F]), np.hstack([Gt, Ft])), gn + fn, f'lr30 + l4x + {tag}')
boot(oof2)
if SAVE:
    s3kit.save(f'mixl4{tag[3:]}', oof2, pt2, met2)
np.savez(f'scratch/s4/{tag}_params.npz', pi=pi, r=r, names=np.array(tn))

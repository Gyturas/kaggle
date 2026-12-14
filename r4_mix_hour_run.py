import sys
import numpy as np
from r4_mix_lib import *

# Joint mixture on the 28 level-split page counts + session-start hour bins (r4_mix_hour_build.py):
#   hour bin counts ~ Poisson(sessions * base share * r[class, bin])
# evaluated like l4x (LR C=0.01, top-30 + pp / llr / pp x paid), bootstrap against l4x.
# usage: r4_mix_hour_run.py K [save]
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
SAVE = 'save' in sys.argv
Hc = np.load('scratch/s4/mix_counts_hr.npz')
hb = Hc['base']
Ehr = lambda O: O.sum(1, keepdims=True) * hb[None, :]
H20, Hh, Hte = Hc['O20'].astype(np.float64), Hc['O'][h].astype(np.float64), Hc['O_te'].astype(np.float64)
A20, B20 = np.hstack([O20, H20]), np.hstack([E20, Ehr(H20)])
Ah, Bh = np.hstack([O_all[h], Hh]), np.hstack([E_all[h], Ehr(Hh)])
Ate, Bte = np.hstack([O_te, Hte]), np.hstack([E_te, Ehr(Hte)])

pi, r, L = em(A20, B20, K)
if K == 4:
    st = (np.array(L4['pi']), np.hstack([np.array(L4['r']), np.ones((4, H20.shape[1]))]))
    pi2, r2, L2 = em(A20, B20, K, init=st)
    print('loglik random starts %.1f, start from l4 %.1f' % (L, L2))
    if L2 > L:
        pi, r, L = pi2, r2, L2
    p = align(r, np.array(L4['r']))
    pi, r = pi[p], r[p]
g = np.exp(logpost(A20, B20, pi, r))
g4 = np.exp(logpost(O20, E20, np.array(L4['pi']), np.array(L4['r'])))
print('pi', pi.round(3), 'churn', ((g * cancel20[:, None]).sum(0) / g.sum(0)).round(3))
print('soft agreement with l4 classes (rows = new class):')
print(np.round((g.T @ g4) / g.sum(0)[:, None], 2))
for c in range(K):
    print(f'  class {c}: hour mult', r[c, 28:].round(2), '| ' + ' '.join(
        f'{n}x{r[c, j]:.2f}' for j, n in enumerate(names) if abs(np.log(r[c, j])) > np.log(1.25)))
# how sharp are the posteriors on the eval rows, old vs new
gh_new = np.exp(logpost(Ah, Bh, pi, r))
gh_old = np.exp(logpost(O_all[h], E_all[h], np.array(L4['pi']), np.array(L4['r'])))
print('mean max posterior on harness rows: l4 %.3f, with hours %.3f' % (gh_old.max(1).mean(), gh_new.max(1).mean()))

tag = f'mixhr{K}'
F, fn = feats_from(logpost(Ah, Bh, pi, r), paid_all[h], tag)
Ft, _ = feats_from(logpost(Ate, Bte, pi, r), paid_te, tag)
oof, pt, met = lr_cv(lambda f: (F, Ft), fn, f'lr30 + {tag}')
boot(oof)
if SAVE:
    s3kit.save(tag, oof, pt, met)
np.savez(f'scratch/s4/{tag}_params.npz', pi=pi, r=r)

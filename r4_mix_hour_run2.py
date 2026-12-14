import sys
import numpy as np
from r4_mix_lib import *

# Joint mixture: 28 level-split page counts + session-timing dimensions (r4_mix_hour_build2.py), K classes.
# specs (comma list), each = parts joined by '+':
#   b8 / b12 / b24 / b6 : session-start hour in 8 / 12 / 24 / 6 equal bins   ~ Poisson(sessions * share * r)
#   we                  : weekend / weekday session starts (2 dims)
#   ns                  : sessions per song (1 dim, expected = paid songs * a_p + free songs * a_f)
# usage: r4_mix_hour_run2.py b8,b24,b8+we K [save]
SPECS = sys.argv[1].split(',')
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SAVE = 'save' in sys.argv
Hc = np.load('scratch/s4/mix_counts_hr2.npz')
hc = list(Hc['cols'])
R = {'fit': Hc['O20'].astype(np.float64), 'h': Hc['O'][h].astype(np.float64), 'te': Hc['O_te'].astype(np.float64)}
SP = {'fit': (sp20, sf20), 'h': (sp_all[h], sf_all[h]), 'te': (sp_te, sf_te)}
# sessions per song by level (least squares on the fit set, like r3_latent_build2.py)
a_ns = np.linalg.lstsq(np.column_stack([sp20, sf20]), R['fit'][:, hc.index('ns')], rcond=None)[0]
print('sessions per song (paid, free):', a_ns.round(4))


def dims(spec, part):
    """extra O / E columns for one spec on one row set"""
    X = R[part]
    ns = X[:, hc.index('ns')]
    hrs = X[:, :24]
    Os, Es = [], []
    for p in spec.split('+'):
        if p.startswith('b'):
            nb = int(p[1:])
            Ob = hrs.reshape(len(X), nb, 24 // nb).sum(2)
            share = R['fit'][:, :24].reshape(-1, nb, 24 // nb).sum(2).sum(0)
            share = share / share.sum()
            Os.append(Ob), Es.append(ns[:, None] * share[None, :])
        elif p == 'we':
            we = X[:, hc.index('we')]
            s = R['fit'][:, hc.index('we')].sum() / R['fit'][:, hc.index('ns')].sum()
            Os.append(np.column_stack([we, ns - we])), Es.append(np.column_stack([ns * s, ns * (1 - s)]))
        elif p == 'ns':
            sp, sf = SP[part]
            Os.append(ns[:, None]), Es.append((sp * a_ns[0] + sf * a_ns[1])[:, None])
    return np.hstack(Os), np.hstack(Es)


g4 = np.exp(logpost(O20, E20, np.array(L4['pi']), np.array(L4['r'])))
for spec in SPECS:
    o20, e20 = dims(spec, 'fit')
    A20, B20 = np.hstack([O20, o20]), np.hstack([E20, e20])
    pi, r, L = em(A20, B20, K)
    if K == 4:
        st = (np.array(L4['pi']), np.hstack([np.array(L4['r']), np.ones((4, o20.shape[1]))]))
        pi2, r2, L2 = em(A20, B20, K, init=st)
        if L2 > L:
            pi, r, L = pi2, r2, L2
        p = align(r, np.array(L4['r']))
        pi, r = pi[p], r[p]
    g = np.exp(logpost(A20, B20, pi, r))
    print(f'\n[{spec}] K={K} pi', pi.round(3), 'churn', ((g * cancel20[:, None]).sum(0) / g.sum(0)).round(3), flush=True)
    for c in range(K):
        print(f'  class {c}: extra mult', r[c, 28:].round(2), '| ' + ' '.join(
            f'{n}x{r[c, j]:.2f}' for j, n in enumerate(names) if abs(np.log(r[c, j])) > np.log(1.4)))
    oh, eh = dims(spec, 'h')
    ot, et = dims(spec, 'te')
    tag = 'mix' + spec.replace('+', '') + ('' if K == 4 else f'k{K}')
    F, fn = feats_from(logpost(np.hstack([O_all[h], oh]), np.hstack([E_all[h], eh]), pi, r), paid_all[h], tag)
    Ft, _ = feats_from(logpost(np.hstack([O_te, ot]), np.hstack([E_te, et]), pi, r), paid_te, tag)
    oof, pt, met = lr_cv(lambda f: (F, Ft), fn, f'lr30 + {tag}')
    boot(oof)
    if SAVE:
        s3kit.save(tag, oof, pt, met)
    np.savez(f'scratch/s4/{tag}_params.npz', pi=pi, r=r)

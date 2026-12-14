import sys
import numpy as np
from r4_mix_lib import *

# Joint mixture: 28 level-split page counts + sessionId-band bins (r4_mix_sid_build.py) [+ 8 hour bins],
# bins ~ Poisson(sessions * base share * r[class, bin]). Evaluated like l4x, bootstrap against l4x.
# usage: r4_mix_sid2_run.py q,q+b8 K [save] [sid2|sid3]   (period-split fine bins of r4_mix_sid2/3_build.py)
SPECS = sys.argv[1].split(',')
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SAVE = 'save' in sys.argv
V2 = 'sid2' in sys.argv or 'sid3' in sys.argv
VN = 'sid3' if 'sid3' in sys.argv else 'sid2'
Q = np.load(f'scratch/s4/mix_counts_{VN}.npz' if V2 else 'scratch/s4/mix_counts_sid.npz')
qc = list(Q['cols'])
NQ = sum(c.startswith('q') for c in qc)
Hh = np.load('scratch/s4/mix_counts_hr2.npz')
R = {'fit': (Q['O20'], Hh['O20']), 'h': (Q['O'][h], Hh['O'][h]), 'te': (Q['O_te'], Hh['O_te'])}


def dims(spec, part):
    q, hr = (x.astype(np.float64) for x in R[part])
    qf, hf = (x.astype(np.float64) for x in R['fit'])
    Os, Es = [], []
    for p in spec.split('+'):
        if p == 'q':
            share = qf[:, :NQ].sum(0) / qf[:, :NQ].sum()
            Os.append(q[:, :NQ]), Es.append(q[:, :NQ].sum(1, keepdims=True) * share[None, :])
        elif p == 'b8':
            Ob = hr[:, :24].reshape(len(hr), 8, 3).sum(2)
            share = hf[:, :24].reshape(-1, 8, 3).sum(2).sum(0)
            share = share / share.sum()
            Os.append(Ob), Es.append(Ob.sum(1, keepdims=True) * share[None, :])
    return np.hstack(Os), np.hstack(Es)


for spec in SPECS:
    o20, e20 = dims(spec, 'fit')
    A20, B20 = np.hstack([O20, o20]), np.hstack([E20, e20])
    pi, r, L = em(A20, B20, K)
    if K == 4:
        st = (np.array(L4['pi']), np.hstack([np.array(L4['r']), np.ones((4, o20.shape[1]))]))
        pi2, r2, L2 = em(A20, B20, K, init=st)
        print('loglik random %.1f, from l4 %.1f' % (L, L2))
        if L2 > L:
            pi, r, L = pi2, r2, L2
        p = align(r, np.array(L4['r']))
        pi, r = pi[p], r[p]
    g = np.exp(logpost(A20, B20, pi, r))
    print(f'\n[{spec}] K={K} pi', pi.round(3), 'churn', ((g * cancel20[:, None]).sum(0) / g.sum(0)).round(3),
          'mean max posterior %.3f' % g.max(1).mean(), flush=True)
    for c in range(K):
        print(f'  class {c}: q-bin mult', r[c, 28:28 + min(NQ, 13)].round(2), '| ' + ' '.join(
            f'{n}x{r[c, j]:.2f}' for j, n in enumerate(names) if abs(np.log(r[c, j])) > np.log(1.4)))
    oh, eh = dims(spec, 'h')
    ot, et = dims(spec, 'te')
    tag = (f'mix{VN}' if V2 else 'mixsid') + spec.replace('+', '').replace('q', '') + f'k{K}'
    lgh = logpost(np.hstack([O_all[h], oh]), np.hstack([E_all[h], eh]), pi, r)
    print('  mean max posterior on harness rows %.3f' % np.exp(lgh).max(1).mean())
    F, fn = feats_from(lgh, paid_all[h], tag)
    Ft, _ = feats_from(logpost(np.hstack([O_te, ot]), np.hstack([E_te, et]), pi, r), paid_te, tag)
    oof, pt, met = lr_cv(lambda f: (F, Ft), fn, f'lr30 + {tag}')
    boot(oof)
    if SAVE:
        s3kit.save(tag, oof, pt, met)
    np.savez(f'scratch/s4/{tag}_params.npz', pi=pi, r=r)

import sys
import numpy as np
from r4_shift_common import *

# shift agent: accuracy (top q = pi labelled 1, pi = .35/.40/.45) of saved OOFs on eval cuts (y14) and late cuts (y7),
# plain and test-weighted (song_all), designs N and T, plus a user-cluster bootstrap of new - ref (200 reps)
# argv: new,ref
new, ref = sys.argv[1].split(',')
A, R = np.load(f'scratch/s4/shift_oof_{new}.npz'), np.load(f'scratch/s4/shift_oof_{ref}.npz')
m_ev = np.zeros(len(cut), bool)
m_ev[hidx] = k.ev & k.s3
m_la = late & s3_7


def cut_acc(y, s, wb, pi):
    o = np.argsort(-s, kind='stable')
    ys, wb = y[o], wb[o]
    p1 = (wb * (ys == 1)).sum() / wb.sum()
    w = wb * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(w) / w.sum()
    tp = np.cumsum(w * (ys == 1)) / w.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def acc(s, w, which):
    m, y, cs = (m_ev, y14, k.ev_cuts) if which == 'eval' else (m_la, y7, late_cuts)
    return np.mean([cut_acc(y[m & (cut == c)], s[m & (cut == c)], w[m & (cut == c)], pi) for c in cs for pi in (.35, .40, .45)])


_, inv = np.unique(uid, return_inverse=True)
for d in ('N', 'T'):
    a, r = A[d].astype(np.float64), R[d].astype(np.float64)
    one = np.ones(len(cut))
    line = []
    for which in ('eval', 'late'):
        for wn, w in (('', one), (' tw', wtest)):
            line.append(f'{which}{wn} {acc(a, w, which):.4f} vs {acc(r, w, which):.4f}')
    print(f'[{d}] acc {new} vs {ref}: ' + ' | '.join(line), flush=True)
    rng = np.random.default_rng(1)
    D = np.zeros((200, 4))
    for b in range(200):
        wb = rng.poisson(1.0, inv.max() + 1).astype(float)[inv]
        D[b] = [acc(a, wb, 'eval') - acc(r, wb, 'eval'), acc(a, wb * wtest, 'eval') - acc(r, wb * wtest, 'eval'),
                acc(a, wb, 'late') - acc(r, wb, 'late'), acc(a, wb * wtest, 'late') - acc(r, wb * wtest, 'late')]
    print(f'[{d}] boot acc diff: ' + ' | '.join(f'{n} {D[:, j].mean():+.4f} [{np.quantile(D[:, j], .025):+.4f}, {np.quantile(D[:, j], .975):+.4f}]'
                                                for j, n in enumerate(['eval', 'eval tw', 'late', 'late tw'])), flush=True)

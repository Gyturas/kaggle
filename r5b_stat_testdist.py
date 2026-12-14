# round 5b stat lens, step 5: does the test's per-block score distribution look like the pseudo-test's?
# compare, for global top-x rules (ranks within the population, the only comparable scale for rank-blended scores),
# the share of each block that is labelled: test (final model te scores) vs pseudo-test (final-model OOF, eval cuts;
# oof9 on eval + held-out cuts), with make-up pi_b. Binomial z for the test count given the pseudo-test share.
import numpy as np
import polars as pl
from r5b_stat_lib import *

te = pl.read_parquet('scratch/s5/r5b_stat_test.parquet')
ts, tb = te['s'].to_numpy(), te['blk'].to_numpy()
XS = [0.05, 0.10, 0.20, 0.30, 0.38, 0.50, 0.60, 0.70, 0.80]


def test_shares(x):
    o = np.argsort(-ts, kind='stable')
    lab = np.zeros(len(ts)); lab[o[:int(round(x * len(ts)))]] = 1
    return np.array([lab[tb == b].mean() for b in range(4)])


def pseudo_shares(D, cuts, pi, x):
    sh = np.zeros(4)
    for c in cuts:
        m = D['cut'] == c
        bb, yy, ss = D['blk'][m], D['y'][m], D['s'][m]
        w = np.zeros(m.sum())
        for b in range(4):
            mb = bb == b
            w[mb & (yy == 1)] = NB[b] * pi[b] / (mb & (yy == 1)).sum()
            w[mb & (yy == 0)] = NB[b] * (1 - pi[b]) / (mb & (yy == 0)).sum()
        o = np.argsort(-ss, kind='stable')
        F = np.cumsum(w[o]) / w.sum()
        k = np.searchsorted(F, x)
        lab = np.zeros(m.sum()); lab[o[:k]] = 1
        sh += np.array([(w * lab)[bb == b].sum() / NB[b] for b in range(4)]) / len(cuts)
    return sh


DA = load('audit')
D9 = load('oof9')
EV = [c for c in np.unique(DA['cut']) if c >= d('2018-10-31')]
L10 = [c for c in np.unique(D9['cut']) if c >= d('2018-10-31')]
E12 = [c for c in np.unique(DA['cut']) if c <= d('2018-10-19')]
for pi, ptag in [(PI_MK, 'make-up'), (np.array([0.227, 0.55, 0.427, 0.12]), 'pi3=.12')]:
    print(f'=== pi_b {ptag}: share of each block inside the global top x (test | pseudo final-model eval | pseudo oof9 late10 | pseudo final-model early) and z of the test count')
    for x in XS:
        t = test_shares(x)
        pa, p9, pe = pseudo_shares(DA, EV, pi, x), pseudo_shares(D9, L10, pi, x), pseudo_shares(DA, E12, pi, x)
        z = (t - pa) * NB / np.sqrt(NB * pa * (1 - pa) + 1e-9)
        print(f'  x {x:.2f}: ' + ' | '.join(f'b{b} {t[b]:.3f} {pa[b]:.3f} {p9[b]:.3f} {pe[b]:.3f} z {z[b]:+.1f}' for b in range(4)))

# round 5b stat lens, step 7: which pi_2 / pi_3 / pi_1 does the test's own score distribution support?
# the only comparable scale is the rank inside the population: for global top-x rules, the share of block b labelled in the
# test vs in the pseudo-test built with a given pi vector (final-model OOF, eval cuts; overall share kept at .26 via pi_0).
# chi2-like discrepancy over x in XS (binomial variance), per block, as pi_b moves across its plausible range.
import numpy as np
import polars as pl
from r5b_stat_lib import *

te = pl.read_parquet('scratch/s5/r5b_stat_test.parquet')
ts, tb = te['s'].to_numpy(), te['blk'].to_numpy()
XS = [0.05, 0.10, 0.20, 0.30, 0.38, 0.45, 0.50, 0.60, 0.70]
o = np.argsort(-ts, kind='stable')
TS = []
for x in XS:
    lab = np.zeros(len(ts)); lab[o[:int(round(x * len(ts)))]] = 1
    TS.append([lab[tb == b].mean() for b in range(4)])
TS = np.array(TS)
DA = load('audit')
EV = [c for c in np.unique(DA['cut']) if c >= d('2018-10-31')]
prep = []
for c in EV:
    m = DA['cut'] == c
    bb, yy, ss = DA['blk'][m], DA['y'][m], DA['s'][m]
    oo = np.argsort(-ss, kind='stable')
    prep.append((bb[oo], yy[oo]))


def pseudo(pi):
    out = np.zeros((len(XS), 4))
    for bb, yy in prep:
        w = np.zeros(len(bb))
        for b in range(4):
            mb = bb == b
            w[mb & (yy == 1)] = NB[b] * pi[b] / (mb & (yy == 1)).sum()
            w[mb & (yy == 0)] = NB[b] * (1 - pi[b]) / (mb & (yy == 0)).sum()
        F = np.cumsum(w) / w.sum()
        for i, x in enumerate(XS):
            k = np.searchsorted(F, x)
            out[i] += np.array([w[:k][bb[:k] == b].sum() / NB[b] for b in range(4)]) / len(prep)
    return out


def disc(pi, b):
    p = pseudo(pi)[:, b]
    v = NB[b] * p * (1 - p) + 1.0
    return (((TS[:, b] - p) * NB[b]) ** 2 / v).sum(), p


for b, grid in [(2, [0.33, 0.37, 0.40, 0.427, 0.46, 0.50]), (3, [0.05, 0.079, 0.10, 0.13, 0.16, 0.20]), (1, [0.45, 0.50, 0.55, 0.60, 0.65, 0.70])]:
    print(f'block {b}: test shares over x {XS}: {np.round(TS[:, b], 3).tolist()}')
    for v in grid:
        pi = PI_MK.copy(); pi[b] = v
        pi[0] = (0.26 * NT - (NB[1:] * pi[1:]).sum()) / NB[0]
        s, p = disc(pi, b)
        print(f'   pi_{b} {v:.3f} (pi_0 {pi[0]:.3f}): discrepancy {s:6.1f} | pseudo shares {np.round(p, 3).tolist()}')

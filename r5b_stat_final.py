# round 5b stat lens, step 6:
#  (1) the final model's own OOF (audit_blend_lr7_lgb3, cuts 10-08..11-06): per-block cand - file and block-2-only - file,
#      stratified user-cluster bootstrap with pi_b drawn
#  (2) sensitivity of each block's gain to the corners of the pi_b ranges (oof9, all 33 cuts and late 10 cuts)
#  (3) realized-test predictive distribution of the bacc difference (Bernoulli outcomes of the flipped test users)
import numpy as np
from r5b_stat_lib import *

rng = np.random.default_rng(7)
VEC = {'cand': Q_CAND, 'b2only': np.array([Q_FILE[0], 1.0, 0.75, Q_FILE[3]])}


def per_block(C, cis, pi, cnt=None):
    return {nm: C.diff(v, Q_FILE, pi, cnt=cnt, cis=cis).mean(0) for nm, v in VEC.items()}


DA = load('audit')
ca = list(np.unique(DA['cut']))
CA = Curves(DA, ca, blocks=(1, 2, 3))
PER = {'early 10-08..10-19': [i for i, c in enumerate(ca) if c <= d('2018-10-19')],
       'mid 10-20..10-30': [i for i, c in enumerate(ca) if d('2018-10-20') <= c <= d('2018-10-30')],
       'eval 10-31..11-06': [i for i, c in enumerate(ca) if c >= d('2018-10-31')],
       'all 10-08..11-06': list(range(len(ca)))}
ub = {b: np.where(DA['ublk'] == b)[0] for b in (1, 2, 3)}
print('(1) final-model OOF: point (make-up pi) and bootstrap (pi drawn, B=1000)')
store = {pn: {nm: [] for nm in VEC} for pn in PER}
for rep in range(1000):
    cnt = np.zeros(DA['nu'])
    for b, u in ub.items():
        cnt[u] = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
    pi = sample_pi(rng, 1)[0]
    rates_cache = None
    for pn, cis in PER.items():
        r = per_block(CA, cis, pi, cnt)
        for nm in VEC:
            store[pn][nm].append(r[nm])
for pn, cis in PER.items():
    pt = per_block(CA, cis, PI_MK)
    for nm in VEC:
        a = np.array(store[pn][nm])
        tot = a.sum(1)
        print(f'  {pn:20s} {nm:6s}-file: point {pt[nm].sum():+.4f} (b1 {pt[nm][0]:+.4f} b2 {pt[nm][1]:+.4f} b3 {pt[nm][2]:+.4f}) | boot mean {tot.mean():+.4f} '
              f'90% [{np.quantile(tot, .05):+.4f}, {np.quantile(tot, .95):+.4f}] P>0 {np.mean(tot > 0):.2f} | per-block P>0 ' +
              ' '.join(f'{np.mean(a[:, j] > 0):.2f}' for j in range(3)))

print('\n(2) oof9: block gains at the corners of the pi ranges (overall share .24/.26), cand - file')
D9 = load('oof9')
c9 = list(np.unique(D9['cut']))
C9 = Curves(D9, c9, blocks=(1, 2, 3))
late = [i for i, c in enumerate(c9) if c >= d('2018-10-31')]
for p1 in (0.50, 0.65):
    for p2 in (0.37, 0.46):
        for p3 in (0.05, 0.10):
            for tot in (0.24, 0.26):
                p0 = (tot * NT - NB[1] * p1 - NB[2] * p2 - NB[3] * p3) / NB[0]
                pi = np.array([p0, p1, p2, p3])
                a = C9.diff(Q_CAND, Q_FILE, pi).mean(0)
                l = C9.diff(Q_CAND, Q_FILE, pi, cis=late).mean(0)
                if tot == 0.26:
                    print(f'  pi1 {p1:.2f} pi2 {p2:.2f} pi3 {p3:.2f} (pi0 {p0:.3f}): all cuts b1 {a[0]:+.4f} b2 {a[1]:+.4f} b3 {a[2]:+.4f} total {a.sum():+.4f} | late10 total {l.sum():+.4f} (b2 {l[1]:+.4f})')

print('\n(3) realized-test difference: band precisions from the oof9 bootstrap (pi drawn), Bernoulli outcomes of the flipped users')
bt = np.load('scratch/s5/r5b_stat_boot.npy', allow_pickle=True).item()
NFLIP = {1: 5, 2: 30, 3: 8}
SIGN = {1: -1, 2: +1, 3: -1}
for pn in ('late10', 'early', 'all'):
    real_c, real_b2, exp_c = [], [], []
    for r_in, _, pi_s, _ in bt['draws']:
        P = (NB * pi_s).sum(); N = NT - P
        g = 0.0; g2 = 0.0; e = 0.0
        for b in (1, 2, 3):
            pr = r_in[(2, pn, 'prec', b)]
            k = rng.binomial(NFLIP[b], min(max(pr, 0), 1))
            v = SIGN[b] * 0.5 * (k / P - (NFLIP[b] - k) / N)
            e += SIGN[b] * 0.5 * NFLIP[b] * (pr / P - (1 - pr) / N)
            g += v
            if b == 2:
                g2 = v
        real_c.append(g); real_b2.append(g2); exp_c.append(e)
    for nm, v in [('cand', real_c), ('b2only', real_b2)]:
        v = np.array(v)
        print(f'  precisions from {pn:6s}: {nm:6s}-file realized on the full test: mean {v.mean():+.4f} sd {v.std():.4f} 90% [{np.quantile(v, .05):+.4f}, {np.quantile(v, .95):+.4f}] P>0 {np.mean(v > 0):.2f} P<0 {np.mean(v < 0):.2f}')
    print(f'      (expected-value version of cand from band precisions: mean {np.mean(exp_c):+.4f})')

# round 5b stat lens, step 4: user-cluster bootstrap (multinomial resampling of users with duplicates, stratified by block;
# every row of a drawn user enters with its multiplicity) of cand - file, per block, with pi_b
#   fixed (make-up, hazard) or drawn from the plausible ranges (block 1 .50-.65, block 2 .37-.46, block 3 .05-.10,
#   block 0 so that the overall share is .24-.26).
# periods: late10 = 10-31..11-09 (used to pick the vector), ho = 11-07..11-09, early = 10-08..10-19 (never used, no shared
#   label days with the late cuts), mid = 10-20..10-30, all = 33 cuts.
# nested OOB: shares tuned on the in-bag users' eval cuts (make-up pi_b), scored on the out-of-bag users (pi_b drawn).
import numpy as np
from r5b_stat_lib import *

B = 2000
D = load('oof9')
allcuts = list(np.unique(D['cut']))
C = Curves(D, allcuts, blocks=(1, 2, 3))
ci_of = {c: i for i, c in enumerate(allcuts)}
PER = {'late10': [c for c in allcuts if c >= d('2018-10-31')],
       'ho': [c for c in allcuts if c >= d('2018-11-07')],
       'early': [c for c in allcuts if c <= d('2018-10-19')],
       'mid': [c for c in allcuts if d('2018-10-20') <= c <= d('2018-10-30')],
       'all': allcuts}
EVI = [ci_of[c] for c in allcuts if d('2018-10-31') <= c <= d('2018-11-06')]
VEC = {'cand': Q_CAND, 'b2only': np.array([Q_FILE[0], 1.0, 0.75, Q_FILE[3]])}
BANDS = {1: (Q_CAND[1], 1.0), 2: (Q_FILE[2], Q_CAND[2]), 3: (Q_CAND[3], Q_FILE[3])}


def evaluate(cnt, pis, q_tuned=None):
    """for each period and each pi in pis: per-block gains of each vector vs file, band precisions (pseudo-test)"""
    res = {}
    rates = {(ci, b): C.rates(ci, b, cnt)[:2] for ci in range(len(allcuts)) for b in (1, 2, 3)}
    for k, pi in enumerate(pis):
        P, N = PN(pi)
        vecs = dict(VEC)
        if q_tuned is not None:
            vecs['tuned'] = q_tuned
            vecs['shrunk'] = (q_tuned + Q_FILE) / 2
        per_cut = {}
        for ci in range(len(allcuts)):
            row = {}
            for b in (1, 2, 3):
                tpr, fpr = rates[(ci, b)]
                F = pi[b] * tpr + (1 - pi[b]) * fpr
                qs = np.array([Q_FILE[b]] + [v[b] for v in vecs.values()] + list(BANDS[b]))
                tq, fq = np.interp(qs, F, tpr), np.interp(qs, F, fpr)
                g = 0.5 * NB[b] * (pi[b] * tq / P - (1 - pi[b]) * fq / N)
                for j, nm in enumerate(vecs):
                    row[(nm, b)] = g[1 + j] - g[0]
                lo, hi = BANDS[b]
                row[('prec', b)] = pi[b] * (tq[-1] - tq[-2]) / (hi - lo)
            per_cut[ci] = row
        for pn, cuts in PER.items():
            cis = [ci_of[c] for c in cuts]
            for key in per_cut[cis[0]]:
                res[(k, pn) + key] = np.mean([per_cut[ci][key] for ci in cis])
    return res


rng = np.random.default_rng(2026)
ub = {b: np.where(D['ublk'] == b)[0] for b in (1, 2, 3)}
print('users per block in the S3-11 table:', {b: len(v) for b, v in ub.items()})
PIS_FIXED = [PI_MK, PI_HZ]
point = evaluate(None, PIS_FIXED + [np.array([0.22, 0.575, 0.415, 0.075])])
draws = []
for rep in range(B):
    cnt = np.zeros(D['nu'])
    for b, u in ub.items():
        cnt[u] = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
    pi_s = sample_pi(rng, 1)[0]
    # nested: tune on in-bag eval cuts with make-up pi
    G = C.g(QG, PI_MK, cnt=cnt, cis=EVI).mean(0)
    qt = Q_FILE.copy(); qt[1:] = QG[G.argmax(1)]
    r_in = evaluate(cnt, PIS_FIXED + [pi_s], q_tuned=qt)
    oob = (cnt == 0).astype(float)
    r_oob = evaluate(oob, [pi_s], q_tuned=qt)
    draws.append((r_in, r_oob, pi_s, qt))
    if rep % 200 == 0:
        print('rep', rep, flush=True)
np.save('scratch/s5/r5b_stat_boot.npy', {'point': point, 'draws': draws}, allow_pickle=True)


def summ(vals):
    v = np.array(vals)
    return f'mean {v.mean():+.4f} sd {v.std():.4f} 90% [{np.quantile(v, .05):+.4f}, {np.quantile(v, .95):+.4f}] P>0 {np.mean(v > 0):.2f}'


print('\n--- point estimates (full data), total over blocks 1-3, x1 (bacc units)')
for k, ptag in enumerate(['make-up', 'hazard', 'mid-range']):
    for pn in PER:
        tot = sum(point[(k, pn, 'cand', b)] for b in (1, 2, 3))
        tot2 = sum(point[(k, pn, 'b2only', b)] for b in (1, 2, 3))
        print(f'  {ptag:9s} {pn:6s}: cand-file {tot:+.4f} (b1 {point[(k, pn, "cand", 1)]:+.4f} b2 {point[(k, pn, "cand", 2)]:+.4f} b3 {point[(k, pn, "cand", 3)]:+.4f}) '
              f'| b2-only {tot2:+.4f} | band precision b1 {point[(k, pn, "prec", 1)]:.3f} b2 {point[(k, pn, "prec", 2)]:.3f} b3 {point[(k, pn, "prec", 3)]:.3f} (break-even {PN([PI_MK, PI_HZ, np.array([0.22, 0.575, 0.415, 0.075])][k])[0] / NT:.3f})')

print('\n--- bootstrap, fixed candidate vs file (in-bag = all resampled users)')
for k, ptag in enumerate(['make-up', 'hazard', 'pi drawn']):
    for pn in PER:
        tot = [sum(r[(k, pn, 'cand', b)] for b in (1, 2, 3)) for r, _, _, _ in draws]
        print(f'  {ptag:9s} {pn:6s}: cand-file {summ(tot)}')
        if pn in ('late10', 'early', 'all') and k == 2:
            for b in (1, 2, 3):
                print(f'        block {b}: {summ([r[(k, pn, "cand", b)] for r, _, _, _ in draws])} | band precision mean {np.mean([r[(k, pn, "prec", b)] for r, _, _, _ in draws]):.3f} '
                      f'90% [{np.quantile([r[(k, pn, "prec", b)] for r, _, _, _ in draws], .05):.3f}, {np.quantile([r[(k, pn, "prec", b)] for r, _, _, _ in draws], .95):.3f}]')
            print(f'        b2-only: {summ([sum(r[(k, pn, "b2only", b)] for b in (1, 2, 3)) for r, _, _, _ in draws])}')

print('\n--- nested OOB: shares tuned on in-bag eval cuts (make-up pi), scored on out-of-bag users with drawn pi')
qt = np.array([x[3][1:] for x in draws])
print('  tuned shares mean', np.round(qt.mean(0), 3).tolist(), '5-95%', np.round(np.quantile(qt, .05, 0), 2).tolist(), np.round(np.quantile(qt, .95, 0), 2).tolist())
for pn in PER:
    for nm in ('tuned', 'shrunk', 'cand', 'b2only'):
        print(f'  {pn:6s} {nm:7s}-file: {summ([sum(ro[(0, pn, nm, b)] for b in (1, 2, 3)) for _, ro, _, _ in draws])}')

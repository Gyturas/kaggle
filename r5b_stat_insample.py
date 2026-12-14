# round 5b stat lens, step 2: weights check, reproduce the lead's in-sample numbers, per-cut differences on all 33 cuts
import numpy as np
from r5b_stat_lib import *

D = load('oof9')
allcuts = np.unique(D['cut'])
EV = [c for c in allcuts if d('2018-10-31') <= c <= d('2018-11-06')]
HO = [c for c in allcuts if d('2018-11-07') <= c <= d('2018-11-09')]
print('cuts', len(allcuts), allcuts[0], '..', allcuts[-1], '| eval', len(EV), 'held-out', len(HO))

# (1) the weights reproduce the test's block counts and churner shares (check on every eval/held-out cut)
for pi, tag in [(PI_MK, 'make-up'), (PI_HZ, 'hazard')]:
    worst = 0
    for c in EV + HO:
        m = D['cut'] == c
        w = np.zeros(m.sum())
        bb, yy = D['blk'][m], D['y'][m]
        for b in range(4):
            mb = bb == b
            w[mb & (yy == 1)] = NB[b] * pi[b] / (mb & (yy == 1)).sum()
            w[mb & (yy == 0)] = NB[b] * (1 - pi[b]) / (mb & (yy == 0)).sum()
        cnt = np.array([w[bb == b].sum() for b in range(4)])
        sh = np.array([(w * yy)[bb == b].sum() / w[bb == b].sum() for b in range(4)])
        worst = max(worst, np.abs(cnt - NB).max(), np.abs(sh - pi).max())
    P, N = PN(pi)
    print(f'{tag}: max |weighted block count - n_b|, |weighted share - pi_b| over cuts = {worst:.2e} | P {P:.1f} N {N:.1f} overall pi {P / NT:.4f}')

# (2) global top-q rule in the pseudo-test (same weights): per-block shares at q=.38 (lead: 0.32/0.99/0.64/0.03)
def glob_shares(cuts, pi, q):
    sh, ba = np.zeros(4), []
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
        lab = np.zeros(m.sum())
        k = np.searchsorted(F, q)
        lab[o[:k]] = 1
        # fractional boundary row
        prev = F[k - 1] if k > 0 else 0
        lab[o[k]] = (q - prev) / (F[k] - prev)
        sh += np.array([(w * lab)[bb == b].sum() / NB[b] for b in range(4)]) / len(cuts)
        P, N = PN(pi)
        ba.append(0.5 * ((w * lab * yy).sum() / P + (w * (1 - lab) * (1 - yy)).sum() / N))
    return sh, np.mean(ba)


C = Curves(D, EV + HO)
iev, iho = list(range(len(EV))), list(range(len(EV), len(EV) + len(HO)))
for pi, tag in [(PI_MK, 'make-up'), (PI_HZ, 'hazard')]:
    for nm, cuts, cis in [('eval', EV, iev), ('held-out', HO, iho)]:
        sh, ba = glob_shares(cuts, pi, 0.38)
        # cross-check: the global rule's bacc equals 0.5 + sum_b g_b(its own block shares)
        gsum = 0.5 + np.mean([sum(C.g(np.array([sh[b]]), pi, cis=[ci], blocks=[b])[0, 0, 0] for b in range(4)) for ci in cis])
        G = C.g(QG, pi, cis=cis).mean(0)  # (block, grid)
        best = QG[G.argmax(1)]
        vb = 0.5 + G.max(1).sum()
        vf = 0.5 + sum(C.g(np.array([Q_FILE[b]]), pi, cis=cis, blocks=[b]).mean(0)[0, 0] for b in range(4))
        vc = 0.5 + sum(C.g(np.array([Q_CAND[b]]), pi, cis=cis, blocks=[b]).mean(0)[0, 0] for b in range(4))
        print(f'{tag:8s} {nm:8s}: global q.38 shares {np.round(sh, 3).tolist()} bacc {ba:.4f} (via g: {gsum:.4f}) | best block shares {best.tolist()} '
              f'bacc {vb:.4f} | file {vf:.4f} cand {vc:.4f} cand-file {vc - vf:+.4f} | best-file {vb - vf:+.4f}')

# (3) per-cut cand - file on every cut 10-08..11-09 (cuts before 10-31 were never used to pick the vector)
CA = Curves(D, list(allcuts), blocks=(1, 2, 3))
print('\nper-cut cand - file (x1e4) by block 1/2/3 and total, make-up pi | hazard pi total')
rows = []
for ci, c in enumerate(allcuts):
    a = CA.diff(Q_CAND, Q_FILE, PI_MK, cis=[ci])[0]
    h = CA.diff(Q_CAND, Q_FILE, PI_HZ, cis=[ci])[0].sum()
    rows.append((c, *a, a.sum(), h))
    print(f'  {str(c)}: ' + ' '.join(f'{x * 1e4:+6.1f}' for x in a) + f' | {a.sum() * 1e4:+6.1f} | {h * 1e4:+6.1f}')
R = np.array([r[1:] for r in rows])
cc = np.array([r[0] for r in rows])
for lo, hi in [('2018-10-08', '2018-10-19'), ('2018-10-20', '2018-10-30'), ('2018-10-31', '2018-11-06'), ('2018-11-07', '2018-11-09'), ('2018-10-08', '2018-10-30')]:
    m = (cc >= d(lo)) & (cc <= d(hi))
    print(f'  mean cuts {lo[5:]}..{hi[5:]}: blocks ' + ' '.join(f'{x * 1e4:+6.1f}' for x in R[m, :3].mean(0)) + f' | total {R[m, 3].mean() * 1e4:+6.1f} | hazard {R[m, 4].mean() * 1e4:+6.1f}')

# (4) same in-sample numbers with the final model's own OOF (cuts <= 11-06)
DA = load('audit')
CAu = Curves(DA, EV, blocks=(1, 2, 3))
for pi, tag in [(PI_MK, 'make-up'), (PI_HZ, 'hazard')]:
    a = CAu.diff(Q_CAND, Q_FILE, pi).mean(0)
    G = CAu.g(QG, pi).mean(0)
    print(f'final-model OOF, eval cuts, {tag}: cand-file by block ' + ' '.join(f'{x * 1e4:+.1f}' for x in a) + f' total {a.sum():+.4f} | best block-1..3 shares {QG[G.argmax(1)].tolist()}')

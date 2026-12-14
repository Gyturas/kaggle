# round 5b stat lens, step 3: honest validation of 'per-block shares beat the file's (global-rule) shares'
#  (a) leave-one-cut-out over 10-31..11-09: tune block-1..3 shares on 9 cuts, score the left-out cut
#  (b) forward splits with a gap (tuning label windows end before the scored cut starts)
#  (c) user-disjoint repeated half splits (stratified by block): tune on half A, score on half B
# vectors scored against the file vector (0.313/1.00/0.65/0.0495): nested-tuned, nested-tuned shrunk halfway to the
# file vector (what 'moderate' did), and the fixed candidate (0.313/0.979/0.75/0.0212)
import sys
import numpy as np
from r5b_stat_lib import *

D = load('oof9')
allcuts = list(np.unique(D['cut']))
C = Curves(D, allcuts, blocks=(1, 2, 3))
ci_of = {c: i for i, c in enumerate(allcuts)}
T10 = [c for c in allcuts if c >= d('2018-10-31')]
EV = [c for c in allcuts if d('2018-10-31') <= c <= d('2018-11-06')]
HO = [c for c in allcuts if c >= d('2018-11-07')]


def tune(cis, pi, cnt=None):
    G = C.g(QG, pi, cnt=cnt, cis=cis).mean(0)  # (3 blocks, grid)
    q = Q_FILE.copy()
    q[1:] = QG[G.argmax(1)]
    return q


def score(q, cis, pi, cnt=None):
    """mean over cuts of the block-1..3 sum of g(q) - g(file)"""
    return C.diff(q, Q_FILE, pi, cnt=cnt, cis=cis).sum(1).mean()


def report(tag, res):
    r = np.array(res)  # rows: (tuned, shrunk, cand) per split
    print(f'  {tag:52s} tuned-file {r[:, 0].mean():+.4f} | shrunk-file {r[:, 1].mean():+.4f} | cand-file {r[:, 2].mean():+.4f}  (n={len(r)})', flush=True)
    return r.mean(0)


out = {}
for pi, ptag in [(PI_MK, 'make-up'), (PI_HZ, 'hazard')]:
    print(f'=== pi_b {ptag} {pi.tolist()}')
    # (a) LOCO
    res, qs = [], []
    for c in T10:
        tr = [ci_of[x] for x in T10 if x != c]
        q = tune(tr, pi)
        qs.append(q[1:])
        sh = (q + Q_FILE) / 2
        res.append([score(q, [ci_of[c]], pi), score(sh, [ci_of[c]], pi), score(Q_CAND, [ci_of[c]], pi)])
    print('  LOCO tuned shares (blocks 1-3) range:', np.round(np.min(qs, 0), 2).tolist(), '..', np.round(np.max(qs, 0), 2).tolist())
    out[(ptag, 'loco')] = report('(a) LOCO over 10-31..11-09', res)
    # LOCO restricted to the 3 held-out cuts as targets, tuned on the 7 eval cuts only (the lead's design, nested)
    q = tune([ci_of[x] for x in EV], pi)
    out[(ptag, 'ev->ho')] = report(f'    tuned on eval 7 cuts {np.round(q[1:], 2).tolist()} -> held-out', [[score(q, [ci_of[x]], pi), score((q + Q_FILE) / 2, [ci_of[x]], pi), score(Q_CAND, [ci_of[x]], pi)] for x in HO])
    # (b) forward with gap: score cut c with shares tuned on cuts <= c - 11 days (expanding / last 10 eligible cuts)
    for mode in ('expanding', 'sliding10'):
        res, qs = [], []
        for c in T10:
            elig = [x for x in allcuts if x <= c - np.timedelta64(11, 'D')]
            if mode == 'sliding10':
                elig = elig[-10:]
            q = tune([ci_of[x] for x in elig], pi)
            qs.append(q[1:])
            res.append([score(q, [ci_of[c]], pi), score((q + Q_FILE) / 2, [ci_of[c]], pi), score(Q_CAND, [ci_of[c]], pi)])
        print(f'  forward {mode} tuned shares range:', np.round(np.min(qs, 0), 2).tolist(), '..', np.round(np.max(qs, 0), 2).tolist())
        out[(ptag, 'fwd_' + mode)] = report(f'(b) forward-{mode}, gap 11d, scored 10-31..11-09', res)
    # pure forward: tune 10-08..10-27, score 11-07..11-09 (no shared label days)
    tr = [ci_of[x] for x in allcuts if x <= d('2018-10-27')]
    q = tune(tr, pi)
    out[(ptag, 'fwd_pure')] = report(f'    tune 10-08..10-27 {np.round(q[1:], 2).tolist()} -> 11-07..11-09', [[score(q, [ci_of[x]], pi), score((q + Q_FILE) / 2, [ci_of[x]], pi), score(Q_CAND, [ci_of[x]], pi)] for x in HO])
    # reverse direction as a stability check: tune on 10-31..11-09, score 10-08..10-19 (no shared label days)
    q = tune([ci_of[x] for x in T10], pi)
    early = [x for x in allcuts if x <= d('2018-10-19')]
    out[(ptag, 'rev')] = report(f'    reverse: tune 10-31..11-09 {np.round(q[1:], 2).tolist()} -> 10-08..10-19', [[score(q, [ci_of[x]], pi), score((q + Q_FILE) / 2, [ci_of[x]], pi), score(Q_CAND, [ci_of[x]], pi)] for x in early])
    # (c) user-disjoint half splits, stratified by block
    rng = np.random.default_rng(11)
    resA, resB, qs = [], [], []
    for rep in range(200):
        a = np.zeros(D['nu'])
        for b in (1, 2, 3):
            ub = np.where(D['ublk'] == b)[0]
            a[rng.choice(ub, len(ub) // 2, replace=False)] = 1
        bmask = 1.0 - a
        q = tune([ci_of[x] for x in EV], pi, cnt=a)
        qs.append(q[1:])
        sh = (q + Q_FILE) / 2
        resA.append([score(q, [ci_of[x] for x in T10], pi, bmask), score(sh, [ci_of[x] for x in T10], pi, bmask), score(Q_CAND, [ci_of[x] for x in T10], pi, bmask)])
        resB.append([score(q, [ci_of[x] for x in HO], pi, bmask), score(sh, [ci_of[x] for x in HO], pi, bmask), score(Q_CAND, [ci_of[x] for x in HO], pi, bmask)])
    qs = np.array(qs)
    print('  user-split tuned shares mean', np.round(qs.mean(0), 3).tolist(), 'sd', np.round(qs.std(0), 3).tolist())
    rA = np.array(resA)
    out[(ptag, 'usplit_all')] = report('(c) user-disjoint: tune half A eval cuts -> half B 10 cuts', resA)
    print(f'      split-to-split sd: tuned {rA[:, 0].std():.4f} cand {rA[:, 2].std():.4f}; P(tuned-file>0) {np.mean(rA[:, 0] > 0):.2f}  P(cand-file>0) {np.mean(rA[:, 2] > 0):.2f}')
    out[(ptag, 'usplit_ho')] = report('    user-disjoint: tune half A eval cuts -> half B held-out', resB)
np.save('scratch/s5/r5b_stat_nested.npy', {str(k): v for k, v in out.items()}, allow_pickle=True)

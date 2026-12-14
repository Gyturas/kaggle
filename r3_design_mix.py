import numpy as np
from datetime import datetime, timedelta

# 1) score-mixture estimate of the churner share pi for each test design, on the real test and on fake tests
#    built from the train table (known truth), 2) the dormant tail, 3) a check whether the train users who are
#    still alive at 11-20 contain their normal share of future churners (if the organizers moved every
#    post-11-20 churner into the test, that share is ~0 and pi = all future churners / 2903).
d = np.load('scratch/s3/design_data.npz')
cut, s, h = d['cut'], d['s'], d['h']
Y = {7: d['y7'], 11: d['y11'], 14: d['y14']}
A = {7: d['a7'], 11: d['a11'], 14: d['a14']}
D = lambda x: np.datetime64(x)
grid = np.linspace(0.001, 0.999, 999)
rng = np.random.default_rng(0)


def cuts(last, n=7):
    return (cut <= D(last)) & (cut > D(last) - np.timedelta64(n, 'D'))


def classes(rows, design, W):
    y = Y[W]
    pos = rows & (y == 1)
    neg = rows & (y == 0)
    if design == 'S3':
        neg &= A[W] == 1
    if design == 'S2':
        neg &= A[7] == 1
    return pos, neg


def fit(x1, x0, xt, edges):
    """ML share of class 1 in xt, class histograms from x1 / x0; returns pi, 95% interval, G (fit)"""
    c1 = np.bincount(np.digitize(x1, edges), minlength=len(edges) + 1) + 0.5
    c0 = np.bincount(np.digitize(x0, edges), minlength=len(edges) + 1) + 0.5
    n = np.bincount(np.digitize(xt, edges), minlength=len(edges) + 1)
    p1, p0 = c1 / c1.sum(), c0 / c0.sum()
    L = (n[None] * np.log(grid[:, None] * p1[None] + (1 - grid[:, None]) * p0[None])).sum(1)
    i = L.argmax()
    q = grid[i] * p1 + (1 - grid[i]) * p0
    G = 2 * (n[n > 0] * np.log(n[n > 0] / (n.sum() * q[n > 0]))).sum()
    ok = grid[L >= L[i] - 1.92]
    return grid[i], ok.min(), ok.max(), G


def tail(x1, x0, xt, k):
    """share of class 1 from the share of users whose last event is older than k hours"""
    a1, a0, at = (x1 > k).mean(), (x0 > k).mean(), (xt > k).mean()
    return (a0 - at) / (a0 - a1)


def estimate(ref_last, tgt_s, tgt_h, W, tag, designs=('S1', 'S3', 'S2')):
    rows = cuts(ref_last) & ~np.isnan(Y[W])
    e_s = np.quantile(tgt_s, np.linspace(0, 1, 11)[1:-1])
    out = {}
    for des in designs:
        pos, neg = classes(rows, des, W)
        pi, lo, hi, G = fit(s[pos], s[neg], tgt_s, e_s)
        # joint score x recency
        rb = [24, 72, 168, 336, 504]
        j1 = np.digitize(s[pos], e_s) * 6 + np.digitize(h[pos], rb)
        j0 = np.digitize(s[neg], e_s) * 6 + np.digitize(h[neg], rb)
        jt = np.digitize(tgt_s, e_s) * 6 + np.digitize(tgt_h, rb)
        pij, _, _, Gj = fit(j1, j0, jt, np.arange(0.5, 65.5))
        pir, _, _, Gr = fit(h[pos], h[neg], tgt_h, np.array(rb, float))
        tl = [tail(h[pos], h[neg], tgt_h, k) for k in (168, 336, 504)]
        out[des] = (pi, lo, hi, G, pij, Gj, pir)
        print(f'{tag:34s} fit as {des} W{W:<2d}: score pi {pi:.3f} [{lo:.2f},{hi:.2f}] G {G:5.1f} | joint pi {pij:.3f} G {Gj:6.1f}'
              f' | recency pi {pir:.3f} | tail>7/14/21d {tl[0]:.2f} {tl[1]:.2f} {tl[2]:.2f}', flush=True)
    return out


if __name__ == '__main__':
    st, ht = d['st'], d['ht']
    print('=== real test (classes from cuts 10-31..11-06)')
    real = {W: estimate('2018-11-06', st, ht, W, 'real test') for W in (7, 11, 14)}
    print('\n=== fake tests at cut 11-06, classes from cuts 10-17..10-23 (same 14-20 day gap as the real test)')
    for W in (14, 11):
        here = (cut == D('2018-11-06')) & ~np.isnan(Y[W])
        for des in ('S1', 'S3', 'S2'):
            for pi_true in (0.30, 0.40):
                pos, neg = classes(here, des, W)
                P, N = np.where(pos)[0], np.where(neg)[0]
                n_pos = min(len(P), int(2903 * pi_true))
                idx = np.concatenate([rng.choice(P, n_pos, replace=False),
                                      rng.choice(N, int(n_pos * (1 - pi_true) / pi_true), replace=False)])
                estimate('2018-10-23', s[idx], h[idx], W, f'fake {des} W{W} pi={pi_true} n={len(idx)}')
    print('\n=== are future churners missing from the train users alive at the end?')
    # positive class = churns in [T+7, T+14) among users with y7 = 0 at T; target = users alive 7 days later
    for tgt, ref in (('2018-11-06', '2018-10-30'), ('2018-11-13', '2018-11-06'), ('2018-10-30', '2018-10-23')):
        rows = cuts(ref) & (Y[7] == 0) & ~np.isnan(Y[14])
        lab = Y[14][rows] == 1
        t = (cut == D(tgt)) & (Y[7] == 0)
        e_s = np.quantile(s[t], np.linspace(0, 1, 21)[1:-1])
        pi, lo, hi, G = fit(s[rows][lab], s[rows][~lab], s[t], e_s)
        truth = np.nanmean(Y[14][t]) if not np.isnan(Y[14][t]).all() else float('nan')
        print(f'target cut {tgt} (n={t.sum()}): share churning 7-14 days later: estimate {pi:.4f} [{lo:.4f},{hi:.4f}]'
              f' truth {truth:.4f} | ref share {lab.mean():.4f}', flush=True)

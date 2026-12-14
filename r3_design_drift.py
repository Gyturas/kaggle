import numpy as np
from scipy.stats import rankdata
from r3_design_mix import d, cut, s, h, Y, A, D, classes, fit, cuts, estimate, rng

# drift checks: (1) dormant shares by class across cuts, extrapolated to 11-20,
# (2) fake tests whose reference cuts have the same history ratio as the real test (50 vs ~33 days),
# (3) removal check with within-cut ranks (removes the score level drift)
print('=== share of users whose last event is older than 7 / 14 days, by cut and class (W14)')
days = [np.datetime64('2018-10-17') + np.timedelta64(i, 'D') for i in range(21)]
rows = []
for c in days:
    m = (cut == c) & ~np.isnan(Y[14])
    pos, n1 = classes(m, 'S1', 14)
    _, n3 = classes(m, 'S3', 14)
    _, n2 = classes(m, 'S2', 14)
    rows.append([(h[g] > k).mean() for k in (168, 336) for g in (pos, n1, n3, n2)])
rows = np.array(rows)
x = np.arange(21) - 20  # days relative to 11-06
names = ['churn', 'S1 neg', 'S3 neg', 'S2 neg']
for j, k in enumerate((7, 14)):
    print(f'>{k}d', ' | '.join(f'{names[g]} 10-17 {rows[0, 4 * j + g]:.3f} 10-27 {rows[10, 4 * j + g]:.3f} 11-06 {rows[20, 4 * j + g]:.3f}' for g in range(4)))
ext = {}
for j, k in enumerate((7, 14)):
    ext[k] = []
    for g in range(4):
        b = np.polyfit(x[10:], rows[10:, 4 * j + g], 1)  # trend over the last 11 cuts
        ext[k].append(np.polyval(b, 14))  # 11-20 is 14 days after 11-06
    print(f'>{k}d extrapolated to 11-20: ' + ' '.join(f'{names[g]} {ext[k][g]:.3f}' for g in range(4)))
tt = {7: (d['ht'] > 168).mean(), 14: (d['ht'] > 336).mean()}
for k in (7, 14):
    c1 = ext[k][0]
    print(f'test share >{k}d {tt[k]:.3f}; implied pi with drift-corrected classes: ' +
          ' '.join(f'{names[g]} {(ext[k][g] - tt[k]) / (ext[k][g] - c1):.2f}' for g in (1, 2, 3)) +
          ' | without drift (11-06 values): ' + ' '.join(f'{names[g]} {(rows[20, 4 * (k == 14) + g] - tt[k]) / (rows[20, 4 * (k == 14) + g] - rows[20, 4 * (k == 14)]):.2f}' for g in (1, 2, 3)))

print('\n=== fake tests at 11-06 with reference cuts 10-22..10-28 (history ratio ~1.5 like 11-20 vs 10-31..11-06)')
for W in (14, 11):
    here = (cut == D('2018-11-06')) & ~np.isnan(Y[W])
    for des in ('S1', 'S3', 'S2'):
        for pi_true in (0.30, 0.40):
            pos, neg = classes(here, des, W)
            P, N = np.where(pos)[0], np.where(neg)[0]
            n_pos = min(len(P), int(2903 * pi_true))
            idx = np.concatenate([rng.choice(P, n_pos, replace=False),
                                  rng.choice(N, int(n_pos * (1 - pi_true) / pi_true), replace=False)])
            estimate('2018-10-28', s[idx], h[idx], W, f'fake {des} W{W} pi={pi_true}', designs=(des,))

print('\n=== removal check with within-cut ranks (rank among all alive users at the cut)')
r = np.zeros(len(s))
for c in np.unique(cut):
    m = cut == c
    r[m] = rankdata(s[m]) / m.sum()
for tgt, ref in (('2018-10-30', '2018-10-23'), ('2018-11-06', '2018-10-30'), ('2018-11-13', '2018-11-06')):
    rows_ = cuts(ref) & (Y[7] == 0) & ~np.isnan(Y[14])
    lab = Y[14][rows_] == 1
    t = (cut == D(tgt)) & (Y[7] == 0)
    e = np.quantile(r[t], np.linspace(0, 1, 21)[1:-1])
    pi, lo, hi, G = fit(r[rows_][lab], r[rows_][~lab], r[t], e)
    truth = np.nanmean(Y[14][t]) if not np.isnan(Y[14][t]).all() else float('nan')
    print(f'target {tgt} (n={t.sum()}): share churning 7-14 days later: estimate {pi:.4f} [{lo:.4f},{hi:.4f}] G {G:.1f}'
          f' | truth {truth:.4f} | ref share {lab.mean():.4f}', flush=True)

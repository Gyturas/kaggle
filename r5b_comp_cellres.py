# residuals of the M0 (common canceller rate) make-up fit by block x paid x activity cell (11-09 W11, lead cells)
import numpy as np
from datetime import datetime
from r5_skeptic_fit import build, make_cells
from r5_skeptic_lib import poisson_fit
T, N, comps, cells = build(datetime(2018, 11, 9), 11, make_cells('lead'))
C, D, A, I = comps
r = poisson_fit(T, [C, D + A, I], ['C', 'DA', 'I'])
lam = r['lam']; sC = r['s']['C']
labels = ['0 ev', '1-59', '60-199', '200-499', '500+']
print('cell (block, paid, events in 11 d before 11-20): N | test observed | expected (cancellers + negatives) | Pearson resid')
for b in range(4):
    for p in (0, 1):
        for k in range(5):
            c = b * 10 + p * 5 + k
            if c not in cells: continue
            i = int(np.where(cells == c)[0][0])
            print(f'  b{b} paid{p} {labels[k]:8s} N {N[i]:5d} | obs {T[i]:4d} | exp {lam[i]:6.1f} (canc {sC * C[i]:5.1f}) | {(T[i] - lam[i]) / np.sqrt(lam[i]):+5.2f}')
    m = (cells // 10) == b
    lo = m & ((cells % 5) <= 1); hi = m & ((cells % 5) >= 2)
    print(f'  block {b} total obs {T[m].sum()} exp {lam[m].sum():.0f} | low-activity cells (0-59 ev) obs {T[lo].sum()} exp {lam[lo].sum():.0f} | 60+ ev obs {T[hi].sum()} exp {lam[hi].sum():.0f}')

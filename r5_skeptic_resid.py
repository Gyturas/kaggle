# where does the S3 cancel-label fit miss?  residuals per cell (lead cells and block x paid x activity), 11-09 W11
import numpy as np
from datetime import datetime
from r5_skeptic_fit import build, make_cells
from r5_skeptic_lib import poisson_fit

for kind in ['coarse', 'lead']:
    T, N, comps, cells = build(datetime(2018, 11, 9), 11, make_cells(kind))
    r = poisson_fit(T, [comps[0], comps[1] + comps[2], comps[3]], ['C', 'DA', 'I'])
    lam = r['lam']
    print(f'--- {kind}: rates {", ".join(f"{k} {v:.3f}" for k, v in r["s"].items())} chi2 {r["chi2"]:.1f} cells {len(T)}')
    z = (T - lam) / np.sqrt(lam)
    for i in np.argsort(-np.abs(z))[:12]:
        c = cells[i]
        if kind == 'coarse':
            lab = f'block {c // 10} paid {(c % 10) // 5} active11 {c % 5}'
        else:
            lab = f'block {c // 10} paid {(c % 10) // 5} act {["0", "1-59", "60-199", "200-499", "500+"][c % 5]}'
        print(f'   {lab:34s} N {N[i]:5d} test {T[i]:4d} exp {lam[i]:7.1f} z {z[i]:+.2f} | expected cancellers {r["s"]["C"] * comps[0][i]:.1f}'
              f' active-other {r["s"]["DA"] * (comps[1][i] + comps[2][i]):.1f}')
    # aggregate residual by activity bin and by block
    if kind == 'lead':
        act = cells % 5; blk = cells // 10
        for nm, g in (('activity bin', act), ('block', blk)):
            print('   by ' + nm + ': ' + ', '.join(f'{v}: obs {T[g == v].sum()} exp {lam[g == v].sum():.0f}' for v in np.unique(g)))

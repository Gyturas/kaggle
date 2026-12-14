# are test negatives sampled uniformly among users active after the cut, or weighted by how active they are?
# split the active non-cancellers of the emulation window by post-window active days (and by post-window events),
# give each level its own sampling rate, refit.
import numpy as np
import polars as pl
from datetime import datetime
from r5_skeptic_lib import snapshot, poisson_fit, hbin, B
from r5_skeptic_fit import make_cells, NOW

for ce, W in [(datetime(2018, 11, 9), 11), (datetime(2018, 11, 6), 14), (datetime(2018, 11, 2), 11)]:
    e = snapshot(ce, post_days=W)
    cb = hbin(ce); nb = int(round(2 * W))
    dd = B.filter((pl.col('bin') >= cb) & (pl.col('bin') < cb + nb)).group_by('userId').agg(days_f=(pl.col('bin') // 2).n_unique())
    e = e.join(dd, on='userId', how='left').with_columns(pl.col('days_f').fill_null(0))
    cc = e['cc_f'].to_numpy() > 0
    act = e['n_f'].to_numpy() > 0
    days = e['days_f'].to_numpy(); nev = e['n_f'].to_numpy()
    for split_name, lev in [('active days', np.digitize(days, [3, 6, 9])), ('events', np.digitize(nev, [30, 120, 400]))]:
        for kind in ['lead', 'rec_act']:
            cf = make_cells(kind)
            ce_, cn = cf(e), cf(NOW)
            cells = np.unique(cn)
            N = np.array([(cn == c).sum() for c in cells]); T = np.array([((cn == c) & NOW['te'].to_numpy()).sum() for c in cells])
            bp_e = e['block'].to_numpy() * 2 + e['paid'].to_numpy().astype(int)
            bp_n = np.array([NOW['block'].to_numpy()[cn == c][0] * 2 + int(NOW['paid'].to_numpy()[cn == c][0]) for c in cells])
            comps = np.zeros((6, len(cells)))   # C, A0..A3, I
            for i, c in enumerate(cells):
                m = ce_ == c
                if m.sum() < 30:
                    m = bp_e == bp_n[i]
                comps[0, i] = cc[m].mean()
                for j in range(4):
                    comps[1 + j, i] = (act & ~cc & (lev == j))[m].mean()
                comps[5, i] = (~act)[m].mean()
            comps = comps * N
            names = ['C', 'A0', 'A1', 'A2', 'A3', 'I']
            full = poisson_fit(T, list(comps), names, starts=[[0, -2, -2, -2, -2, -6], [0, -3, -2, -1.5, -1.5, -6], [0, -1.5, -1.8, -2, -2.5, -6]])
            one = poisson_fit(T, [comps[0], comps[1:5].sum(0), comps[5]], ['C', 'A', 'I'])
            s = full['s']
            print(f'{ce:%m-%d} W{W} {kind:7s} split by {split_name:11s}: sC {s["C"]:.2f} | sA by level ' + ' '.join(f'{s[n]:.3f}' for n in names[1:5])
                  + f' | sI {s["I"]:.3f} | pi {full["shares"]["C"]:.3f} | chi2 {full["chi2"]:.1f} vs one-rate {one["chi2"]:.1f}, dDev {2 * (one["nll"] - full["nll"]):.1f} (3 dof)'
                  + f' | level shares among active non-cancellers ' + ' '.join(f'{comps[1 + j].sum() / comps[1:5].sum():.2f}' for j in range(4)), flush=True)

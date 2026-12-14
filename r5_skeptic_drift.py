# hazard-drift adjusted fits + profile likelihood of the number of test cancellers + paid/free contrast check
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from r5_skeptic_fit import build, make_cells, fit_all, emu, NOW
from r5_skeptic_lib import poisson_fit

W = 11
cuts = [datetime(2018, 10, 17) + timedelta(days=3 * i) for i in range(8)] + [datetime(2018, 11, 9)]
# per block x paid trend of each component share (C, D, A, I) over the emulation cuts
rows = []
for c in cuts:
    e = emu(c, W)
    cc = e['cc_f'].to_numpy() > 0; sd = (e['sdg_f'].to_numpy() > 0) & ~cc; act = e['n_f'].to_numpy() > 0
    bp = e['block'].to_numpy() * 2 + e['paid'].to_numpy().astype(int)
    for g in range(8):
        m = bp == g
        rows.append([(c - datetime(2018, 11, 9)).days, g, cc[m].mean(), sd[m].mean(), (act & ~cc & ~sd)[m].mean(), (~act)[m].mean()])
R = np.array(rows)
slope = np.zeros((8, 4))
for g in range(8):
    m = R[:, 1] == g
    for j in range(4):
        y = np.maximum(R[m, 2 + j], 1e-4)
        slope[g, j] = np.polyfit(R[m, 0], np.log(y), 1)[0]
print('per-day log-trend of component shares (block x paid; C D A I):')
for g in range(8):
    print(f'  block {g // 2} paid {g % 2}: ' + ' '.join(f'{100 * (np.exp(s) - 1):+.2f}%' for s in slope[g]))


def build_drift(cut_e, kind, horizon):
    """like build() but each cell's component shares are moved by the block x paid trend over `horizon` days"""
    T, N, comps, cells = build(cut_e, W, make_cells(kind))
    P = np.array([c / N for c in comps])
    cn = make_cells(kind)(NOW)
    bp = np.array([NOW['block'].to_numpy()[cn == c][0] * 2 + int(NOW['paid'].to_numpy()[cn == c][0]) for c in cells])
    f = np.exp(slope[bp] * horizon).T            # 4 x cells
    P2 = P * f
    P2[2] = np.clip(1 - P2[0] - P2[1] - P2[3], 0, 1)   # A absorbs the rest
    return T, N, [N * P2[j] for j in range(4)], cells


for kind in ['lead', 'rec_act', 'beh']:
    for hz in (0, 11, 16):
        T, N, comps, cells = build_drift(datetime(2018, 11, 9), kind, hz)
        out = fit_all(T, comps, tag=f'{kind} 11-09 W11 drift +{hz}d')

# profile likelihood of the number of test cancellers (S3 model with D and A merged, I free), lead cells, 11-09 W11
print('\nprofile: number of cancellers in the test (C rate fixed), lead cells / rec_act cells')
for kind in ['lead', 'rec_act']:
    T, N, comps, cells = build(datetime(2018, 11, 9), W, make_cells(kind))
    PC = comps[0].sum()
    base = poisson_fit(T, [comps[0], comps[1] + comps[2], comps[3]], ['C', 'DA', 'I'])
    disp = base['chi2'] / (len(T) - 3)
    line = []
    for nC in (450, 550, 650, 700, 728, 760, 800, 900, 1000, 1161):
        r = poisson_fit(T, [comps[0], comps[1] + comps[2], comps[3]], ['C', 'DA', 'I'], fixed={'C': nC / PC})
        line.append(f'{nC}: {2 * (r["nll"] - base["nll"]):6.1f}')
    print(f'  {kind}: free fit nC {base["s"]["C"] * PC:.0f} (pi {base["shares"]["C"]:.3f}), dispersion {disp:.2f} | dDev at nC = ' + ', '.join(line))

# paid / free contrast: observed test shares vs what each label predicts with the simplest model
print('\npaid vs free (11-09 W11 emulation, block x paid cells): expected test counts')
for lab in ['cancel', 'either']:
    T, N, comps, cells = build(datetime(2018, 11, 9), W, make_cells('coarse'), label=lab)
    r = poisson_fit(T, [comps[0], comps[1] + comps[2], comps[3]], ['C', 'DA', 'I'], fixed={'C': 1.0})
    paid = (cells % 10) // 5
    for p in (0, 1):
        m = paid == p
        print(f'  label {lab:6s} all positives in test: paid={p}: observed {T[m].sum()} expected {r["lam"][m].sum():.0f} (N {N[m].sum()})'
              f' | chi2 total {r["chi2"]:.1f} pi {r["shares"]["C"]:.3f} sDA {r["s"]["DA"]:.3f} sI {r["s"]["I"]:.3f}')

# round 5b, lens "test composition": how many post-11-20 cancellers sit in each block of the test?
# (A) per-block 11-day component rates (C cancel, D submit-downgrade w/o cancel, A other active, I inactive) by emulation cut
# (B) the skeptic's Poisson make-up fit with a FREE canceller rate per block (common rate for active negatives),
#     plus a version with per-block negative rates too; profile likelihood of each block's canceller count
# (C) backtest of the per-block projection of active negatives (A+D) 11 days ahead: how wrong is it per block?
import sys
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from r5_skeptic_fit import build, make_cells, emu, NOW
from r5_skeptic_lib import poisson_fit, snapshot

W = 11
NT = NOW.group_by('block').agg(N=pl.len(), T=pl.col('te').sum()).sort('block')
N_b, T_b = NT['N'].to_numpy(), NT['T'].to_numpy()
print('11-20 alive N per block', N_b.tolist(), '| test T per block', T_b.tolist(), flush=True)


def blk_of(cells, kind):
    div = {'lead': 10, 'coarse': 10, 'fine': 100, 'rec': 100}.get(kind, 1000)
    return (cells // div).astype(int)


# ---------- (A) per-block component rates by emulation cut ----------
print('\n(A) per-block 11-day rates among users alive at the cut: C / D / A / I')
cuts = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(0, 33)]
rows = []
for c in cuts:
    e = emu(c, W)
    cc = e['cc_f'].to_numpy() > 0; sd = (e['sdg_f'].to_numpy() > 0) & ~cc; act = e['n_f'].to_numpy() > 0
    b = e['block'].to_numpy()
    for k in range(4):
        m = b == k
        rows.append(dict(cut=c, block=k, N=int(m.sum()), C=cc[m].mean(), D=sd[m].mean(), A=(act & ~cc & ~sd)[m].mean(), I=(~act)[m].mean(),
                         paid=e['paid'].to_numpy()[m].mean()))
R = pl.DataFrame(rows)
R.write_parquet('scratch/s5/r5b_comp_rates.parquet')
for k in range(4):
    d = R.filter(pl.col('block') == k)
    print(f' block {k}: ' + ' '.join(f'{x:%m-%d}:{c:.3f}/{a:.2f}/{i:.2f}' for x, c, a, i in
                                      zip(d['cut'].to_list()[::4], d['C'].to_list()[::4], d['A'].to_list()[::4], d['I'].to_list()[::4])), flush=True)


# ---------- (B) Poisson fits with per-block canceller rates ----------
def fit_variants(cut_e, kind, Wf=W, verbose=True):
    T, N, comps, cells = build(cut_e, Wf, make_cells(kind))
    bl = blk_of(cells, kind)
    C, D, A, I = comps
    DA = D + A
    Cb = [C * (bl == k) for k in range(4)]
    DAb = [DA * (bl == k) for k in range(4)]
    PC_b = np.array([C[bl == k].sum() for k in range(4)])
    m0 = poisson_fit(T, [C, DA, I], ['C', 'DA', 'I'])
    m1 = poisson_fit(T, Cb + [DA, I], ['C0', 'C1', 'C2', 'C3', 'DA', 'I'],
                     starts=[[0, 0, 0, 0, -1.8, -6], [-0.3, 0.2, -0.3, -1, -1.8, -6], [0.2, 0.2, 0.2, 0.2, -1.9, -8]])
    m2 = poisson_fit(T, Cb + DAb + [I], ['C0', 'C1', 'C2', 'C3', 'A0', 'A1', 'A2', 'A3', 'I'],
                     starts=[[0, 0, 0, 0, -1.8, -1.8, -1.8, -1.8, -6], [0.1, 0.1, -0.2, -0.5, -1.8, -1.6, -1.9, -2.0, -8]])
    out = {}
    for nm, m in (('M0 common sC', m0), ('M1 sC per block', m1), ('M2 sC,sA per block', m2)):
        s = m['s']
        sc = np.array([s['C']] * 4) if 'C' in s else np.array([s[f'C{k}'] for k in range(4)])
        cb = sc * PC_b
        lam_b = np.array([m['lam'][bl == k].sum() for k in range(4)])
        sa = [s['DA']] if 'DA' in s else [s[f'A{k}'] for k in range(4)]
        out[nm] = dict(cb=cb, pi=cb / T_b, nll=m['nll'], chi2=m['chi2'], lam_b=lam_b, sa=sa, sI=s['I'])
        if verbose:
            print(f'  {cut_e:%m-%d} W{Wf} {kind:8s} {nm:18s} cancellers ' + ' '.join(f'{x:6.0f}' for x in cb) + f' (sum {cb.sum():4.0f})'
                  + ' | pi_b ' + ' '.join(f'{x:.3f}' for x in cb / T_b) + ' | fitted T_b ' + ' '.join(f'{x:5.0f}' for x in lam_b)
                  + f' | sA {" ".join(f"{x:.3f}" for x in sa)} sI {s["I"]:.3f} | chi2 {m["chi2"]:.1f} nll-dev vs M0 {2 * (m0["nll"] - m["nll"]):.1f}', flush=True)
    out['_data'] = (T, N, comps, cells, bl, PC_b)
    return out


def profile_block(T, comps, bl, PC_b, k, grid, disp):
    C, D, A, I = comps
    DA = D + A
    Cb = [C * (bl == j) for j in range(4)]
    names = ['C0', 'C1', 'C2', 'C3', 'DA', 'I']
    base = poisson_fit(T, Cb + [DA, I], names, starts=[[0, 0, 0, 0, -1.8, -6], [-0.3, 0.2, -0.3, -1, -1.8, -6]])
    res = []
    for g in grid:
        r = poisson_fit(T, Cb + [DA, I], names, fixed={f'C{k}': max(g, 1e-6) / PC_b[k]},
                        starts=[[0, 0, 0, -1.8, -6], [-0.3, 0.2, -0.3, -1.8, -6]])
        res.append(2 * (r['nll'] - base['nll']) / disp)
    return np.array(res)


print('\n(B) Poisson make-up fits, expected test cancellers per block (blocks 0..3)', flush=True)
results = {}
for cut_e in (datetime(2018, 11, 9), datetime(2018, 11, 6), datetime(2018, 11, 2), datetime(2018, 10, 29)):
    for kind in ('coarse', 'lead', 'rec_act', 'beh', 'sess'):
        results[(cut_e, kind)] = fit_variants(cut_e, kind)

# profile likelihoods (quasi: deviance / dispersion of the M1 fit) for the lead and rec_act cells at 11-09 / 11-06
print('\n(B2) profile likelihood of the number of test cancellers per block under M1 (quasi-Poisson scaled)', flush=True)
grids = [np.arange(300, 701, 25), np.arange(60, 221, 10), np.arange(40, 201, 10), np.arange(0, 61, 4)]
for cut_e in (datetime(2018, 11, 9), datetime(2018, 11, 6)):
    for kind in ('lead', 'rec_act'):
        o = results[(cut_e, kind)]
        T, N, comps, cells, bl, PC_b = o['_data']
        disp = max(o['M1 sC per block']['chi2'] / (len(T) - 6), 1.0)
        for k in range(4):
            dev = profile_block(T, comps, bl, PC_b, k, grids[k], disp)
            ok = grids[k][dev < 3.84]
            print(f'  {cut_e:%m-%d} {kind:8s} block {k}: disp {disp:.2f} | 95% range of cancellers {ok.min() if len(ok) else np.nan}-{ok.max() if len(ok) else np.nan}'
                  f' -> pi {ok.min() / T_b[k] if len(ok) else np.nan:.3f}-{ok.max() / T_b[k] if len(ok) else np.nan:.3f} | dev ' +
                  ' '.join(f'{g}:{d:.1f}' for g, d in zip(grids[k], dev)), flush=True)

# ---------- (C) backtest of the per-block projection of active negatives ----------
# project from emulation cut e to target cut t = e + h (cells at t, per-cell rates from e), compare with the actual A+D at t
print('\n(C) backtest: projected vs actual active non-cancellers (D+A) per block, 11-day windows', flush=True)
for kind in ('lead', 'rec_act'):
    for e_cut, t_cut in [(datetime(2018, 10, 18), datetime(2018, 10, 29)), (datetime(2018, 10, 22), datetime(2018, 11, 2)),
                         (datetime(2018, 10, 26), datetime(2018, 11, 6)), (datetime(2018, 10, 29), datetime(2018, 11, 9)),
                         (datetime(2018, 10, 22), datetime(2018, 11, 9))]:
        e = emu(e_cut, W); t = emu(t_cut, W)
        cf = make_cells(kind)
        ce, ct = cf(e), cf(t)
        cc = e['cc_f'].to_numpy() > 0; act = e['n_f'].to_numpy() > 0
        cct = t['cc_f'].to_numpy() > 0; actt = t['n_f'].to_numpy() > 0
        bp_e = e['block'].to_numpy() * 2 + e['paid'].to_numpy().astype(int)
        bp_t = t['block'].to_numpy() * 2 + t['paid'].to_numpy().astype(int)
        projA = np.zeros(4); projC = np.zeros(4)
        for c in np.unique(ct):
            mt = ct == c
            m = ce == c
            if m.sum() < 30:
                m = bp_e == bp_t[mt][0]
            k = t['block'].to_numpy()[mt][0]
            projA[k] += mt.sum() * (act & ~cc)[m].mean()
            projC[k] += mt.sum() * cc[m].mean()
        bt = t['block'].to_numpy()
        actA = np.array([(actt & ~cct)[bt == k].sum() for k in range(4)])
        actC = np.array([cct[bt == k].sum() for k in range(4)])
        print(f'  {kind:8s} {e_cut:%m-%d} -> {t_cut:%m-%d}: active non-canc proj/actual ' + ' '.join(f'{p:.0f}/{a} ({100 * (p / a - 1):+.1f}%)' for p, a in zip(projA, actA))
              + ' | cancellers proj/actual ' + ' '.join(f'{p:.0f}/{a} ({100 * (p / max(a, 1) - 1):+.0f}%)' for p, a in zip(projC, actC)), flush=True)

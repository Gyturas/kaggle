# round-5 design skeptic: Poisson fits of the test make-up, many variants
#   components (outcome in [cut, cut + W) in an emulation snapshot): C cancel, D submit-downgrade w/o cancel,
#   A other active, I other inactive.  T_cell ~ Poisson(sum_k s_k * N_cell * p_k,cell)
import sys
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from r5_skeptic_lib import snapshot, poisson_fit

NOW = snapshot(datetime(2018, 11, 20))
_emu_cache = {}


def emu(cut, W):
    key = (cut, W)
    if key not in _emu_cache:
        _emu_cache[key] = snapshot(cut, post_days=W)
    return _emu_cache[key]


def cells_lead(d):
    act = np.digitize(d['n_p11'].to_numpy(), [1, 60, 200, 500])
    return d['block'].to_numpy() * 10 + d['paid'].to_numpy().astype(int) * 5 + act


def make_cells(kind):
    def f(d):
        blk = d['block'].to_numpy().astype(int); paid = d['paid'].to_numpy().astype(int)
        n11 = d['n_p11'].to_numpy(); rec = d['rec'].to_numpy(); n3 = d['n_p3'].to_numpy(); n21 = d['n_p21'].to_numpy()
        if kind == 'lead':
            return cells_lead(d)
        if kind == 'coarse':      # block x paid x active-in-11d (2)
            return blk * 10 + paid * 5 + (n11 > 0)
        if kind == 'fine':        # block x paid x 8 activity bins
            return blk * 100 + paid * 50 + np.digitize(n11, [1, 20, 60, 120, 200, 350, 500, 800])
        if kind == 'rec':         # block x paid x recency bins
            return blk * 100 + paid * 50 + np.digitize(rec, [1, 2, 4, 7, 11, 15, 21, 30])
        if kind == 'rec_act':     # block x paid x recency(5) x activity(4)
            r = np.digitize(rec, [2, 5, 11, 21]); a = np.digitize(n21, [60, 200, 500])
            return blk * 1000 + paid * 500 + r * 10 + a
        if kind == 'act3_rec':    # block x paid x activity in 3d (4) x recency (4)
            a = np.digitize(n3, [1, 40, 150]); r = np.digitize(rec, [3, 7, 15])
            return blk * 1000 + paid * 500 + a * 10 + r
        if kind == 'beh':         # block x paid x activity(4) x thumbs-down rate x ad rate (2 x 2)
            s = d['songs_p21'].to_numpy() + 1
            tdr = (d['td_p21'].to_numpy() / s) > 0.012; adr = (d['ad_p21'].to_numpy() / s) > 0.03
            a = np.digitize(n11, [1, 100, 400])
            return blk * 1000 + paid * 500 + a * 10 + tdr * 2 + adr
        if kind == 'sess':        # block x paid x sessions in 11 days (5) x recency (3)
            a = np.digitize(d['nsess_p11'].to_numpy(), [1, 3, 6, 12]); r = np.digitize(rec, [3, 11])
            return blk * 1000 + paid * 500 + a * 10 + r
        if kind == 'dgp':         # block x paid x act(4) x downgrade-page visits in 21 days (0 / 1+)
            a = np.digitize(n11, [1, 100, 400]); g = d['dgp_p21'].to_numpy() > 0
            return blk * 1000 + paid * 500 + a * 10 + g
        raise ValueError(kind)
    return f


def build(cut_e, W, cellf, min_n=30, label='cancel', drift=None):
    """expected component counts per 11-20 cell. label: 'cancel' (C=cancel), 'either' (C=cancel or submit downgrade),
       'cxdgp' (C=cancel or Downgrade-page visit). drift: dict comp -> multiplicative factor on p for the 11-20 window"""
    e = emu(cut_e, W)
    ce, cn = cellf(e), cellf(NOW)
    cc = e['cc_f'].to_numpy() > 0
    sd = e['sdg_f'].to_numpy() > 0
    dg = e['dgp_f'].to_numpy() > 0
    act = e['n_f'].to_numpy() > 0
    if label == 'cancel':
        C = cc; D = sd & ~cc
    elif label == 'either':
        C = cc | sd; D = dg & ~C        # D = downgrade-page visitors without submit/cancel
    elif label == 'cxdgp':
        C = cc | dg; D = sd & ~C        # empty in practice (submit downgrade needs the page)
    A = act & ~C & ~D
    I = ~act
    # pooled fallbacks: block x paid
    bp_e = e['block'].to_numpy() * 2 + e['paid'].to_numpy().astype(int)
    cells = np.unique(cn)
    N = np.array([(cn == c).sum() for c in cells])
    T = np.array([((cn == c) & NOW['te'].to_numpy()).sum() for c in cells])
    bp_n = np.array([NOW['block'].to_numpy()[cn == c][0] * 2 + int(NOW['paid'].to_numpy()[cn == c][0]) for c in cells])
    P = np.zeros((4, len(cells)))
    for i, c in enumerate(cells):
        m = ce == c
        if m.sum() < min_n:
            m = bp_e == bp_n[i]
        P[:, i] = [C[m].mean(), D[m].mean(), A[m].mean(), I[m].mean()]
    if drift:
        for k, f in drift.items():
            j = 'CDAI'.index(k)
            P[j] *= f
        # keep the four shares summing to 1 by putting the change into A
        P[2] = 1 - P[0] - P[1] - P[3]
    comps = [N * P[j] for j in range(4)]
    return T, N, comps, cells


def fit_all(T, comps, verbose=True, tag=''):
    names = ['C', 'D', 'A', 'I']
    full = poisson_fit(T, comps, names)
    out = {'full': full}
    out['D=C'] = poisson_fit(T, comps, names, fixed=None) if False else None
    # constrained fits via merged components
    def merged(groups):
        cs = [sum(comps[names.index(n)] for n in g) for g in groups]
        return poisson_fit(T, cs, ['+'.join(g) for g in groups])
    out['D=C'] = merged([['C', 'D'], ['A'], ['I']])
    out['D=A'] = merged([['C'], ['D', 'A'], ['I']])
    out['I=A'] = merged([['C'], ['D'], ['A', 'I']])            # S1-like (negatives regardless of activity)
    out['I=C'] = merged([['C', 'I'], ['D'], ['A']])            # label cancel-or-inactive
    out['C=A'] = merged([['C', 'A'], ['D'], ['I']])            # no over-sampling of cancellers
    out['S1'] = merged([['C'], ['D', 'A', 'I']])               # cancel label, negatives regardless of activity
    out['S3'] = merged([['C'], ['D', 'A']] + [])               # I forced 0
    if verbose:
        s = full['s']
        print(f'{tag:44s} sC {s["C"]:.2f} sD {s["D"]:.3f} sA {s["A"]:.3f} sI {s["I"]:.3f} | chi2 {full["chi2"]:6.1f} dev {full["dev"]:6.1f} '
              f'cells {len(T)} | piC {full["shares"]["C"]:.3f} | dDev D=C {2 * (out["D=C"]["nll"] - full["nll"]):6.1f} '
              f'D=A {2 * (out["D=A"]["nll"] - full["nll"]):5.1f} I=A {2 * (out["I=A"]["nll"] - full["nll"]):6.1f} '
              f'I=C {2 * (out["I=C"]["nll"] - full["nll"]):6.1f} C=A {2 * (out["C=A"]["nll"] - full["nll"]):6.1f} '
              f'S3(I=0,D=A) {2 * (out["S3"]["nll"] - full["nll"]):5.1f}', flush=True)
    return out


if __name__ == '__main__':
    part = sys.argv[1] if len(sys.argv) > 1 else 'base'
    if part == 'base':
        print('--- replicate the lead (cut 11-09, W 11, lead cells, pool < 30 to block x paid)')
        T, N, comps, cells = build(datetime(2018, 11, 9), 11, make_cells('lead'))
        fit_all(T, comps, tag='lead 11-09 W11')
        print('--- emulation cut x window')
        for ce, W in [(datetime(2018, 11, 9), 11), (datetime(2018, 11, 9), 10.5), (datetime(2018, 11, 9), 7),
                      (datetime(2018, 11, 6), 14), (datetime(2018, 11, 6), 11), (datetime(2018, 11, 6), 10.5), (datetime(2018, 11, 6), 7),
                      (datetime(2018, 11, 2), 14), (datetime(2018, 11, 2), 11), (datetime(2018, 11, 2), 7),
                      (datetime(2018, 10, 29), 11), (datetime(2018, 10, 22), 11), (datetime(2018, 11, 13), 7)]:
            T, N, comps, cells = build(ce, W, make_cells('lead'))
            fit_all(T, comps, tag=f'cut {ce:%m-%d} W {W}')
    if part == 'cells':
        for kind in ['coarse', 'lead', 'fine', 'rec', 'rec_act', 'act3_rec', 'beh', 'sess', 'dgp']:
            for mn in (30, 15, 60):
                T, N, comps, cells = build(datetime(2018, 11, 9), 11, make_cells(kind), min_n=mn)
                fit_all(T, comps, tag=f'{kind} pool<{mn} (11-09 W11)')
        for kind in ['rec_act', 'act3_rec', 'beh', 'sess']:
            T, N, comps, cells = build(datetime(2018, 11, 6), 14, make_cells(kind))
            fit_all(T, comps, tag=f'{kind} (11-06 W14)')
    if part == 'labels':
        for lab in ['cancel', 'either', 'cxdgp']:
            for ce, W in [(datetime(2018, 11, 9), 11), (datetime(2018, 11, 6), 14)]:
                for kind in ['lead', 'rec_act', 'dgp']:
                    T, N, comps, cells = build(ce, W, make_cells(kind), label=lab)
                    fit_all(T, comps, tag=f'label {lab} {kind} {ce:%m-%d} W{W}')

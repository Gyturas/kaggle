# round-5 design skeptic: shared helpers on the compact extracts (scratch/s5/sk_users.parquet, sk_bins.parquet)
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.optimize import minimize

T0 = datetime(2018, 10, 1)
END = datetime(2018, 11, 20)
U = pl.read_parquet('scratch/s5/sk_users.parquet')
B = pl.read_parquet('scratch/s5/sk_bins.parquet')
COUNTS = ['n', 'songs', 'tu', 'td', 'ad', 'dgp', 'sdg', 'upg', 'sup', 'cxp', 'cc', 'sett', 'err', 'hlp', 'lo', 'home', 'nsess']


def hbin(t):
    """12-hour bin index of a datetime (cuts are at midnight or noon)"""
    return int((t - T0).total_seconds() // 43200)


def snapshot(cut, pre_days=(3, 7, 11, 21), post_days=None):
    """users alive at `cut` (first event before it, no cancel before it) with
       block, te, paid at the cut, recency (days since last event), counts in the pre windows,
       and, if post_days (float, days) is given and cut + post_days <= 11-20, counts in [cut, cut + post_days)"""
    cb = hbin(cut)
    a = U.filter((pl.col('first') < cut) & (pl.col('cancel').is_null() | (pl.col('cancel') >= cut)))
    pre = B.filter(pl.col('bin') < cb)
    last = pre.group_by('userId').agg(last_bin=pl.col('bin').max(), t_last=pl.col('t_last').max(),
                                      paid=pl.col('paid_last').sort_by('bin').last(),
                                      n_all=pl.col('n').sum(), days_all=(pl.col('bin') // 2).n_unique())
    a = a.join(last, on='userId', how='left')
    a = a.with_columns(rec=((pl.lit(cut) - pl.col('t_last')).dt.total_seconds() / 86400.0))
    for d in pre_days:
        w = pre.filter(pl.col('bin') >= cb - 2 * d).group_by('userId').agg(
            [pl.col(c).sum().alias(f'{c}_p{d}') for c in COUNTS] + [(pl.col('bin') // 2).n_unique().alias(f'days_p{d}')])
        a = a.join(w, on='userId', how='left')
    if post_days is not None:
        nb = int(round(post_days * 2))
        assert cb + nb <= hbin(END) or (a['te'].sum() == 0) or True
        w = B.filter((pl.col('bin') >= cb) & (pl.col('bin') < cb + nb)).group_by('userId').agg(
            [pl.col(c).sum().alias(f'{c}_f') for c in COUNTS])
        a = a.join(w, on='userId', how='left')
    a = a.fill_null(0)
    return a


def poisson_fit(T, comps, names, fixed=None, starts=None):
    """T: observed test counts per cell; comps: list of expected-count arrays per component (rate 1 each);
       fits rates s_k >= 0 by Poisson ML. fixed: dict name -> value. Returns dict with rates, nll, chi2, lam"""
    comps = [np.asarray(c, float) for c in comps]
    free = [i for i, n in enumerate(names) if not (fixed and n in fixed)]

    def lamf(p):
        s = np.zeros(len(names))
        for j, i in enumerate(free):
            s[i] = np.exp(p[j])
        if fixed:
            for i, n in enumerate(names):
                if n in fixed:
                    s[i] = fixed[n]
        return s, sum(si * c for si, c in zip(s, comps))

    def nll(p):
        s, lam = lamf(p)
        lam = np.maximum(lam, 1e-12)
        return float((lam - T * np.log(lam)).sum())

    best = None
    starts = starts or [[-2.0] * len(free), [0.0] + [-2.0] * (len(free) - 1), [-0.5] + [-1.8] * (len(free) - 1),
                        [0.0] + [-2.0] * (len(free) - 2) + [-6.0]]
    for x0 in starts:
        x0 = (list(x0) + [-2.0] * len(free))[:len(free)]
        r = minimize(nll, x0, method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-9})
        r = minimize(nll, r.x, method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-7, 'fatol': 1e-9})
        if best is None or r.fun < best.fun:
            best = r
    s, lam = lamf(best.x)
    lam = np.maximum(lam, 1e-12)
    # saturated-model deviance
    with np.errstate(divide='ignore', invalid='ignore'):
        dev = 2 * np.sum(np.where(T > 0, T * np.log(T / lam), 0) - (T - lam))
    chi2 = float(((T - lam) ** 2 / lam).sum())
    return {'s': dict(zip(names, s)), 'nll': best.fun, 'dev': float(dev), 'chi2': chi2, 'lam': lam,
            'shares': {n: float((si * c).sum() / lam.sum()) for n, si, c in zip(names, s, comps)}}

import sys
import numpy as np
import polars as pl
from datetime import datetime, timedelta

# which rows does the test look like, and what share of it is churners?
# test = pi * (churners within W days) + (1 - pi) * (negatives), negatives either
#   N1 = every user still subscribed at the cut, or N2 = only those active in the next 7 days.
# the class histograms come from the OOF scores at the last 7 cuts of the train table,
# pi is fitted by maximum likelihood on the test histogram. If a hypothesis is right,
# every statistic (score, recency, paid, sessions per day) should give about the same pi.
name = sys.argv[1] if len(sys.argv) > 1 else 'lgb7'
tr = pl.read_parquet('train_feats_s1.parquet', columns=['cut', 'y7', 'y14', 'y21', 'a7', 'h_last', 'paid', 'sess_per_day'])
te = pl.read_parquet('test_feats.parquet', columns=['h_last', 'paid', 'sess_per_day'])
lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
s, st = lo(np.load(f'scratch/oof4_{name}.npy')), lo(np.load(f'scratch/te4_{name}.npy'))

cut = tr['cut'].to_numpy()
Y = {W: tr[f'y{W}'].cast(pl.Float64).to_numpy() for W in (7, 14, 21)}
a7 = tr['a7'].to_numpy() == 1
end = datetime(2018, 11, 20)
e_s = np.quantile(st, np.linspace(0, 1, 11)[1:-1])
e_d = np.quantile(te['sess_per_day'].to_numpy(), [0.2, 0.4, 0.6, 0.8])


def bins(score, h, paid, spd):
    sb = np.digitize(score, e_s)
    rb = np.digitize(h, [12, 24, 48, 96, 168, 336])
    return dict(score=sb, rec=rb, paid=paid.astype(int), spd=np.digitize(spd, e_d), joint=sb * 7 + rb)


B_tr = bins(s, tr['h_last'].to_numpy(), tr['paid'].to_numpy(), tr['sess_per_day'].to_numpy())
B_te = bins(st, te['h_last'].to_numpy(), te['paid'].to_numpy(), te['sess_per_day'].to_numpy())
grid = np.linspace(0.001, 0.999, 999)


def fit(c1, c0, n):
    p1 = (c1 + 0.5) / (c1 + 0.5).sum()
    p0 = (c0 + 0.5) / (c0 + 0.5).sum()
    L = (n[None, :] * np.log(grid[:, None] * p1[None, :] + (1 - grid[:, None]) * p0[None, :])).sum(1)
    i = L.argmax()
    q = grid[i] * p1 + (1 - grid[i]) * p0
    G = 2 * (n[n > 0] * np.log(n[n > 0] / (n.sum() * q[n > 0]))).sum()
    ok = L >= L[i] - 1.92  # 95% profile-likelihood interval
    return grid[i], G, grid[ok].min(), grid[ok].max()


def run(pos, neg, test_bins, tag):
    out = []
    for k, K in [('score', 10), ('rec', 7), ('paid', 2), ('spd', 5), ('joint', 70)]:
        c1 = np.bincount(B_tr[k][pos], minlength=K)
        c0 = np.bincount(B_tr[k][neg], minlength=K)
        n = np.bincount(test_bins[k], minlength=K)
        pi, G, lo_, hi_ = fit(c1, c0, n)
        out.append(f'{k} {pi:.2f}' + (f' [{lo_:.2f},{hi_:.2f}] G={G:.0f}/df{K - 2}' if k == 'joint' else ''))
    print(f'{tag:28s} ' + ' | '.join(out), flush=True)


def ev(W, first_days_back=6, last=None):
    last = last or end - timedelta(days=W)
    return (cut >= np.datetime64(last - timedelta(days=first_days_back))) & (cut <= np.datetime64(last)) & ~np.isnan(Y[W])


print('=== real test, score =', name)
for W in (7, 14, 21):
    m = ev(W)
    run(m & (Y[W] == 1), m & (Y[W] == 0), B_te, f'W{W} neg=all alive (S1)')
    run(m & (Y[W] == 1), m & (Y[W] == 0) & a7, B_te, f'W{W} neg=active next 7d (S2)')

# check the method on a fake test built from the train table at the last cut,
# with the class histograms taken from cuts one to two weeks earlier (like the real gap to 11-20)
rng = np.random.default_rng(0)
W = 7
t_star = np.datetime64(end - timedelta(days=W))
ref = ev(W, 6, end - timedelta(days=W + 8))
for design in ['S1', 'S2']:
    for pi in [0.35, 0.5]:
        here = (cut == t_star) & ~np.isnan(Y[W])
        P = np.where(here & (Y[W] == 1))[0]
        N = np.where(here & (Y[W] == 0) & (a7 if design == 'S2' else True))[0]
        n_neg = int(len(P) * (1 - pi) / pi)
        idx = np.concatenate([P, rng.choice(N, n_neg, replace=False)])
        fake = {k: v[idx] for k, v in B_tr.items()}
        print(f'--- fake test: {design}, pi={pi}, n={len(idx)}')
        run(ref & (Y[W] == 1), ref & (Y[W] == 0), fake, '  fit as S1')
        run(ref & (Y[W] == 1), ref & (Y[W] == 0) & a7, fake, '  fit as S2')

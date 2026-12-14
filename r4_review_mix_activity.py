import numpy as np
import polars as pl
import s3kit

# Review check 7: test users are more active than train users (53% in the top activity tercile of the users alive at
# 11-20). Is the sessionId gain concentrated in low-activity users (where the page-count classes are fuzzy)?
# Eval rows reweighted to the test activity mix (terciles of sessions before the cut, per cut) + within-tercile AUC.
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
Q = np.load('scratch/s4/mix_counts_sid3.npz')
D = np.load('scratch/s4/mix_counts.npz', allow_pickle=True)
h = D['cut'] <= np.datetime64(s3kit.LAST)
ns = Q['O'][h][:, :140].sum(1)
t = np.zeros(k.n, int)
for c in np.unique(k.cut):
    m = k.cut == c
    t[m] = np.searchsorted(np.quantile(ns[m], [1 / 3, 2 / 3]), ns[m], side='right')
tshare = np.array([0.153, 0.318, 0.529])
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
M = {'mixsid3k4': L('mixsid3k4'), 'l4x': L('latent_lr30_l4x'), 'base': L('base_r2blend')}
_, inv = np.unique(tr['userId'].cast(pl.Int64).to_numpy(), return_inverse=True)
nu = inv.max() + 1


def wauc(y, s, w):
    o = np.argsort(s, kind='stable')
    y, s, w = y[o], s[o], w[o]
    st = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
    gn, gp = np.add.reduceat(w * (y == 0), st), np.add.reduceat(w * (y == 1), st)
    return (gp * (np.cumsum(gn) - gn + 0.5 * gn)).sum() / (gp.sum() * gn.sum())


def ev(s, w, pop, sub=None):
    m0 = k.ev & (k.s3 if pop == 'S3' else ~np.isnan(k.y14))
    if sub is not None:
        m0 = m0 & sub
    return np.mean([wauc(k.y14[m0 & (k.cut == c)], s[m0 & (k.cut == c)], w[m0 & (k.cut == c)]) for c in k.ev_cuts])


w = np.zeros(k.n)
for c in np.unique(k.cut):
    m = k.cut == c
    cs = np.bincount(t[m], minlength=3) / m.sum()
    w[m] = (tshare / cs)[t[m]]
for pop in ('S3', 'S1'):
    print(pop, 'plain    ', {n: round(ev(s, np.ones(k.n), pop), 4) for n, s in M.items()})
    print(pop, 'test-like activity weights', {n: round(ev(s, w, pop), 4) for n, s in M.items()})
    for j in range(3):
        print(f'   within tercile {j}:', {n: round(ev(s, np.ones(k.n), pop, t == j), 4) for n, s in M.items()})
rng = np.random.default_rng(11)
dd = []
for b in range(100):
    bw = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)[inv]
    dd.append(ev(M['mixsid3k4'], w * bw, 'S3') - ev(M['l4x'], w * bw, 'S3'))
print('activity-reweighted AUC S3 gain mixsid3k4 - l4x: %+.4f, 95%% CI [%+.4f, %+.4f] (100 user reps)' % (
    ev(M['mixsid3k4'], w, 'S3') - ev(M['l4x'], w, 'S3'), np.quantile(dd, .025), np.quantile(dd, .975)))

import numpy as np
import polars as pl
from datetime import datetime
from scipy.special import logsumexp

# Review check 5b: is the odd test class mix an artifact of posterior calibration / activity?
# Hard class (argmax) shares among SHARP users only (max posterior > 0.99), by activity tercile (sessions before 11-20),
# train users alive at 11-20 vs test users.
D = np.load('scratch/s4/mix_counts.npz', allow_pickle=True)
Q = np.load('scratch/s4/mix_counts_sid3.npz')
P = np.load('scratch/s4/mixsid3k4_params.npz')
pi_, r = P['pi'], P['r']
share = Q['O20'][:, :140].astype(np.float64).sum(0)
share /= share.sum()


def post(O, sp, sf, Oq):
    E = np.outer(sp, D['bp']) + np.outer(sf, D['bf'])
    Oq = Oq.astype(np.float64)[:, :140]
    ll = O.astype(np.float64) @ np.log(r[:, :28]).T - E @ r[:, :28].T + Oq @ np.log(r[:, 28:]).T \
        - np.outer(Oq.sum(1), share @ r[:, 28:].T) + np.log(pi_)[None, :]
    return np.exp(ll - logsumexp(ll, 1)[:, None])


g20 = post(D['O20'], D['sp20'], D['sf20'], Q['O20'])
gte = post(D['O_te'], D['sp_te'], D['sf_te'], Q['O_te'])
alive = D['cancel20'] == 0
ns20, nste = Q['O20'][:, :140].sum(1), Q['O_te'][:, :140].sum(1)
# days since last session start before 11-20
cq = list(Q['cols'])
print('sessions before 11-20: train alive median %.0f mean %.1f | test median %.0f mean %.1f' % (
    np.median(ns20[alive]), ns20[alive].mean(), np.median(nste), nste.mean()))
edges = np.quantile(ns20[alive], [1 / 3, 2 / 3])
print('activity tercile edges (train alive)', edges)
for nm, g, ns in [('train alive', g20[alive], ns20[alive]), ('test', gte, nste)]:
    t = np.searchsorted(edges, ns, side='right')
    sharp = g.max(1) > 0.99
    print(f'{nm:11s} share per tercile {np.bincount(t, minlength=3) / len(t)} | sharp(>0.99) share {sharp.mean():.3f}')
    for j in range(3):
        m = (t == j) & sharp
        print(f'   tercile {j}: n {m.sum():5d} hard class shares {np.bincount(g[m].argmax(1), minlength=4) / m.sum()}')
    m = sharp
    print(f'   all sharp : n {m.sum():5d} hard class shares {np.bincount(g[m].argmax(1), minlength=4) / m.sum()}')
# test vs train alive, reweighted to the test activity terciles
t_tr = np.searchsorted(edges, ns20[alive], side='right')
t_te = np.searchsorted(edges, nste, side='right')
w = (np.bincount(t_te, minlength=3) / len(t_te))[t_tr] / (np.bincount(t_tr, minlength=3) / len(t_tr))[t_tr]
print('train alive class mix reweighted to the test activity terciles', (g20[alive] * w[:, None]).sum(0) / w.sum(), '| test', gte.mean(0))

import numpy as np
import polars as pl
from datetime import datetime
from scipy.special import logsumexp

# Review check 5c: test composition in (run class x activity tercile) cells, activity = sessions before the cut,
# terciles relative to the users alive at that cut (test: train users alive at 11-20). Fit
# test cells = pi * churner cells + (1 - pi) * negative cells (S1 or S3 negatives), chi2 over 12 cells.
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
e20 = np.quantile(ns20[alive], [1 / 3, 2 / 3])


def cells(g, t):
    return np.concatenate([(g * (t == j)[:, None]).mean(0) for j in range(3)])


ct = cells(gte, np.searchsorted(e20, nste, side='right'))
pos_ = {str(u): i for i, u in enumerate(D['uid20'])}
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14'])
cut_all = D['cut']
nsq = Q['O'][:, :140].sum(1)
print('test cells (tercile 0..2 x normal/happy/angry/adheavy):', ct.round(3))
for c, W in [('2018-10-31', 14), ('2018-11-06', 14), ('2018-11-13', 7)]:
    m = cut_all == np.datetime64(c)
    kc = keys.filter(pl.col('cut') == datetime.fromisoformat(c))
    G = g20[[pos_[u] for u in kc['userId'].to_list()]]
    ns = nsq[m]
    t = np.searchsorted(np.quantile(ns, [1 / 3, 2 / 3]), ns, side='right')
    y, a = kc[f'y{W}'].to_numpy(), kc[f'a{W}'].to_numpy() == 1
    cp = cells(G[y == 1], t[y == 1])
    for nm, neg in [('S1', y == 0), ('S3', (y == 0) & a)]:
        cn = cells(G[neg], t[neg])
        best = None
        for p in np.arange(0, 1.0001, 0.01):
            mix = p * cp + (1 - p) * cn
            var = ct * (1 - ct) / len(gte) + p ** 2 * cp * (1 - cp) / (y == 1).sum() + 1e-9
            chi = ((ct - mix) ** 2 / var).sum()
            if best is None or chi < best[1]:
                best = (p, chi)
        # profile: chi2 at a few fixed pi
        prof = []
        for p in (0.2, 0.3, 0.4, 0.45):
            mix = p * cp + (1 - p) * cn
            var = ct * (1 - ct) / len(gte) + p ** 2 * cp * (1 - cp) / (y == 1).sum() + 1e-9
            prof.append(((ct - mix) ** 2 / var).sum())
        print(f'cut {c} y{W} {nm}: best pi {best[0]:.2f} chi2 {best[1]:.1f} (12 cells, 10 df) | chi2 at pi .20/.30/.40/.45: ' + ' '.join(f'{x:.1f}' for x in prof))

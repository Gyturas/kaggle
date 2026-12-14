import numpy as np
import polars as pl
from scipy.special import logsumexp
import s3kit

# Review check 6 (mix agent): robustness of the gain if the test positives are LESS concentrated in the high-churn
# runs than train churners (what the test class mix implies when pi ~ 0.40, see r4_review_mix_classmix.py).
# Eval rows are reweighted: churners of class c get weight target_c / train_churner_share_c (class = posterior of the
# user at 11-20, the static run identity); negatives keep weight 1. Then weighted AUC / acc and a user bootstrap.
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
uids = tr['userId'].to_list()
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
pos_ = {str(u): i for i, u in enumerate(D['uid20'])}
G = g20[[pos_[u] for u in uids]]
mt = gte.mean(0)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
M = {'mixsid3k4': L('mixsid3k4'), 'mixsidk4': L('mixsidk4'), 'l4x': L('latent_lr30_l4x'), 'base': L('base_r2blend')}
_, inv = np.unique(tr['userId'].cast(pl.Int64).to_numpy(), return_inverse=True)
nu = inv.max() + 1


def wauc(y, s, w):
    o = np.argsort(s, kind='stable')
    y, s, w = y[o], s[o], w[o]
    st = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
    gn, gp = np.add.reduceat(w * (y == 0), st), np.add.reduceat(w * (y == 1), st)
    return (gp * (np.cumsum(gn) - gn + 0.5 * gn)).sum() / (gp.sum() * gn.sum())


def wacc(y, s, w, pi):
    o = np.argsort(-s, kind='stable')
    ys, wb = y[o], w[o]
    p1 = (wb * ys).sum() / wb.sum()
    ww = wb * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw, tp = np.cumsum(ww) / ww.sum(), np.cumsum(ww * ys) / ww.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def evaluate(s, wrow, pop):
    m0 = k.ev & (k.s3 if pop == 'S3' else ~np.isnan(k.y14))
    a = [wauc(k.y14[m0 & (k.cut == c)], s[m0 & (k.cut == c)], wrow[m0 & (k.cut == c)]) for c in k.ev_cuts]
    ac = [wacc(k.y14[m0 & (k.cut == c)], s[m0 & (k.cut == c)], wrow[m0 & (k.cut == c)], 0.40) for c in k.ev_cuts]
    return np.mean(a), np.mean(ac)


for pop in ('S1', 'S3'):
    m0 = k.ev & (k.s3 if pop == 'S3' else ~np.isnan(k.y14))
    mpos = G[m0 & (k.y14 == 1)].mean(0)
    mneg = G[m0 & (k.y14 == 0)].mean(0)
    for pi in (0.30, 0.40):
        tgt = np.clip((mt - (1 - pi) * mneg) / pi, 1e-3, None)
        tgt /= tgt.sum()
        ratio = tgt / mpos
        w = np.where(k.y14 == 1, G @ ratio, 1.0)
        print(f'\n[{pop} negatives, pi {pi}] train churner mix {mpos.round(3)} -> implied test positive mix {tgt.round(3)} (weights x{ratio.round(2)})')
        res = {}
        for n, s in M.items():
            res[n] = evaluate(s, w, pop)
            r0 = evaluate(s, np.ones(k.n), pop)
            print(f'  {n:10s} AUC {pop} reweighted {res[n][0]:.4f} (plain {r0[0]:.4f}) | acc pi=q=.40 reweighted {res[n][1]:.4f} (plain {r0[1]:.4f})')
        rng = np.random.default_rng(5)
        dd = []
        for b in range(100):
            bw = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)[inv]
            x1, x2 = evaluate(M['mixsid3k4'], w * bw, pop), evaluate(M['l4x'], w * bw, pop)
            dd.append((x1[0] - x2[0], x1[1] - x2[1]))
        dd = np.array(dd)
        print(f'  mixsid3k4 - l4x reweighted: AUC {res["mixsid3k4"][0] - res["l4x"][0]:+.4f} 95% CI [{np.quantile(dd[:, 0], .025):+.4f}, {np.quantile(dd[:, 0], .975):+.4f}]'
              f' | acc {res["mixsid3k4"][1] - res["l4x"][1]:+.4f} [{np.quantile(dd[:, 1], .025):+.4f}, {np.quantile(dd[:, 1], .975):+.4f}]  (100 user reps)')

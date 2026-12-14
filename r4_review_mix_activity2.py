import numpy as np
import polars as pl
import s3kit

# Review check 7b: accuracy (S3, pi = q = .35/.40/.45, as s3kit) under the test-like activity weights of
# r4_review_mix_activity.py, mixsid3k4 vs l4x and vs the round-2 blend, user bootstrap.
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
Q = np.load('scratch/s4/mix_counts_sid3.npz')
D = np.load('scratch/s4/mix_counts.npz', allow_pickle=True)
h = D['cut'] <= np.datetime64(s3kit.LAST)
ns = Q['O'][h][:, :140].sum(1)
w = np.ones(k.n)
tshare = np.array([0.153, 0.318, 0.529])
for c in np.unique(k.cut):
    m = k.cut == c
    t = np.searchsorted(np.quantile(ns[m], [1 / 3, 2 / 3]), ns[m], side='right')
    cs = np.bincount(t, minlength=3) / m.sum()
    w[m] = np.where(cs[t] > 0, tshare[t] / np.maximum(cs[t], 1e-12), 0)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
M = {'mixsid3k4': L('mixsid3k4'), 'l4x': L('latent_lr30_l4x'), 'base': L('base_r2blend')}
_, inv = np.unique(tr['userId'].cast(pl.Int64).to_numpy(), return_inverse=True)
nu = inv.max() + 1
m3 = k.ev & k.s3
P = {n: [np.where(m3 & (k.cut == c))[0][np.argsort(-s[m3 & (k.cut == c)], kind='stable')] for c in k.ev_cuts] for n, s in M.items()}


def acc(n, ww):
    out = []
    for o in P[n]:
        ys, wb = k.y14[o], ww[o]
        for pi in (.35, .40, .45):
            p1 = (wb * ys).sum() / wb.sum()
            x = wb * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
            cw, tp = np.cumsum(x) / x.sum(), np.cumsum(x * ys) / x.sum()
            i = min(np.searchsorted(cw, pi), len(cw) - 1)
            out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)


print('acc S3 plain   ', {n: round(acc(n, np.ones(k.n)), 4) for n in M})
print('acc S3 activity', {n: round(acc(n, w), 4) for n in M})
rng = np.random.default_rng(13)
dd = []
for b in range(150):
    bw = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)[inv] * w
    a = {n: acc(n, bw) for n in M}
    dd.append((a['mixsid3k4'] - a['l4x'], a['mixsid3k4'] - a['base']))
dd = np.array(dd)
for j, nm in enumerate(['l4x', 'base']):
    print(f'activity-weighted acc S3 gain mixsid3k4 - {nm}: {acc("mixsid3k4", w) - acc(nm, w):+.4f}, 95% CI [{np.quantile(dd[:, j], .025):+.4f}, {np.quantile(dd[:, j], .975):+.4f}], P>0 {np.mean(dd[:, j] > 0):.2f}')

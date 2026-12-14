import numpy as np
import polars as pl
from scipy.stats import spearmanr
import s3kit

# Review check 2 (mix agent): reproduce the headline metrics from the saved OOF files and re-run a user-cluster
# bootstrap with my own code (multinomial resampling of users, tie-aware weighted AUC), plus test-prediction checks.
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
uid = tr['userId'].cast(pl.Int64).to_numpy()
L = lambda n, p='oof': np.load(f'scratch/s3/{n}_{p}.npy')
M = {'mixsid3k4': L('mixsid3k4'), 'mixsidk4': L('mixsidk4'), 'mixsid2k4': L('mixsid2k4'), 'mixsid3k4_C0.03': L('mixsid3k4_C0.03'),
     'l4x': L('latent_lr30_l4x'), 'base': L('base_r2blend'), 'mixl4': L('mixl4')}
for n, o in M.items():
    assert len(o) == k.n and not np.isnan(o).any(), n
    k.report(o, n)
bl = 0.5 * k.rk(M['mixsid3k4']) + 0.5 * k.rk(M['base'])
k.report(bl, 'blend 0.5 rk mixsid3k4 + 0.5 rk base')
bl4 = 0.5 * k.rk(M['l4x']) + 0.5 * k.rk(M['base'])
k.report(bl4, 'blend 0.5 rk l4x + 0.5 rk base')

# ---- bootstrap
_, inv = np.unique(uid, return_inverse=True)
nu = inv.max() + 1
m3, m1 = k.ev & k.s3, k.ev & ~np.isnan(k.y14)


def prep(s):
    out = []
    for c in k.ev_cuts:
        r = []
        for m in (m3, m1):
            i = np.where(m & (k.cut == c))[0]
            o = i[np.argsort(s[i], kind='stable')]
            sv = s[o]
            st = np.r_[0, np.where(np.diff(sv) != 0)[0] + 1]     # starts of tie groups
            r.append((o, st))
        i = np.where(m3 & (k.cut == c))[0]
        r.append(i[np.argsort(-s[i], kind='stable')])            # descending order for accuracy (as s3kit.acc)
        out.append(r)
    return out


def wauc(o, st, w):
    y = k.y14[o]
    ww = w[o]
    gn = np.add.reduceat(ww * (y == 0), st)
    gp = np.add.reduceat(ww * (y == 1), st)
    below = np.cumsum(gn) - gn
    return (gp * (below + 0.5 * gn)).sum() / (gp.sum() * gn.sum())


def wacc(o, w, pi):
    ys = k.y14[o]
    wb = w[o]
    p1 = (wb * ys).sum() / wb.sum()
    ww = wb * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(ww) / ww.sum()
    tp = np.cumsum(ww * ys) / ww.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def metrics(P, w):
    a3 = np.mean([wauc(*p[0], w) for p in P])
    a1 = np.mean([wauc(*p[1], w) for p in P])
    ac = np.mean([wacc(p[2], w, pi) for p in P for pi in (.35, .40, .45)])
    return np.array([a3, a1, ac])


def boot(new, ref, label, B=200, seed=7):
    pn, pr = prep(new), prep(ref)
    one = np.ones(k.n)
    d0 = metrics(pn, one) - metrics(pr, one)
    rng = np.random.default_rng(seed)
    Dd = np.zeros((B, 3))
    for b in range(B):
        w = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)[inv]
        Dd[b] = metrics(pn, w) - metrics(pr, w)
    txt = []
    for j, n in enumerate(['AUC S3', 'AUC S1', 'acc S3']):
        lo, hi = np.quantile(Dd[:, j], [.025, .975])
        txt.append(f'{n} {d0[j]:+.4f} [{lo:+.4f}, {hi:+.4f}] P>0 {np.mean(Dd[:, j] > 0):.2f}')
    print(f'boot {label:32s}: ' + ' | '.join(txt), flush=True)


boot(M['mixsid3k4'], M['l4x'], 'mixsid3k4 vs l4x')
boot(M['mixsidk4'], M['l4x'], 'mixsidk4 (static) vs l4x')
boot(M['mixsid3k4'], M['mixsidk4'], 'mixsid3k4 vs mixsidk4')
boot(M['mixsid3k4'], M['base'], 'mixsid3k4 vs base r2 blend')
boot(bl, M['mixsid3k4'], 'blend w/ base vs mixsid3k4')

# per-cut AUC S3 gain and per-fold gain (my own loop)
from sklearn.metrics import roc_auc_score
g = []
for c in k.ev_cuts:
    m = m3 & (k.cut == c)
    g.append(roc_auc_score(k.y14[m], M['mixsid3k4'][m]) - roc_auc_score(k.y14[m], M['l4x'][m]))
print('per cut AUC S3 gain', np.round(g, 4))
print('per fold AUC S3 gain', [round(np.mean([roc_auc_score(k.y14[m3 & (k.cut == c) & (k.fo == f)], M['mixsid3k4'][m3 & (k.cut == c) & (k.fo == f)])
                                              - roc_auc_score(k.y14[m3 & (k.cut == c) & (k.fo == f)], M['l4x'][m3 & (k.cut == c) & (k.fo == f)]) for c in k.ev_cuts]), 4) for f in range(5)])

# ---- test predictions
t = L('mixsid3k4', 'te')
tb, tl, ts = L('base_r2blend', 'te'), L('latent_lr30_l4x', 'te'), L('mixsidk4', 'te')
print('test pred: n %d, nan %d, min %.4f max %.4f mean %.4f, unique %d' % (len(t), np.isnan(t).sum(), t.min(), t.max(), t.mean(), len(np.unique(t))))
print('Spearman with base blend %.3f, with l4x %.3f, with mixsidk4 %.3f' % (spearmanr(t, tb)[0], spearmanr(t, tl)[0], spearmanr(t, ts)[0]))
oo = M['mixsid3k4']
print('OOF Spearman (eval rows) mixsid3k4 vs base %.3f, vs l4x %.3f' % (spearmanr(oo[k.ev], M['base'][k.ev])[0], spearmanr(oo[k.ev], M['l4x'][k.ev])[0]))
for q in (0.37, 0.40):
    n1 = int(round(q * len(t)))
    a = set(np.argsort(-t)[:n1])
    for nm, other in [('base', tb), ('l4x', tl)]:
        b = set(np.argsort(-other)[:n1])
        print(f'q={q}: top-{n1} overlap with {nm}: {len(a & b) / n1:.3f}')
print('test mean pred %.4f vs OOF mean on eval rows %.4f (S1 churn14 %.4f)' % (t.mean(), oo[k.ev].mean(), np.nanmean(k.y14[k.ev])))

# review of the audit agent: reproduce the reported metrics from the saved OOF files and re-run a user-cluster
# bootstrap with my own code (multinomial resampling of users, own weighted AUC), not the audit's r4_audit_boot.py
import sys, time
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
import s3kit

t0 = time.time()
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
names = ['base_r2blend', 'latent_lr30_base', 'audit_lr30_base', 'latent_lr30_l4x', 'audit_lr30_ch', 'audit_lr30_l4chxp',
         'audit_lgb60_chunk', 'audit_blend_lr7_lgb3', 'audit_either_lr30_l4chxp', 'audit_either_blend', 'audit_hedge_blend',
         'audit_lr30_sep']
S = {n: L(n) for n in names}
for n in names:
    assert len(S[n]) == k.n and not np.isnan(S[n][k.ev]).any(), n
    k.report(S[n], n)
S['hedge+base'] = 0.5 * k.rk(S['audit_hedge_blend']) + 0.5 * k.rk(S['base_r2blend'])
k.report(S['hedge+base'], '0.5 hedge + 0.5 base (rank)')
S['lr7lgb3+base'] = 0.5 * k.rk(S['audit_blend_lr7_lgb3']) + 0.5 * k.rk(S['base_r2blend'])
k.report(S['lr7lgb3+base'], '0.5 lr7_lgb3 + 0.5 base (rank)')

# per-cut AUC S3 deltas vs the base blend
m3 = k.ev & k.s3
for n in ['audit_hedge_blend', 'audit_blend_lr7_lgb3', 'audit_lr30_ch']:
    d = [roc_auc_score(k.y14[m3 & (k.cut == c)], S[n][m3 & (k.cut == c)]) - roc_auc_score(k.y14[m3 & (k.cut == c)], S['base_r2blend'][m3 & (k.cut == c)])
         for c in k.ev_cuts]
    print(f'{n:24s} per-cut dAUC S3 vs base', np.round(d, 4))

# ---------------- bootstrap ----------------
uid = tr['userId'].cast(pl.Int64).to_numpy()
m1 = k.ev & k.pop('S1')
users = np.unique(uid[m1])
upos = np.searchsorted(users, uid)
upos[~m1] = 0   # unused
pairs = [('audit_hedge_blend', 'base_r2blend'), ('audit_blend_lr7_lgb3', 'base_r2blend'), ('audit_either_blend', 'base_r2blend'),
         ('audit_lr30_ch', 'audit_lr30_base'), ('audit_lr30_l4chxp', 'latent_lr30_l4x'), ('audit_hedge_blend', 'audit_blend_lr7_lgb3')]
need = sorted({n for p in pairs for n in p})

# precompute per (model, pop, cut): rows sorted by score ascending + tie groups (for weighted AUC)
auc_pre = {}
for n in need:
    for pop, m in [('S3', m3), ('S1', m1)]:
        for c in k.ev_cuts:
            ix = np.where(m & (k.cut == c))[0]
            o = ix[np.argsort(S[n][ix], kind='stable')]
            s = S[n][o]
            starts = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
            auc_pre[(n, pop, c)] = (upos[o], k.y14[o] == 1, starts)
# per (model, cut): S3 rows sorted by -score (as Kit.acc)
acc_pre = {}
for n in need:
    for c in k.ev_cuts:
        ix = np.where(m3 & (k.cut == c))[0]
        o = ix[np.argsort(-S[n][ix], kind='stable')]
        acc_pre[(n, c)] = (upos[o], k.y14[o] == 1)


def wauc(pre, cnt):
    up, y, starts = pre
    w = cnt[up]
    pw = np.add.reduceat(w * y, starts)
    nw = np.add.reduceat(w * ~y, starts)
    before = np.cumsum(nw) - nw
    return (pw * (before + 0.5 * nw)).sum() / (pw.sum() * nw.sum())


def wacc(pre, cnt, pi):
    up, y = pre
    b = cnt[up]
    yb = (b * y).sum() / b.sum()
    w = b * np.where(y, pi / yb, (1 - pi) / (1 - yb))
    cw = np.cumsum(w) / w.sum()
    tp = np.cumsum(w * y) / w.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def stats(n, cnt):
    a3 = np.mean([wauc(auc_pre[(n, 'S3', c)], cnt) for c in k.ev_cuts])
    a1 = np.mean([wauc(auc_pre[(n, 'S1', c)], cnt) for c in k.ev_cuts])
    ac = np.mean([wacc(acc_pre[(n, c)], cnt, pi) for c in k.ev_cuts for pi in (0.35, 0.40, 0.45)])
    return np.array([a3, a1, ac])


one = np.ones(len(users))
full = {n: stats(n, one) for n in need}
for n in need:   # my weighted functions must give Kit's numbers at weight 1
    r = [k.auc(S[n], 'S3'), k.auc(S[n], 'S1'), np.mean([k.acc(S[n], p, p, 'S3') for p in (0.35, 0.40, 0.45)])]
    assert np.allclose(full[n], r, atol=1e-9), (n, full[n], r)
print('own weighted metrics match Kit at weight 1 | users', len(users), '| rows S3', m3.sum(), 'S1', m1.sum(), flush=True)

B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = np.random.default_rng(12345)
res = {p: [] for p in pairs}
for r in range(B):
    cnt = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float)
    st = {n: stats(n, cnt) for n in need}
    for p in pairs:
        res[p].append(st[p[0]] - st[p[1]])
for p in pairs:
    v = np.array(res[p])
    d = full[p[0]] - full[p[1]]
    print(f'{p[0]} - {p[1]}')
    for j, lab in enumerate(['AUC S3', 'AUC S1', 'acc S3']):
        print(f'   {lab}: full {d[j]:+.4f} | boot sd {v[:, j].std():.4f} 95% CI [{np.percentile(v[:, j], 2.5):+.4f}, '
              f'{np.percentile(v[:, j], 97.5):+.4f}] P(<=0) {np.mean(v[:, j] <= 0):.3f}')
print(round(time.time() - t0), 's')

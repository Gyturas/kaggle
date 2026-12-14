# review of the audit agent: user-cluster bootstrap of hedge-minus-base accuracy (q = .40) on pseudo-tests with the
# real test chunk mix (label-based sampling, constant odds multiplier) and on the audit's mixture shares
import numpy as np
import polars as pl
from datetime import timedelta
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
T = np.array([2077, 243, 300, 283], float)
T /= T.sum()
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = tr.select('userId', 'cut').with_row_index('r')
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(k.n, bool)
dn[j['r'].unique().to_numpy()] = True
ye = np.where(np.isnan(k.y14), np.nan, np.maximum(np.nan_to_num(k.y14), dn))
uid = tr['userId'].cast(pl.Int64).to_numpy()
users = np.unique(uid[k.ev])
upos = np.searchsorted(users, uid)
A = np.load('scratch/s3/audit_hedge_blend_oof.npy')
B = np.load('scratch/s3/base_r2blend_oof.npy')
C = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
E = np.load('scratch/s3/audit_either_blend_oof.npy')


def shares_kappa(y, cc, pi):
    r = np.array([y[cc == g].mean() for g in range(4)])
    o = r / (1 - r)
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        p = np.exp(mid) * o / (1 + np.exp(mid) * o)
        lo, hi = (mid, hi) if (T * p).sum() < pi else (lo, mid)
    return p


def acc_q(score, y, w, q=0.40):
    o = np.argsort(-score, kind='stable')
    ws, ys = w[o] / w.sum(), y[o]
    cw, tp = np.cumsum(ws), np.cumsum(ws * ys)
    i = min(np.searchsorted(cw, q), len(cw) - 1)
    pi = (ws * ys).sum()
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


scen = [('y14 S3 kappa pi .40', k.y14, k.s3, 0.40, None), ('y14 S1 kappa pi .40', k.y14, ~np.isnan(k.y14), 0.40, None),
        ('y14e S1 kappa pi .40', ye, ~np.isnan(ye), 0.40, None), ('y14e S3 kappa pi .40', ye, (ye == 1) | (k.a14 & (ye == 0)), 0.40, None),
        ('y14 S1 mixture shares', k.y14, ~np.isnan(k.y14), None, [0.353, 0.601, 0.494, 0.277]),
        ('y14e S1 mixture shares', ye, ~np.isnan(ye), None, [0.353, 0.601, 0.494, 0.277])]
rng = np.random.default_rng(7)
cnts = [np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float) for _ in range(200)]
for name, yy, popm, pi, sh in scen:
    rows = []
    for c in k.ev_cuts:
        m = k.ev & popm & (k.cut == c)
        y, cc = yy[m], ch[m]
        p = shares_kappa(y, cc, pi) if sh is None else np.array(sh)
        w = np.zeros(m.sum())
        for g in range(4):
            a1, a0 = (cc == g) & (y == 1), (cc == g) & (y == 0)
            w[a1], w[a0] = T[g] * p[g] / a1.sum(), T[g] * (1 - p[g]) / a0.sum()
        rows.append((m, y, w))
    def delta(cnt, S):
        return np.mean([acc_q(S[m], y, w * cnt[upos[m]]) - acc_q(B[m], y, w * cnt[upos[m]]) for m, y, w in rows])
    full = {nm: delta(np.ones(len(users)), S) for nm, S in [('hedge', A), ('cancel', C), ('either', E)]}
    bs = np.array([delta(cn, A) for cn in cnts])
    print(f'{name:24s} acc vs base at q .40: hedge {full["hedge"]:+.4f} 95% CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] '
          f'P(<=0) {np.mean(bs <= 0):.3f} | cancel blend {full["cancel"]:+.4f} | either blend {full["either"]:+.4f}', flush=True)

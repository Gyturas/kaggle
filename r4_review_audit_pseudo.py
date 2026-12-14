# review of the audit agent: score the models on "pseudo-tests" built from the eval cuts that have the REAL test's
# chunk mix (2077/243/300/283) and a chosen churner share per chunk, under several label / design hypotheses.
# Kit.acc only reweights labels globally, so its chunk mix differs from the test's; this checks whether the chunk gain
# survives the test's actual chunk mix and weaker per-chunk contrasts (e.g. the audit's own score-mixture shares).
import numpy as np
import polars as pl
from datetime import timedelta
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
T = np.array([2077, 243, 300, 283], float)
T = T / T.sum()

# cancel-or-downgrade label (same definition as the audit, rebuilt here)
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = tr.select('userId', 'cut').with_row_index('r')
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(k.n, bool)
dn[j['r'].unique().to_numpy()] = True
ye = np.where(np.isnan(k.y14), np.nan, np.maximum(np.nan_to_num(k.y14), dn))
LAB = {'y14': k.y14, 'y14e': ye}
POP = {('y14', 'S1'): ~np.isnan(k.y14), ('y14', 'S3'): k.s3,
       ('y14e', 'S1'): ~np.isnan(ye), ('y14e', 'S3'): (ye == 1) | (k.a14 & (ye == 0))}

names = ['base_r2blend', 'latent_lr30_l4x', 'audit_lr30_ch', 'audit_blend_lr7_lgb3', 'audit_either_blend', 'audit_hedge_blend']
S = {n: np.load(f'scratch/s3/{n}_oof.npy') for n in names}


def solve_kappa(rates, pi):
    """constant odds multiplier (label-based sampling) so that the test-mix-weighted churner share equals pi"""
    o = rates / (1 - rates)
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        p = np.exp(mid) * o / (1 + np.exp(mid) * o)
        lo, hi = (mid, hi) if (T * p).sum() < pi else (lo, mid)
    return np.exp(mid) * o / (1 + np.exp(mid) * o)


def metrics(score, y, w, q):
    """weighted AUC, accuracy and balanced accuracy when the top q (by weight) is labelled 1"""
    o = np.argsort(-score, kind='stable')
    y, w, s = y[o], w[o], score[o]
    # AUC with ties: ascending order groups
    oa = np.argsort(s, kind='stable')
    ya, wa, sa = y[oa], w[oa], s[oa]
    st = np.r_[0, np.where(np.diff(sa) != 0)[0] + 1]
    pw, nw = np.add.reduceat(wa * ya, st), np.add.reduceat(wa * (1 - ya), st)
    auc = (pw * (np.cumsum(nw) - nw + 0.5 * nw)).sum() / (pw.sum() * nw.sum())
    w = w / w.sum()
    cw = np.cumsum(w)
    tp = np.cumsum(w * y)
    i = min(np.searchsorted(cw, q), len(cw) - 1)
    pi = (w * y).sum()
    TP, FP = tp[i], cw[i] - tp[i]
    acc = TP + (1 - pi) - FP
    ba = 0.5 * (TP / pi + 1 - FP / (1 - pi))
    return auc, acc, ba


def run(title, lab, pop, shares=None, pi=None, q=0.40):
    y_all, m0 = LAB[lab], k.ev & POP[(lab, pop)]
    out = {n: [] for n in names}
    used = []
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        y, cc = y_all[m], ch[m]
        rates = np.array([y[cc == g].mean() for g in range(4)])
        p = solve_kappa(rates, pi) if shares is None else np.asarray(shares)
        used.append(p)
        w = np.zeros(m.sum())
        for g in range(4):
            a1, a0 = (cc == g) & (y == 1), (cc == g) & (y == 0)
            w[a1] = T[g] * p[g] / a1.sum()
            w[a0] = T[g] * (1 - p[g]) / a0.sum()
        for n in names:
            out[n].append(metrics(S[n][m], y, w, q))
    p = np.mean(used, 0)
    print(f'--- {title}: label {lab} pop {pop} | churner share by chunk {np.round(p, 3)} -> pi {(T * p).sum():.3f} | q {q}')
    base = np.mean(out['base_r2blend'], 0)
    for n in names:
        r = np.mean(out[n], 0)
        print(f'   {n:22s} AUC {r[0]:.4f} ({r[0] - base[0]:+.4f})  acc {r[1]:.4f} ({r[1] - base[1]:+.4f})  bal.acc {r[2]:.4f} ({r[2] - base[2]:+.4f})')


# A) label-based sampling with a constant odds multiplier (chunk contrasts as in train), real test chunk mix
for lab in ('y14', 'y14e'):
    for pop in ('S1', 'S3'):
        for pi in (0.25, 0.40):
            run(f'const-kappa pi {pi}', lab, pop, pi=pi)
# B) churner shares by chunk from the audit's own score-mixture fit of the test (much weaker chunk contrasts)
run('audit mixture shares S1', 'y14', 'S1', shares=[0.353, 0.601, 0.494, 0.277])
run('audit mixture shares S3', 'y14', 'S3', shares=[0.243, 0.513, 0.380, 0.191])
run('audit mixture shares S1, either label', 'y14e', 'S1', shares=[0.353, 0.601, 0.494, 0.277])
# C) no chunk effect at all in the test (equal churner share in every chunk) - worst case for the chunk models
run('flat shares 0.40', 'y14', 'S1', shares=[0.40] * 4)
run('flat shares 0.40', 'y14', 'S3', shares=[0.40] * 4)

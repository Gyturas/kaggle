import json, time
import numpy as np
from sklearn.linear_model import LogisticRegression
import s3kit

# S3 needs the negatives to come back within 14 days. With session rate lam (sess_per_day) and cancel
# hazard h (hz_all, expected cancels per day), a Poisson model gives
#   P(cancel in 14d) = 1 - exp(-14 h),  P(active, no cancel) = exp(-14 h) - exp(-14 lam)
# so the S3 log-odds is a nonlinear mix of the two that LR cannot build on its own. Test it on top of LR top-30.
t0 = time.time()
top30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=sorted(set(top30 + ['hz_all', 'sess_per_day'])))
k = s3kit.Kit(tr)
lab = ~np.isnan(k.y14)
R0 = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))


def mech(df):
    lam = df['sess_per_day'].fill_null(0).to_numpy().astype(float)
    h = df['hz_all'].fill_null(0).to_numpy().astype(float)
    pc = 1 - np.exp(-14 * h)
    pa = np.exp(-14 * h) - np.exp(-14 * lam)
    odds = np.log(pc + 1e-6) - np.log(np.clip(pa, 1e-4, None))
    ex = np.log(14 * lam / (1 - np.exp(-14 * lam) + 1e-9) + 1e-3)     # expected sessions given at least one
    return np.column_stack([odds, ex])


X = np.column_stack([tr[c].to_numpy().astype(float) for c in top30] + [mech(tr)])
Xt = np.column_stack([te[c].to_numpy().astype(float) for c in top30] + [mech(te)])
names = top30 + ['llr_s3odds', 'llr_ex']      # llr_ prefix: prep_lr keeps them on the raw (log) scale
res = {}
for rows_name, rows in [('all', lab), ('s3', k.s3)]:
    for use in ['top30+odds']:          # top30 alone = r3_ftime_cv.py lr (0.7562 all rows / 0.7564 S3 rows)
        idx = list(range(30)) if use == 'top30' else list(range(32))
        oof, pt = np.full(k.n, np.nan), np.zeros(te.height)
        for f in range(5):
            a, b = (k.fo != f) & rows, k.fo == f
            A, B = s3kit.prep_lr(X[a][:, idx], np.vstack([X[b][:, idx], Xt[:, idx]]), [names[i] for i in idx])
            p = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a]).predict_proba(B)[:, 1]
            oof[b] = p[:b.sum()]
            pt += p[b.sum():] / 5
        res[(rows_name, use)] = (oof, pt)
        k.report(oof, f'LR {use} rows={rows_name}')
        k.report(0.5 * k.rk(oof) + 0.5 * R0, '  0.5*rk(that) + 0.5*rk(base blend)')
        print(f'[{round(time.time() - t0)}s]', flush=True)
np.save('scratch/s3/ftime_tmp_odds.npy', {f'{a}|{b}': v for (a, b), v in res.items()}, allow_pickle=True)

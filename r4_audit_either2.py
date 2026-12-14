# audit: cancel-or-downgrade label (y14e) versions of the chunk models: LR top-30 + l4x + chunk (+ x paid) and
# LightGBM top-60 + chunk, their 0.7/0.3 rank blend, and the 50/50 hedge with the cancel-label chunk blend
import json
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import timedelta
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from r3_models_common import X, Xt, meta, cols, fo, hidx, k, rank, BASE
import s3kit

# y14e on the full 37-cut table: y14 or any Submit Downgrade in [cut, cut + 14 d); null where y14 is null
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = meta.select('userId', 'cut').with_row_index('r')
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(meta.height, bool)
dn[j['r'].unique().to_numpy()] = True
y14 = meta['y14'].cast(pl.Float64).to_numpy()
yef = np.where(np.isnan(y14), np.nan, np.maximum(np.nan_to_num(y14), dn))
ye = yef[hidx]
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
chf = meta.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
te_ids = pl.read_parquet('test_feats.parquet', columns=['userId'])
cht = te_ids.join(uc, on='userId', how='left')['chunk'].to_numpy()
ch = chf[hidx]
s1e = k.ev & ~np.isnan(ye)
s3e = k.ev & ((ye == 1) | (k.a14 & (ye == 0)))


def acc_e(s, pi, q, m0):
    out = []
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        ys = ye[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)


def both(s, tag):
    r = k.report(s, tag)
    ae3 = np.mean([roc_auc_score(ye[s3e & (k.cut == c)], s[s3e & (k.cut == c)]) for c in k.ev_cuts])
    ae1 = np.mean([roc_auc_score(ye[s1e & (k.cut == c)], s[s1e & (k.cut == c)]) for c in k.ev_cuts])
    print(f'{"":6s}on y14e: AUC S3 {ae3:.4f} S1 {ae1:.4f} | acc S1 pi .40/.45 q .40 {acc_e(s, .40, .40, s1e):.4f} {acc_e(s, .45, .40, s1e):.4f}'
          f' | acc S3 pi .40/.45 q .40 {acc_e(s, .40, .40, s3e):.4f} {acc_e(s, .45, .40, s3e):.4f}', flush=True)
    return r


# ---- LR: top-30 + l4x + chunk dummies + chunk x paid (harness rows) ----
L4X = [f'{p}_l4_{c}' for p in ('pp', 'llr') for c in (1, 2, 3)] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
top = rank[:30]
fi = [cols.index(c) for c in top]
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['cut'] + L4X).filter(pl.col('cut') <= s3kit.LAST)
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=L4X)
paid_i = cols.index('paid')
Ah = np.asarray(X[hidx][:, fi], dtype=np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(float)
Dt = np.column_stack([(cht == c) for c in (1, 2, 3)]).astype(float)
ph, pt_ = np.asarray(X[hidx][:, paid_i], dtype=float)[:, None], Xt[:, paid_i].astype(float)[:, None]
A = np.hstack([Ah, lt.select(L4X).to_numpy(), D, D * ph])
At = np.hstack([Xt[:, fi].astype(np.float64), lte.to_numpy(), Dt, Dt * pt_])
names = top + L4X + ['ch_1', 'ch_2', 'ch_3', 'chp_1', 'chp_2', 'chp_3']
lr_o, lr_t = np.full(k.n, np.nan), np.zeros(len(At))
ok = ~np.isnan(ye)
for f in range(5):
    a, b = (k.fo != f) & ok, k.fo == f
    P, Q = s3kit.prep_lr(A[a], np.vstack([A[b], At]), names)
    p = LogisticRegression(C=0.01, max_iter=3000).fit(P, ye[a]).decision_function(Q)
    lr_o[b], lr_t = p[:b.sum()], lr_t + p[b.sum():] / 5
del A, Ah
r = both(lr_o, 'either LR top30+l4x+chunk')
s3kit.save('audit_either_lr30_l4chxp', lr_o, lr_t, r)

# ---- LightGBM: top-60 + chunk, rows with y14e known (all cuts <= 11-06) ----
fi60 = [cols.index(c) for c in rank[:60]]
B_ = np.column_stack([X[:, fi60], chf]).astype(np.float32)
Bt = np.column_stack([Xt[:, fi60], cht]).astype(np.float32)
rows = ~np.isnan(yef)
gb_o, gb_t = np.full(k.n, np.nan), np.zeros(len(Bt))
for f in range(5):
    a = np.where((fo != f) & rows)[0]
    ds = lgb.Dataset(B_[a], yef[a], feature_name=rank[:60] + ['chunk'], categorical_feature=['chunk'], free_raw_data=True)
    m = lgb.train(BASE, ds, 300)
    b = fo[hidx] == f
    gb_o[b] = m.predict(B_[hidx[b]])
    gb_t += m.predict(Bt) / 5
    print('lgb fold', f, flush=True)
r = both(gb_o, 'either LGB top60+chunk 300')
s3kit.save('audit_either_lgb60_chunk', gb_o, gb_t, r)

# ---- blends ----
rt = lambda t: rankdata(t) / len(t)
e_o, e_t = 0.7 * k.rk(lr_o) + 0.3 * k.rk(gb_o), 0.7 * rt(lr_t) + 0.3 * rt(gb_t)
r = both(e_o, 'either blend 0.7 LR + 0.3 LGB')
s3kit.save('audit_either_blend', e_o, e_t, r)
c_o, c_t = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy'), np.load('scratch/s3/audit_blend_lr7_lgb3_te.npy')
both(c_o, 'cancel blend (audit_blend_lr7_lgb3)')
h_o, h_t = 0.5 * k.rk(c_o) + 0.5 * k.rk(e_o), 0.5 * rt(c_t) + 0.5 * rt(e_t)
r = both(h_o, 'hedge 0.5 cancel blend + 0.5 either blend')
s3kit.save('audit_hedge_blend', h_o, h_t, r)

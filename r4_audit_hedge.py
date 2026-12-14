# audit: cancel-label vs cancel-or-downgrade-label chunk models, and their 50/50 rank blend, scored on both labels
import numpy as np
import polars as pl
from datetime import timedelta
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = tr.select('userId', 'cut').with_row_index('r')
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(k.n, bool)
dn[j['r'].unique().to_numpy()] = True
ye = np.where(np.isnan(k.y14), np.nan, np.maximum(np.nan_to_num(k.y14), dn))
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


L = lambda n: (np.load(f'scratch/s3/{n}_oof.npy'), np.load(f'scratch/s3/{n}_te.npy'))
c_o, c_t = L('audit_blend_lr7_lgb3')
e_o, e_t = L('audit_lr30_chxp_either')
h_o = 0.5 * k.rk(c_o) + 0.5 * k.rk(e_o)
h_t = 0.5 * rankdata(c_t) / len(c_t) + 0.5 * rankdata(e_t) / len(e_t)
for nm, s in [('cancel-label chunk blend', c_o), ('either-label chunk LR', e_o), ('50/50 hedge', h_o)]:
    r = k.report(s, nm)
    ae = np.mean([roc_auc_score(ye[s3e & (k.cut == c)], s[s3e & (k.cut == c)]) for c in k.ev_cuts])
    print(f'      on y14e: AUC S3 {ae:.4f} | acc S1 (pi .40/.45, q .40) {acc_e(s, 0.40, 0.40, s1e):.4f} {acc_e(s, 0.45, 0.40, s1e):.4f}'
          f' | acc S3 (pi .40/.45, q .40) {acc_e(s, 0.40, 0.40, s3e):.4f} {acc_e(s, 0.45, 0.40, s3e):.4f}')
    if nm == '50/50 hedge':
        r['note'] = 0
        s3kit.save('audit_hedge_cancel_either', h_o, h_t, {kk: v for kk, v in r.items() if kk != 'note'})

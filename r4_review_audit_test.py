# review of the audit agent: checks of the saved TEST scores (shape, NaN, chunk join, blend recipe, overlap with the
# round-2 blend / the submitted 42% file), the chunk mix that Kit.acc implicitly evaluates on, and q-curves of the
# hedge vs the base on pseudo-tests with the real test chunk mix
import numpy as np
import polars as pl
from datetime import timedelta
from scipy.stats import rankdata, spearmanr
import s3kit

te = pl.read_parquet('test_feats.parquet', columns=['userId', 'paid'])
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
cht = te.select('userId').join(uc, on='userId', how='left')['chunk']
print('test rows', te.height, '| chunk nulls', cht.null_count(), '| users per chunk', np.bincount(cht.to_numpy()))
cht = cht.to_numpy()
R = lambda n: np.load(f'scratch/s3/{n}_te.npy')
names = ['base_r2blend', 'latent_lr30_l4x', 'audit_lr30_l4chxp', 'audit_lgb60_chunk', 'audit_blend_lr7_lgb3', 'audit_either_lr30_l4chxp',
         'audit_either_lgb60_chunk', 'audit_either_blend', 'audit_hedge_blend']
P = {n: R(n) for n in names}
rt = lambda t: rankdata(t) / len(t)
# recompute the blend recipes from their parts
b1 = 0.7 * rt(P['audit_lr30_l4chxp']) + 0.3 * rt(P['audit_lgb60_chunk'])
b2 = 0.7 * rt(P['audit_either_lr30_l4chxp']) + 0.3 * rt(P['audit_either_lgb60_chunk'])
h = 0.5 * rt(P['audit_blend_lr7_lgb3']) + 0.5 * rt(P['audit_either_blend'])
print('recipe check: lr7_lgb3', np.allclose(b1, P['audit_blend_lr7_lgb3']), '| either_blend', np.allclose(b2, P['audit_either_blend']),
      '| hedge', np.allclose(h, P['audit_hedge_blend']))
q = int(round(0.40 * te.height))
top_base = set(np.argsort(-P['base_r2blend'])[:q])
sub = pl.read_csv('submission_final.csv').with_columns(pl.col('id').cast(pl.Utf8))
subj = te.select('userId').join(sub, left_on='userId', right_on='id', how='left')['target'].to_numpy()
print('submitted 42% file: ones among test_feats users', int(subj.sum()), '| null', np.isnan(subj.astype(float)).sum())
for n in names:
    s = P[n]
    top = np.argsort(-s)[:q]
    lab = np.zeros(te.height, bool)
    lab[top] = True
    print(f'{n:26s} len {len(s)} nan {np.isnan(s).sum()} sd {s.std():.3f} uniq {len(np.unique(s))} | spearman vs base {spearmanr(s, P["base_r2blend"])[0]:.3f}'
          f' | top40 changed vs base {len(set(top) - top_base):4d} | vs submitted file: agree {np.mean(lab == (subj == 1)):.3f}'
          f' | share labelled 1 by chunk {[round(lab[cht == c].mean(), 2) for c in range(4)]}')

# Kit.acc reweights only by label; what chunk mix does that imply on the eval cuts?
tr, _, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
for pop in ('S1', 'S3'):
    m = k.ev & k.pop(pop)
    y = k.y14[m]
    for pi in (0.25, 0.40):
        w = np.where(y == 1, pi / y.mean(), (1 - pi) / (1 - y.mean()))
        mix = [w[ch[m] == c].sum() / w.sum() for c in range(4)]
        print(f'Kit reweighting {pop} pi {pi}: implied chunk mix {np.round(mix, 3)} vs real test {np.round(np.bincount(cht) / len(cht), 3)}')

# q-curves on pseudo-tests with the real chunk mix (label-based sampling, constant odds multiplier)
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = tr.select('userId', 'cut').with_row_index('r')
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(k.n, bool)
dn[j['r'].unique().to_numpy()] = True
ye = np.where(np.isnan(k.y14), np.nan, np.maximum(np.nan_to_num(k.y14), dn))
T = np.bincount(cht) / len(cht)
O = {n: np.load(f'scratch/s3/{n}_oof.npy') for n in ['base_r2blend', 'audit_blend_lr7_lgb3', 'audit_either_blend', 'audit_hedge_blend']}


def pseudo_w(y, cc, pi):
    rates = np.array([y[cc == g].mean() for g in range(4)])
    o = rates / (1 - rates)
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        p = np.exp(mid) * o / (1 + np.exp(mid) * o)
        lo, hi = (mid, hi) if (T * p).sum() < pi else (lo, mid)
    w = np.zeros(len(y))
    for g in range(4):
        a1, a0 = (cc == g) & (y == 1), (cc == g) & (y == 0)
        w[a1], w[a0] = T[g] * p[g] / a1.sum(), T[g] * (1 - p[g]) / a0.sum()
    return w


qs = np.round(np.arange(0.24, 0.51, 0.02), 2)
for lab, yy, popm, pi in [('y14 S3', k.y14, k.s3, 0.40), ('y14 S1', k.y14, ~np.isnan(k.y14), 0.40), ('y14 S1', k.y14, ~np.isnan(k.y14), 0.25),
                          ('y14e S1', ye, ~np.isnan(ye), 0.40), ('y14e S3', ye, (ye == 1) | (k.a14 & (ye == 0)), 0.40), ('y14e S1', ye, ~np.isnan(ye), 0.45)]:
    curves = {n: np.zeros(len(qs)) for n in O}
    for c in k.ev_cuts:
        m = k.ev & popm & (k.cut == c)
        y, cc = yy[m], ch[m]
        w = pseudo_w(y, cc, pi)
        for n in O:
            o = np.argsort(-O[n][m], kind='stable')
            ws, ys = w[o] / w.sum(), y[o]
            cw, tp = np.cumsum(ws), np.cumsum(ws * ys)
            for i, qq in enumerate(qs):
                ix = min(np.searchsorted(cw, qq), len(cw) - 1)
                curves[n][i] += (tp[ix] + (1 - pi) - (cw[ix] - tp[ix])) / len(k.ev_cuts)
    print(f'q-curve, pseudo-test {lab} pi {pi} (real chunk mix): q = {qs.tolist()}')
    for n in O:
        print(f'   {n:22s}', np.round(curves[n], 4).tolist(), '| best q', qs[curves[n].argmax()], '| at .40', round(curves[n][qs == 0.40][0], 4))

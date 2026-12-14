import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
import s3kit

# review of the "models" agent (models_blend = equal-weight rank average of 5 round-2 parts + 5 new models)
# 1) cache alignment, 2) reproduce metrics, 3) test file sanity, 4) robustness of the gain, 5) leakage spot checks
rng = np.random.default_rng(0)
CHK = ['h_last', 'h_song', 'span', 'llr_happy', 'n_all']
tr, te, _ = s3kit.load(feats=CHK)
k = s3kit.Kit(tr)
uid = tr['userId'].cast(pl.Int64).to_numpy()
print('polars', pl.__version__, '| harness rows', k.n, '| test rows', te.height, flush=True)

# ---------------- 1. alignment of the models_* cache with the parquet tables ----------------
print('\n== 1. cache alignment')
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y14', 'a14'] + CHK)
meta = pl.read_parquet('scratch/s3/models_meta.parquet')
same = meta.height == full.height and (meta['userId'].cast(pl.Int64) == full['userId'].cast(pl.Int64)).all() \
    and (meta['cut'] == full['cut']).all()
print('meta rows', meta.height, 'parquet rows', full.height, '| same userId/cut order:', same)
print('meta y14 == parquet y14:', meta['y14'].eq_missing(full['y14']).all(), '| a14:', meta['a14'].eq_missing(full['a14']).all())

# recompute ym14 = cancel in [T, min(T+14d, 11-20)) from the cancel times
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
cu, cti = ct['userId'].cast(pl.Int64).to_numpy(), ct['ct'].to_numpy()
o = np.argsort(cu)
cu, cti = cu[o], cti[o]
mu, mc = meta['userId'].cast(pl.Int64).to_numpy(), meta['cut'].to_numpy()
pos = np.clip(np.searchsorted(cu, mu), 0, len(cu) - 1)
has = cu[pos] == mu
tc = np.where(has, cti[pos], np.datetime64('NaT'))
stop = np.minimum(mc + np.timedelta64(14, 'D'), np.datetime64('2018-11-20T00:00:00'))
ym = (has & (tc >= mc) & (tc < stop)).astype(float)
print('ym14 recomputed == meta ym14:', bool((ym == meta['ym14'].to_numpy()).all()),
      '| late-cut rows', int((mc > np.datetime64('2018-11-06')).sum()), 'pos rate late', round(ym[mc > np.datetime64('2018-11-06')].mean(), 4))
known = ~np.isnan(meta['y14'].cast(pl.Float64).to_numpy())
print('ym14 == y14 where known:', bool((ym[known] == meta['y14'].cast(pl.Float64).to_numpy()[known]).all()))

names_all = [c for c in pl.read_parquet_schema('test_feats.parquet') if c not in s3kit.DROP]
cols_cache = pl.read_parquet('scratch/s3/models_cols.parquet')['col'].to_list()
print('cached feature list == s3kit feature list:', cols_cache == names_all, len(cols_cache))
X = np.load('scratch/s3/models_X.npy', mmap_mode='r')
idx = np.sort(rng.choice(X.shape[0], 3000, replace=False))
ok = True
for c in CHK:
    a = np.asarray(X[idx][:, cols_cache.index(c)])
    b = full[c].to_numpy()[idx].astype(np.float32)
    ok &= bool(np.array_equal(a, b, equal_nan=True))
print('X rows', X.shape, '| spot check of 3000 rows x', len(CHK), 'cols equal:', ok)
Xt = np.load('scratch/s3/models_Xt.npy')
Tt = pl.read_parquet('test_feats.parquet', columns=names_all).to_numpy().astype(np.float32)
print('Xt == test_feats (all cells):', bool(np.array_equal(Xt, Tt, equal_nan=True)), Xt.shape)
del X, Xt, Tt

# ---------------- 2. reproduce ----------------
print('\n== 2. reproduce')
oof = np.load('scratch/s3/models_blend_oof.npy')
pt = np.load('scratch/s3/models_blend_te.npy')
base = np.load('scratch/s3/base_r2blend_oof.npy')
bte = np.load('scratch/s3/base_r2blend_te.npy')
print('len oof', len(oof), '== harness rows:', len(oof) == k.n, '| nan in oof', int(np.isnan(oof).sum()))
r_new = k.report(oof, 'models_blend (saved)')
r_base = k.report(base, 'base r2 blend (saved)')
r_mix = k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base), '0.5 rk(new) + 0.5 rk(base)')
print('claimed: 0.7592 / 0.7078 / S1 0.7826, with base 0.7590 / 0.7075')

fs = pl.read_csv('scratch/final_scores.csv')
print('final_scores id order == test_feats userId order:', bool((fs['id'].to_numpy() == te['userId'].cast(pl.Int64).to_numpy()).all()))
R, RT = {}, {}
for n, path, col in [('r2_lr', 'oof3_lr20', 'lr'), ('r2_spline', 'oof6_spline_0.01', 'spline'), ('r2_lgb', 'oof4_lgb7', 'lgb'),
                     ('r2_lgb31', 'oof5_lgb31', 'lgb31'), ('r2_cat', 'oof5_cat60', 'cat')]:
    R[n] = k.rk(s3kit.old_oof(f'scratch/{path}.npy'))
    RT[n] = rankdata(fs[col].to_numpy()) / fs.height
NEW = ['models_lr20_ym14', 'models_spline20_C0.01', 'models_lrint20', 'models_lrint12', 'models_hybrid']
for n in NEW:
    p = np.load(f'scratch/s3/{n}_oof.npy')
    assert len(p) == k.n and not np.isnan(p).any()
    R[n] = k.rk(p)
    RT[n] = rankdata(np.load(f'scratch/s3/{n}_te.npy')) / te.height
    k.report(p, '   part ' + n)
eq, eqt = sum(R.values()) / 10, sum(RT.values()) / 10
print('rebuilt eq_all vs saved: max|diff| oof %.2e te %.2e' % (np.abs(eq - oof).max(), np.abs(eqt - pt).max()))
r2w = {'r2_lr': .2, 'r2_spline': .3, 'r2_lgb': .2, 'r2_lgb31': .15, 'r2_cat': .15}
r2, r2t = sum(w * R[n] for n, w in r2w.items()), sum(w * RT[n] for n, w in r2w.items())
print('rebuilt r2 vs base file: max|diff| oof %.2e te %.2e | base te vs final_scores score %.2e'
      % (np.abs(r2 - base).max(), np.abs(r2t - bte).max(), np.abs(bte - fs['score'].to_numpy()).max()))

# ---------------- 3. test file ----------------
print('\n== 3. test predictions')
m_ev = k.ev & k.s3
print('te len', len(pt), 'nan', int(np.isnan(pt).sum()), 'unique', len(np.unique(pt)),
      'min %.3f max %.3f mean %.4f std %.4f' % (pt.min(), pt.max(), pt.mean(), pt.std()))
print('oof all rows   mean %.4f std %.4f | oof eval S3 rows mean %.4f std %.4f' % (oof.mean(), oof.std(), oof[m_ev].mean(), oof[m_ev].std()))
print('base te        mean %.4f std %.4f' % (bte.mean(), bte.std()))
print('Spearman(new te, base te) = %.4f | Pearson of ranks oof (eval S3) = %.4f'
      % (spearmanr(pt, bte).correlation, spearmanr(oof[m_ev], base[m_ev]).correlation))
q = int(round(0.42 * len(pt)))
tn, tb = set(np.argsort(-pt)[:q]), set(np.argsort(-bte)[:q])
print(f'top-42% test labels changed vs base: {len(tn - tb)} of {q}')
# each part: mean Spearman with the other parts, on the OOF eval rows of the last cut vs on the test
last = m_ev & (k.cut == k.ev_cuts[-1])
for n in R:
    so = np.mean([spearmanr(R[n][last], R[o][last]).correlation for o in R if o != n])
    st = np.mean([spearmanr(RT[n], RT[o]).correlation for o in RT if o != n])
    print(f'   {n:24s} mean Spearman with other parts: oof {so:.3f}  test {st:.3f}')

# ---------------- 4. robustness ----------------
print('\n== 4. robustness (new - base)')


def percut(s):
    return np.array([roc_auc_score(k.y14[m_ev & (k.cut == c)], s[m_ev & (k.cut == c)]) for c in k.ev_cuts])


def perfold(s):
    fo = k.fo
    return np.array([np.mean([roc_auc_score(k.y14[m_ev & (k.cut == c) & (fo == f)], s[m_ev & (k.cut == c) & (fo == f)])
                              for c in k.ev_cuts]) for f in range(5)])


dc, df = percut(oof) - percut(base), perfold(oof) - perfold(base)
print('per-cut AUC diff ', np.round(dc, 4), 'better', int((dc > 0).sum()), '/ 7')
print('per-fold AUC diff', np.round(df, 4), 'better', int((df > 0).sum()), '/ 5')
for pi in (0.35, 0.40, 0.45):
    print(f'acc pi={pi}: q=pi new {k.acc(oof, pi, pi):.4f} base {k.acc(base, pi, pi):.4f} diff {k.acc(oof, pi, pi) - k.acc(base, pi, pi):+.4f}'
          f' | q=.42 new {k.acc(oof, pi, .42):.4f} base {k.acc(base, pi, .42):.4f} diff {k.acc(oof, pi, .42) - k.acc(base, pi, .42):+.4f}')

# paired bootstrap over users (Poisson weights), eval S3 rows, mean over the 7 cuts
y = k.y14[m_ev]
cuts = k.cut[m_ev]
uu, ui = np.unique(uid[m_ev], return_inverse=True)
prep = []
for c in k.ev_cuts:
    ii = np.where(cuts == c)[0]
    d = {'ii': ii}
    for nm, s in [('new', oof[m_ev][ii]), ('base', base[m_ev][ii])]:
        _, inv = np.unique(s, return_inverse=True)
        d[nm] = (inv, inv.max() + 1, np.argsort(-s, kind='stable'))
    prep.append(d)


def wauc(inv, ng, yy, w):
    P = np.bincount(inv, weights=w * yy, minlength=ng)
    N = np.bincount(inv, weights=w * (1 - yy), minlength=ng)
    return (P * (np.cumsum(N) - N + 0.5 * N)).sum() / (P.sum() * N.sum())


def wacc(order, yy, w, pi, qq):
    ys, ws = yy[order], w[order]
    p1 = (ws * ys).sum() / ws.sum()
    ww = ws * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(ww) / ww.sum()
    tp = np.cumsum(ww * (ys == 1)) / ww.sum()
    i = min(np.searchsorted(cw, qq), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def stats(wu, qfix=None):
    w = wu[ui]
    out = {}
    for nm in ('new', 'base'):
        a, ac = [], []
        for d in prep:
            ii = d['ii']
            inv, ng, order = d[nm]
            a.append(wauc(inv, ng, y[ii], w[ii]))
            ac.append(np.mean([wacc(order, y[ii], w[ii], pi, pi if qfix is None else qfix) for pi in (0.35, 0.40, 0.45)]))
        out[nm] = (np.mean(a), np.mean(ac))
    return out


s0 = stats(np.ones(len(uu)))
print('check unweighted: AUC new %.4f base %.4f | acc new %.4f base %.4f' % (s0['new'][0], s0['base'][0], s0['new'][1], s0['base'][1]))
B = 300
da, dq = [], []
for b in range(B):
    s = stats(rng.poisson(1.0, len(uu)).astype(float))
    da.append(s['new'][0] - s['base'][0])
    dq.append(s['new'][1] - s['base'][1])
da, dq = np.array(da), np.array(dq)
print(f'user bootstrap ({B}): AUC diff mean {da.mean():+.4f} sd {da.std():.4f} 95% [{np.percentile(da, 2.5):+.4f}, {np.percentile(da, 97.5):+.4f}] P(<=0) {np.mean(da <= 0):.3f}')
print(f'                      acc diff mean {dq.mean():+.4f} sd {dq.std():.4f} 95% [{np.percentile(dq, 2.5):+.4f}, {np.percentile(dq, 97.5):+.4f}] P(<=0) {np.mean(dq <= 0):.3f}')

# other fixed blends: is the gain specific to the new models?
r2parts = ['r2_lr', 'r2_spline', 'r2_lgb', 'r2_lgb31', 'r2_cat']
k.report(sum(R[n] for n in r2parts) / 5, 'eq weights, r2 parts only')
k.report(sum(R[n] for n in NEW) / 5, 'eq weights, new parts only')
k.report(0.5 * r2 + 0.5 * sum(R[n] for n in NEW) / 5, '0.5 r2 blend + 0.5 eq(new)')
for n in NEW:
    k.report(sum(R[o] for o in R if o != n) / 9, 'eq_all without ' + n)

# ---------------- 5. leakage spot checks ----------------
print('\n== 5. leakage spot checks')
print('train h_last min %.6f h (must be > 0), test h_last min %.6f h' % (full['h_last'].min(), te['h_last'].min()))
print('train h_song min %.6f, test h_song min %.6f' % (full['h_song'].min(), te['h_song'].min()))
print('per-fold AUC diff (5 decimals)', np.round(df, 5))
sp = full.group_by('cut').agg(pl.col('span').max().alias('span_max'), pl.col('llr_happy').abs().mean().alias('abs_llr'),
                              pl.col('n_all').median().alias('n_all_med')).sort('cut')
print(sp.filter(pl.col('cut').is_in([datetime(2018, 10, 8), datetime(2018, 10, 31), datetime(2018, 11, 6), datetime(2018, 11, 13)])))
print('test span max %.2f | |llr_happy| mean %.3f | n_all median %.0f' % (te['span'].max(), te['llr_happy'].abs().mean(), te['n_all'].median()))
tl = pl.scan_parquet('test.parquet').select(pl.col('time').min().alias('t_min'), pl.col('time').max().alias('t_max'),
                                            (pl.col('time') >= datetime(2018, 11, 20)).sum().alias('n_at_or_after_11_20')).collect()
print('raw test log time range:', tl.row(0))

# ---------------- 6. feature ranking stability and train -> test shift of the top-20 LR inputs ----------------
print('\n== 6. ranking / shift')
import json
rank = json.load(open('scratch/feat_rank_s1.json'))
rank_b = json.load(open('scratch/feat_rank_s1b.json'))
print('top-20 overlap feat_rank_s1 vs s1b:', len(set(rank[:20]) & set(rank_b[:20])), '| top-60 overlap:', len(set(rank[:60]) & set(rank_b[:60])))
top = rank[:20]
A = pl.read_parquet('train_feats_s1.parquet', columns=top).to_numpy()
Bt = pl.read_parquet('test_feats.parquet', columns=top).to_numpy()
PA, PB = s3kit.prep_lr(A, Bt, top)
del A
fc = full['cut'].to_numpy()
fy, fa = full['y14'].cast(pl.Float64).to_numpy(), full['a14'].to_numpy() == 1
ev_full = (fc >= np.datetime64('2018-10-31')) & (fc <= np.datetime64('2018-11-06')) & ((fy == 1) | (fa & (fy == 0)))
for j, c in enumerate(top):
    print(f'   {c:18s} train eval-S3 mean {PA[ev_full, j].mean():+.2f} sd {PA[ev_full, j].std():.2f} | test mean {PB[:, j].mean():+.2f} '
          f'sd {PB[:, j].std():.2f} | test share at clip +-5 {np.mean(np.abs(PB[:, j]) >= 4.999):.3f}')

# ---------------- 7. (optional, argv 'lr') does training on the late cuts with ym14 inflate the OOF? ----------------
import sys
if len(sys.argv) > 1 and sys.argv[1] == 'lr':
    from sklearn.linear_model import LogisticRegression
    print('\n== 7. LR20 C=.01: y14 on cuts <= 11-06 vs ym14 on all 37 cuts')
    F = pl.read_parquet('train_feats_s1.parquet', columns=top).to_numpy()
    fo_all = full['userId'].cast(pl.Int64).to_numpy() % 5
    hmask = fc <= np.datetime64('2018-11-06')
    hidx = np.where(hmask)[0]
    ym14 = meta['ym14'].cast(pl.Float64).to_numpy()
    y14f = full['y14'].cast(pl.Float64).to_numpy()
    for name, yy, rows in [('y14, cuts <= 11-06', y14f, hmask & ~np.isnan(y14f)), ('ym14, all 37 cuts', ym14, ~np.isnan(ym14))]:
        oo = np.full(k.n, np.nan)
        for f in range(5):
            a = np.where((fo_all != f) & rows)[0]
            b = fo_all[hidx] == f
            A_, B_ = s3kit.prep_lr(F[a], F[hidx[b]], top)
            oo[b] = LogisticRegression(C=0.01, max_iter=3000).fit(A_, yy[a]).predict_proba(B_)[:, 1]
        k.report(oo, 'LR20 C.01 ' + name)
        k.report(0.5 * k.rk(oo) + 0.5 * k.rk(base), '   + 0.5 base')

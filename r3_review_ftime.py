import json, sys, time
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import s3kit

# Review of the ftime claim (ftime_lr30odds_s3). Read-only: nothing is saved.
#  A. integrity of the saved OOF / test arrays
#  B. metrics of the saved arrays and the 0.5/0.5 rank blend with the round-2 blend
#  C. per-cut deltas (AUC S3, acc at pi=q=.35/.40/.45)
#  D. user-cluster bootstrap of the deltas
#  E. independent retrain of the odds model
#  F. test predictions and the two new features (train eval rows vs test)
t0 = time.time()
top30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
need = sorted(set(top30 + ['hz_all', 'sess_per_day', 'span']))
tr, te, _ = s3kit.load(feats=need)
k = s3kit.Kit(tr)
uid = tr['userId'].cast(pl.Int64).to_numpy()
print('rows', k.n, 'test rows', te.height, 'S3 eval rows', int((k.ev & k.s3).sum()))

D = 'scratch/s3/'
if len(sys.argv) > 1 and sys.argv[1] == 'path':
    # G. rebuild the top-30 (incl. hz_all, sess_per_day) with feats.make_feats from the caches and compare with the
    #    parquet values: train at cut 11-06, test at 11-20 (same function -> same definitions / units)
    from datetime import datetime
    import feats
    day = pl.read_parquet('scratch/cache_day_train.parquet')
    sp = pl.read_parquet('scratch/cache_sp_train.parquet')
    st = pl.read_parquet('scratch/cache_static_train.parquet')
    base_r = feats.base_rates(day)
    mix = feats.fit_mix(feats.make_feats(day, sp, st, datetime(2018, 11, 20), base_r), base_r)
    chk = sorted(set(top30 + ['hz_all', 'sess_per_day', 'span']))
    for name, T, ref, src in [('train 11-06', datetime(2018, 11, 6), tr.filter(pl.col('cut') == datetime(2018, 11, 6)), 'train'),
                              ('test 11-20', datetime(2018, 11, 20), te, 'test')]:
        if src == 'test':
            day = pl.read_parquet('scratch/cache_day_test.parquet')
            sp = pl.read_parquet('scratch/cache_sp_test.parquet')
            st = pl.read_parquet('scratch/cache_static_test.parquet')
        f = feats.add_llr(feats.make_feats(day, sp, st, T, base_r), base_r, mix)
        g = ref.select(['userId'] + chk).join(f.select(['userId'] + chk), on='userId', how='left', suffix='_new')
        worst = max((float(np.nanmax(np.abs(g[c].cast(pl.Float64).to_numpy() - g[c + '_new'].cast(pl.Float64).to_numpy())
                                     / (1 + np.abs(g[c].cast(pl.Float64).to_numpy())))), c) for c in chk)
        print(f'{name}: rows {g.height}, missing rebuilt {g["hz_all_new"].null_count()}, worst rel diff {worst[0]:.2e} ({worst[1]})')
    # H. S3-row vs all-row LR top-30 (no new features): per-cut acc at each pi
    lr = np.load(D + 'ftime_tmp_lr_oofs.npy', allow_pickle=True).item()
    s3o, allo = lr['s3|top30'][0], lr['all|top30'][0]
    k.report(allo, 'LR top30 all rows'); k.report(s3o, 'LR top30 S3 rows')
    m0 = k.ev & k.s3
    for pi in (0.35, 0.40, 0.45):
        d = []
        for c in k.ev_cuts:
            m = m0 & (k.cut == c)
            ys1 = k.y14[m][np.argsort(-s3o[m], kind='stable')]
            ys0 = k.y14[m][np.argsort(-allo[m], kind='stable')]
            r = []
            for ys in (ys1, ys0):
                w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
                cw = np.cumsum(w) / w.sum(); tp = np.cumsum(w * (ys == 1)) / w.sum()
                i = min(np.searchsorted(cw, pi), len(cw) - 1)
                r.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
            d.append(r[0] - r[1])
        print(f'acc S3 rows - all rows, pi={pi:.2f}: mean {np.mean(d):+.4f} | ' + ' '.join(f'{x:+.4f}' for x in d)
              + f' | wins {(np.array(d) > 0).sum()}/7')
    sys.exit()
if len(sys.argv) > 1 and sys.argv[1] == 'mean':
    # J. is the test score level plausible? mean OOF score of churners / non-churners on the S3 eval rows,
    #    and the churner share that a linear mix of the two would need to match the test mean
    od, pto = np.load(D + 'ftime_lr30odds_s3_oof.npy'), np.load(D + 'ftime_lr30odds_s3_te.npy')
    m = k.ev & k.s3
    m1, m0_ = od[m & (k.y14 == 1)].mean(), od[m & (k.y14 == 0)].mean()
    print(f'OOF mean churners {m1:.4f}, non-churners {m0_:.4f}, test mean {pto.mean():.4f} -> implied share {(pto.mean() - m0_) / (m1 - m0_):.3f}')
    sys.exit()
if len(sys.argv) > 1 and sys.argv[1] == 'accboot':
    # I. user-cluster bootstrap of the mean acc S3 delta (pi = q = .35/.40/.45), the 7 cuts share most users
    lr = np.load(D + 'ftime_tmp_lr_oofs.npy', allow_pickle=True).item()
    R0 = k.rk(np.load(D + 'base_r2blend_oof.npy'))
    od, pl0, al0 = np.load(D + 'ftime_lr30odds_s3_oof.npy'), lr['s3|top30'][0], lr['all|top30'][0]
    S = {'base': R0, 'odds': od, 'plain': pl0, 'all-rows LR': al0,
         'blend odds': 0.5 * k.rk(od) + 0.5 * R0, 'blend plain': 0.5 * k.rk(pl0) + 0.5 * R0}
    uid = tr['userId'].cast(pl.Int64).to_numpy()
    m0 = k.ev & k.s3
    users = np.unique(uid[m0])
    pos = np.clip(np.searchsorted(users, uid), 0, len(users) - 1)
    srt = {}   # per model and cut: row indices sorted by score
    for n, s in S.items():
        for c in k.ev_cuts:
            ix = np.where(m0 & (k.cut == c))[0]
            srt[(n, c)] = ix[np.argsort(-s[ix], kind='stable')]

    def acc_w(n, bw):
        out = []
        for c in k.ev_cuts:
            ix = srt[(n, c)]
            ys, b = k.y14[ix], bw[pos[ix]]
            yb = (b * ys).sum() / b.sum()
            for pi in (0.35, 0.40, 0.45):
                w = b * np.where(ys == 1, pi / yb, (1 - pi) / (1 - yb))
                cw = np.cumsum(w) / w.sum(); tp = np.cumsum(w * (ys == 1)) / w.sum()
                i = min(np.searchsorted(cw, pi), len(cw) - 1)
                out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
        return np.mean(out)

    pairs = [('blend odds', 'base'), ('blend plain', 'base'), ('odds', 'plain'), ('blend odds', 'blend plain'),
             ('plain', 'all-rows LR')]
    full = {p: acc_w(p[0], np.ones(len(users))) - acc_w(p[1], np.ones(len(users))) for p in pairs}
    rng = np.random.default_rng(1)
    bs = {p: [] for p in pairs}
    for r in range(200):
        bw = rng.poisson(1.0, len(users)).astype(float)
        for p in pairs:
            bs[p].append(acc_w(p[0], bw) - acc_w(p[1], bw))
    for p in pairs:
        v = np.array(bs[p])
        print(f'acc S3 {p[0]} - {p[1]}: full {full[p]:+.4f}  boot sd {v.std():.4f}  95% CI '
              f'[{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]  P(<=0) {np.mean(v <= 0):.2f}')
    print('done', round(time.time() - t0), 's')
    sys.exit()
oof = np.load(D + 'ftime_lr30odds_s3_oof.npy'); pt = np.load(D + 'ftime_lr30odds_s3_te.npy')
oof0 = np.load(D + 'ftime_lr30_s3_oof.npy'); pt0 = np.load(D + 'ftime_lr30_s3_te.npy')
base = np.load(D + 'base_r2blend_oof.npy'); base_te = np.load(D + 'base_r2blend_te.npy')

# ---- A. integrity ----
for name, a in [('odds oof', oof), ('plain oof', oof0), ('base oof', base)]:
    print(f'{name:10s} len {len(a)} (n={k.n}) nan {np.isnan(a).sum()} min {np.nanmin(a):.4f} max {np.nanmax(a):.4f}')
for name, a in [('odds te', pt), ('plain te', pt0), ('base te', base_te)]:
    print(f'{name:10s} len {len(a)} nan {np.isnan(a).sum()} std {np.std(a):.4f} n_unique {len(np.unique(a))}')

# ---- B. metrics ----
R0 = k.rk(base)
bl = 0.5 * k.rk(oof) + 0.5 * R0
bl0 = 0.5 * k.rk(oof0) + 0.5 * R0
res = {}
for name, s in [('base', base), ('odds', oof), ('plain', oof0), ('blend odds', bl), ('blend plain', bl0)]:
    res[name] = k.report(s, name)


# ---- C. per-cut deltas ----
def acc_cut(score, pi, m):
    ys = k.y14[m][np.argsort(-score[m], kind='stable')]
    w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
    cw = np.cumsum(w) / w.sum()
    tp = np.cumsum(w * (ys == 1)) / w.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def percut(score, w=None):
    m0 = k.ev & k.s3
    out = []
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        out.append([roc_auc_score(k.y14[m], score[m])] + [acc_cut(score, pi, m) for pi in (0.35, 0.40, 0.45)])
    return np.array(out)   # 7 x (auc, acc35, acc40, acc45)


P = {n: percut(s) for n, s in [('base', base), ('odds', oof), ('plain', oof0), ('blend odds', bl), ('blend plain', bl0)]}
for a, b in [('odds', 'plain'), ('blend odds', 'base'), ('blend plain', 'base'), ('blend odds', 'blend plain')]:
    d = P[a] - P[b]
    print(f'\n{a} - {b}')
    for j, lab in enumerate(['AUC S3', 'acc .35', 'acc .40', 'acc .45']):
        print(f'  {lab:8s} mean {d[:, j].mean():+.4f} | per cut ' + ' '.join(f'{x:+.4f}' for x in d[:, j])
              + f' | wins {(d[:, j] > 0).sum()}/7')

# ---- D. user-cluster (Poisson) bootstrap of mean AUC S3 / acc deltas ----
rng = np.random.default_rng(0)
m0 = k.ev & k.s3
users = np.unique(uid[m0])
pos = np.searchsorted(users, uid)
pairs = [('odds', 'plain', oof, oof0), ('blend odds', 'base', bl, base), ('blend odds', 'blend plain', bl, bl0)]
B = 200
boot = {p[:2]: [] for p in pairs}
for r in range(B):
    wu = rng.poisson(1.0, len(users)).astype(float)
    w = wu[np.clip(pos, 0, len(users) - 1)]
    for a, b, sa, sb in pairs:
        da = []
        for c in k.ev_cuts:
            m = m0 & (k.cut == c) & (w > 0)
            da.append(roc_auc_score(k.y14[m], sa[m], sample_weight=w[m]) - roc_auc_score(k.y14[m], sb[m], sample_weight=w[m]))
        boot[(a, b)].append(np.mean(da))
print('\nbootstrap (users, B=%d) of mean AUC S3 delta:' % B)
for (a, b), v in boot.items():
    v = np.array(v)
    print(f'  {a} - {b}: sd {v.std():.4f}  95% CI [{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]  P(delta<=0) {np.mean(v <= 0):.2f}')
print(f'[{round(time.time() - t0)}s]', flush=True)


# ---- E. independent retrain (same recipe as described in the claim) ----
def mech(df):
    lam = df['sess_per_day'].fill_null(0).to_numpy().astype(float)
    h = df['hz_all'].fill_null(0).to_numpy().astype(float)
    pc = 1 - np.exp(-14 * h)
    pa = np.exp(-14 * h) - np.exp(-14 * lam)
    odds = np.log(pc + 1e-6) - np.log(np.clip(pa, 1e-4, None))
    ex = np.log(14 * lam / (1 - np.exp(-14 * lam) + 1e-9) + 1e-3)
    return np.column_stack([odds, ex]), pa


M, pa_tr = mech(tr)
Mt, pa_te = mech(te)
X = np.column_stack([tr[c].to_numpy().astype(float) for c in top30] + [M])
Xt = np.column_stack([te[c].to_numpy().astype(float) for c in top30] + [Mt])
names = top30 + ['llr_s3odds', 'llr_ex']
my, my_t = np.full(k.n, np.nan), np.zeros(te.height)
for f in range(5):
    a, b = (k.fo != f) & k.s3, k.fo == f
    A, Bm = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
    p = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a]).predict_proba(Bm)[:, 1]
    my[b] = p[:b.sum()]
    my_t += p[b.sum():] / 5
print(f'\nretrain [{round(time.time() - t0)}s]: max |oof diff| {np.nanmax(np.abs(my - oof)):.2e}  max |te diff| {np.max(np.abs(my_t - pt)):.2e}')
k.report(my, 'retrained odds')

# ---- F. test predictions and the new features ----
print('\nSpearman test: odds vs base %.4f | plain vs base %.4f | odds vs plain %.4f' % (
    spearmanr(pt, base_te)[0], spearmanr(pt0, base_te)[0], spearmanr(pt, pt0)[0]))
q = 0.42
top = lambda s: s >= np.quantile(s, 1 - q)
print('top 42%% overlap odds vs base %.3f, label agreement %.3f' % (
    (top(pt) & top(base_te)).sum() / top(base_te).sum(), (top(pt) == top(base_te)).mean()))
ev3 = k.ev & k.s3
for name, s in [('oof S3 eval rows', oof[ev3]), ('oof all eval rows', oof[k.ev]), ('test', pt)]:
    print(f'{name:18s} mean {s.mean():.4f} q10/50/90 ' + ' '.join(f'{v:.4f}' for v in np.quantile(s, [.1, .5, .9])))
print('S3 eval rows churn share %.3f; S3 train rows churn share %.3f' % (k.y14[ev3].mean(), k.y14[k.s3].mean()))
for j, n in enumerate(['llr_s3odds', 'llr_ex']):
    a, b = M[k.ev, j], Mt[:, j]
    print(f'{n:11s} eval rows mean {a.mean():.3f} q10/50/90 ' + ' '.join(f'{v:.3f}' for v in np.quantile(a, [.1, .5, .9]))
          + f' | test mean {b.mean():.3f} q10/50/90 ' + ' '.join(f'{v:.3f}' for v in np.quantile(b, [.1, .5, .9]))
          + f' | nonfinite tr {(~np.isfinite(M[:, j])).sum()} te {(~np.isfinite(Mt[:, j])).sum()}')
print('pa clipped (<1e-4): eval rows %.4f, test %.4f; hz_all null tr %d te %d; sess_per_day null tr %d te %d' % (
    (pa_tr[k.ev] < 1e-4).mean(), (pa_te < 1e-4).mean(), tr['hz_all'].null_count(), te['hz_all'].null_count(),
    tr['sess_per_day'].null_count(), te['sess_per_day'].null_count()))
print('span eval rows q10/50/90', np.quantile(tr['span'].to_numpy()[k.ev], [.1, .5, .9]).round(1),
      '| test', np.quantile(te['span'].to_numpy(), [.1, .5, .9]).round(1))
print('done', round(time.time() - t0), 's')

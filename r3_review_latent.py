import sys, json, time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import feats, s3kit

# Review of the "latent" claim (best = latent_lr30_l4x). Sections, argv[1] = comma list:
#   rep   - recompute the saved OOF metrics, 50/50 blend with base, per cut / per fold / per pi, user bootstrap
#   test  - sanity of the saved test predictions
#   feat  - refit the level-split K=4 mixture at 11-20, recompute the l4 features, compare with the stored files
#   refit - leakage check: fit the mixture on events before 10-31 only (before every eval cut), redo LR top-30 + l4x
#   rank  - pre-existing selection check: top-30 ranking from the training folds only (LightGBM gain, y7, as cv3.py)
# writes nothing except the printed log
t0 = time.time()
SEC = sys.argv[1].split(',')
rank30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
TE = lambda n: np.load(f'scratch/s3/{n}_te.npy')
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(30)]   # 10-08 .. 11-06

tr0, te0, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr0)
m0 = k.ev & k.s3
base = L('base_r2blend')


def cut_auc(s, c, w=None, fo=None):
    m = m0 & (k.cut == c) if fo is None else m0 & (k.cut == c) & (k.fo == fo)
    return roc_auc_score(k.y14[m], s[m], sample_weight=None if w is None else w[m])


def cut_acc(s, pi, c, wb=None):
    # same as Kit.acc for one cut, with optional bootstrap weights
    m = m0 & (k.cut == c)
    o = np.argsort(-s[m], kind='stable')
    ys = k.y14[m][o]
    wb = np.ones(len(ys)) if wb is None else wb[m][o]
    p1 = (wb * (ys == 1)).sum() / wb.sum()
    w = wb * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(w) / w.sum()
    tp = np.cumsum(w * (ys == 1)) / w.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def blend(s):
    return 0.5 * k.rk(s) + 0.5 * k.rk(base)


# ---------------- rep
if 'rep' in SEC:
    new, ref = L('latent_lr30_l4x'), L('latent_lr30_base')
    print('OOF lengths new / base / ref / load() rows:', len(new), len(base), len(ref), k.n, '| NaN', np.isnan(new).sum())
    k.report(new, 'latent_lr30_l4x (saved OOF)')
    k.report(ref, 'latent_lr30_base (saved OOF)')
    k.report(base, 'base_r2blend')
    bl = blend(new)
    k.report(bl, '0.5 rk new + 0.5 rk base')
    for w in (0.3, 0.7):
        k.report(w * k.rk(new) + (1 - w) * k.rk(base), f'{w} rk new + {1 - w:.1f} rk base')
    for n in ['latent_lr20_l4x', 'latent_lr30_l4xm', 'latent_lr30y7_l4x', 'latent_lr30_l4']:
        s = L(n)
        k.report(s, n)
        k.report(blend(s), '   + base 50/50')

    print('\nper eval cut, S3 rows: n, churn share, AUC diffs')
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        print(str(c)[:10], m.sum(), round(k.y14[m].mean(), 3),
              '| new-ref %+.4f new-base %+.4f blend-base %+.4f' % (cut_auc(new, c) - cut_auc(ref, c),
                                                                  cut_auc(new, c) - cut_auc(base, c), cut_auc(bl, c) - cut_auc(base, c)))
    print('\nper eval cut, accuracy diffs blend-base at pi = .35 / .40 / .45, and new-ref')
    for c in k.ev_cuts:
        print(str(c)[:10], ' '.join('%+.4f' % (cut_acc(bl, pi, c) - cut_acc(base, pi, c)) for pi in (.35, .40, .45)),
              '|', ' '.join('%+.4f' % (cut_acc(new, pi, c) - cut_acc(ref, pi, c)) for pi in (.35, .40, .45)))
    print('\nper fold (users disjoint), mean over the 7 cuts of AUC within fold: new-ref, new-base, blend-base')
    for f in range(5):
        d = lambda s, r: np.mean([cut_auc(s, c, fo=f) - cut_auc(r, c, fo=f) for c in k.ev_cuts])
        print('fold', f, '%+.4f %+.4f %+.4f' % (d(new, ref), d(new, base), d(bl, base)))

    # user-level Poisson bootstrap of the differences (rows of one user move together)
    uid = tr0['userId'].cast(pl.Int64).to_numpy()
    _, inv = np.unique(uid, return_inverse=True)
    rng = np.random.default_rng(0)
    B = 200
    D = np.zeros((B, 4))
    for b in range(B):
        w = rng.poisson(1.0, inv.max() + 1).astype(float)[inv]
        a = lambda s: np.mean([cut_auc(s, c, w) for c in k.ev_cuts])
        acc = lambda s: np.mean([cut_acc(s, pi, c, w) for c in k.ev_cuts for pi in (.35, .40, .45)])
        D[b] = [a(new) - a(ref), a(bl) - a(base), acc(new) - acc(ref), acc(bl) - acc(base)]
    for j, n in enumerate(['AUC new-ref', 'AUC blend-base', 'acc new-ref', 'acc blend-base']):
        print(f'bootstrap {n:15s} mean {D[:, j].mean():+.4f}  90% CI [{np.quantile(D[:, j], .05):+.4f}, {np.quantile(D[:, j], .95):+.4f}]  P(>0) {np.mean(D[:, j] > 0):.3f}')
    print(round(time.time() - t0), 's', flush=True)

# ---------------- test
if 'test' in SEC:
    pt, pb, pr = TE('latent_lr30_l4x'), TE('base_r2blend'), TE('latent_lr30_base')
    print('test pred length', len(pt), 'NaN', np.isnan(pt).sum(), 'unique', np.unique(pt).size, 'std %.4f' % pt.std())
    print('Spearman with base blend %.4f, with LR30 ref %.4f; base blend vs LR30 ref %.4f' % (
        spearmanr(pt, pb).correlation, spearmanr(pt, pr).correlation, spearmanr(pb, pr).correlation))
    new = L('latent_lr30_l4x')
    q = [.05, .25, .5, .75, .95]
    print('test  mean %.4f quantiles' % pt.mean(), np.quantile(pt, q).round(4))
    for c in [k.ev_cuts[0], k.ev_cuts[-1]]:
        m = k.cut == c
        print(str(c)[:10], 'OOF all alive mean %.4f quantiles' % new[m].mean(), np.quantile(new[m], q).round(4),
              '| S3 rows mean %.4f' % new[m & k.s3].mean())
    for qq in (.35, .40, .45):
        a, b = pt >= np.quantile(pt, 1 - qq), pb >= np.quantile(pb, 1 - qq)
        print(f'top {qq:.2f}: share of new top set also in base top set {np.mean(b[a]):.3f}, labels that change {np.mean(a != b):.3f}')
    # do the latent features shift at the test (50 days of history) against train cuts?
    cols = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3']
    lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['cut'] + cols)
    lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=cols)
    print('test latent nulls', lte.null_count().sum_horizontal().item())
    for c in [datetime(2018, 10, 31), datetime(2018, 11, 6), datetime(2018, 11, 13)]:
        x = lt.filter(pl.col('cut') == c)
        print(c.date(), ' '.join(f'{n} {x[n].mean():.3f}/{x[n].std():.2f}' for n in cols))
    print('test      ', ' '.join(f'{n} {lte[n].mean():.3f}/{lte[n].std():.2f}' for n in cols))
    del lt

# ---------------- mixture code, the same as r3_latent_build2.py (level-split, K=4)
P = [p for p in feats.pnames if p != 'song']
cc = ['userId', 'date'] + [f'c_{p}' for p in feats.pnames] + [f'cp_{p}' for p in feats.pnames]
if {'feat', 'refit'} & set(SEC):
    day_tr = pl.read_parquet('scratch/cache_day_train.parquet', columns=cc)
    day_te = pl.read_parquet('scratch/cache_day_test.parquet', columns=cc)
    bse = feats.base_rates(day_tr)


def counts(day, T, incl=False):
    x = day.filter(pl.col('date') <= T.date()) if incl else day.filter(pl.col('date') < T.date())
    a = []
    for p in feats.pnames:
        a += [pl.col('c_' + p).sum().alias(f'o_{p}'), pl.col('cp_' + p).sum().alias(f'op_{p}')]
    return x.group_by('userId').agg(a).sort('userId')


def obs_exp(c):
    sp = c['op_song'].to_numpy().astype(float)
    sf = c['o_song'].to_numpy().astype(float) - sp
    O, E = [], []
    for p in P:
        o, op = c[f'o_{p}'].to_numpy().astype(float), c[f'op_{p}'].to_numpy().astype(float)
        if bse[p][0] > 1e-4:
            O.append(op), E.append(sp * bse[p][0])
        if bse[p][1] > 1e-4:
            O.append(o - op), E.append(sf * bse[p][1])
    return np.column_stack(O), np.column_stack(E)


def fit4(O, E, K=4):
    best = None
    for s in range(4):
        rng = np.random.default_rng(s)
        r = np.exp(rng.normal(0, 0.3, (K, O.shape[1])))
        pi = np.ones(K) / K
        for it in range(400):
            ll = O @ np.log(r).T - E @ r.T + np.log(pi)[None, :]
            lz = logsumexp(ll, 1)
            g = np.exp(ll - lz[:, None])
            pi = np.clip(g.mean(0), 1e-4, None)
            pi /= pi.sum()
            r = np.clip((g.T @ O) / (g.T @ E + 1e-9), 1e-3, None)
        if best is None or lz.sum() > best[0]:
            best = (lz.sum(), pi, r)
    _, pi, r = best
    o = np.argsort(-pi)
    return pi[o], r[o]


def post(c, pi, r):
    O, E = obs_exp(c)
    ll = O @ np.log(r).T - E @ r.T + np.log(pi)[None, :]
    lg = ll - logsumexp(ll, 1)[:, None]
    out = {'userId': c['userId']}
    for j in (1, 2, 3):
        out[f'pp_l4_{j}'] = np.exp(lg[:, j])
        out[f'llr_l4_{j}'] = lg[:, j] - np.log(np.clip(-np.expm1(lg[:, j]), 1e-300, None))
    return pl.DataFrame(out)


L4 = [f'pp_l4_{j}' for j in (1, 2, 3)] + [f'llr_l4_{j}' for j in (1, 2, 3)]

# ---------------- feat
if 'feat' in SEC:
    pi, r = fit4(*obs_exp(counts(day_tr, END)))
    js = json.load(open('scratch/s3/latent_l4_params.json'))
    print('refit at 11-20: pi', pi.round(4), '| max |diff| vs saved params: pi %.2e r %.2e' % (
        np.abs(pi - np.array(js['pi'])).max(), np.abs(r - np.array(js['r'])).max()))
    lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4)
    for T in [datetime(2018, 10, 8), datetime(2018, 10, 31), datetime(2018, 11, 6), datetime(2018, 11, 13)]:
        s = lt.filter(pl.col('cut') == T)
        for incl in (False, True):
            x = s.join(post(counts(day_tr, T, incl), pi, r), on='userId', how='left', suffix='_re')
            d = max(np.nanmax(np.abs(x[c].to_numpy() - x[c + '_re'].to_numpy())) for c in L4)
            print(T.date(), 'rows', s.height, 'nulls', x['pp_l4_1_re'].null_count(),
                  'counts incl. cut day' if incl else 'counts before cut day', 'max |stored - recomputed| %.2e' % d)
    lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + L4 + ['pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3'])
    x = lte.join(post(counts(day_te, END), pi, r), on='userId', how='left', suffix='_re')
    print('test: max |stored - recomputed| %.2e' % max(np.nanmax(np.abs(x[c].to_numpy() - x[c + '_re'].to_numpy())) for c in L4))
    paid_te = te0['paid'].cast(pl.Float64).to_numpy()
    print('test pp_l4xp = pp_l4 * paid: max diff %.2e, paid nulls %d' % (
        max(np.nanmax(np.abs(lte[f'pp_l4xp_{j}'].to_numpy() - lte[f'pp_l4_{j}'].to_numpy() * paid_te)) for j in (1, 2, 3)),
        te0['paid'].null_count()))
    lx = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['cut', 'pp_l4_1', 'pp_l4xp_1']).filter(pl.col('cut') <= s3kit.LAST)
    print('train pp_l4xp_1 = pp_l4_1 * paid: max diff %.2e, paid nulls %d' % (
        np.nanmax(np.abs(lx['pp_l4xp_1'].to_numpy() - lx['pp_l4_1'].to_numpy() * tr0['paid'].cast(pl.Float64).to_numpy())),
        tr0['paid'].null_count()))
    print(round(time.time() - t0), 's', flush=True)


def lr_cv(X, names, Xt=None, C=0.01):
    oof, pt = np.full(k.n, np.nan), np.zeros(0 if Xt is None else len(Xt))
    for f in range(5):
        a, b = k.fo != f, k.fo == f
        BB = X[b] if Xt is None else np.vstack([X[b], Xt])
        A, Bp = s3kit.prep_lr(X[a], BB, names)
        p = LogisticRegression(C=C, max_iter=3000).fit(A, k.y14[a]).predict_proba(Bp)[:, 1]
        oof[b] = p[:b.sum()]
        if Xt is not None:
            pt += p[b.sum():] / 5
    return oof, pt


# ---------------- refit
if 'refit' in SEC:
    F = datetime(2018, 10, 31)
    pi, r = fit4(*obs_exp(counts(day_tr, F)))
    names = json.load(open('scratch/s3/latent_l4_params.json'))['names']
    r20 = np.array(json.load(open('scratch/s3/latent_l4_params.json'))['r'])
    print('fit on events before 10-31: pi', pi.round(3))
    for c in range(4):
        print(f'  class {c}: ' + ' '.join(f'{n}x{r[c, j]:.2f}' for j, n in enumerate(names) if abs(np.log(r[c, j])) > np.log(1.25)))
    # posteriors at every cut with the early fit
    parts = [post(counts(day_tr, T), pi, r).with_columns(pl.lit(T).alias('cut')) for T in CUTS]
    early = tr0.select('userId', 'cut').with_row_index('i').join(pl.concat(parts), on=['userId', 'cut'], how='left').sort('i')
    print('early-fit features: nulls', early['pp_l4_1'].null_count())
    paid = tr0['paid'].cast(pl.Float64).to_numpy()
    Xe = early.select(L4).to_numpy()
    Xe = np.column_stack([Xe] + [Xe[:, j] * paid for j in range(3)])
    lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet',
                         columns=['userId', 'cut'] + L4 + ['pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']).filter(pl.col('cut') <= s3kit.LAST)
    assert (lt['userId'] == tr0['userId']).all() and (lt['cut'] == tr0['cut']).all()
    Xs = lt.drop('userId', 'cut').to_numpy()
    del lt
    # correlation of early-fit and stored (11-20 fit) features on the eval rows
    print('corr early vs 11-20-fit features (eval rows):', [round(np.corrcoef(Xe[k.ev, j], Xs[k.ev, j])[0, 1], 3) for j in range(9)])
    trf, tef, _ = s3kit.load(feats=rank30)
    Xb = trf.select(rank30).to_numpy().astype(np.float64)
    Xbt = tef.select(rank30).to_numpy().astype(np.float64)
    del trf
    xn = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3', 'pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
    lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=xn).to_numpy()
    o_ref, _ = lr_cv(Xb, rank30)
    k.report(o_ref, 'rerun LR30 base')
    print('   max |rerun - saved latent_lr30_base OOF| %.2e' % np.abs(o_ref - L('latent_lr30_base')).max())
    o_st, p_st = lr_cv(np.hstack([Xb, Xs]), rank30 + xn, np.hstack([Xbt, lte]))
    k.report(o_st, 'rerun LR30 + l4x (stored 11-20 fit)')
    print('   max |rerun - saved OOF| %.2e, max |rerun - saved test| %.2e' % (
        np.abs(o_st - L('latent_lr30_l4x')).max(), np.abs(p_st - TE('latent_lr30_l4x')).max()))
    o_e, _ = lr_cv(np.hstack([Xb, Xe]), rank30 + xn)
    k.report(o_e, 'LR30 + l4x (fit before 10-31 only)')
    k.report(blend(o_e), '   + base 50/50')
    print('per cut AUC diff early-fit - LR30 base:', [round(cut_auc(o_e, c) - cut_auc(o_ref, c), 4) for c in k.ev_cuts])
    print('per cut AUC diff early-fit - stored-fit:', [round(cut_auc(o_e, c) - cut_auc(o_st, c), 4) for c in k.ev_cuts])
    print(round(time.time() - t0), 's', flush=True)

# ---------------- rank
if 'rank' in SEC:
    import lightgbm as lgb
    full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7'])
    DROP = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser']
    allc = [c for c in pl.scan_parquet('train_feats_s1.parquet').collect_schema().names() if c not in DROP]
    X = np.empty((full.height, len(allc)), np.float32)
    for i in range(0, len(allc), 40):           # read in column chunks to keep memory low
        ch = allc[i:i + 40]
        X[:, i:i + 40] = pl.read_parquet('train_feats_s1.parquet', columns=ch).select(
            [pl.col(c).cast(pl.Float32) for c in ch]).to_numpy()
    y7 = full['y7'].cast(pl.Float64).to_numpy()
    fo = full['userId'].cast(pl.Int64).to_numpy() % 5
    keep = full['cut'].to_numpy() <= np.datetime64(s3kit.LAST)
    del full
    prm = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=2, seed=0)
    xn = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3', 'pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
    Xs = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['cut'] + xn).filter(
        pl.col('cut') <= s3kit.LAST).drop('cut').to_numpy()
    o_b, o_n = np.full(k.n, np.nan), np.full(k.n, np.nan)
    overlap = []
    for f in range(5):
        a = (fo != f) & ~np.isnan(y7)
        m = lgb.train(prm, lgb.Dataset(X[a], y7[a]), 300)
        top = [allc[i] for i in np.argsort(-m.feature_importance('gain'))[:30]]
        overlap.append(len(set(top) & set(rank30)))
        idx = [allc.index(c) for c in top]
        Xk = X[keep][:, idx].astype(np.float64)
        a2, b2 = k.fo != f, k.fo == f
        A, Bp = s3kit.prep_lr(Xk[a2], Xk[b2], top)
        o_b[b2] = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a2]).predict_proba(Bp)[:, 1]
        Xk = np.hstack([Xk, Xs])
        A, Bp = s3kit.prep_lr(Xk[a2], Xk[b2], top + xn)
        o_n[b2] = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a2]).predict_proba(Bp)[:, 1]
        print('fold', f, 'top-30 overlap with the global ranking', overlap[-1], round(time.time() - t0), 's', flush=True)
    k.report(o_b, 'LR30 base, fold-wise top-30')
    k.report(o_n, 'LR30 + l4x, fold-wise top-30')
    k.report(blend(o_n), '   + base 50/50')

# ---------------- heavy
if 'heavy' in SEC:
    # test users are heavier (median song_all 679 against ~350 at the eval cuts): does the gain hold for them?
    sa = pl.read_parquet('train_feats_s1.parquet', columns=['cut', 'song_all']).filter(
        pl.col('cut') <= s3kit.LAST)['song_all'].to_numpy().astype(float)
    sat = pl.read_parquet('test_feats.parquet', columns=['song_all'])['song_all'].to_numpy().astype(float)
    new, ref = L('latent_lr30_l4x'), L('latent_lr30_base')
    bl = blend(new)
    # weights so that the eval rows of each cut follow the test distribution of song_all (test deciles)
    edges = np.quantile(sat, np.linspace(0, 1, 11))[1:-1]
    share_te = np.bincount(np.digitize(sat, edges), minlength=10) / len(sat)
    btr = np.digitize(sa, edges)
    w = np.zeros(k.n)
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        sh = np.bincount(btr[m], minlength=10) / m.sum()
        w[m] = share_te[btr[m]] / sh[btr[m]]
    sh_all = np.bincount(btr[m0], minlength=10) / m0.sum()
    print('eval S3 rows per test-decile of song_all (share):', sh_all.round(3))
    for n, s in [('LR30 ref', ref), ('LR30 + l4x', new), ('base blend', base), ('blend 50/50', bl)]:
        print(f'{n:12s} test-like weighted AUC %.4f | acc .35/.40/.45 %s' % (
            np.mean([cut_auc(s, c, w) for c in k.ev_cuts]),
            ' '.join('%.4f' % np.mean([cut_acc(s, pi, c, w) for c in k.ev_cuts]) for pi in (.35, .40, .45))))
    for lo, hi in [(0, 300), (300, 679), (679, 1e9)]:
        g = (sa >= lo) & (sa < hi)
        d = lambda s, r: np.mean([cut_auc(s, c, g.astype(float)) - cut_auc(r, c, g.astype(float)) for c in k.ev_cuts])
        print(f'song_all in [{lo}, {hi}): eval S3 rows {np.sum(g & m0)}, churn {k.y14[g & m0].mean():.3f} | AUC new-ref %+.4f new-base %+.4f blend-base %+.4f' % (
            d(new, ref), d(new, base), d(bl, base)))

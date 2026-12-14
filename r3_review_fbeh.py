import sys, json, time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.stats import spearmanr, rankdata
import s3kit

# review of the fbeh claim (fbeh_lr30_x3): read-only checks, nothing is saved
# usage: r3_review_fbeh.py meta|repro|test|recompute|nested|refit
part = sys.argv[1]
t0 = time.time()
X3 = ['b_adf_all', 'b_ud_all', 'b_frac_end_logout']
S3 = 'scratch/s3/'

if part == 'meta':
    print('polars', pl.__version__)
    print('ev schema', pl.read_parquet_schema(S3 + 'fbeh_ev_train.parquet'))
    print('raw time', pl.read_parquet_schema('train.parquet')['time'], pl.read_parquet_schema('test.parquet')['time'])
    print('cut dtypes', pl.read_parquet_schema('train_feats_s1.parquet')['cut'], pl.read_parquet_schema('test_feats.parquet')['cut'],
          pl.read_parquet_schema(S3 + 'fbeh_feats_train.parquet')['cut'], pl.read_parquet_schema(S3 + 'fbeh_feats_test.parquet')['cut'])
    keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
    fb = pl.read_parquet(S3 + 'fbeh_feats_train.parquet', columns=['userId', 'cut'] + X3)
    print('train rows', keys.height, fb.height, 'same order:', (keys['userId'] == fb['userId']).all(), (keys['cut'] == fb['cut']).all())
    tk = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut'])
    ft = pl.read_parquet(S3 + 'fbeh_feats_test.parquet', columns=['userId', 'cut'] + X3)
    print('test rows', tk.height, ft.height, 'same order:', (tk['userId'] == ft['userId']).all(), 'test cut', tk['cut'].unique().to_list())
    print('1261737 in train/test feats:', (keys['userId'] == '1261737').sum(), (tk['userId'] == '1261737').sum())
    print('train null share (all cuts):', {c: round(fb[c].null_count() / fb.height, 4) for c in X3})
    print('test null share:', {c: round(ft[c].null_count() / ft.height, 4) for c in X3})
    # null share by cut (a failed join would show up as whole cuts of nulls)
    print(fb.group_by('cut').agg([pl.col(c).null_count().alias(c) for c in X3] + [pl.len()]).sort('cut').head(40))
    # distribution: train at the last cuts vs test at 11-20 (same definitions -> similar ranges)
    for c in X3:
        rows = []
        for T in ['2018-10-15', '2018-11-06', '2018-11-13']:
            v = fb.filter(pl.col('cut') == datetime.fromisoformat(T))[c].drop_nulls().to_numpy()
            rows.append((T, np.round(np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]), 4), round(float(v.mean()), 4)))
        v = ft[c].drop_nulls().to_numpy()
        rows.append(('test', np.round(np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]), 4), round(float(v.mean()), 4)))
        print(c)
        for r in rows:
            print('   ', r)
    print('cache_day columns', pl.read_parquet_schema('scratch/cache_day_train.parquet').names()[:60])

if part in ('repro', 'test'):
    tr, te, _ = s3kit.load(feats=[])
    k = s3kit.Kit(tr)
    oof = np.load(S3 + 'fbeh_lr30_x3_oof.npy')
    base = np.load(S3 + 'fbeh_lr30_base_oof.npy')
    blend0 = np.load(S3 + 'base_r2blend_oof.npy')
    print('rows load()', k.n, '| oof x3', oof.shape, 'nan', int(np.isnan(oof).sum()), '| lr30 base', base.shape, '| r2 blend', blend0.shape)
    print('y14 nan in load() rows', int(np.isnan(k.y14).sum()), '| S3 eval rows', int((k.ev & k.s3).sum()), 'pos share', round(float(k.y14[k.ev & k.s3].mean()), 4))

if part == 'repro':
    r_x3 = k.report(oof, 'x3 (saved oof)')
    r_b = k.report(base, 'lr30 base (saved oof)')
    rb = k.rk(blend0)
    r_bb = k.report(blend0, 'r2 blend alone')
    bl_x3 = 0.5 * k.rk(oof) + 0.5 * rb
    bl_b = 0.5 * k.rk(base) + 0.5 * rb
    r_blx3 = k.report(bl_x3, '0.5 rk(x3) + 0.5 rk(r2 blend)')
    r_blb = k.report(bl_b, '0.5 rk(lr30) + 0.5 rk(r2 blend)')

    # per eval cut: AUC S3 and acc (pi=q=.40)
    m0 = k.ev & k.s3
    from sklearn.metrics import roc_auc_score
    print('\nper cut  | AUC x3 - lr30 | AUC blend(x3) - r2 blend | AUC blend(x3) - blend(lr30) | n rows, pos')
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        a = lambda s: roc_auc_score(k.y14[m], s[m])
        print(str(c)[:10], f'{a(oof) - a(base):+.5f}  {a(bl_x3) - a(blend0):+.5f}  {a(bl_x3) - a(bl_b):+.5f}  {m.sum()} {int(k.y14[m].sum())}')
    # acc at several pi (q = pi and q = 0.42 fixed)
    print('\nacc S3 at pi=q, and at q=.42:  x3 | lr30 | blend(x3) | r2 blend | blend(lr30)')
    for pi in [0.30, 0.35, 0.40, 0.45, 0.50]:
        v = [k.acc(s, pi, pi) for s in (oof, base, bl_x3, blend0, bl_b)]
        w = [k.acc(s, pi, 0.42) for s in (oof, base, bl_x3, blend0, bl_b)]
        print(f'pi {pi:.2f}  q=pi ' + ' '.join(f'{x:.4f}' for x in v) + '  | q=.42 ' + ' '.join(f'{x:.4f}' for x in w))

    # user-cluster bootstrap of the AUC difference (Poisson weights per user), mean over the 7 eval cuts
    def wauc(y, s, w):
        # weighted AUC with ties: P(s_pos > s_neg) + 0.5 P(tie)
        u, inv = np.unique(s, return_inverse=True)
        wp = np.bincount(inv, w * (y == 1), len(u))
        wn = np.bincount(inv, w * (y == 0), len(u))
        cn = np.cumsum(wn) - wn
        return float((wp * (cn + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))

    rng = np.random.default_rng(0)
    uid = tr['userId'].cast(pl.Int64).to_numpy()
    uu, uinv = np.unique(uid, return_inverse=True)
    pairs = {'x3 - lr30': (oof, base), 'blend(x3) - r2 blend': (bl_x3, blend0), 'blend(x3) - blend(lr30)': (bl_x3, bl_b)}
    B = 300
    diffs = {kk: [] for kk in pairs}
    idx = [np.where(m0 & (k.cut == c))[0] for c in k.ev_cuts]
    for b in range(B):
        wu = rng.poisson(1.0, len(uu)).astype(float)
        w = wu[uinv]
        for kk, (s1, s2) in pairs.items():
            d = np.mean([wauc(k.y14[i], s1[i], w[i]) - wauc(k.y14[i], s2[i], w[i]) for i in idx])
            diffs[kk].append(d)
    print(f'\nuser bootstrap ({B} reps) of mean AUC S3 difference:')
    for kk, d in diffs.items():
        d = np.array(d)
        print(f'  {kk:28s} mean {d.mean():+.5f} sd {d.std():.5f} 95% [{np.quantile(d, .025):+.5f}, {np.quantile(d, .975):+.5f}] P(<=0) {np.mean(d <= 0):.2f}')
    print(round(time.time() - t0), 's')

if part == 'test':
    pt = np.load(S3 + 'fbeh_lr30_x3_te.npy')
    pb = np.load(S3 + 'base_r2blend_te.npy')
    p30 = np.load(S3 + 'fbeh_lr30_base_te.npy')
    print('te len', len(pt), 'nan', int(np.isnan(pt).sum()), 'std', round(float(pt.std()), 5), 'n unique', len(np.unique(pt)), '| test rows', te.height)
    print('spearman x3 vs r2 blend te', round(spearmanr(pt, pb)[0], 4), '| x3 vs lr30 base te', round(spearmanr(pt, p30)[0], 4))
    print('oof spearman x3 vs r2 blend (eval S3 rows)', round(spearmanr(oof[k.ev & k.s3], blend0[k.ev & k.s3])[0], 4))
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    print('test pred   mean', round(float(pt.mean()), 4), 'quantiles', np.round(np.quantile(pt, q), 4))
    for nm, mm in [('oof all eval rows', k.ev), ('oof S3 eval rows', k.ev & k.s3), ('oof S3 positives', k.ev & k.s3 & (k.y14 == 1)),
                   ('oof S3 negatives', k.ev & k.s3 & (k.y14 == 0))]:
        print(f'{nm:20s} mean', round(float(oof[mm].mean()), 4), 'quantiles', np.round(np.quantile(oof[mm], q), 4))
    # top 42% overlap with the r2 blend labels
    n1 = int(round(0.42 * len(pt)))
    top_x3 = set(np.argsort(-pt)[:n1]); top_b = set(np.argsort(-pb)[:n1])
    print('top-42% label agreement with r2 blend:', round(1 - 2 * (n1 - len(top_x3 & top_b)) / len(pt), 4))
    pbl = 0.5 * rankdata(pt) / len(pt) + 0.5 * rankdata(pb) / len(pb)
    top_bl = set(np.argsort(-pbl)[:n1])
    print('0.5/0.5 rank blend: labels changed vs r2 blend at q=.42:', 2 * (n1 - len(top_bl & top_b)), 'of', len(pt))

if part == 'recompute':
    # independent recomputation of the 3 features from the raw logs (not via fbeh_ev / r3_fbeh_build), sample of users
    rng = np.random.default_rng(1)
    fb = pl.read_parquet(S3 + 'fbeh_feats_train.parquet', columns=['userId', 'cut'] + X3)
    ft = pl.read_parquet(S3 + 'fbeh_feats_test.parquet', columns=['userId', 'cut'] + X3)
    cuts = [datetime(2018, 10, 8), datetime(2018, 10, 20), datetime(2018, 11, 1), datetime(2018, 11, 6), datetime(2018, 11, 13)]
    jobs = [('train.parquet', fb, cuts), ('test.parquet', ft, [datetime(2018, 11, 20)])]
    for path, stored, cl in jobs:
        users = rng.choice(stored['userId'].unique().to_numpy(), 250, replace=False).tolist()
        d = pl.scan_parquet(path).filter(pl.col('userId').is_in(users)) \
              .select('userId', 'time', 'page', 'level', 'sessionId', 'auth').collect()
        d = d.filter(pl.col('auth') == 'Logged In', ~pl.col('page').is_in(['Cancel', 'Cancellation Confirmation']))
        print(path, 'sample events', d.height, 'max time', d['time'].max(), round(time.time() - t0), 's', flush=True)
        out = []
        for T in cl:
            x = d.filter(pl.col('time') < T)
            g = x.group_by('userId').agg(
                ((pl.col('page') == 'Roll Advert') & (pl.col('level') == 'free')).sum().alias('adf'),
                ((pl.col('page') == 'NextSong') & (pl.col('level') == 'free')).sum().alias('songf'),
                (pl.col('page') == 'Thumbs Down').sum().alias('dn'), (pl.col('page') == 'Thumbs Up').sum().alias('up'))
            g = g.with_columns((pl.col('adf') / (pl.col('songf') + 5)).alias('r_adf'),
                               ((pl.col('dn') + 1) / (pl.col('up') + 1)).log().alias('r_ud'))
            s = x.sort('time').group_by('userId', 'sessionId').agg(pl.col('page').last().alias('last'))
            s = s.group_by('userId').agg((pl.col('last') == 'Logout').mean().alias('r_logout'))
            g = g.join(s, on='userId', how='left').with_columns(pl.lit(T).alias('cut'))
            out.append(g)
        g = pl.concat(out).join(stored, on=['userId', 'cut'], how='inner')
        print('  matched rows', g.height)
        for a, b in [('r_adf', 'b_adf_all'), ('r_ud', 'b_ud_all'), ('r_logout', 'b_frac_end_logout')]:
            diff = (g[a].cast(pl.Float64) - g[b].cast(pl.Float64)).abs()
            print(f'  {b:18s} max |diff| {diff.max():.2e}  rows with |diff|>1e-4: {(diff > 1e-4).sum()}  nulls stored {g[b].null_count()}')
        # check: the same features computed WITH events up to T+1 day differ (so the check has power)
        T = cl[-1]
        x = d.filter(pl.col('time') < T + timedelta(days=1)) if path == 'train.parquet' else None
        if x is not None:
            gg = x.group_by('userId').agg(((pl.col('page') == 'Thumbs Down').sum() + 1).truediv((pl.col('page') == 'Thumbs Up').sum() + 1).log().alias('ud1'))
            gg = gg.with_columns(pl.lit(T).alias('cut')).join(stored, on=['userId', 'cut'], how='inner')
            print('  power check (ud with one extra day) rows differing:', ((gg['ud1'] - gg['b_ud_all']).abs() > 1e-4).sum(), 'of', gg.height)
        del d
    print(round(time.time() - t0), 's')

if part == 'others':
    # recompute the metrics of the other saved fbeh runs (claimed in the summary)
    tr, te, _ = s3kit.load(feats=[])
    k = s3kit.Kit(tr)
    rb = k.rk(np.load(S3 + 'base_r2blend_oof.npy'))
    for nm in ['lr30_new', 'lr30_x8', 'lr30_x25', 'lr30_x4', 'lr30_x7', 'fast_y14_base_100', 'fast_y14_new_100',
               'fast_y14_sel_100', 'fast_y14_x5_100', 'expolr_a0.0001']:
        o = np.load(S3 + f'fbeh_{nm}_oof.npy')
        t = np.load(S3 + f'fbeh_{nm}_te.npy')
        assert len(o) == k.n and len(t) == te.height and not np.isnan(o).any() and not np.isnan(t).any()
        k.report(o, nm)
        k.report(0.5 * k.rk(o) + 0.5 * rb, '   blend with r2')

if part == 'nested':
    # was the x3 choice stable when the within-bin AUC is computed on the training folds only?
    tr, te, _ = s3kit.load(feats=[])
    k = s3kit.Kit(tr)
    rb = k.rk(np.load(S3 + 'base_r2blend_oof.npy'))
    names = [c for c in pl.read_parquet_schema(S3 + 'fbeh_feats_train.parquet') if c.startswith('b_')]
    f = pl.scan_parquet(S3 + 'fbeh_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST).select(names).collect()
    m = np.where(k.ev & k.s3)[0]
    grp = (np.floor(rb * 10).astype(int) * 100 + np.searchsorted(k.ev_cuts, k.cut).clip(0, 99))[m]
    y, fo_m = k.y14[m], k.fo[m]
    # group index lists for: rows of the other folds (selection data) and rows of the held-out fold
    sets = [[np.where((grp == g) & (fo_m != fo))[0] for g in np.unique(grp)] for fo in range(5)] + \
           [[np.where((grp == g) & (fo_m == fo))[0] for g in np.unique(grp)] for fo in range(5)]

    def within(x, groups):
        num = den = 0.0
        for i in groups:
            i = i[~np.isnan(x[i])]
            yy = y[i]
            n1 = yy.sum(); n0 = len(yy) - n1
            if n1 == 0 or n0 == 0 or np.std(x[i]) == 0:
                continue
            r = rankdata(x[i])
            num += (r[yy == 1].sum() - n1 * (n1 + 1) / 2)
            den += n1 * n0
        return num / den

    res = {}
    for c in names:
        x = f[c].cast(pl.Float64).to_numpy()[m]
        res[c] = [within(x, s) for s in sets]
    print(round(time.time() - t0), 's')
    for fo in range(5):
        order = sorted(names, key=lambda c: -abs(res[c][fo] - 0.5))
        print(f'fold {fo} (selection on other folds) top 12:', [(c, round(res[c][fo], 4)) for c in order[:12]])
        print('    rank of x3 feats:', [order.index(c) + 1 for c in X3])
    print('\nheld-out fold within-bin AUC of the x3 features (fold 0..4):')
    for c in X3:
        print(f'  {c:18s} train-folds', [round(v, 4) for v in res[c][:5]], ' held-out', [round(v, 4) for v in res[c][5:]])

if part == 'refit':
    # refit the documented model (LR C=0.01, top-30 + x3, cuts <= 11-06, y14, all alive rows) and compare to the saved oof/te
    from sklearn.linear_model import LogisticRegression
    tr, te, _ = s3kit.load(feats=[])
    k = s3kit.Kit(tr)
    top = json.load(open('scratch/feat_rank_s1.json'))[:30]
    X = pl.scan_parquet('train_feats_s1.parquet').filter(pl.col('cut') <= s3kit.LAST).select([pl.col(c).cast(pl.Float32) for c in top]).collect().to_numpy()
    Xt = pl.read_parquet('test_feats.parquet').select([pl.col(c).cast(pl.Float32) for c in top]).to_numpy()
    A = pl.scan_parquet(S3 + 'fbeh_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST).select([pl.col(c).cast(pl.Float32) for c in X3]).collect().to_numpy()
    B = pl.read_parquet(S3 + 'fbeh_feats_test.parquet').select([pl.col(c).cast(pl.Float32) for c in X3]).to_numpy()
    X, Xt = np.hstack([X, A]), np.hstack([Xt, B])
    names = top + X3
    print('top30', top)
    oof, pt = np.full(k.n, np.nan), np.zeros(len(Xt))
    for fo in range(5):
        a, b = k.fo != fo, k.fo == fo
        P, Q = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
        mdl = LogisticRegression(C=0.01, max_iter=3000).fit(P, k.y14[a])
        p = mdl.predict_proba(Q)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
        if fo == 0:
            print('fold 0 coefs of x3:', dict(zip(X3, np.round(mdl.coef_[0][-3:], 4))))
        print('fold', fo, round(time.time() - t0), 's', flush=True)
    saved, saved_te = np.load(S3 + 'fbeh_lr30_x3_oof.npy'), np.load(S3 + 'fbeh_lr30_x3_te.npy')
    print('refit vs saved oof: max |diff|', float(np.abs(oof - saved).max()), 'corr', float(np.corrcoef(oof, saved)[0, 1]))
    print('refit vs saved te : max |diff|', float(np.abs(pt - saved_te).max()), 'corr', float(np.corrcoef(pt, saved_te)[0, 1]))
    k.report(oof, 'refit x3')

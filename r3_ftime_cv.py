import sys, json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import s3kit

# Round 3 (tag ftime): do the timing / return features help?
#   lr  : LR on the round-2 top-30 + new features (prep_lr, C=0.01), label y14, cuts <= 11-06
#   lgb : LightGBM baseline params on all features + new features, label y14, all alive rows
# usage: r3_ftime_cv.py lr | lgb [feature-set names...]
t0 = time.time()
rank = json.load(open('scratch/feat_rank_s1.json'))
top30 = rank[:30]
ft_tr = pl.read_parquet('scratch/s3/ftime_feats_train.parquet')
ft_te = pl.read_parquet('scratch/s3/ftime_feats_test.parquet')
FT = [c for c in ft_tr.columns if c.startswith('ft_')]
SEL = ['ft_ew10', 'ft_ew3', 'ft_df28', 'ft_wkend', 'ft_df7', 'ft_gap_med', 'ft_df14', 'ft_night', 'ft_streak']
mode = sys.argv[1]

if mode == 'lr':
    tr, te, _ = s3kit.load(feats=sorted(set(top30 + ['hz_all', 'sess_per_day', 'span'])))
elif all(x.startswith('top60') for x in sys.argv[2:]):
    tr, te, _ = s3kit.load(feats=rank[:60])     # smaller paired test when the machine is busy
else:
    tr, te, _ = s3kit.load()
base_cols = [c for c in te.columns if c not in s3kit.DROP]
tr = tr.join(ft_tr, on=['userId', 'cut'], how='left')
te = te.join(ft_te, on=['userId', 'cut'], how='left')
k = s3kit.Kit(tr)
lab = ~np.isnan(k.y14)
base_te = np.load('scratch/s3/base_r2blend_te.npy')
R0 = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))


def mat(df, names):
    out = np.empty((df.height, len(names)), dtype=np.float32)
    for i, c in enumerate(names):
        out[:, i] = df[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
    return out


def show(oof, tag):
    r = k.report(oof, tag)
    b = k.report(0.5 * k.rk(oof) + 0.5 * R0, '  0.5*rk(that) + 0.5*rk(base blend)')
    return r, b


def per_cut(oof, ref):
    """AUC S3 difference per eval cut (new - ref)"""
    from sklearn.metrics import roc_auc_score
    m = k.ev & k.s3
    d = [roc_auc_score(k.y14[m & (k.cut == c)], oof[m & (k.cut == c)]) -
         roc_auc_score(k.y14[m & (k.cut == c)], ref[m & (k.cut == c)]) for c in k.ev_cuts]
    return ' '.join(f'{x:+.4f}' for x in d)


def run_lr(names, rows, tag, C=0.01):
    X, Xt = mat(tr, names), mat(te, names)
    oof, pt = np.full(k.n, np.nan), np.zeros(te.height)
    for f in range(5):
        a, b = (k.fo != f) & rows, k.fo == f
        A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
        p = LogisticRegression(C=C, max_iter=3000).fit(A, k.y14[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    print(f'[{round(time.time() - t0)}s]', flush=True)
    return oof, pt


params = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=2, seed=0)


def run_lgb(names, rows, tag):
    X, Xt = mat(tr, names), mat(te, names)
    oof, pt = np.full(k.n, np.nan), np.zeros(te.height)
    imp = np.zeros(len(names))
    for f in range(5):
        a, b = (k.fo != f) & rows, k.fo == f
        m = lgb.train(params, lgb.Dataset(X[a], k.y14[a], feature_name=names), 300)
        oof[b] = m.predict(X[b])
        pt += m.predict(Xt) / 5
        imp += m.feature_importance('gain')
        print(f'  fold {f} [{round(time.time() - t0)}s]', flush=True)
    del X, Xt
    order = np.argsort(-imp)
    print('  top new feats by gain rank:', [(names[i], int(np.where(order == i)[0][0])) for i in order if names[i].startswith('ft_')][:15])
    return oof, pt


if mode == 'lr':
    res = {}
    sets = {'top30': top30, 'top30+ft_all': top30 + FT, 'top30+ft_sel': top30 + SEL}
    for rows_name, rows in [('all', lab), ('s3', k.s3)]:
        for sname, names in sets.items():
            tag = f'LR {sname} rows={rows_name}'
            oof, pt = run_lr(names, rows, tag)
            show(oof, tag)
            res[(rows_name, sname)] = (oof, pt)
            if sname != 'top30':
                print('   per-cut AUC S3 vs top30:', per_cut(oof, res[(rows_name, 'top30')][0]), flush=True)
    np.save('scratch/s3/ftime_tmp_lr_oofs.npy', {f'{a}|{b}': v for (a, b), v in res.items()}, allow_pickle=True)
else:
    sets = sys.argv[2:] or ['base', 'base+ft_all']
    res = {}
    for sname in sets:
        core = rank[:60] if sname.startswith('top60') else base_cols
        names = core + (FT if sname.endswith('+ft_all') else SEL if sname.endswith('+ft_sel') else [])
        oof, pt = run_lgb(names, lab, sname)
        show(oof, f'LGB {sname}')
        res[sname] = (oof, pt)
        np.save(f'scratch/s3/ftime_tmp_lgb_{sname}.npy', np.vstack([oof, np.r_[pt, np.full(k.n - len(pt), np.nan)]]))
        if len(res) > 1:
            print(f'   per-cut AUC S3 vs {sets[0]}:', per_cut(oof, res[sets[0]][0]), flush=True)
print('done', round(time.time() - t0), 's')

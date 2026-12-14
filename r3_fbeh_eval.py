import sys, json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import s3kit

# test the behaviour features: (a) LightGBM baseline params, cuts <= 11-06, label y14, all alive rows
#                              (b) LR on the round-2 top-30 (+ new features)
# usage: r3_fbeh_eval.py lgb|lr [base|new|<comma list of new feats>]
mode = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else 'new'
t0 = time.time()
tr, te, _ = s3kit.load(feats=[])
k = s3kit.Kit(tr)
rank = json.load(open('scratch/feat_rank_s1.json'))
all_new = [c for c in pl.read_parquet_schema('scratch/s3/fbeh_feats_train.parquet') if c.startswith('b_')]
new = [] if which == 'base' else all_new if which == 'new' else which.split(',')


def get_base(names):
    q = pl.scan_parquet('train_feats_s1.parquet').filter(pl.col('cut') <= s3kit.LAST)
    A = q.select([pl.col(c).cast(pl.Float32) for c in names]).collect().to_numpy()
    B = pl.read_parquet('test_feats.parquet').select([pl.col(c).cast(pl.Float32) for c in names]).to_numpy()
    return A, B


def get_new(names):
    q = pl.scan_parquet('scratch/s3/fbeh_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST)
    chk = q.select('userId', 'cut').collect()
    assert (chk['userId'] == tr['userId']).all() and (chk['cut'] == tr['cut']).all()
    A = q.select([pl.col(c).cast(pl.Float32) for c in names]).collect().to_numpy()
    t = pl.read_parquet('scratch/s3/fbeh_feats_test.parquet')
    assert (t['userId'] == te['userId']).all()
    return A, t.select([pl.col(c).cast(pl.Float32) for c in names]).to_numpy()


base_r2 = np.load('scratch/s3/base_r2blend_oof.npy')
rb = k.rk(base_r2)


def finish(oof, pt, name):
    r = k.report(oof, name)
    rb2 = k.report(0.5 * k.rk(oof) + 0.5 * rb, '  0.5 rk(that) + 0.5 rk(base blend)')
    m = k.ev & k.s3
    per_cut = [float(np.round(np.corrcoef(oof[m & (k.cut == c)], k.y14[m & (k.cut == c)])[0, 1], 4)) for c in k.ev_cuts]
    print('  per-cut corr', per_cut, round(time.time() - t0), 's', flush=True)
    s3kit.save(name, oof, pt, r)
    np.save(f'scratch/s3/{name}_blendauc.npy', np.array([rb2['auc_s3'], rb2['acc_s3']]))
    return r


if mode == 'lgb':
    cols = [c for c in pl.read_parquet_schema('test_feats.parquet') if c not in s3kit.DROP]
    X, Xt = get_base(cols)
    if new:
        A, B = get_new(new)
        X, Xt = np.hstack([X, A]), np.hstack([Xt, B])
        del A, B
    names = cols + new
    print('X', X.shape, round(time.time() - t0), 's', flush=True)
    params = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=2, seed=0)
    full = lgb.Dataset(X, k.y14, feature_name=names, free_raw_data=False).construct()
    oof, pt, imp = np.full(k.n, np.nan), np.zeros(len(Xt)), np.zeros(len(names))
    for f in range(5):
        a = np.where(k.fo != f)[0]
        m = lgb.train(params, full.subset(a), 300)
        oof[k.fo == f] = m.predict(X[k.fo == f])
        pt += m.predict(Xt) / 5
        imp += m.feature_importance('gain')
        print('fold', f, round(time.time() - t0), 's', flush=True)
    order = np.argsort(-imp)
    print('top 40 by gain:', [(names[i], int(imp[i] / imp.sum() * 1000)) for i in order[:40]])
    print('new feats by gain rank:', [(names[i], int(np.where(order == i)[0][0])) for i in order if names[i].startswith('b_')][:40])
    json.dump([names[i] for i in order], open(f'scratch/s3/fbeh_lgb_rank_{which if len(which) < 10 else "sel"}.json', 'w'))
    finish(oof, pt, f'fbeh_lgb_{which if len(which) < 10 else "sel"}')

if mode == 'lr':
    top = rank[:30]
    X, Xt = get_base(top)
    if new:
        A, B = get_new(new)
        X, Xt = np.hstack([X, A]), np.hstack([Xt, B])
        del A, B
    names = top + new
    C = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
    oof, pt = np.full(k.n, np.nan), np.zeros(len(Xt))
    for f in range(5):
        a, b = k.fo != f, k.fo == f
        A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
        p = LogisticRegression(C=C, max_iter=3000).fit(A, k.y14[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    finish(oof, pt, f'fbeh_lr30_{which if len(which) < 10 else "x" + str(len(new))}')

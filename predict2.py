import json
import numpy as np
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# final models on all train rows (7-day labels), blend in logit space, write submissions
W = 7
wts = {'lr': 0.7, 'lgb': 0.1, 'cat': 0.2}
tr = pl.read_parquet('train_feats.parquet').filter(pl.col(f'y{W}').is_not_null())
te = pl.read_parquet('test_feats.parquet')
rank = json.load(open('scratch/feat_rank.json'))
y = tr[f'y{W}'].to_numpy()


def mats(n):
    cols = rank[:n]
    return cols, tr.select(cols).to_numpy().astype(np.float64), te.select(cols).to_numpy().astype(np.float64)


def prep_lr(A, B, names):
    raw = np.array([c.startswith(('llr_', 'z_', 'pp_')) for c in names])
    t = lambda x: np.sign(x) * np.log1p(np.abs(x))
    A, B = A.copy(), B.copy()
    A[:, ~raw], B[:, ~raw] = t(A[:, ~raw]), t(B[:, ~raw])
    A[:, raw], B[:, raw] = np.clip(A[:, raw], -30, 30), np.clip(B[:, raw], -30, 30)
    med = np.nanmedian(A, 0)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)
    s = StandardScaler().fit(A)
    return np.clip(s.transform(A), -5, 5), np.clip(s.transform(B), -5, 5)


P = {}
cols, X, Xt = mats(25)
A, B = prep_lr(X, Xt, cols)
lr = LogisticRegression(C=0.01, max_iter=3000).fit(A, y)
P['lr'] = lr.predict_proba(B)[:, 1]
print('lr coefs:', sorted(zip(np.round(lr.coef_[0], 3), cols), key=lambda t: -abs(t[0]))[:12])

cols, X, Xt = mats(30)
P['lgb'] = np.mean([lgb.train(dict(objective='binary', learning_rate=0.015, num_leaves=15, min_child_samples=200,
                                   feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                                   verbose=-1, n_jobs=8, seed=s), lgb.Dataset(X, y), 600).predict(Xt)
                    for s in range(5)], axis=0)

cols, X, Xt = mats(60)
P['cat'] = np.mean([CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, random_seed=s,
                                       thread_count=8, verbose=0).fit(X, y).predict_proba(Xt)[:, 1]
                    for s in range(3)], axis=0)

names = list(P)
print('test means', {k: round(v.mean(), 4) for k, v in P.items()})
print('corr', np.round(np.corrcoef([P[k] for k in names]), 3).tolist(), names)

lg = lambda p: np.log(p / (1 - p))
z = sum(w * lg(np.clip(P[k], 1e-6, 1 - 1e-6)) for k, w in wts.items())
p = 1 / (1 + np.exp(-z))

# test class prior under label shift (Saerens et al. 2002 EM)
pi_tr = y.mean()
pi = pi_tr
for it in range(500):
    a = p * pi / pi_tr
    b = (1 - p) * (1 - pi) / (1 - pi_tr)
    post = a / (a + b)
    pi = post.mean()
print('train prior %.4f, raw test mean %.4f, EM test prior %.4f' % (pi_tr, p.mean(), pi))

ids = te['userId'].cast(pl.Int64)
sub = pl.read_csv('example_submission.csv').select('id')
for name, q in [('raw', p), ('shift', post)]:
    s = sub.join(pl.DataFrame({'id': ids, 'target': q}), on='id', how='left')
    # 1261737 collects the logged-out / guest rows, it is not a real user and can never cancel
    s = s.with_columns(pl.col('target').fill_null(0.0))
    assert s.height == 2904 and s['target'].null_count() == 0 and s['id'].n_unique() == 2904
    s.write_csv(f'submission_{name}.csv')
    print(name, 'mean %.4f' % s['target'].mean(), '->', f'submission_{name}.csv')

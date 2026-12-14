import sys, json
import numpy as np
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer

# final version
# rows   = every user still subscribed at each cut (10-08 .. 11-13), label = cancels within 7 days
# models = LR (top 20), spline LR (top 30), two LightGBMs, CatBoost (top 60), ranks averaged
# output = top 42% of the test labelled 1 (test looks like ~40% churners, metric most likely accuracy)
share = float(sys.argv[1]) if len(sys.argv) > 1 else 0.42
weights = {'lr': 0.2, 'spline': 0.3, 'lgb': 0.2, 'lgb31': 0.15, 'cat': 0.15}

tr = pl.read_parquet('train_feats_s1.parquet').filter(pl.col('y7').is_not_null())
te = pl.read_parquet('test_feats.parquet')
rank = json.load(open('scratch/feat_rank_s1.json'))
drop = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser']
cols = [c for c in te.columns if c not in drop]
y = tr['y7'].to_numpy()
print('train rows', len(y), 'churn rate', round(y.mean(), 4), '| test users', te.height, flush=True)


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


def get(df, names, dtype=np.float64):
    return df.select(names).to_numpy().astype(dtype)


pred = {}

# 1) logistic regression on the top 20 features
names = rank[:20]
A, B = prep_lr(get(tr, names), get(te, names), names)
pred['lr'] = LogisticRegression(C=0.01, max_iter=3000).fit(A, y).predict_proba(B)[:, 1]
print('lr done', flush=True)

# 2) logistic regression with a smooth curve (spline) for each of the top 30 features
names = rank[:30]
A, B = prep_lr(get(tr, names), get(te, names), names)
sp = SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='linear').fit(A[::10])
SA, SB = sp.transform(A), sp.transform(B)
sc = StandardScaler().fit(SA)
pred['spline'] = LogisticRegression(C=0.01, max_iter=3000).fit(sc.transform(SA), y).predict_proba(sc.transform(SB))[:, 1]
print('spline lr done', flush=True)

# 3) and 4) LightGBM on all features, small trees and bigger trees, a few seeds each
X, Xt = get(tr, cols, np.float32), get(te, cols, np.float32)
base = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=8)
pred['lgb'] = np.mean([lgb.train(dict(base, seed=s), lgb.Dataset(X, y), 300).predict(Xt) for s in range(5)], axis=0)
print('lgb done', flush=True)
big = dict(base, num_leaves=31, learning_rate=0.02, min_child_samples=500)
pred['lgb31'] = np.mean([lgb.train(dict(big, seed=s), lgb.Dataset(X, y), 700).predict(Xt) for s in range(3)], axis=0)
print('lgb31 done', flush=True)

# 5) CatBoost on the top 60
names = rank[:60]
cat = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, verbose=0, thread_count=8, random_seed=0)
pred['cat'] = cat.fit(get(tr, names, np.float32), y).predict_proba(get(te, names, np.float32))[:, 1]
print('cat done', flush=True)

for k, p in pred.items():
    print(f'{k:7s} mean prob {p.mean():.4f}')
print('rank correlation between models:')
P = np.array([rankdata(p) for p in pred.values()])
print(np.round(np.corrcoef(P), 3))

score = sum(w * rankdata(pred[k]) / te.height for k, w in weights.items())
ids = te['userId'].cast(pl.Int64)
k = round(te.height * share)
top = set(ids.to_numpy()[np.argsort(-score)[:k]].tolist())
ex = pl.read_csv('example_submission.csv')
sub = ex.select('id').with_columns(pl.col('id').is_in(list(top)).cast(pl.Int64).alias('target'))
assert sub.height == ex.height and sub['id'].to_list() == ex['id'].to_list() and sub['target'].dtype == ex['target'].dtype
assert sub.filter(pl.col('id') == 1261737)['target'][0] == 0
sub.write_csv('submission_final.csv')
pl.DataFrame({'id': ids, 'score': score, **{k: v for k, v in pred.items()}}).write_csv('scratch/final_scores.csv')
print('submission_final.csv:', sub['target'].sum(), 'of', sub.height, 'labelled 1')

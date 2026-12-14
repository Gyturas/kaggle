import sys, json
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# final version: rows = every user still subscribed at the cut, label = cancels within W days,
# models trained per window, ranks averaged, top half of the test labelled 1
Ws = [int(w) for w in sys.argv[1].split(',')] if len(sys.argv) > 1 else [14]
w_lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
share = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

tr = pl.read_parquet('train_feats_s1.parquet')
te = pl.read_parquet('test_feats.parquet')
rank = json.load(open('scratch/feat_rank_s1.json'))
drop = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser']
cols = [c for c in te.columns if c not in drop]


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


score = np.zeros(te.height)
for W in Ws:
    d = tr.filter(pl.col(f'y{W}').is_not_null())
    y = d[f'y{W}'].to_numpy()
    X, Xt = d.select(cols).to_numpy().astype(np.float32), te.select(cols).to_numpy().astype(np.float32)
    p_lgb = np.mean([lgb.train(dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200,
                                    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                                    verbose=-1, n_jobs=8, seed=s), lgb.Dataset(X, y), 300).predict(Xt)
                     for s in range(5)], axis=0)
    names = rank[:25]
    A, B = prep_lr(d.select(names).to_numpy().astype(np.float64), te.select(names).to_numpy().astype(np.float64), names)
    p_lr = LogisticRegression(C=0.01, max_iter=3000).fit(A, y).predict_proba(B)[:, 1]
    print(f'y{W}: rows {len(y)} pos {y.mean():.4f} | test mean lgb {p_lgb.mean():.4f} lr {p_lr.mean():.4f} | corr {np.corrcoef(p_lgb, p_lr)[0, 1]:.3f}')
    score += (1 - w_lr) * rankdata(p_lgb) + w_lr * rankdata(p_lr)

ids = te['userId'].cast(pl.Int64)
k = round(te.height * share)
top = set(ids.to_numpy()[np.argsort(-score)[:k]].tolist())
ex = pl.read_csv('example_submission.csv')
sub = ex.select('id').with_columns(pl.col('id').is_in(list(top)).cast(pl.Int64).alias('target'))
assert sub.height == ex.height and sub['id'].to_list() == ex['id'].to_list() and sub['target'].dtype == ex['target'].dtype
assert sub.filter(pl.col('id') == 1261737)['target'][0] == 0
sub.write_csv('submission_final.csv')
pl.DataFrame({'id': ids, 'score': score / score.max()}).write_csv('scratch/final_scores.csv')
print('submission_final.csv:', sub['target'].sum(), 'of', sub.height, 'labelled 1')

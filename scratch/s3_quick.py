import numpy as np, polars as pl, lightgbm as lgb, time
from sklearn.metrics import roc_auc_score
from datetime import datetime
# quick scope: if test negatives = users active after the cut (S3), how much does targeting that population help?
t0 = time.time()
tr = pl.read_parquet('train_feats_s1.parquet').filter(pl.col('cut') <= datetime(2018, 11, 6))
drop = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser']
cols = [c for c in tr.columns if c not in drop]
X = tr.select(cols).to_numpy().astype(np.float32)
cut = tr['cut'].to_numpy(); fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
y14 = tr['y14'].to_numpy().astype(float); a14 = tr['a14'].to_numpy() == 1
print('rows', len(y14), '| churners active in window:', a14[y14 == 1].mean().round(4), flush=True)
s3 = (y14 == 1) | a14
ev = cut >= np.datetime64(datetime(2018, 10, 31))
base = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=8)
def oof(rows, target):
    p = np.full(len(X), np.nan)
    for k in range(5):
        a = (fo != k) & rows
        p[fo == k] = lgb.train(base, lgb.Dataset(X[a], target[a]), 300).predict(X[fo == k])
    return p
def auc(score, popmask):
    m = ev & popmask
    return np.mean([roc_auc_score(y14[m & (cut == c)], score[m & (cut == c)]) for c in np.unique(cut[m])])
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
p_s1 = oof(np.ones(len(X), bool), y14)
print('S1-trained y14 LGB      AUC on S3 pop %.4f | on S1 pop %.4f' % (auc(p_s1, s3), auc(p_s1, np.ones(len(X), bool))), round(time.time() - t0), flush=True)
p_s3 = oof(s3, y14)
print('S3-trained y14 LGB      AUC on S3 pop %.4f | on S1 pop %.4f' % (auc(p_s3, s3), auc(p_s3, np.ones(len(X), bool))), round(time.time() - t0), flush=True)
p_act = oof(np.ones(len(X), bool), a14.astype(float))
print('activity model a14      AUC (all) %.4f' % roc_auc_score(a14[ev], p_act[ev]), flush=True)
corr = np.log(np.clip(p_s1, 1e-6, 1)) - np.log(np.clip(p_act, 1e-6, 1))
print('S1 churn / P(active)    AUC on S3 pop %.4f | on S1 pop %.4f' % (auc(corr, s3), auc(corr, np.ones(len(X), bool))), round(time.time() - t0), flush=True)
np.save('scratch/s3q_p_s1.npy', p_s1); np.save('scratch/s3q_p_s3.npy', p_s3); np.save('scratch/s3q_p_act.npy', p_act)

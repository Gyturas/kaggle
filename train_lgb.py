import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import datetime, timedelta
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score
from sklearn.model_selection import GroupKFold

W = int(sys.argv[1]) if len(sys.argv) > 1 else 7
tr = pl.read_parquet('train_feats.parquet')
tr = tr.filter(pl.col(f'y{W}').is_not_null())
cats = []
drop = ['userId', 'cut', 'y7', 'y10', 'y14', 'state', 'plat', 'browser']
cols = [c for c in tr.columns if c not in drop]

def to_pd(df):
    x = df.select(cols).to_pandas()
    for c in cats:
        x[c] = x[c].astype('category')
    return x

params = dict(objective='binary', learning_rate=0.02, num_leaves=15, min_child_samples=200,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
              verbose=-1, n_jobs=8, cat_smooth=50, min_data_per_group=200)

# out of time: validate on the last cut, train on cuts whose window ends before it
last = tr['cut'].max()
va = tr.filter(pl.col('cut') == last)
trn = tr.filter(pl.col('cut') + timedelta(days=W) <= last)
X, y = to_pd(trn), trn[f'y{W}'].to_numpy()
Xv, yv = to_pd(va), va[f'y{W}'].to_numpy()
m = lgb.train(params, lgb.Dataset(X, y), 3000, valid_sets=[lgb.Dataset(Xv, yv)],
              callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(0)])
p = m.predict(Xv, num_iteration=m.best_iteration)
print(f'W={W} OOT cut {last.date()} train rows {len(y)} pos {y.mean():.4f} | val rows {len(yv)} pos {yv.sum()}'
      f' | best it {m.best_iteration} AUC {roc_auc_score(yv, p):.4f} AP {average_precision_score(yv, p):.4f} LL {log_loss(yv, p):.4f}')

imp = sorted(zip(m.feature_importance('gain'), cols), reverse=True)
print('top features:', ', '.join(f'{c} {g:.0f}' for g, c in imp[:30]))

# group kfold on everything
X, y, g = to_pd(tr), tr[f'y{W}'].to_numpy(), tr['userId'].to_numpy()
oof = np.zeros(len(y))
its = []
for k, (a, b) in enumerate(GroupKFold(5).split(X, y, g)):
    m = lgb.train(params, lgb.Dataset(X.iloc[a], y[a]), 3000, valid_sets=[lgb.Dataset(X.iloc[b], y[b])],
                  callbacks=[lgb.early_stopping(300, verbose=False), lgb.log_evaluation(0)])
    oof[b] = m.predict(X.iloc[b], num_iteration=m.best_iteration)
    its.append(m.best_iteration)
cut = tr['cut'].to_numpy()
per_cut = [roc_auc_score(y[cut == c], oof[cut == c]) for c in np.unique(cut)]
print(f'W={W} GKF AUC {roc_auc_score(y, oof):.4f} mean per-cut AUC {np.mean(per_cut):.4f} AP {average_precision_score(y, oof):.4f} its {its}')

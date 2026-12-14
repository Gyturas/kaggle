import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import datetime, timedelta
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

# user-disjoint CV: train on 4/5 of users (all cuts), score the other 1/5 on the late cuts of each horizon
tr = pl.read_parquet('train_feats.parquet')
drop = ['userId', 'cut', 'y7', 'y10', 'y14', 'state', 'plat', 'browser']
cols = [c for c in tr.columns if c not in drop]
end = datetime(2018, 11, 20)

users = tr['userId'].unique().sort().to_numpy()
fold = dict(zip(users, np.arange(len(users)) % 5))
rng = np.random.default_rng(0)
perm = rng.permutation(len(users))
fold = dict(zip(users[perm], np.arange(len(users)) % 5))
tr = tr.with_columns(pl.col('userId').replace_strict(fold).alias('fold'))

X = tr.select(cols).to_numpy().astype(np.float32)
cut = tr['cut'].to_numpy()
fo = tr['fold'].to_numpy()
Y = {W: tr[f'y{W}'].to_numpy() for W in [7, 10, 14]}  # nan where not available


def ev_mask(W):
    last = end - timedelta(days=W)
    return (cut >= np.datetime64(last - timedelta(days=6))) & (cut <= np.datetime64(last)) & ~np.isnan(Y[W])


def run(train_W, params, rounds, min_cut=None, w=None, tag=''):
    preds = np.full(len(X), np.nan)
    for k in range(5):
        a = (fo != k) & ~np.isnan(Y[train_W])
        if min_cut is not None:
            a &= cut >= np.datetime64(min_cut)
        b = fo == k
        ds = lgb.Dataset(X[a], Y[train_W][a], weight=None if w is None else w[a], free_raw_data=True)
        m = lgb.train(params, ds, rounds)
        preds[b] = m.predict(X[b])
    out = []
    for W in [7, 10, 14]:
        mk = ev_mask(W)
        aucs = [roc_auc_score(Y[W][mk & (cut == c)], preds[mk & (cut == c)]) for c in np.unique(cut[mk])]
        out.append(np.mean(aucs))
    print(f'{tag:40s} train y{train_W} -> eval y7 {out[0]:.4f}  y10 {out[1]:.4f}  y14 {out[2]:.4f}  mean {np.mean(out):.4f}', flush=True)
    return preds


base = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200,
            feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=8)

if __name__ == '__main__':
    fs = sys.argv[1] if len(sys.argv) > 1 else 'all'
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    if fs.startswith('top'):
        import json
        rank = json.load(open('scratch/feat_rank.json'))[:int(fs[3:])]
        keep = [cols.index(c) for c in rank]
        X = X[:, keep]
    if fs == 'nollr':
        keep = [i for i, c in enumerate(cols) if not c.startswith(('llr_', 'pp_'))]
        X = X[:, keep]
    run(W, base, 300, tag=f'{fs} 300r')

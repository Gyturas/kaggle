import sys, json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import datetime, timedelta
from sklearn.metrics import roc_auc_score

# user-disjoint CV on the "all alive users" table; scores as on a 50/50 test (AUC, accuracy when labelling top half)
tr = pl.read_parquet('train_feats_s1.parquet')
drop = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser']
cols = [c for c in tr.columns if c not in drop]
X = tr.select(cols).to_numpy().astype(np.float32)
cut = tr['cut'].to_numpy()
fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
Y = {W: tr[f'y{W}'].cast(pl.Float64).to_numpy() for W in [7, 14, 21, 28]}
A7 = tr['a7'].to_numpy() == 1
end = datetime(2018, 11, 20)


def ev_mask(W):
    last = end - timedelta(days=W)
    return (cut >= np.datetime64(last - timedelta(days=6))) & (cut <= np.datetime64(last)) & ~np.isnan(Y[W])


def acc50(y, s):
    # accuracy on a 50/50 reweighted sample when the top half (by weight) is labelled 1
    o = np.argsort(-s)
    ys = y[o]
    w = np.where(ys == 1, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
    cw = np.cumsum(w) / w.sum()
    tp = np.cumsum(w * (ys == 1)) / w.sum()
    i = np.searchsorted(cw, 0.5)
    return tp[i] + (1 - 0.5 - (cw[i] - tp[i]))


def report(pred, tag):
    out = []
    for W in [7, 14, 21]:
        mk = ev_mask(W)
        aucs = [roc_auc_score(Y[W][mk & (cut == c)], pred[mk & (cut == c)]) for c in np.unique(cut[mk])]
        accs = [acc50(Y[W][mk & (cut == c)], pred[mk & (cut == c)]) for c in np.unique(cut[mk])]
        out.append(f'y{W}: AUC {np.mean(aucs):.4f} acc50 {np.mean(accs):.4f}')
    print(f'{tag:34s} ' + ' | '.join(out), flush=True)


def run(train_mask_fn, label_W, params, rounds, feats=None, tag=''):
    Xs = X if feats is None else X[:, [cols.index(c) for c in feats]]
    pred = np.full(len(Xs), np.nan)
    for k in range(5):
        a = (fo != k) & ~np.isnan(Y[label_W]) & train_mask_fn()
        b = fo == k
        m = lgb.train(params, lgb.Dataset(Xs[a], Y[label_W][a]), rounds)
        pred[b] = m.predict(Xs[b])
    report(pred, tag)
    return pred


base = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200,
            feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=8)

if __name__ == '__main__':
    t0 = time.time()
    p_old = run(lambda: A7, 7, base, 300, tag='old: active-only rows, y7')
    np.save('scratch/oof2_old.npy', p_old)
    for W in [7, 14, 21]:
        p = run(lambda: np.ones(len(X), bool), W, base, 300, tag=f'new: all alive rows, y{W}')
        np.save(f'scratch/oof2_s1_y{W}.npy', p)
    print(round(time.time() - t0), 's')

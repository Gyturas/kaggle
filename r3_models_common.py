import time
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import datetime
from sklearn.metrics import roc_auc_score
import s3kit

# shared helpers for the r3_models_* scripts
# X / Xt / meta are the cached full 37-cut table (r3_models_cache.py); "h" = harness rows (cut <= 11-06),
# OOF arrays are always returned on the harness rows, in the same order as s3kit.load()
LAST = np.datetime64(datetime(2018, 11, 6))

X = np.load('scratch/s3/models_X.npy', mmap_mode='r')
Xt = np.load('scratch/s3/models_Xt.npy')
meta = pl.read_parquet('scratch/s3/models_meta.parquet')
cols = pl.read_parquet('scratch/s3/models_cols.parquet')['col'].to_list()
cut = meta['cut'].to_numpy()
fo = meta['userId'].cast(pl.Int64).to_numpy() % 5
h = cut <= LAST
hidx = np.where(h)[0]
k = s3kit.Kit(meta.filter(pl.col('cut') <= LAST))
lab = {c: meta[c].cast(pl.Float64).to_numpy() for c in ['y7', 'y14', 'y21', 'y28', 'ym14', 'ym21', 'ym28']}
a14 = meta['a14'].to_numpy() == 1
rank = __import__('json').load(open('scratch/feat_rank_s1.json'))
base_oof = np.load('scratch/s3/base_r2blend_oof.npy')
base_te = np.load('scratch/s3/base_r2blend_te.npy')
T0 = time.time()

BASE = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2)


def percut(score):
    """AUC on the S3 population for each of the 7 eval cuts"""
    m = k.ev & k.s3
    return np.array([roc_auc_score(k.y14[m & (k.cut == c)], score[m & (k.cut == c)]) for c in k.ev_cuts])


def show(score, tag, ref=None):
    """report + blend with the round-2 blend + per-cut wins against ref (default: the round-2 blend)"""
    r = k.report(score, tag)
    b = k.report(0.5 * k.rk(score) + 0.5 * k.rk(base_oof), '   + 0.5 base blend')
    ref = base_oof if ref is None else ref
    wins = int((percut(score) > percut(ref)).sum())
    print(f'{"":40s} wins vs ref on {wins}/7 cuts | {time.time() - T0:.0f}s', flush=True)
    r['blend_auc_s3'], r['blend_acc_s3'] = b['auc_s3'], b['acc_s3']
    return r


def train_rows(y, extra=None):
    """rows usable for training: label known (+ optional extra mask)"""
    ok = ~np.isnan(y)
    return ok if extra is None else ok & extra


def cv_lgb(params, rounds, y, rows, feats=None, weight=None, rounds_list=None):
    """5-fold LightGBM with the fixed folds. y / rows / weight are on the full table.
    returns {rounds: (oof on harness rows, test pred)} for every value in rounds_list (default [rounds])"""
    rounds_list = rounds_list or [rounds]
    fi = None if feats is None else [cols.index(c) for c in feats]
    Xt_ = Xt if fi is None else Xt[:, fi]
    out = {r: (np.full(len(hidx), np.nan), np.zeros(len(Xt))) for r in rounds_list}
    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        Xa = X[a] if fi is None else X[a][:, fi]
        ds = lgb.Dataset(Xa, y[a], weight=None if weight is None else weight[a], free_raw_data=True)
        m = lgb.train(params, ds, max(rounds_list))
        del ds, Xa
        b = fo[hidx] == f
        Xb = X[hidx[b]] if fi is None else X[hidx[b]][:, fi]
        for r in rounds_list:
            out[r][0][b] = m.predict(Xb, num_iteration=r)
            out[r][1][:] += m.predict(Xt_, num_iteration=r) / 5
    return out

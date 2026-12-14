import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from r3_models_common import *   # X (mmap), Xt, meta, cols, cut, fo, h, hidx, k, lab, a14, rank, base_oof, show, cv_lgb, BASE

# round 4 (tag ens): shared data for the production ensemble.
# All models: fixed folds userId % 5, OOF on the harness rows (cut <= 11-06, s3kit.load() order),
# test score = average of the 5 fold models.

# round-3 latent features (level-split K=4 Poisson mixture), same row order as the models_* cache
L4 = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3']
L4X = L4 + ['pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
_lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4X)
assert (_lt['userId'] == meta['userId']).all() and (_lt['cut'] == meta['cut']).all()
_lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + L4X)
assert (_lte['userId'] == pl.read_parquet('test_feats.parquet', columns=['userId'])['userId']).all()
LT = _lt.select(L4X).to_numpy().astype(np.float32)
LTt = _lte.select(L4X).to_numpy().astype(np.float32)
del _lt, _lte

# labels and training-row sets (on the full 37-cut table)
ym14, y14 = lab['ym14'], lab['y14']
ROWS = {
    'm_s1': ~np.isnan(ym14),                           # all alive rows, 37 cuts, label ym14 (window cut at 11-20)
    'm_s3': (ym14 == 1) | (a14 & (ym14 == 0)),         # churners + non-churners active after the cut, 37 cuts
    'k_s1': ~np.isnan(y14),                            # all alive rows, cuts <= 11-06, label y14
    'k_s3': (y14 == 1) | (a14 & (y14 == 0)),           # S3 rows, cuts <= 11-06
}
LABEL = {'m_s1': ym14, 'm_s3': ym14, 'k_s1': y14, 'k_s3': y14}


def matrix(names):
    """train matrix (all 37 cuts) and test matrix, float32, for names from the cache and / or L4X"""
    F = np.empty((len(cut), len(names)), np.float32)
    Ft = np.empty((len(Xt), len(names)), np.float32)
    ic = [i for i, c in enumerate(names) if c in cols]
    F[:, ic] = X[:, [cols.index(names[i]) for i in ic]]
    Ft[:, ic] = Xt[:, [cols.index(names[i]) for i in ic]]
    for i, c in enumerate(names):
        if c in L4X:
            F[:, i], Ft[:, i] = LT[:, L4X.index(c)], LTt[:, L4X.index(c)]
    return F, Ft


def cv_lr(F, Ft, names, rows_name, C=0.01):
    """5-fold LR (s3kit.prep_lr), OOF on the harness rows + fold-averaged test scores"""
    y, rows = LABEL[rows_name], ROWS[rows_name]
    oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Ft))
    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        b = fo[hidx] == f
        A, B = s3kit.prep_lr(F[a], np.vstack([F[hidx[b]], Ft]), names)
        p = LogisticRegression(C=C, max_iter=3000).fit(A, y[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    return oof, pt


def cv_spline(F, Ft, names, rows_name, C=0.01, knots=5, lin=()):
    """spline LR as round-2 cv6.py / r3_models_spline.py: cubic splines with quantile knots per feature,
    rescaled, then LR. Features named in `lin` stay linear (not splined).
    The spline basis is built in chunks as float32 to keep memory low."""
    y, rows = LABEL[rows_name], ROWS[rows_name]
    oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Ft))
    il = np.array([c in lin for c in names])

    def expand(sp, A):
        return np.hstack([sp.transform(A[:, ~il]), A[:, il]])

    def basis(sp, sc, A):
        out = np.empty((len(A), sc.n_features_in_), np.float32)
        for i in range(0, len(A), 50000):
            out[i:i + 50000] = sc.transform(expand(sp, A[i:i + 50000]))
        return out

    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        b = fo[hidx] == f
        A, B = s3kit.prep_lr(F[a], np.vstack([F[hidx[b]], Ft]), names)
        sp = SplineTransformer(n_knots=knots, degree=3, knots='quantile', extrapolation='linear').fit(A[::10][:, ~il])
        sc = StandardScaler().fit(expand(sp, A[::5]))
        SA, SB = basis(sp, sc, A), basis(sp, sc, B)
        del A, B
        p = LogisticRegression(C=C, max_iter=3000).fit(SA, y[a]).predict_proba(SB)[:, 1]
        del SA
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    return oof, pt

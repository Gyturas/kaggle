import sys, json, time
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
import s3kit

# LR on the round-2 top-30 features (cuts <= 11-06, label y14) plus groups of latent features
t0 = time.time()
# argv: groups (comma list), C, number of round-2 top features, 'spline' for per-feature spline shapes
NTOP = int(sys.argv[3]) if len(sys.argv) > 3 else 30
SPLINE = len(sys.argv) > 4 and sys.argv[4] == 'spline'
rank = json.load(open('scratch/feat_rank_s1.json'))[:NTOP]
tr, te, cols = s3kit.load(feats=rank)
k = s3kit.Kit(tr)
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet')
# (latent_feats_* is the merged file from r3_latent_merge.py: build 1 + level-split models + pp_l4xp_*)
# posterior-mean multipliers under the level-split K=4 model (r3_latent_jm.py)
l4m = pl.read_parquet('scratch/s3/latent4_feats_train.parquet').filter(pl.col('cut') <= s3kit.LAST)
assert (l4m['userId'] == tr['userId']).all()
lt = pl.concat([lt, l4m.drop('userId', 'cut')], how='horizontal')
lte = pl.concat([lte, pl.read_parquet('scratch/s3/latent4_feats_test.parquet').drop('userId', 'cut')], how='horizontal')
base_oof = np.load('scratch/s3/base_r2blend_oof.npy')

# class x activity (log sessions per day)
la, lat_ = np.log1p(tr['sess_per_day'].fill_null(0).to_numpy()), np.log1p(te['sess_per_day'].fill_null(0).to_numpy())
la, lat_ = (la - la.mean()) / la.std(), (lat_ - la.mean()) / la.std()
lt = lt.with_columns([(pl.col(f'pp_l4_{c}') * la).alias(f'pp_l4xa_{c}') for c in (1, 2, 3)])
lte = lte.with_columns([(pl.col(f'pp_l4_{c}') * lat_).alias(f'pp_l4xa_{c}') for c in (1, 2, 3)])
L = [c for c in lt.columns if c not in ('userId', 'cut')]
J = lambda K, w='': [c for c in L if c.startswith((f'pp_j{K}{w}_', f'llr_j{K}{w}_'))] if K != '' else \
    [c for c in L if c.startswith((f'pp_{w}_', f'llr_{w}_'))]
groups = {
    'base': [],
    'j2': J(2), 'j3': J(3), 'j4': J(4), 'j6': J(6), 'j8': J(8),
    'j4w': J(4, 'w'), 'j6w': J(6, 'w'),
    's4': J('', 's4'), 'l4': J('', 'l4'), 'ls4': J('', 'ls4'), 'ls6': J('', 'ls6'),
    'l3': J('', 'l3'), 'l5': J('', 'l5'), 'l6': J('', 'l6'), 'l8': J('', 'l8'),
    'eb': [c for c in L if c.startswith('z_eb_')],
    'ebw': [c for c in L if c.startswith('z_ebw_')],
    'jm': [c for c in L if c.startswith('z_jm_')],
    'hz': ['hzeb_song', 'hzebw_song', 'hzeb_day', 'hztype_day', 'hztype_ratio'],
}
groups['j4+eb+hz'] = groups['j4'] + groups['eb'] + groups['hz']
groups['j6+hz'] = groups['j6'] + groups['hz']
groups['j4+jm'] = groups['j4'] + groups['jm']
groups['ls4+jm'] = groups['ls4'] + groups['jm']
groups['l4+l6'] = groups['l4'] + groups['l6']
groups['l4+hz'] = groups['l4'] + groups['hz']
groups['l4+j4'] = groups['l4'] + groups['j4']
groups['l4x'] = groups['l4'] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
groups['l4xa'] = groups['l4x'] + [f'pp_l4xa_{c}' for c in (1, 2, 3)]
groups['l4xm'] = groups['l4x'] + [c for c in L if c.startswith('z_jml_')]
groups['all'] = groups['j4'] + groups['j6'] + groups['j4w'] + groups['eb'] + groups['ebw'] + groups['jm'] + groups['hz']
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
for g in sys.argv[1].split(','):
    names = rank + groups[g]
    X = pl.concat([tr.select(rank), lt.select(groups[g])], how='horizontal').to_numpy().astype(np.float64)
    Xt = pl.concat([te.select(rank), lte.select(groups[g])], how='horizontal').to_numpy().astype(np.float64)
    oof, pt = np.full(k.n, np.nan), np.zeros(len(Xt))
    for f in range(5):
        a, b = k.fo != f, k.fo == f
        A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
        if SPLINE:   # as round-2 cv6.py: cubic splines with 5 quantile knots per feature, then rescale
            sp = SplineTransformer(n_knots=5, degree=3, knots='quantile', extrapolation='linear').fit(A[::10])
            A, B = sp.transform(A), sp.transform(B)
            sc = StandardScaler().fit(A)
            A, B = sc.transform(A), sc.transform(B)
        m = LogisticRegression(C=C, max_iter=3000).fit(A, k.y14[a])
        p = m.predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    tag = f'lr{NTOP}' + ('spl' if SPLINE else '')
    r = k.report(oof, f'{tag} + {g} ({len(groups[g])}) C={C}')
    s3kit.save(f'latent_{tag}_{g}' + ('' if C == 0.01 else f'_C{C}'), oof, pt, r)
    k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base_oof), f'  0.5 rk + 0.5 base blend')
    print(round(time.time() - t0), 's', flush=True)

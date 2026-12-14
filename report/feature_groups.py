# report: how much each feature group adds to the final LR (audit_lr30_l4chxp)
# refit the LR without one group at a time; same folds, C, preprocessing and labels as r4_audit_lr.py
# run from the project folder: PYTHONPATH=. uv run python report/feature_groups.py [only]
import sys
import json
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
import s3kit

rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=rank)
k = s3kit.Kit(tr)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
L4X = [f'{p}_l4_{c}' for p in ('pp', 'llr') for c in (1, 2, 3)] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4X).filter(pl.col('cut') <= s3kit.LAST)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
paid = tr['paid'].to_numpy().astype(np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(np.float64)
X = np.hstack([tr.select(rank).to_numpy().astype(np.float64), lt.select(L4X).to_numpy().astype(np.float64), D, D * paid[:, None]])
names = rank + L4X + ['ch_1', 'ch_2', 'ch_3', 'chp_1', 'chp_2', 'chp_3']
del tr, lt

groups = {
    'run': ['ch_1', 'ch_2', 'ch_3', 'chp_1', 'chp_2', 'chp_3'],
    'latent': ['pp_adh', 'llr_adh', 'pp_happy', 'llr_happy', 'llr_angry', 'pp_angry'] + L4X,
    'hazard': ['hz_all', 'hz_28', 'hz_per100', 'hz_14', 'risk_per_day', 'risk_28'],
    'pages': ['z_ad', 'oep_up', 'oe_ad', 'oep_ad', 'down_28', 'r_down_all', 'oef_down', 'oef_ad', 'z_down', 'oe_down'],
    'activity': ['sess_per_day', 'active_frac', 's_gap_mean', 's_gap_med', 's_n_mean', 's_dur_mean', 'hour_mean'],
    'paid': ['paid'],
}
allg = sum(groups.values(), [])
assert sorted(allg) == sorted(names) and len(allg) == len(names)


def fit_lr(use):
    idx = [names.index(c) for c in use]
    A = X[:, idx]
    oof = np.full(k.n, np.nan)
    for f in range(5):
        a, b = k.fo != f, k.fo == f
        P, Q = s3kit.prep_lr(A[a], A[b], use)
        m = LogisticRegression(C=0.01, max_iter=3000).fit(P, k.y14[a])
        oof[b] = m.decision_function(Q)
    return oof


configs = {'full': names, 'only_run_paid': groups['run'] + ['paid']}
for g, cols in groups.items():
    configs['no_' + g] = [c for c in names if c not in cols]
for g, cols in groups.items():
    configs['only_' + g] = cols
# second pass (python report/feature_groups.py only): just the one-group models, added to the saved results
second = len(sys.argv) > 1 and sys.argv[1] == 'only'
out = json.load(open('report/feature_groups.json'))['results'] if second else {}
for name, use in configs.items():
    if name in out or (second and not name.startswith('only_')):
        continue
    oof = fit_lr(use)
    out[name] = {'n_feats': len(use), 'auc_s3': k.auc(oof, 'S3'), 'auc_s1': k.auc(oof, 'S1')}
    print(name, out[name], flush=True)
json.dump({'groups': groups, 'results': out}, open('report/feature_groups.json', 'w'), indent=1)
print('saved report/feature_groups.json')

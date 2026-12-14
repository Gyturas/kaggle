# report: is the run-feature gain a time leak? train the LR only on cuts whose 14-day label window ends
# before the validation period starts (cut <= 10-16, window ends <= 10-30), then score the usual 7 validation cuts
# run from the project folder: PYTHONPATH=. uv run python report/time_check.py
import json
import numpy as np
import polars as pl
from datetime import datetime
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
Xb = np.hstack([tr.select(rank).to_numpy().astype(np.float64), lt.select(L4X).to_numpy().astype(np.float64)])
Xr = np.hstack([Xb, D, D * paid[:, None]])
nb = rank + L4X
nr = nb + ['ch_1', 'ch_2', 'ch_3', 'chp_1', 'chp_2', 'chp_3']
del tr, lt


def bacc(s, pi=0.25, q=0.38):
    out = []
    for c in k.ev_cuts:
        m = k.ev & k.s3 & (k.cut == c)
        ys = k.y14[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        tp = (w[:i + 1] * (ys[:i + 1] == 1)).sum() / (w * (ys == 1)).sum()
        tn = (w[i + 1:] * (ys[i + 1:] == 0)).sum() / (w * (ys == 0)).sum()
        out.append((tp + tn) / 2)
    return float(np.mean(out))


res = {}
for last in ['2018-10-16', '2018-11-06']:
    early = k.cut <= np.datetime64(datetime.fromisoformat(last))
    for tag, A, names in [('no_run', Xb, nb), ('run', Xr, nr)]:
        oof = np.full(k.n, np.nan)
        for f in range(5):
            a, b = (k.fo != f) & early, (k.fo == f) & k.ev
            P, Q = s3kit.prep_lr(A[a], A[b], names)
            m = LogisticRegression(C=0.01, max_iter=3000).fit(P, k.y14[a])
            oof[b] = m.decision_function(Q)
        r = {'train_rows': int(early.sum()), 'auc_s3': k.auc(np.nan_to_num(oof), 'S3'), 'bacc38': bacc(np.nan_to_num(oof))}
        res[f'cuts<={last} {tag}'] = r
        print(last, tag, r, flush=True)
json.dump(res, open('report/time_check.json', 'w'), indent=1)
print('saved report/time_check.json')

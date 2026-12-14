# report: extra numbers asked for in review (latent types vs runs, inactivity, fallback file by run)
# run from the project folder: PYTHONPATH=. uv run python report/checks.py
import json
import numpy as np
import polars as pl
from datetime import datetime

out = {}
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')

# 1. latent types (round-1 EM, posterior > 0.5) against the simulator runs
te = pl.read_parquet('test_feats.parquet', columns=['userId', 'pp_happy', 'pp_angry', 'pp_adh']).join(uc, on='userId')
tr = (pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y14', 'pp_happy', 'pp_angry', 'pp_adh'])
      .filter(pl.col('cut') >= datetime(2018, 10, 31), pl.col('cut') <= datetime(2018, 11, 6)).join(uc, on='userId'))
lat = {}
for c in ['pp_happy', 'pp_angry', 'pp_adh']:
    for name, d in [('test', te), ('train_eval_rows', tr)]:
        m = d.filter(pl.col(c) > 0.5)
        lat[f'{c} {name}'] = {'n': m.height, 'share_by_run': [round(m.filter(pl.col('chunk') == r).height / max(m.height, 1), 3) for r in range(4)]}
    # 14-day churn inside each run: class vs the rest (train rows at the 7 validation cuts, all not-yet-cancelled users)
    g = (tr.with_columns((pl.col(c) > 0.5).alias('cls')).group_by('chunk', 'cls')
         .agg(pl.len().alias('rows'), pl.col('y14').mean().alias('churn14')).sort('chunk', 'cls'))
    lat[f'{c} churn14 by run'] = g.to_dicts()
out['latent_vs_runs'] = lat
for k, v in lat.items():
    print(k, v)

# 2. activity in the last three weeks before 11-20
cols = ['userId', 'ts', 'page']
a = pl.read_parquet('train.parquet', columns=cols).filter(pl.col('userId') != '1261737')
b = pl.read_parquet('test.parquet', columns=cols).filter(pl.col('userId') != '1261737')
t0 = int(datetime(2018, 10, 30).timestamp() * 1000)
ua = a.group_by('userId').agg(pl.col('ts').max().alias('last'),
                              pl.col('ts').filter(pl.col('page') == 'Cancellation Confirmation').min().alias('cancel'))
ub = b.group_by('userId').agg(pl.col('ts').max().alias('last'))
act = {
    'train users': ua.height,
    'train cancellers': int(ua['cancel'].is_not_null().sum()),
    'train cancellers who cancelled before 10-30': int((ua['cancel'] < t0).sum()),
    'train users, last event before 10-30 (all)': round(float((ua['last'] < t0).mean()), 4),
    'train never-cancelled users, last event before 10-30': round(float((ua.filter(pl.col('cancel').is_null())['last'] < t0).mean()), 4),
    'test users': ub.height,
    'test users, last event before 10-30': round(float((ub['last'] < t0).mean()), 4),
}
out['inactivity'] = act
for k, v in act.items():
    print(k, v)

# 3. the no-run fallback file and the final file by run
for name, path in [('fallback', 'scratch/r5_fallback_no_run_feature_q38.csv'), ('final', 'submission_final.csv')]:
    s = (pl.read_csv(path).filter(pl.col('id') != 1261737)
         .join(uc.select(pl.col('userId').cast(pl.Int64).alias('id'), 'chunk'), on='id'))
    g = s.group_by('chunk').agg(pl.len().alias('users'), pl.col('target').sum().alias('labelled')).sort('chunk')
    out[f'{name}_by_run'] = g.to_dicts()
    print(name, g.to_dicts(), 'total', int(s['target'].sum()))
json.dump(out, open('report/checks.json', 'w'), indent=1, default=str)
print('saved report/checks.json')

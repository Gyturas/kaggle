import sys
import numpy as np
import polars as pl
from scipy.stats import rankdata

# round 3 final file: rank-average the test scores of the chosen models (saved by the r3_* experiments in scratch/s3/)
# and label the top `share` of the test users 1.
# usage: uv run python predict5.py <share> <name>:<weight> <name>:<weight> ...
#   e.g. uv run python predict5.py 0.42 base_r2blend:0.5 models_blend:0.5
share = float(sys.argv[1])
parts = [(a.split(':')[0], float(a.split(':')[1])) for a in sys.argv[2:]]

te = pl.read_parquet('test_feats.parquet', columns=['userId'])
n = te.height
score = np.zeros(n)
for name, w in parts:
    p = np.load(f'scratch/s3/{name}_te.npy')
    assert len(p) == n and not np.isnan(p).any(), name
    score += w * rankdata(p) / n
    print(f'{name:30s} weight {w:.2f}  rank corr with base {np.corrcoef(rankdata(p), rankdata(np.load("scratch/s3/base_r2blend_te.npy")))[0, 1]:.3f}')

ids = te['userId'].cast(pl.Int64)
k = round(n * share)
top = set(ids.to_numpy()[np.argsort(-score)[:k]].tolist())
ex = pl.read_csv('example_submission.csv')
sub = ex.select('id').with_columns(pl.col('id').is_in(list(top)).cast(pl.Int64).alias('target'))
assert sub.height == ex.height and sub['id'].to_list() == ex['id'].to_list() and sub['target'].dtype == ex['target'].dtype
assert sub.filter(pl.col('id') == 1261737)['target'][0] == 0
sub.write_csv('submission_final.csv')
pl.DataFrame({'id': ids, 'score': score}).write_csv('scratch/final_scores_r3.csv')

prev = pl.read_csv('old_submissions/submission_final_v2_top42_r2blend.csv')
j = sub.join(prev, on='id', suffix='_prev')
print('submission_final.csv:', sub['target'].sum(), 'of', sub.height, 'labelled 1 |',
      'changed vs the 0.70 file:', j.filter(pl.col('target') != pl.col('target_prev')).height, 'users')

import sys
import numpy as np
import polars as pl

# round 4 (tag ens): candidate submission from the saved ens_blend test scores (does not touch submission_final.csv)
# usage: uv run python r4_ens_submit.py <share q> [name, default ens_blend]
share = float(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else 'ens_blend'
te = pl.read_parquet('test_feats.parquet', columns=['userId'])
score = np.load(f'scratch/s3/{name}_te.npy')
assert len(score) == te.height and not np.isnan(score).any()
ids = te['userId'].cast(pl.Int64).to_numpy()
k = int(round(te.height * share))
top = set(ids[np.argsort(-score, kind='stable')[:k]].tolist())
ex = pl.read_csv('example_submission.csv')
sub = ex.select('id').with_columns(pl.col('id').is_in(list(top)).cast(pl.Int64).alias('target'))
assert sub.height == ex.height and sub['id'].to_list() == ex['id'].to_list() and sub['target'].dtype == ex['target'].dtype
guest = sub.filter(pl.col('id') == 1261737)['target'][0]
print('guest user 1261737 label:', guest)
out = f'scratch/s4/ens_submission_{name}_q{share:.2f}.csv'
sub.write_csv(out)
print(out, ':', sub['target'].sum(), 'of', sub.height, 'labelled 1')
for f in ['old_submissions/submission_final_v2_top42_r2blend.csv', 'submission_final.csv']:
    prev = pl.read_csv(f)
    j = sub.join(prev, on='id', suffix='_prev')
    print(f'  changed vs {f}: {j.filter(pl.col("target") != pl.col("target_prev")).height} users '
          f'(prev has {prev["target"].sum()} ones)')

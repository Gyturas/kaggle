import numpy as np
import polars as pl

# final file (round 5)
# model: audit_blend_lr7_lgb3 = 0.7 * rank(LR with the simulator-run dummies) + 0.3 * rank(LightGBM with the run)
# step 1: label the top 38% of the test users as 1
# step 2: run 2 has a higher churn share in the test (about 0.39-0.43) than the model expects,
#         so label its top 75% instead of the ~65% from step 1 (30 more users)
SHARE = 0.38
RUN2_SHARE = 0.75

te = pl.read_parquet('test_feats.parquet', columns=['userId'])
te = te.with_columns(pl.Series('score', np.load('scratch/s3/audit_blend_lr7_lgb3_te.npy')))
runs = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
te = te.join(runs, on='userId', how='left')
assert te['chunk'].null_count() == 0

te = te.sort('score', descending=True)
k = round(te.height * SHARE)
top = te['userId'][:k].to_list()
assert te['score'][k - 1] > te['score'][k]  # no tie at the cut
run2 = te.filter(pl.col('chunk') == 2)  # still sorted by score
k2 = round(run2.height * RUN2_SHARE)
assert run2['score'][k2 - 1] > run2['score'][k2]
top = set(top) | set(run2['userId'][:k2].to_list())
top = [int(u) for u in top]

ex = pl.read_csv('example_submission.csv')
sub = ex.select('id').with_columns(pl.col('id').is_in(top).cast(pl.Int64).alias('target'))
assert sub.height == ex.height and sub['id'].to_list() == ex['id'].to_list() and sub['target'].dtype == ex['target'].dtype
assert sub.filter(pl.col('id') == 1261737)['target'][0] == 0
sub.write_csv('submission_final.csv')

check = sub.join(runs.select(pl.col('userId').cast(pl.Int64).alias('id'), 'chunk'), on='id', how='left')
print('submission_final.csv:', sub['target'].sum(), 'of', sub.height, 'labelled 1')
print(check.filter(pl.col('id') != 1261737).group_by('chunk').agg(users=pl.len(), labelled=pl.col('target').sum()).sort('chunk'))

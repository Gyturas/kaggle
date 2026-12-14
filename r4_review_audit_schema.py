# review of the audit agent: quick look at the raw schemas, the test_feats ids and the example submission
import polars as pl

for f in ['train.parquet', 'test.parquet']:
    s = pl.scan_parquet(f).collect_schema()
    print(f, dict(s))
    print('  rows', pl.scan_parquet(f).select(pl.len()).collect().item())

te = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut'])
print('test_feats rows', te.height, 'unique users', te['userId'].n_unique(), 'dtype', te['userId'].dtype,
      'guest in test_feats?', te.filter(pl.col('userId').cast(pl.Utf8) == '1261737').height, 'cut', te['cut'].unique().to_list())
ex = pl.read_csv('example_submission.csv')
print('example rows', ex.height, 'guest in example?', ex.filter(pl.col('id') == 1261737).height)
ids_ex = set(ex['id'].cast(pl.Utf8).to_list())
ids_te = set(te['userId'].cast(pl.Utf8).to_list())
print('example ids not in test_feats', sorted(ids_ex - ids_te)[:5], len(ids_ex - ids_te), ' test_feats ids not in example', len(ids_te - ids_ex))
sf = pl.read_csv('submission_final.csv')
print('submission_final rows', sf.height, 'mean target', sf['target'].mean(), ' guest row', sf.filter(pl.col('id') == 1261737).rows())
tr = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
print('train_feats_s1 rows', tr.height, 'users', tr['userId'].n_unique(), 'dtype', tr['userId'].dtype)

# audit: value sets per file, the logged-out pseudo-user, and possible duplicate people across train / test
import numpy as np
import polars as pl

STARTS = [0, 19878692, 21111305, 22859862]
pl.Config.set_tbl_rows(40)
for col in ['auth', 'page', 'level', 'method', 'status']:
    a = pl.scan_parquet('train.parquet').group_by(col).len().collect().rename({'len': 'train'})
    b = pl.scan_parquet('test.parquet').group_by(col).len().collect().rename({'len': 'test'})
    print(a.join(b, on=col, how='full', coalesce=True).sort(col))

# pseudo-user 1261737 (test): which sessions do its rows sit in?
te = pl.read_parquet('test.parquet', columns=['userId', 'sessionId', 'auth', 'ts', '__index_level_0__'])
te = te.with_columns(pl.Series('chunk', np.searchsorted(np.array(STARTS), te['__index_level_0__'].to_numpy(), side='right') - 1))
g = te.filter(pl.col('userId') == '1261737')
print('pseudo-user rows', g.height, 'auth', g.group_by('auth').len().sort('auth').rows())
gs = g.select('chunk', 'sessionId').unique()
ts_ = te.filter(pl.col('userId') != '1261737').select('chunk', 'sessionId', 'userId').unique()
tr = pl.read_parquet('train.parquet', columns=['userId', 'sessionId', 'auth', '__index_level_0__'])
tr = tr.with_columns(pl.Series('chunk', np.searchsorted(np.array(STARTS), tr['__index_level_0__'].to_numpy(), side='right') - 1))
print('train auth values', tr.group_by('auth').len().rows(), ' train userId empty?', tr.filter(pl.col('userId') == '').height)
trs = tr.select('chunk', 'sessionId', 'userId').unique()
m1 = gs.join(ts_, on=['chunk', 'sessionId'], how='inner')
m2 = gs.join(trs, on=['chunk', 'sessionId'], how='inner')
print('pseudo-user sessions', gs.height, '| shared with a test user session', m1.select('chunk', 'sessionId').unique().height,
      '| shared with a train user session', m2.select('chunk', 'sessionId').unique().height)
# sessionId shared by two different real users in the same chunk?
both = pl.concat([ts_, trs]).group_by(['chunk', 'sessionId']).agg(pl.col('userId').n_unique().alias('nu'))
print('sessionIds with >1 real user in the same chunk:', both.filter(pl.col('nu') > 1).height)
del tr, te

# duplicate people across files
cols = ['userId', 'firstName', 'lastName', 'gender', 'location', 'registration', 'userAgent']
a = pl.scan_parquet('train.parquet').select(cols).group_by('userId').agg(pl.all().drop_nulls().first()).collect(engine='streaming').with_columns(pl.lit('train').alias('f'))
b = pl.scan_parquet('test.parquet').select(cols).group_by('userId').agg(pl.all().drop_nulls().first()).collect(engine='streaming').with_columns(pl.lit('test').alias('f'))
u = pl.concat([a, b]).filter(pl.col('userId') != '1261737')
for key in [['firstName', 'lastName', 'registration'], ['firstName', 'lastName', 'location'], ['registration']]:
    d = u.group_by(key).agg(pl.len().alias('n'), pl.col('f').n_unique().alias('nf')).filter(pl.col('n') > 1)
    print('duplicate', key, ': groups', d.height, ' spanning train+test', d.filter(pl.col('nf') > 1).height)

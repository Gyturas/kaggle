# audit: row order of the raw files and of example_submission.csv vs labels (train) and our scores (test)
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk', 'churn')
for f in ['train.parquet', 'test.parquet']:
    d = pl.read_parquet(f, columns=['userId', 'ts']).with_row_index('row')
    # users stored as contiguous blocks?
    blocks = (d['userId'] != d['userId'].shift(1)).sum()
    print(f, 'rows', d.height, 'user blocks', blocks, 'users', d['userId'].n_unique())
    fu = d.group_by('userId', maintain_order=True).agg(pl.col('row').first().alias('first_row'), pl.col('ts').min().alias('first_ts'),
                                                       pl.col('ts').max().alias('last_ts'), pl.len().alias('n'))
    fu = fu.with_row_index('pos').join(uc, on='userId', how='left')
    uid = fu['userId'].cast(pl.Int64).to_numpy()
    print('  block order sorted by userId?', (np.diff(uid) > 0).mean(), ' by first ts?', (np.diff(fu['first_ts'].to_numpy()) >= 0).mean())
    print('  spearman(pos, userId)', round(spearmanr(fu['pos'], uid)[0], 4), ' (pos, first_ts)', round(spearmanr(fu['pos'], fu['first_ts'])[0], 4),
          ' (pos, n rows)', round(spearmanr(fu['pos'], fu['n'])[0], 4), ' (pos, chunk)', round(spearmanr(fu['pos'], fu['chunk'])[0], 4))
    if f == 'train.parquet':
        y = fu['churn'].to_numpy().astype(int)
        print('  train: AUC of block position for in-window churn', round(roc_auc_score(y, fu['pos']), 4))
        dec = np.minimum((fu['pos'].to_numpy() * 10) // fu.height, 9)
        print('  churn rate by position decile', [round(y[dec == i].mean(), 3) for i in range(10)])
        print('  AUC of userId for churn', round(roc_auc_score(y, uid), 4))
    fu.write_parquet(f'scratch/s4/audit_order_{f.split(".")[0]}.parquet')

# test: block position vs our scores (test_feats row order)
te = pl.read_parquet('test_feats.parquet', columns=['userId'])
base = np.load('scratch/s3/base_r2blend_te.npy')
l4x = np.load('scratch/s3/latent_lr30_l4x_te.npy')
fo = pl.read_parquet('scratch/s4/audit_order_test.parquet')
t = te.with_row_index('feat_row').join(fo, on='userId', how='left').sort('feat_row')
pos = t['pos'].to_numpy()
print('test_feats rows', te.height, 'matched', (~np.isnan(pos.astype(float))).sum())
print('test_feats row order == test.parquet block order?', np.array_equal(pos, np.arange(len(pos))), ' spearman', round(spearmanr(pos, np.arange(len(pos)))[0], 4))
for nm, s in [('base', base), ('l4x', l4x)]:
    print(nm, 'spearman(block pos, score)', round(spearmanr(pos, s)[0], 4), ' (userId, score)', round(spearmanr(t['userId'].cast(pl.Int64), s)[0], 4))
    dec = np.minimum((pos * 10) // len(pos), 9)
    print('  mean score rank by position decile', [round((np.argsort(np.argsort(s))[dec == i] / len(s)).mean(), 3) for i in range(10)])

# example_submission: order and 0/1 values
ex = pl.read_csv('example_submission.csv').with_row_index('ex_row')
print('example rows', ex.height, 'target mean', ex['target'].mean(), 'values', ex['target'].unique().to_list())
ex = ex.with_columns(pl.col('id').cast(pl.Utf8).alias('userId'))
j = t.join(ex.select('userId', 'ex_row', 'target'), on='userId', how='left').sort('feat_row')
print('ids missing from example', j['ex_row'].null_count(), ' example ids not in test_feats', ex.filter(~pl.col('userId').is_in(te['userId'])).height)
exr = j['ex_row'].to_numpy()
print('example order == test.parquet block order? spearman', round(spearmanr(exr, pos)[0], 4), ' == test_feats order?', round(spearmanr(exr, np.arange(len(exr)))[0], 4))
print('example order vs userId spearman', round(spearmanr(exr, j['userId'].cast(pl.Int64))[0], 4))
tg = j['target'].to_numpy()
for nm, s in [('base', base), ('l4x', l4x)]:
    print(nm, 'AUC of score vs example target', round(roc_auc_score(tg, s), 4), ' spearman(example row, score)', round(spearmanr(exr, s)[0], 4))
    dec = np.minimum((exr * 10) // len(exr), 9)
    print('  mean score rank by example-row decile', [round((np.argsort(np.argsort(s))[dec == i] / len(s)).mean(), 3) for i in range(10)])
print('example target by example-row decile', [round(tg[np.minimum((exr * 10) // len(exr), 9) == i].mean(), 3) for i in range(10)])
ch = j['chunk'].to_numpy()
print('example target mean by chunk', [round(tg[ch == c].mean(), 3) for c in range(4)])
# run test of the 0/1 sequence in file order
seq = ex['target'].to_numpy()
runs = 1 + (np.diff(seq) != 0).sum()
p1 = seq.mean(); n = len(seq)
print('runs', runs, 'expected if random', round(1 + 2 * n * p1 * (1 - p1), 1))
# compare to our submission_final
sf = pl.read_csv('submission_final.csv')
print('submission_final same id order as example?', sf['id'].to_list() == ex['id'].to_list(), ' agreement with example target', (sf['target'].to_numpy() == seq).mean())

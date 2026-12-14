# round 5b, statistical-validity lens, step 1: independent data assembly + sanity checks
# rows = train_feats_s1 rows with cut <= 11-09 (file order) -> oof9 scores; S3-11 population; block per user
# writes scratch/s5/r5b_stat_rows.parquet (S3-11 rows on cuts 10-08..11-09 with score, y, block)
import numpy as np
import polars as pl
from datetime import datetime

full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
print('train_feats_s1 rows', full.height, 'cuts', full['cut'].min(), '..', full['cut'].max(), 'n cuts', full['cut'].n_unique())
keep = (full['cut'] <= datetime(2018, 11, 9)).to_numpy()
# file order check: rows with cut <= 11-09 must be a prefix? (not required; we only need the mask order)
print('rows cut<=11-09:', keep.sum(), '| is prefix:', bool(keep[:keep.sum()].all()))
rows = full.filter(pl.col('cut') <= datetime(2018, 11, 9))
s9 = np.load('scratch/s5/r5_s3m_blend_b11_lgbym11_ns_oof9.npy')
print('oof9 len', len(s9), 'nan', np.isnan(s9).sum())
assert len(s9) == rows.height
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet')
print('labels rows', lab.height, lab.columns)
assert lab.height == full.height
lab9 = lab.filter(pl.col('cut') <= datetime(2018, 11, 9))
assert (lab9['userId'] == rows['userId']).all() and (lab9['cut'] == rows['cut']).all()
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet')
print('chunk file', uc.height, uc.columns, uc.dtypes, uc['chunk'].value_counts().sort('chunk').to_dicts())
d = rows.hstack(lab9.select('y11', 'a11', 'y10', 'a10')).with_columns(pl.Series('s', s9))
d = d.join(uc.select(pl.col('userId').cast(pl.String), pl.col('chunk').cast(pl.Int64).alias('blk')), on='userId', how='left', maintain_order='left')
print('missing block', d['blk'].null_count())
d = d.with_row_index('r')
pop = d.filter(pl.col('y11').is_not_null() & ((pl.col('y11') == 1) | ((pl.col('a11') == 1) & (pl.col('y11') == 0))))
print('S3-11 rows', pop.height)
g = pop.group_by('cut', 'blk').agg(n=pl.len(), pos=pl.col('y11').sum()).sort('cut', 'blk')
w = g.with_columns(r=(pl.col('pos') / pl.col('n')).round(3)).pivot(on='blk', index='cut', values=['n', 'r'])
with pl.Config(tbl_rows=40, tbl_cols=12):
    print(w)
pop.write_parquet('scratch/s5/r5b_stat_rows.parquet')

# test side: block counts, final file shares, candidate shares, consistency with the te scores
te = pl.read_parquet('test_feats.parquet', columns=['userId'])
st = np.load('scratch/s3/audit_blend_lr7_lgb3_te.npy')
print('test_feats rows', te.height, 'te scores', len(st))
te = te.with_columns(pl.Series('s', st)).join(uc.select(pl.col('userId').cast(pl.String), pl.col('chunk').cast(pl.Int64).alias('blk')), on='userId', how='left', maintain_order='left')
print('test blocks', te['blk'].value_counts().sort('blk').to_dicts(), 'missing', te['blk'].null_count())
f = pl.read_csv('submission_final.csv').rename({'target': 'cur'})
c = pl.read_csv('scratch/r5_candidate_blockshares.csv').rename({'target': 'cand'})
t = te.with_columns(pl.col('userId').cast(pl.Int64).alias('id')).join(f, on='id', how='left').join(c, on='id', how='left')
print('ids missing cur/cand', t['cur'].null_count(), t['cand'].null_count(), '| guest rows in files', f.filter(pl.col('id') == 1261737).to_dicts(), c.filter(pl.col('id') == 1261737).to_dicts())
print('file id sets equal', set(f['id'].to_list()) == set(c['id'].to_list()), len(f), len(c))
for b in range(4):
    tb = t.filter(pl.col('blk') == b)
    o = tb.sort('s', descending=True)
    k1, k2 = int(o['cur'].sum()), int(o['cand'].sum())
    topk_cur = bool((o['cur'].head(k1) == 1).all()) and (k1 == 0 or True)
    topk_cand = bool((o['cand'].head(k2) == 1).all())
    print(f'block {b}: n {tb.height} cur {k1} ({k1 / tb.height:.4f}) cand {k2} ({k2 / tb.height:.4f}) | cur is top-k by te score {topk_cur} | cand top-k {topk_cand} | changed {int((tb["cur"] != tb["cand"]).sum())}')
print('total cur', int(t['cur'].sum()), 'cand', int(t['cand'].sum()), 'changed', int((t['cur'] != t['cand']).sum()))
# global rule check: cur == top 38% globally?
o = t.sort('s', descending=True)
k = int(o['cur'].sum())
print('cur equals global top-k by te score:', bool((o['cur'].head(k) == 1).all()), k, k / t.height)
t.select('userId', 'blk', 's', 'cur', 'cand').write_parquet('scratch/s5/r5b_stat_test.parquet')

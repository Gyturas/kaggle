# review of the audit agent: the chunk was attached with polars left joins (row order not guaranteed in every polars
# version). Check that the joined chunk is aligned with the rows, against a plain dict lookup, for train and test,
# and that the saved test scores really move with the dict-based chunk.
import numpy as np
import polars as pl
import s3kit

print('polars', pl.__version__)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
mp = dict(zip(uc['userId'].to_list(), uc['chunk'].to_list()))
tr, te, _ = s3kit.load(feats=['paid'])
for name, d in [('train rows', tr), ('test rows', te)]:
    j = d.select('userId').join(uc, on='userId', how='left')
    same_ids = (j['userId'] == d['userId']).all()
    by_dict = np.array([mp[u] for u in d['userId'].to_list()])
    print(f'{name}: n {d.height} | join keeps row order: {same_ids} | joined chunk == dict chunk: {np.array_equal(j["chunk"].to_numpy(), by_dict)}')
meta = pl.read_parquet('scratch/s3/models_meta.parquet', columns=['userId'])
j = meta.join(uc, on='userId', how='left')
print('models_meta rows: join keeps order', (j['userId'] == meta['userId']).all(),
      '| chunk == dict', np.array_equal(j['chunk'].to_numpy(), np.array([mp[u] for u in meta['userId'].to_list()])))

# do the saved test scores move with the (dict) chunk? LR top-30 + chunk minus LR top-30 alone, by chunk
cht = np.array([mp[u] for u in te['userId'].to_list()])
d = np.load('scratch/s3/audit_lr30_ch_te.npy') - np.load('scratch/s3/audit_lr30_base_te.npy')
print('test: (LR+chunk) - (LR) logit, mean / sd by chunk:', [(round(d[cht == c].mean(), 3), round(d[cht == c].std(), 3)) for c in range(4)])
print('   R^2 of that difference explained by the chunk:', round(1 - sum(((d[cht == c] - d[cht == c].mean()) ** 2).sum() for c in range(4)) / ((d - d.mean()) ** 2).sum(), 3))
ch = np.array([mp[u] for u in tr['userId'].to_list()])
do = np.load('scratch/s3/audit_lr30_ch_oof.npy') - np.load('scratch/s3/audit_lr30_base_oof.npy')
print('train OOF: same difference by chunk:', [(round(do[ch == c].mean(), 3), round(do[ch == c].std(), 3)) for c in range(4)])

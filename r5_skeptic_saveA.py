# save the faithful file-A OOF with the real file-A test scores (old_submissions/submission_raw.csv, whose top 50% is file A)
import numpy as np
import polars as pl
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
oof = np.load('scratch/s5/oofA_faithful.npy')
raw = pl.read_csv('old_submissions/submission_raw.csv')
t = te.select(pl.col('userId').cast(pl.Int64).alias('id')).join(raw, on='id', how='left')
assert t['target'].null_count() == 0 and t.height == te.height
m = k.report(oof, 'r5_skeptic_fileA (faithful file-A OOF)')
s3kit.save('r5_skeptic_fileA', oof, t['target'].to_numpy(), m)

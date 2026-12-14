# review of the audit agent: how far does adding the chunk move users (logit of LR+chunk minus LR), by cut and chunk?
# if the move shrinks with longer histories, the chunk adds less at 11-20 (test) than on the eval cuts
import numpy as np
import polars as pl
import s3kit

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
d = np.load('scratch/s3/audit_lr30_ch_oof.npy') - np.load('scratch/s3/audit_lr30_base_oof.npy')
dt = np.load('scratch/s3/audit_lr30_ch_te.npy') - np.load('scratch/s3/audit_lr30_base_te.npy')
cuts = np.unique(k.cut)
print('mean logit shift by chunk 0/1/2/3 (chunk 1 minus chunk 3 = spread)')
for c in cuts[::3].tolist() + [cuts[-1]]:
    m = k.cut == c
    s = [d[m & (ch == g)].mean() for g in range(4)]
    print(f'  {str(c)[:10]}  {np.round(s, 3)}  spread {s[1] - s[3]:.3f}')
s = [dt[cht == g].mean() for g in range(4)]
print(f'  TEST 11-20  {np.round(s, 3)}  spread {s[1] - s[3]:.3f}')

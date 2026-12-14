# review of the audit agent: row alignment of the tables mixed in r4_audit_either2.py / r4_audit_lgb.py
# (models_meta / models_X / models_Xt vs train_feats_s1 / test_feats, and the latent feature files)
import numpy as np
import polars as pl
import s3kit

tr, te, _ = s3kit.load(feats=['paid', 'sess_per_day'])
meta = pl.read_parquet('scratch/s3/models_meta.parquet', columns=['userId', 'cut']).filter(pl.col('cut') <= s3kit.LAST)
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut']).filter(pl.col('cut') <= s3kit.LAST)
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'])
print('meta(h) == load rows:', meta.height == tr.height and (meta['userId'] == tr['userId']).all() and (meta['cut'] == tr['cut']).all())
print('latent_feats_train(h) == load rows:', lt.height == tr.height and (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all())
print('latent_feats_test == test_feats rows:', (lte['userId'] == te['userId']).all())
cols = pl.read_parquet('scratch/s3/models_cols.parquet')['col'].to_list()
X = np.load('scratch/s3/models_X.npy', mmap_mode='r')
Xt = np.load('scratch/s3/models_Xt.npy', mmap_mode='r')
full = pl.read_parquet('scratch/s3/models_meta.parquet', columns=['cut'])['cut'].to_numpy()
h = np.where(full <= np.datetime64(s3kit.LAST))[0]
for f in ['paid', 'sess_per_day']:
    i = cols.index(f)
    a = np.asarray(X[h, i], dtype=np.float64)
    b = tr[f].cast(pl.Float64).to_numpy()
    print(f'models_X[{f}] == load rows: {np.allclose(a, b, equal_nan=True, rtol=1e-5, atol=1e-5)} | models_Xt[{f}] == test_feats: '
          f'{np.allclose(np.asarray(Xt[:, i], dtype=np.float64), te[f].cast(pl.Float64).to_numpy(), equal_nan=True, rtol=1e-5, atol=1e-5)}')

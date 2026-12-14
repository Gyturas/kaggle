# audit: how much does the chunk (organisers' row block = simulation run) tell about churn on the eval cuts?
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
import s3kit

uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
tr, te, _ = s3kit.load(feats=['paid', 'sess_per_day'])
k = s3kit.Kit(tr)
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
assert not np.isnan(ch.astype(float)).any()
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut', 'pp_l4_1', 'pp_l4_2', 'pp_l4_3']).filter(pl.col('cut') <= s3kit.LAST)
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId', 'pp_l4_1', 'pp_l4_2', 'pp_l4_3'])
P = lt.select('pp_l4_1', 'pp_l4_2', 'pp_l4_3').to_numpy()
P = np.column_stack([1 - P.sum(1), P])
Pt = lte.select('pp_l4_1', 'pp_l4_2', 'pp_l4_3').to_numpy()
Pt = np.column_stack([1 - Pt.sum(1), Pt])

ev = k.ev
print('== chunk vs argmax latent class (eval cuts, all rows) ==')
print(pl.DataFrame({'chunk': ch[ev], 'cls': P[ev].argmax(1)}).group_by(['chunk', 'cls']).len().pivot(on='cls', index='chunk', values='len').sort('chunk'))
print('== test: chunk vs argmax class ==')
print(pl.DataFrame({'chunk': cht, 'cls': Pt.argmax(1)}).group_by(['chunk', 'cls']).len().pivot(on='cls', index='chunk', values='len').sort('chunk'))
print('== mean posterior of each class by chunk (eval rows) ==')
for c in range(4):
    print(c, np.round(P[ev & (ch == c)].mean(0), 3), ' test', np.round(Pt[cht == c].mean(0), 3), ' n test', (cht == c).sum())

for pop in ('S1', 'S3'):
    m = ev & k.pop(pop)
    print(f'== {pop}: y14 rate by chunk on eval cuts ==')
    for c in range(4):
        mm = m & (ch == c)
        print(c, 'rows', mm.sum(), 'y14', round(np.nanmean(k.y14[mm]), 4))
    # chunk alone as a score: train-fold churn rate of the chunk
    sc = np.zeros(k.n)
    for f in range(5):
        a, b = (k.fo != f) & m, k.fo == f
        rate = np.array([np.nanmean(k.y14[a & (ch == c)]) for c in range(4)])
        sc[b] = rate[ch[b]]
    print(pop, 'AUC of chunk alone', round(k.auc(sc, pop), 4))

# residual: does chunk add to the base blend and to the l4x model? (logit offset + chunk dummies, fold-wise)
from sklearn.linear_model import LogisticRegression
for name in ['base_r2blend', 'latent_lr30_l4x']:
    oof = np.load(f'scratch/s3/{name}_oof.npy')
    z = np.log(np.clip(oof, 1e-6, 1 - 1e-6) / (1 - np.clip(oof, 1e-6, 1 - 1e-6))) if oof.max() <= 1 else oof
    D = np.column_stack([z] + [(ch == c).astype(float) for c in (1, 2, 3)])
    new = np.zeros(k.n)
    ok = ~np.isnan(k.y14)
    for f in range(5):
        a, b = (k.fo != f) & ok, k.fo == f
        lr = LogisticRegression(C=100, max_iter=2000).fit(D[a], k.y14[a])
        new[b] = lr.decision_function(D[b])
    print(name, 'coefs (last fold)', np.round(lr.coef_, 3))
    k.report(oof, name)
    k.report(new, name + ' + chunk dummies')
    # within-chunk AUC of the model
    m = ev & k.s3
    for c in range(4):
        mm = m & (ch == c)
        print('  chunk', c, 'S3 AUC within chunk', round(roc_auc_score(k.y14[mm], oof[mm]), 4), 'n', mm.sum())

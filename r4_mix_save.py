import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from r4_mix_lib import *

# Final feature file of the mix agent: the K=4 joint mixture on the 28 level-split page counts + sessionId-band
# bins (r4_mix_sid_run.py, spec q), fitted at 11-20 on the train users (unsupervised, like l4).
# Writes scratch/s4/mix_feats_{train,test}.parquet (keys userId, cut; all 37 cuts + test):
#   pp_mixsid_{1,2,3}, llr_mixsid_{1,2,3}, pp_mixsidxp_{1,2,3}  (classes 1..3 = happy, angry, ad-heavy runs)
#   mixsid_lq = mean log(sessionId / largest sessionId of that day) over the sessions before the cut
# plus sanity checks: same fit as the evaluated model, per-cut gains, test class shares.
Q = np.load('scratch/s4/mix_counts_sid.npz')
qc = list(Q['cols'])
NQ = sum(c.startswith('q') for c in qc)
share = Q['O20'][:, :NQ].astype(np.float64).sum(0)
share = share / share.sum()


def qdims(Oq):
    Oq = Oq.astype(np.float64)[:, :NQ]
    return Oq, Oq.sum(1, keepdims=True) * share[None, :]


o20, e20 = qdims(Q['O20'])
A20, B20 = np.hstack([O20, o20]), np.hstack([E20, e20])
pi, r, L = em(A20, B20, 4)
st = (np.array(L4['pi']), np.hstack([np.array(L4['r']), np.ones((4, NQ))]))
pi2, r2, L2 = em(A20, B20, 4, init=st)
if L2 > L:
    pi, r = pi2, r2
p = align(r, np.array(L4['r']))
pi, r = pi[p], r[p]
ref = np.load('scratch/s4/mixsidk4_params.npz')
print('max |diff| vs evaluated fit: pi %.2e r %.2e' % (np.abs(pi - ref['pi']).max(), np.abs(r - ref['r']).max()))

oa, ea = qdims(Q['O'])
ot, et = qdims(Q['O_te'])
F, fn = feats_from(logpost(np.hstack([O_all, oa]), np.hstack([E_all, ea]), pi, r), paid_all, 'mixsid')
Ft, _ = feats_from(logpost(np.hstack([O_te, ot]), np.hstack([E_te, et]), pi, r), paid_te, 'mixsid')
iq, ins = qc.index('lq_sum'), qc.index('ns')
lq = Q['O'][:, iq] / np.maximum(Q['O'][:, ins], 1)
lq_te = Q['O_te'][:, iq] / np.maximum(Q['O_te'][:, ins], 1)

keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
out = keys.with_columns([pl.Series(n, F[:, j].astype(np.float32)) for j, n in enumerate(fn)] + [pl.Series('mixsid_lq', lq.astype(np.float32))])
out.write_parquet('scratch/s4/mix_feats_train.parquet')
kt = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut'])
outt = kt.with_columns([pl.Series(n, Ft[:, j].astype(np.float32)) for j, n in enumerate(fn)] + [pl.Series('mixsid_lq', lq_te.astype(np.float32))])
outt.write_parquet('scratch/s4/mix_feats_test.parquet')
print('saved', out.shape, outt.shape, 'nulls', out.null_count().sum_horizontal().item(), outt.null_count().sum_horizontal().item())

# class shares: train users alive at a few cuts vs the test users
for c in ['2018-10-31', '2018-11-06', '2018-11-13']:
    m = cut_all == np.datetime64(c)
    print(c, 'mean pp (happy, angry, adheavy) %s | sharp share %.3f' % (F[m][:, [0, 3, 6]].mean(0).round(3),
          np.mean(np.max(np.column_stack([1 - F[m][:, [0, 3, 6]].sum(1), F[m][:, [0, 3, 6]]]), 1) > 0.9)))
print('test       mean pp (happy, angry, adheavy) %s | sharp share %.3f' % (Ft[:, [0, 3, 6]].mean(0).round(3),
      np.mean(np.max(np.column_stack([1 - Ft[:, [0, 3, 6]].sum(1), Ft[:, [0, 3, 6]]]), 1) > 0.9)))

# per-cut AUC S3 of the saved OOF against l4x
new = np.load('scratch/s3/mixsidk4_oof.npy')
m3 = k.ev & k.s3
print('per eval cut AUC S3 new - l4x:', [round(roc_auc_score(k.y14[m3 & (k.cut == c)], new[m3 & (k.cut == c)])
                                         - roc_auc_score(k.y14[m3 & (k.cut == c)], ref_oof[m3 & (k.cut == c)]), 4) for c in k.ev_cuts])
for f in range(5):
    mf = m3 & (k.fo == f)
    print('fold', f, 'AUC S3 new - l4x (mean over cuts) %+.4f' % np.mean(
        [roc_auc_score(k.y14[mf & (k.cut == c)], new[mf & (k.cut == c)]) - roc_auc_score(k.y14[mf & (k.cut == c)], ref_oof[mf & (k.cut == c)]) for c in k.ev_cuts]))

# LR with the within-band position as one more feature
Fh = np.column_stack([F[h], lq[h]])
Fte = np.column_stack([Ft, lq_te])
oof, pt, met = lr_cv(lambda f: (Fh, Fte), fn + ['mixsid_lq'], 'lr30 + mixsid + lq')
boot(oof, label='vs l4x')
boot(oof, ref=new, label='vs mixsidk4')
s3kit.save('mixsidlq', oof, pt, met)

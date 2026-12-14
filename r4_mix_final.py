import numpy as np
import polars as pl
from datetime import datetime, timedelta
from r4_mix_lib import *

# Final step of the mix agent:
#  1. refit the best mixture (pages + sessionId bands in 7 weekly periods, K=4, r4_mix_sid3_build.py) at 11-20,
#     add its features to scratch/s4/mix_feats_{train,test}.parquet: pp_mixsid3_{1,2,3}, llr_..., pp_mixsid3xp_...
#  2. bootstrap mixsid3k4 against mixsidk4 and l4x
#  3. leakage check: the static-band model (mix_counts_sid.npz) fitted on events before 10-31 only
#  4. LR with C = 0.03 on top-30 + the sid3 group


def qd(Oq, share, nq):
    Oq = Oq.astype(np.float64)[:, :nq]
    return Oq, Oq.sum(1, keepdims=True) * share[None, :]


def fit(A, B, nq):
    pi, r, L = em(A, B, 4)
    st = (np.array(L4['pi']), np.hstack([np.array(L4['r']), np.ones((4, nq))]))
    pi2, r2, L2 = em(A, B, 4, init=st)
    if L2 > L:
        pi, r = pi2, r2
    p = align(r, np.array(L4['r']))
    return pi[p], r[p]


# ---- 1. sid3 features for all rows
Q = np.load('scratch/s4/mix_counts_sid3.npz')
nq = sum(c.startswith('q') for c in Q['cols'])
share = Q['O20'][:, :nq].astype(np.float64).sum(0)
share /= share.sum()
o20, e20 = qd(Q['O20'], share, nq)
pi, r = fit(np.hstack([O20, o20]), np.hstack([E20, e20]), nq)
ref = np.load('scratch/s4/mixsid3k4_params.npz')
print('max |diff| vs evaluated sid3 fit: pi %.2e r %.2e' % (np.abs(pi - ref['pi']).max(), np.abs(r - ref['r']).max()))
oa, ea = qd(Q['O'], share, nq)
ot, et = qd(Q['O_te'], share, nq)
F, fn = feats_from(logpost(np.hstack([O_all, oa]), np.hstack([E_all, ea]), pi, r), paid_all, 'mixsid3')
Ft, _ = feats_from(logpost(np.hstack([O_te, ot]), np.hstack([E_te, et]), pi, r), paid_te, 'mixsid3')
for part, X in [('train', F), ('test', Ft)]:
    a = pl.read_parquet(f'scratch/s4/mix_feats_{part}.parquet')
    a = a.select([c for c in a.columns if not c.startswith(('pp_mixsid3', 'llr_mixsid3'))])     # rerun-safe
    a = a.with_columns([pl.Series(n, X[:, j].astype(np.float32)) for j, n in enumerate(fn)])
    a.write_parquet(f'scratch/s4/mix_feats_{part}.parquet')
    print(part, a.shape, a.columns)
print('test mean pp (happy, angry, adheavy)', Ft[:, [0, 3, 6]].mean(0).round(3))

# ---- 2. bootstrap
s3 = np.load('scratch/s3/mixsid3k4_oof.npy')
s1 = np.load('scratch/s3/mixsidk4_oof.npy')
boot(s3, ref=s1, label='sid3 vs sid')
boot(s3, label='sid3 vs l4x')
k.report(s3, 'mixsid3k4 (saved OOF)')

# ---- 3. leakage check: static-band model fitted on events before 10-31 only
import feats
cc = ['userId', 'date'] + [f'c_{p}' for p in feats.pnames] + [f'cp_{p}' for p in feats.pnames]
F0 = datetime(2018, 10, 31)
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=cc).filter(pl.col('date') < F0.date())
agg = []
for p in feats.pnames:
    agg += [pl.col('c_' + p).sum().alias(f'o_{p}'), pl.col('cp_' + p).sum().alias(f'op_{p}')]
c0 = day.group_by('userId').agg(agg).sort('userId')
spe = c0['op_song'].to_numpy().astype(float)
sfe = c0['o_song'].to_numpy().astype(float) - spe
Oe = np.column_stack([c0[f'op_{n[:-2]}'].to_numpy() if n.endswith('_p') else c0[f'o_{n[:-2]}'].to_numpy() - c0[f'op_{n[:-2]}'].to_numpy()
                      for n in names]).astype(float)
Ee = E_of(spe, sfe)
Qs = np.load('scratch/s4/mix_counts_sid.npz')
nqs = sum(c.startswith('q') for c in Qs['cols'])
# q-bin counts before 10-31 for the same users: rows of the 10-31 cut hold exactly the counts before 10-31
m31 = cut_all == np.datetime64(F0)
u31 = uid_all[m31]
pos = {u: i for i, u in enumerate(u31)}
ue = c0['userId'].cast(pl.Int64).to_numpy()
keep = np.array([u in pos for u in ue])
Oq = Qs['O'][m31][[pos[u] for u in ue[keep]]]
shs = Qs['O20'][:, :nqs].astype(np.float64).sum(0)
shs /= shs.sum()
oq, eq = qd(Oq, shs, nqs)
pe, re_ = fit(np.hstack([Oe[keep], oq]), np.hstack([Ee[keep], eq]), nqs)
print('early fit (events before 10-31, users alive at 10-31): pi', pe.round(3))
oa, ea = qd(Qs['O'], shs, nqs)
Fe, fne = feats_from(logpost(np.hstack([O_all[h], oa[h]]), np.hstack([E_all[h], ea[h]]), pe, re_), paid_all[h], 'mixsidE')
ot, et = qd(Qs['O_te'], shs, nqs)
Fet, _ = feats_from(logpost(np.hstack([O_te, ot]), np.hstack([E_te, et]), pe, re_), paid_te, 'mixsidE')
oofe, pte, mete = lr_cv(lambda f: (Fe, Fet), fne, 'lr30 + static-band model fitted before 10-31')
boot(oofe, ref=s1, label='early fit vs 11-20 fit (sid)')

# ---- 4. C = 0.03
Fh = F[h]
oofc, ptc, metc = lr_cv(lambda f: (Fh, Ft), fn, 'lr30 + mixsid3, C=0.03', C=0.03)
boot(oofc, ref=s3, label='C=0.03 vs C=0.01')
s3kit.save('mixsid3k4_C0.03', oofc, ptc, metc)

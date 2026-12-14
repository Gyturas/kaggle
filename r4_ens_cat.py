import sys, time
from catboost import CatBoostClassifier
from r4_ens_common import *

# CatBoost with the round-2 settings (depth 6, 800 iterations, lr 0.05, l2 10) on the top-60 + l4x,
# label ym14 on all alive rows. usage: r4_ens_cat.py [every]  (every=2: train on every 2nd cut, half the time)
t0 = time.time()
every = int(sys.argv[1]) if len(sys.argv) > 1 else 1
names = rank[:60] + L4X
F, Ft = matrix(names)
day = ((cut - cut.min()) // np.timedelta64(1, 'D')).astype(int)
rows = ROWS['m_s1'] & (day % every == 0)
oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Ft))
for f in range(5):
    a = np.where((fo != f) & rows)[0]
    b = fo[hidx] == f
    m = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, verbose=0, thread_count=2,
                           random_seed=0, allow_writing_files=False)
    m.fit(F[a], ym14[a])
    oof[b] = m.predict_proba(F[hidx[b]])[:, 1]
    pt += m.predict_proba(Ft)[:, 1] / 5
    print('fold', f, round(time.time() - t0), 's', flush=True)
tag = 'ens_cat_m_s1'
r = show(oof, tag + ('' if every == 1 else f' (every {every}th cut)'))
s3kit.save(tag, oof, pt, r)

import sys, time
import lightgbm as lgb
from r4_ens_common import *

# LightGBM with the round-2 params + the l4 latent features, label ym14 on all 37 cuts.
# Trees do not need both pp_l4 and llr_l4 (same order), so llr_l4 + pp_l4 x paid are added.
# usage: r4_ens_lgb.py base|big all|r60 [rows: m_s1 (default) | m_s3] [every: train on every n-th cut, default 1]
t0 = time.time()
setups = {
    'base': (dict(BASE, seed=0), [300]),                                                          # round-2 'lgb'
    'big': (dict(BASE, num_leaves=31, learning_rate=0.02, min_child_samples=500, seed=0), [500, 700]),  # round-2 'lgb31'
}
name, fs = sys.argv[1], sys.argv[2]
rs = sys.argv[3] if len(sys.argv) > 3 else 'm_s1'
every = int(sys.argv[4]) if len(sys.argv) > 4 else 1
params, rl = setups[name]
lat = ['llr_l4_1', 'llr_l4_2', 'llr_l4_3', 'pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
names = (cols if fs == 'all' else rank[:60]) + lat
F, Ft = matrix(names)
y, rows = LABEL[rs], ROWS[rs]
day = ((cut - cut.min()) // np.timedelta64(1, 'D')).astype(int)
rows = rows & (day % every == 0)
ri = np.where(rows)[0]
full = lgb.Dataset(F if rows.all() else F[ri], y[ri], free_raw_data=True).construct()   # binned once, folds are subsets
print('dataset built', len(names), 'features', round(time.time() - t0), 's', flush=True)
out = {r: (np.full(len(hidx), np.nan), np.zeros(len(Ft))) for r in rl}
for f in range(5):
    m = lgb.train(params, full.subset(np.where(fo[ri] != f)[0]), max(rl))
    b = fo[hidx] == f
    for r in rl:
        out[r][0][b] = m.predict(F[hidx[b]], num_iteration=r)
        out[r][1][:] += m.predict(Ft, num_iteration=r) / 5
    print('fold', f, round(time.time() - t0), 's', flush=True)
for r, (oof, pt) in out.items():
    tag = f'ens_lgb{name}{fs}{r}_{rs}' + ('' if every == 1 else f'_e{every}')
    res = show(oof, tag)
    s3kit.save(tag, oof, pt, res)

import numpy as np
import polars as pl
from scipy.stats import rankdata
import s3kit

# review of the 'ens' claim, part 4:
#  a) are the l4 latent classes the eventsim chunks? (argmax class vs the audit agent's user -> chunk map)
#  b) late eval cuts (11-04..11-06) for the 50/50 blend ens + base, against r3best and base (user bootstrap)
#  c) how many test labels change between the candidates at q = .37 / .40
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
chmap = pl.read_parquet('scratch/s4/audit_user_chunk.parquet', columns=['userId', 'chunk'])
PP = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3']
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + PP)
lt = lt.filter(pl.col('cut') == pl.datetime(2018, 11, 6)).join(chmap, on='userId', how='left')
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + PP).join(chmap, on='userId', how='left')
for name, d in (('train rows at cut 11-06', lt), ('test users at 11-20', lte)):
    p = d.select(PP).to_numpy()
    cls = np.argmax(np.column_stack([1 - p.sum(1), p]), 1)
    tab = np.zeros((4, 4), int)
    np.add.at(tab, (cls, d['chunk'].to_numpy()), 1)
    print(f'== a) {name}: rows = l4 class (0 normal, 1..3), columns = chunk 0..3')
    print(tab, '| share of users whose class matches the most common chunk of that class: %.3f' % (tab.max(1).sum() / tab.sum()))

# ---- b)
uid = meta['userId'].cast(pl.Int64).to_numpy()
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
T = lambda n: np.load(f'scratch/s3/{n}_te.npy')
base = k.rk(L('base_r2blend'))
ens = k.rk(L('ens_blend'))
S = {'base': base, 'r3best': 0.5 * k.rk(L('latent_lr30_l4x')) + 0.5 * base, 'ens': ens, 'ens+base': 0.5 * ens + 0.5 * base}
users, ui = np.unique(uid, return_inverse=True)
y = k.y14
prep = {}
for n, s in S.items():
    for pop, mm in (('S3', k.s3), ('S1', ~np.isnan(y))):
        for c in k.ev_cuts:
            ii = np.where(mm & (k.cut == c))[0]
            _, inv = np.unique(s[ii], return_inverse=True)
            prep[(n, pop, c)] = (ii, inv, inv.max() + 1)


def wauc(n, pop, c, w):
    ii, inv, ng = prep[(n, pop, c)]
    pos = np.bincount(inv, weights=w[ii] * y[ii], minlength=ng)
    neg = np.bincount(inv, weights=w[ii] * (1 - y[ii]), minlength=ng)
    return (pos * (np.cumsum(neg) - 0.5 * neg)).sum() / (pos.sum() * neg.sum())


def per_cut(w):
    return {(n, pop): np.array([wauc(n, pop, c, w) for c in k.ev_cuts]) for n in S for pop in ('S3', 'S1')}


full = per_cut(np.ones(k.n))
rng = np.random.default_rng(11)
reps = [per_cut(np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float)[ui]) for _ in range(500)]
print('\n== b) AUC gain on the late eval cuts 11-04..11-06 and change late minus early (10-31..11-03), 500 user-bootstrap reps')
for a, r in (('ens+base', 'base'), ('ens+base', 'r3best'), ('ens', 'ens+base')):
    for pop in ('S3', 'S1'):
        g = lambda R: (R[(a, pop)] - R[(r, pop)])
        late = np.array([g(R)[4:].mean() for R in reps])
        chg = np.array([g(R)[4:].mean() - g(R)[:4].mean() for R in reps])
        print(f'{a}-{r} {pop}: per cut {np.round(g(full), 4)} | late {g(full)[4:].mean():+.4f} [{np.percentile(late, 2.5):+.4f}, '
              f'{np.percentile(late, 97.5):+.4f}] | late-early {g(full)[4:].mean() - g(full)[:4].mean():+.4f} '
              f'[{np.percentile(chg, 2.5):+.4f}, {np.percentile(chg, 97.5):+.4f}]')

# ---- c)
NT = 2903
rt = lambda n: rankdata(T(n)) / NT
TS = {'base': rt('base_r2blend'), 'ens': rt('ens_blend')}
TS['r3best'] = 0.5 * rt('latent_lr30_l4x') + 0.5 * TS['base']
TS['ens+base'] = 0.5 * TS['ens'] + 0.5 * TS['base']
print('\n== c) test users labelled differently (top q sets), q = .37 / .40')
for q in (0.37, 0.40):
    nq = int(round(q * NT))
    top = {n: set(np.argsort(-s, kind='stable')[:nq]) for n, s in TS.items()}
    print(f'q {q:.2f} ({nq} ones): ' + ' | '.join(f'{a} vs {b} {2 * len(top[a] - top[b])}' for a, b in
                                                 (('ens', 'base'), ('ens', 'r3best'), ('ens', 'ens+base'), ('r3best', 'base'))))

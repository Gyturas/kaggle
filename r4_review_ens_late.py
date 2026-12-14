import numpy as np
import polars as pl
from datetime import datetime
from sklearn.metrics import roc_auc_score
import s3kit

# review of the 'ens' claim, part 3: the gain is not flat over the cuts (r4_review_ens_trend.py).
#  a) where does it come from: AUC inside each eventsim chunk (user -> chunk map of the audit agent) vs overall
#  b) user bootstrap of the gain on the last eval cuts 11-04..11-06 (closest to the test cut 11-20)
#  c) eval rows reweighted to the test distribution of song_all (test users have ~50 days of history)
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
uid = meta['userId'].cast(pl.Int64).to_numpy()
ch = meta.select('userId').join(pl.read_parquet('scratch/s4/audit_user_chunk.parquet', columns=['userId', 'chunk']),
                                on='userId', how='left')['chunk'].to_numpy()
assert not np.isnan(ch.astype(float)).any()
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
base = k.rk(L('base_r2blend'))
S = {'base': base, 'r3best': 0.5 * k.rk(L('latent_lr30_l4x')) + 0.5 * base, 'ens': k.rk(L('ens_blend'))}
y, s3 = k.y14, k.s3
cuts = np.unique(k.cut)

print('== a) S3 rows per cut: churn rate by chunk, AUC gain overall and inside chunk 0 / between chunks')
print('cut        churn% ch0  ch1  ch2  ch3 | share ch1 of pos | ens-base all  in ch0 | ens-r3 all  in ch0 | AUC of chunk id alone')
for c in cuts[cuts >= np.datetime64(datetime(2018, 10, 17))]:
    m = s3 & (k.cut == c)
    rates = [y[m & (ch == j)].mean() * 100 for j in range(4)]
    a = {n: roc_auc_score(y[m], s[m]) for n, s in S.items()}
    m0 = m & (ch == 0)
    a0 = {n: roc_auc_score(y[m0], s[m0]) for n, s in S.items()}
    # how well the chunk alone ranks (chunk churn rate on this cut as the score; an upper bound of what it can add)
    cr = np.array([y[m & (ch == j)].mean() for j in range(4)])[ch[m].astype(int)]
    print(f'{str(c)[:10]}  {rates[0]:4.1f} {rates[1]:4.1f} {rates[2]:4.1f} {rates[3]:4.1f} | {np.mean(ch[m & (y == 1)] == 1):.3f}            | '
          f'{a["ens"] - a["base"]:+.4f}  {a0["ens"] - a0["base"]:+.4f} | {a["ens"] - a["r3best"]:+.4f}  {a0["ens"] - a0["r3best"]:+.4f} | {roc_auc_score(y[m], cr):.4f}')

# chunk mix: test users vs alive (S1) train rows at the eval cuts
te_ch = pl.read_parquet('test_feats.parquet', columns=['userId']).join(
    pl.read_parquet('scratch/s4/audit_user_chunk.parquet', columns=['userId', 'chunk']), on='userId', how='left')['chunk'].to_numpy()
m1 = k.ev & ~np.isnan(y)
print('\nchunk shares: test users', np.round(np.bincount(te_ch, minlength=4) / len(te_ch), 3),
      '| alive train rows at the eval cuts', np.round(np.bincount(ch[m1].astype(int), minlength=4) / m1.sum(), 3),
      '| at 11-06', np.round(np.bincount(ch[m1 & (k.cut == cuts[-1])].astype(int), minlength=4) / (m1 & (k.cut == cuts[-1])).sum(), 3))

# ---- b) bootstrap of the gain on groups of cuts
users, ui = np.unique(uid, return_inverse=True)
groups = {'eval 10-31..11-06': k.ev_cuts, 'early eval 10-31..11-03': k.ev_cuts[:4], 'late eval 11-04..11-06': k.ev_cuts[4:]}
prep = {}
for n, s in S.items():
    for pop, mm in (('S3', s3), ('S1', ~np.isnan(y))):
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
rng = np.random.default_rng(7)
B = 500
reps = [per_cut(np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float)[ui]) for _ in range(B)]
print(f'\n== b) user bootstrap ({B} reps) of AUC gains on groups of eval cuts: full-sample [2.5%, 97.5%] P(<=0)')
for a, r in (('ens', 'base'), ('ens', 'r3best'), ('r3best', 'base')):
    for pop in ('S3', 'S1'):
        line = []
        for g, gc in groups.items():
            j = np.isin(k.ev_cuts, gc)
            d0 = (full[(a, pop)] - full[(r, pop)])[j].mean()
            d = np.array([(R[(a, pop)] - R[(r, pop)])[j].mean() for R in reps])
            line.append(f'{g}: {d0:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] P {np.mean(d <= 0):.2f}')
        # change of the gain from the first 4 to the last 3 eval cuts
        dd = np.array([(R[(a, pop)] - R[(r, pop)])[4:].mean() - (R[(a, pop)] - R[(r, pop)])[:4].mean() for R in reps])
        d0 = (full[(a, pop)] - full[(r, pop)])[4:].mean() - (full[(a, pop)] - full[(r, pop)])[:4].mean()
        print(f'{a}-{r} {pop} | ' + ' | '.join(line) + f' | late minus early {d0:+.4f} [{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]', flush=True)

# ---- c) eval rows reweighted so that song_all follows the test distribution (test deciles)
cols = pl.read_parquet('scratch/s3/models_cols.parquet')['col'].to_list()
X = np.load('scratch/s3/models_X.npy', mmap_mode='r')
Xt = np.load('scratch/s3/models_Xt.npy', mmap_mode='r')
full_cut = pl.read_parquet('scratch/s3/models_meta.parquet', columns=['cut'])['cut'].to_numpy()
hrow = np.where(full_cut <= np.datetime64(s3kit.LAST))[0]
sa = np.asarray(X[hrow, cols.index('song_all')], dtype=float)
sat = np.asarray(Xt[:, cols.index('song_all')], dtype=float)
edges = np.quantile(sat, np.linspace(0, 1, 11))
edges[0], edges[-1] = -np.inf, np.inf
w = np.zeros(k.n)
for c in k.ev_cuts:
    m = k.cut == c
    b = np.clip(np.searchsorted(edges, sa[m], side='right') - 1, 0, 9)
    cnt = np.bincount(b, minlength=10).astype(float)
    w[m] = 0.1 / np.maximum(cnt[b], 1) * m.sum()
print('\n== c) song_all: test median %.0f, eval-cut median %.0f; eval rows reweighted to the test deciles (ESS %.0f of %d S3 eval rows)'
      % (np.median(sat), np.median(sa[k.ev]), w[k.ev & s3].sum() ** 2 / (w[k.ev & s3] ** 2).sum(), (k.ev & s3).sum()))
for pop, mm in (('S3', s3), ('S1', ~np.isnan(y))):
    r = {}
    for n, s in S.items():
        r[n] = np.mean([roc_auc_score(y[mm & (k.cut == c)], s[mm & (k.cut == c)], sample_weight=w[mm & (k.cut == c)]) for c in k.ev_cuts])
    print(f'{pop} weighted AUC: base {r["base"]:.4f} r3best {r["r3best"]:.4f} ens {r["ens"]:.4f} | ens-base {r["ens"] - r["base"]:+.4f} '
          f'ens-r3best {r["ens"] - r["r3best"]:+.4f} r3best-base {r["r3best"] - r["base"]:+.4f}')

import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.special import logsumexp
import feats

# Joint latent-class model, version 2:
#  - pages split by level (paid / free counts get their own class multipliers)
#  - plus a class-specific session rate: number of session pieces ~ Poisson(songs * base rate * r_c)
# Output: scratch/s3/<OUT>_feats_{train,test}.parquet (keys userId, cut), OUT = latent2 by default
# usage: r3_latent_build2.py l3,l5,l6,l8 latent3
t0 = time.time()
P = [k for k in feats.pnames if k != 'song']
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
cc = ['userId', 'date'] + [f'c_{k}' for k in feats.pnames] + [f'cp_{k}' for k in feats.pnames]


def load_day(name):
    day = pl.read_parquet(f'scratch/cache_day_{name}.parquet', columns=cc)
    ns = pl.read_parquet(f'scratch/cache_sp_{name}.parquet', columns=['userId', 'date']).group_by('userId', 'date').agg(pl.len().alias('nsess'))
    return day.join(ns, on=['userId', 'date'], how='left').with_columns(pl.col('nsess').fill_null(0))


day_tr, day_te = load_day('train'), load_day('test')
base = feats.base_rates(day_tr.drop('nsess'))
# sessions per song by level: least squares of daily session pieces on paid and free songs
A = day_tr.select(pl.col('cp_song'), pl.col('c_song') - pl.col('cp_song')).to_numpy().astype(float)
bs = np.linalg.lstsq(A, day_tr['nsess'].to_numpy().astype(float), rcond=None)[0]
print('sessions per song (paid, free):', bs.round(4))


def counts(day, T):
    x = day.filter(pl.col('date') < T.date())
    a = [pl.col('nsess').sum().alias('o_sess')]
    for k in feats.pnames:
        a += [pl.col('c_' + k).sum().alias(f'o_{k}'), pl.col('cp_' + k).sum().alias(f'op_{k}')]
    return x.group_by('userId').agg(a).sort('userId')


def obs_exp(c, split, sess):
    sp = c['op_song'].to_numpy().astype(float)
    sf = c['o_song'].to_numpy().astype(float) - sp
    O, E = [], []
    for k in P:
        o, op = c[f'o_{k}'].to_numpy().astype(float), c[f'op_{k}'].to_numpy().astype(float)
        if split:
            if base[k][0] > 1e-4:
                O.append(op), E.append(sp * base[k][0])
            if base[k][1] > 1e-4:
                O.append(o - op), E.append(sf * base[k][1])
        else:
            O.append(o), E.append(sp * base[k][0] + sf * base[k][1])
    if sess:
        O.append(c['o_sess'].to_numpy().astype(float)), E.append(sp * bs[0] + sf * bs[1])
    return np.column_stack(O), np.column_stack(E)


def class_ll(O, E, pi, r):
    return O @ np.log(r).T - E @ r.T + np.log(pi)[None, :]


def fit_joint(O, E, K, seeds=4, iters=400):
    best = None
    for s in range(seeds):
        rng = np.random.default_rng(s)
        r = np.exp(rng.normal(0, 0.3, (K, O.shape[1])))
        pi = np.ones(K) / K
        for it in range(iters):
            ll = class_ll(O, E, pi, r)
            lz = logsumexp(ll, 1)
            g = np.exp(ll - lz[:, None])
            pi = np.clip(g.mean(0), 1e-4, None)
            pi /= pi.sum()
            r = np.clip((g.T @ O) / (g.T @ E + 1e-9), 1e-3, None)
        if best is None or lz.sum() > best[0]:
            best = (lz.sum(), pi, r)
    L, pi, r = best
    o = np.argsort(-pi)
    return pi[o], r[o]


c20 = counts(day_tr, END)
yy = c20.select('userId').join(pl.read_parquet('scratch/cache_ct_train.parquet'), on='userId', how='left')['ct'].is_not_null().to_numpy()
import sys
# which variants to fit: name -> (split pages by level, add session rate, number of classes)
allv = {'s4': (False, True, 4), 'l4': (True, False, 4), 'ls4': (True, True, 4), 'ls6': (True, True, 6),
        'l3': (True, False, 3), 'l5': (True, False, 5), 'l6': (True, False, 6), 'l8': (True, False, 8)}
variants = {v: allv[v] for v in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['s4', 'l4', 'ls4', 'ls6'])}
OUT = sys.argv[2] if len(sys.argv) > 2 else 'latent2'
mix = {}
for v, (split, sess, K) in variants.items():
    O, E = obs_exp(c20, split, sess)
    pi, r = fit_joint(O, E, K)
    g = np.exp(class_ll(O, E, pi, r) - logsumexp(class_ll(O, E, pi, r), 1)[:, None])
    print(v, 'pi', pi.round(3), 'churn', ((g * yy[:, None]).sum(0) / g.sum(0)).round(3),
          'sess mult' if sess else '', r[:, -1].round(2) if sess else '', flush=True)
    mix[v] = (split, sess, pi, r)
    if split and not sess:
        names = [f'{k}_{l}' for k in P for l, b in (('p', base[k][0]), ('f', base[k][1])) if b > 1e-4]
        for c in range(K):
            print(f'   class {c}: ' + ' '.join(f'{n}x{r[c, j]:.2f}' for j, n in enumerate(names) if abs(np.log(r[c, j])) > np.log(1.25)))


def make(c):
    out = {'userId': c['userId']}
    for v, (split, sess, pi, r) in mix.items():
        O, E = obs_exp(c, split, sess)
        ll = class_ll(O, E, pi, r)
        lg = ll - logsumexp(ll, 1)[:, None]
        for k in range(1, len(pi)):
            out[f'pp_{v}_{k}'] = np.exp(lg[:, k])
            out[f'llr_{v}_{k}'] = lg[:, k] - np.log(np.clip(-np.expm1(lg[:, k]), 1e-300, None))
    return pl.DataFrame(out)


keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).with_row_index('i')
lat = pl.concat([make(counts(day_tr, T)).with_columns(pl.lit(T).alias('cut')) for T in CUTS])
tr = keys.join(lat, on=['userId', 'cut'], how='left').sort('i').drop('i')
fcols = [c for c in tr.columns if c not in ('userId', 'cut')]
tr = tr.with_columns([pl.col(c).cast(pl.Float32) for c in fcols])
print('train', tr.shape, 'nulls', tr[fcols[0]].null_count())
tr.write_parquet(f'scratch/s3/{OUT}_feats_train.parquet')
te = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut']).join(make(counts(day_te, END)), on='userId', how='left')
te = te.with_columns([pl.col(c).cast(pl.Float32) for c in fcols])
print('test', te.shape, 'nulls', te[fcols[0]].null_count())
te.write_parquet(f'scratch/s3/{OUT}_feats_test.parquet')
print(round(time.time() - t0), 's')

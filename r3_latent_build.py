import time, json
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
import feats

# Round 3, tag "latent": better latent-type / rate features.
#  (1) one joint K-class Poisson mixture over all pages (O_ik ~ Poisson(E_ik * r_ck)), fitted by EM at 11-20 on train users
#  (2) empirical-Bayes gamma-Poisson shrunken rate multipliers per page, (O + a) / (E + b)
#  (3) the same evidence with exponentially weighted counts (half-life 7 / 14 days)
#  (4) cancel rate per class (printed), and a fold-wise "type hazard" feature
# Output: scratch/s3/latent_feats_{train,test}.parquet, keys userId, cut (train rows in the order of train_feats_s1)
t0 = time.time()
P = [k for k in feats.pnames if k != 'song']          # 16 pages
HL = [7, 14]
END = datetime(2018, 11, 20)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
KS = [2, 3, 4, 5, 6, 8]
cc = ['userId', 'date', 'lev_last'] + [f'c_{k}' for k in feats.pnames] + [f'cp_{k}' for k in feats.pnames]
day_tr = pl.read_parquet('scratch/cache_day_train.parquet', columns=cc)
day_te = pl.read_parquet('scratch/cache_day_test.parquet', columns=cc)
base = feats.base_rates(day_tr)
bp = np.array([base[k][0] for k in P])
bf = np.array([base[k][1] for k in P])


def counts(day, T):
    """all-history and exponentially weighted page counts (all levels and paid level) before T"""
    Td = T.date()
    x = day.filter(pl.col('date') < Td).with_columns((pl.lit(Td) - pl.col('date')).dt.total_days().alias('ago'))
    a = [pl.col('lev_last').sort_by('date').last().alias('paid')]
    for k in feats.pnames:
        a += [pl.col('c_' + k).sum().alias(f'o_{k}'), pl.col('cp_' + k).sum().alias(f'op_{k}')]
        for h in HL:
            w = 0.5 ** (pl.col('ago') / h)
            a += [(pl.col('c_' + k) * w).sum().alias(f'o{h}_{k}'), (pl.col('cp_' + k) * w).sum().alias(f'op{h}_{k}')]
    return x.group_by('userId').agg(a).sort('userId')


def obs_exp(c, h=''):
    """O and E (n x 16), E from song plays split by level with the base rates"""
    sp = c[f'op{h}_song'].to_numpy().astype(float)
    sf = c[f'o{h}_song'].to_numpy().astype(float) - sp
    O = np.column_stack([c[f'o{h}_{k}'].to_numpy().astype(float) for k in P])
    E = sp[:, None] * bp[None, :] + sf[:, None] * bf[None, :]
    return O, E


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
        L = lz.sum()
        if best is None or L > best[0]:
            best = (L, pi, r)
    L, pi, r = best
    o = np.argsort(-pi)                     # class 0 = biggest class
    return L, pi[o], r[o]


def fit_gp(o, e):
    """gamma(a, b) prior on the rate multiplier, fitted by the negative-binomial marginal likelihood"""
    m = e > 1e-6
    o, e = o[m], e[m]
    nll = lambda t: -(gammaln(o + np.exp(t[0])) - gammaln(np.exp(t[0])) + np.exp(t[0]) * t[1]
                      - (o + np.exp(t[0])) * np.log(np.exp(t[1]) + e)).sum()
    res = minimize(nll, [np.log(3), np.log(3)], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-3))
    return np.exp(res.x)


# ---- fit at 11-20 on all train users (unsupervised, same convention as round 2)
c20 = counts(day_tr, END)
O, E = obs_exp(c20)
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
yy = c20.select('userId').join(ct, on='userId', how='left')['ct'].is_not_null().to_numpy().astype(float)
fo20 = c20['userId'].cast(pl.Int64).to_numpy() % 5
# expected cancels from the round-2 per-visit cancel chances (paid, free)
hz = {'ad': (0.0211, 0.0036), 'downgrade': (0.0144, 0.0), 'settings': (0.0067, 0.0080), 'down': (0.0022, 0.0048)}
H20 = sum(h[0] * c20[f'op_{k}'].to_numpy() + h[1] * (c20[f'o_{k}'].to_numpy() - c20[f'op_{k}'].to_numpy()) for k, h in hz.items())
print('users', len(O), 'churned', yy.mean().round(3), 'observed/expected cancels overall', (yy.sum() / H20.sum()).round(3))

mix = {}
for K in KS:
    L, pi, r = fit_joint(O, E, K)
    g = np.exp(class_ll(O, E, pi, r) - logsumexp(class_ll(O, E, pi, r), 1)[:, None])
    churn = (g * yy[:, None]).sum(0) / g.sum(0)
    ratio = (g * yy[:, None]).sum(0) / (g * H20[:, None]).sum(0)
    bic = -2 * L + (K * len(P) + K - 1) * np.log(len(O))
    print(f'K={K} logL {L:.0f} BIC {bic:.0f}', flush=True)
    for c in range(K):
        big = ' '.join(f'{k}x{r[c, j]:.2f}' for j, k in enumerate(P) if abs(np.log(r[c, j])) > np.log(1.25))
        print(f'   class {c}: pi {pi[c]:.3f} churn {churn[c]:.3f} cancels obs/exp {ratio[c]:.2f} | {big}')
    mix[K] = (pi, r)

# per-page gamma priors
gp = {k: fit_gp(O[:, j], E[:, j]) for j, k in enumerate(P)}
print('gamma priors (a, b, mean, cv):', {k: (round(a, 2), round(b, 2), round(a / b, 2), round(1 / np.sqrt(a), 2)) for k, (a, b) in gp.items()})
json.dump({'mix': {K: [v[0].tolist(), v[1].tolist()] for K, v in mix.items()}, 'gp': {k: list(v) for k, v in gp.items()},
           'pages': P}, open('scratch/s3/latent_params.json', 'w'))

# fold-wise class hazard ratios (cancels observed / expected), used for the type-hazard feature
KH = 6
gH = np.exp(class_ll(O, E, *mix[KH]) - logsumexp(class_ll(O, E, *mix[KH]), 1)[:, None])
hr_fold = {}
for f in range(6):                      # f = 5: all users (for the test)
    m = fo20 != f
    hr_fold[f] = (gH[m] * yy[m, None]).sum(0) / (gH[m] * H20[m, None]).sum(0)
print('class hazard ratios K=6 (all users):', hr_fold[5].round(2))
TRIG = [P.index(k) for k in hz]
hp = np.array([hz[k][0] for k in hz])
hf = np.array([hz[k][1] for k in hz])


def make(c, T, fold):
    """latent features for one cut (c = counts(day, T)); fold = array of fold ids (5 = test)"""
    out = {'userId': c['userId']}
    paid = c['paid'].to_numpy().astype(float)
    for h in ['', '14']:
        O, E = obs_exp(c, h)
        tag = 'w' if h else ''
        for K in KS:
            ll = class_ll(O, E, *mix[K])
            lg = ll - logsumexp(ll, 1)[:, None]
            for k in range(1, K):
                lrest = np.log(np.clip(-np.expm1(lg[:, k]), 1e-300, None))
                out[f'pp_j{K}{tag}_{k}'] = np.exp(lg[:, k])
                out[f'llr_j{K}{tag}_{k}'] = lg[:, k] - lrest
            if K == KH:
                g = np.exp(lg)
                # posterior mean multipliers under the K=6 mixture (only the trigger pages and thumbs up)
                rm = g @ mix[K][1]
                for k in ['up', 'down', 'ad', 'downgrade', 'settings', 'upgrade']:
                    out[f'z_jm{tag}_{k}'] = np.log(rm[:, P.index(k)])
        # empirical-Bayes shrunken multipliers
        lam = np.column_stack([(O[:, j] + gp[k][0]) / (E[:, j] + gp[k][1]) for j, k in enumerate(P)])
        for j, k in enumerate(P):
            out[f'z_eb{tag}_{k}'] = np.log(lam[:, j])
        # cancel hazard per song at the current level from the shrunken rates, and with the class hazard ratio
        hzs = np.where(paid == 1, (hp * bp[TRIG] * lam[:, TRIG]).sum(1), (hf * bf[TRIG] * lam[:, TRIG]).sum(1)) * 1000
        out[f'hzeb{tag}_song'] = hzs
        if h == '14':
            songs_day = c['o14_song'].to_numpy() / sum(0.5 ** (d / 14) for d in range(1, (T - datetime(2018, 10, 1)).days + 1))
            out['hzeb_day'] = hzs * songs_day
            ll = class_ll(O, E, *mix[KH])
            g = np.exp(ll - logsumexp(ll, 1)[:, None])
            hr = np.array([hr_fold[f] for f in fold])
            out['hztype_day'] = hzs * songs_day * (g * hr).sum(1)
            out['hztype_ratio'] = (g * hr).sum(1)
    return pl.DataFrame(out)


keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).with_row_index('i')
parts = []
for T in CUTS:
    c = counts(day_tr, T)
    fold = c['userId'].cast(pl.Int64).to_numpy() % 5
    parts.append(make(c, T, fold).with_columns(pl.lit(T).alias('cut')))
    if T.day % 10 == 0:
        print(T.date(), round(time.time() - t0), 's', flush=True)
lat = pl.concat(parts)
tr = keys.join(lat, on=['userId', 'cut'], how='left').sort('i').drop('i')
fcols = [c for c in tr.columns if c not in ('userId', 'cut')]
tr = tr.with_columns([pl.col(c).cast(pl.Float32) for c in fcols])
print('train', tr.shape, 'null rows', tr[fcols[0]].null_count())
tr.write_parquet('scratch/s3/latent_feats_train.parquet')

c = counts(day_te, END)
te_keys = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut'])
te = te_keys.join(make(c, END, np.full(c.height, 5)), on='userId', how='left')
te = te.with_columns([pl.col(c).cast(pl.Float32) for c in fcols])
print('test', te.shape, 'null rows', te[fcols[0]].null_count())
te.write_parquet('scratch/s3/latent_feats_test.parquet')
print('features:', len(fcols), round(time.time() - t0), 's')

import json
import numpy as np
import polars as pl
from datetime import datetime
from scipy.special import logsumexp
import feats

# posterior-mean rate multipliers under the level-split K=4 model: z_jml_<page>_<level> = log(sum_c pp_c * r_c,page)
# refits the l4 model at 11-20 (same data, seeds and EM as r3_latent_build2.py, so the same classes),
# then uses the pp_l4_* columns of the merged latent_feats files. Output: scratch/s3/latent4_feats_{train,test}.parquet
P = [k for k in feats.pnames if k != 'song']
cc = ['userId', 'date'] + [f'c_{k}' for k in feats.pnames] + [f'cp_{k}' for k in feats.pnames]
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=cc)
base = feats.base_rates(day)
c = day.filter(pl.col('date') < datetime(2018, 11, 20).date()).group_by('userId').agg(
    [pl.col('c_' + k).sum().alias(f'o_{k}') for k in feats.pnames] + [pl.col('cp_' + k).sum().alias(f'op_{k}') for k in feats.pnames]).sort('userId')
sp = c['op_song'].to_numpy().astype(float)
sf = c['o_song'].to_numpy().astype(float) - sp
O, E, names = [], [], []
for k in P:
    o, op = c[f'o_{k}'].to_numpy().astype(float), c[f'op_{k}'].to_numpy().astype(float)
    if base[k][0] > 1e-4:
        O.append(op), E.append(sp * base[k][0]), names.append(f'{k}_p')
    if base[k][1] > 1e-4:
        O.append(o - op), E.append(sf * base[k][1]), names.append(f'{k}_f')
O, E = np.column_stack(O), np.column_stack(E)
best = None
for s in range(4):
    rng = np.random.default_rng(s)
    r = np.exp(rng.normal(0, 0.3, (4, O.shape[1])))
    pi = np.ones(4) / 4
    for it in range(400):
        ll = O @ np.log(r).T - E @ r.T + np.log(pi)[None, :]
        lz = logsumexp(ll, 1)
        g = np.exp(ll - lz[:, None])
        pi = np.clip(g.mean(0), 1e-4, None)
        pi /= pi.sum()
        r = np.clip((g.T @ O) / (g.T @ E + 1e-9), 1e-3, None)
    if best is None or lz.sum() > best[0]:
        best = (lz.sum(), pi, r)
_, pi, r = best
o = np.argsort(-pi)
pi, r = pi[o], r[o]
print('pi', pi.round(3))
json.dump({'pi': pi.tolist(), 'r': r.tolist(), 'names': names}, open('scratch/s3/latent_l4_params.json', 'w'))
keep = ['ad_p', 'ad_f', 'down_p', 'down_f', 'up_p', 'up_f', 'downgrade_p', 'upgrade_f', 'sub_down_p']
for part in ['train', 'test']:
    m = pl.read_parquet(f'scratch/s3/latent_feats_{part}.parquet', columns=['userId', 'cut', 'pp_l4_1', 'pp_l4_2', 'pp_l4_3'])
    g = m.select('pp_l4_1', 'pp_l4_2', 'pp_l4_3').to_numpy().astype(float)
    g = np.column_stack([1 - g.sum(1), g])
    rm = g @ r
    out = m.select('userId', 'cut').with_columns([pl.Series(f'z_jml_{n}', np.log(rm[:, names.index(n)]).astype(np.float32)) for n in keep])
    out.write_parquet(f'scratch/s3/latent4_feats_{part}.parquet')
    print(part, out.shape)

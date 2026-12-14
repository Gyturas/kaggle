import json, time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.special import logsumexp
import feats

# shift agent, step 1: one compact table for the history-length experiments
#   all 37 train cuts (10-08 .. 11-13) + the test rows at 11-20
#   keys / labels, round-2 top-30, evidence columns, stored l4 features,
#   and the "data part" of every mixture log-likelihood so posteriors can be recomputed with less evidence:
#     D_l4_k  = O @ log r_k - E @ r_k            (level-split K=4 mixture, params from latent_l4_params.json)
#     D_<g>   = llr_<g> - logit(pi_<g>)           (round-2 two-class group mixtures happy / angry / adh)
# output: scratch/s4/shift_train.parquet, scratch/s4/shift_test.parquet
t0 = time.time()
END = datetime(2018, 11, 20)
START = datetime(2018, 10, 1)
CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
top30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
extra = ['song_all', 'song_allp', 'span', 'h_first', 'days_all', 'tenure', 'ns_all', 'n_all']
keys = ['userId', 'cut', 'y7', 'y14', 'a7', 'a14']
need = top30 + [c for c in extra if c not in top30]

tr = pl.read_parquet('train_feats_s1.parquet', columns=keys + need)
te = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut'] + need)
L4 = ['pp_l4_1', 'pp_l4_2', 'pp_l4_3', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3', 'pp_l4xp_1', 'pp_l4xp_2', 'pp_l4xp_3']
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4)
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + L4)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
assert (lte['userId'] == te['userId']).all()
tr = pl.concat([tr, lt.drop('userId', 'cut')], how='horizontal')
te = pl.concat([te, lte.drop('userId')], how='horizontal')
del lt, lte

# ---- l4 class data log-likelihoods (same code as r3_review_latent.py)
P = [p for p in feats.pnames if p != 'song']
cc = ['userId', 'date'] + [f'c_{p}' for p in feats.pnames] + [f'cp_{p}' for p in feats.pnames]
day_tr = pl.read_parquet('scratch/cache_day_train.parquet', columns=cc)
day_te = pl.read_parquet('scratch/cache_day_test.parquet', columns=cc)
bse = feats.base_rates(day_tr)
js = json.load(open('scratch/s3/latent_l4_params.json'))
pi4, r4 = np.array(js['pi']), np.array(js['r'])


def counts(day, T):
    a = []
    for p in feats.pnames:
        a += [pl.col('c_' + p).sum().alias(f'o_{p}'), pl.col('cp_' + p).sum().alias(f'op_{p}')]
    return day.filter(pl.col('date') < T.date()).group_by('userId').agg(a).sort('userId')


def data_ll(c):
    sp = c['op_song'].to_numpy().astype(float)
    sf = c['o_song'].to_numpy().astype(float) - sp
    O, E = [], []
    for p in P:
        o, op = c[f'o_{p}'].to_numpy().astype(float), c[f'op_{p}'].to_numpy().astype(float)
        if bse[p][0] > 1e-4:
            O.append(op), E.append(sp * bse[p][0])
        if bse[p][1] > 1e-4:
            O.append(o - op), E.append(sf * bse[p][1])
    O, E = np.column_stack(O), np.column_stack(E)
    D = O @ np.log(r4).T - E @ r4.T
    out = {'userId': c['userId'], 'E_tot': E.sum(1), 'O_tot': O.sum(1)}
    for j in range(4):
        out[f'D_l4_{j}'] = D[:, j]
    return pl.DataFrame(out)


parts = [data_ll(counts(day_tr, T)).with_columns(pl.lit(T).alias('cut')) for T in CUTS]
dl = tr.select('userId', 'cut').with_row_index('i').join(pl.concat(parts), on=['userId', 'cut'], how='left').sort('i').drop('i')
tr = pl.concat([tr, dl.drop('userId', 'cut')], how='horizontal')
dlt = te.select('userId').join(data_ll(counts(day_te, END)), on='userId', how='left')
te = pl.concat([te, dlt.drop('userId')], how='horizontal')
print('l4 data part nulls train / test:', tr['D_l4_0'].null_count(), te['D_l4_0'].null_count(), round(time.time() - t0), 's', flush=True)


def l4_post(D, s=1.0):
    """posterior log-probs of the 4 classes, with the data part scaled by s (s=1: the stored model)"""
    ll = np.log(pi4)[None, :] + D * np.asarray(s).reshape(-1, 1)
    return ll - logsumexp(ll, 1)[:, None]


# sanity: recomputed llr_l4 must equal the stored ones
for name, f in [('train', tr), ('test', te)]:
    D = f.select([f'D_l4_{j}' for j in range(4)]).to_numpy()
    lg = l4_post(D)
    llr = lg[:, 1:] - np.log(np.clip(-np.expm1(lg[:, 1:]), 1e-300, None))
    st = f.select(['llr_l4_1', 'llr_l4_2', 'llr_l4_3']).to_numpy()
    print(name, 'max |recomputed - stored llr_l4| %.3e' % np.nanmax(np.abs(llr - st)), flush=True)

# ---- round-2 group mixtures: refit exactly as build2.py to get pi, then data part = llr - logit(pi)
day_full = pl.read_parquet('scratch/cache_day_train.parquet')
sp_full = pl.read_parquet('scratch/cache_sp_train.parquet')
st_full = pl.read_parquet('scratch/cache_static_train.parquet')
base = feats.base_rates(day_full)
mix = feats.fit_mix(feats.make_feats(day_full, sp_full, st_full, END, base), base)
del day_full, sp_full, st_full
prior = {g: float(np.log(mix[g][1] / (1 - mix[g][1]))) for g in mix}
print('round-2 group priors (logit pi):', {g: round(v, 3) for g, v in prior.items()}, flush=True)
# check the refit: rebuild the test llr_ with it and compare with the stored test features
ft = feats.add_llr(feats.make_feats(pl.read_parquet('scratch/cache_day_test.parquet'), pl.read_parquet('scratch/cache_sp_test.parquet'),
                                    pl.read_parquet('scratch/cache_static_test.parquet'), END, base), base, mix)
chk = te.select('userId', 'llr_happy', 'llr_angry', 'llr_adh').join(ft.select('userId', 'llr_happy', 'llr_angry', 'llr_adh'),
                                                                     on='userId', how='left', suffix='_re')
print('test: max |stored - refit llr| ' + ' '.join('%s %.2e' % (g, np.nanmax(np.abs(chk[f'llr_{g}'].to_numpy() - chk[f'llr_{g}_re'].to_numpy())))
                                                     for g in ['happy', 'angry', 'adh']), flush=True)
for g in ['happy', 'angry', 'adh']:
    tr = tr.with_columns((pl.col(f'llr_{g}') - prior[g]).alias(f'D_{g}'))
    te = te.with_columns((pl.col(f'llr_{g}') - prior[g]).alias(f'D_{g}'))
json.dump(prior, open('scratch/s4/shift_r2_priors.json', 'w'))
json.dump({g: [list(mix[g][0]), float(mix[g][1]), list(map(float, mix[g][2])), list(map(float, mix[g][3]))] for g in mix},
          open('scratch/s4/shift_r2_mix.json', 'w'))

tr = tr.with_columns([pl.col(c).cast(pl.Float32) for c in tr.columns if c not in keys])
te = te.with_columns([pl.col(c).cast(pl.Float32) for c in te.columns if c not in ('userId', 'cut')])
tr.write_parquet('scratch/s4/shift_train.parquet')
te.write_parquet('scratch/s4/shift_test.parquet')
print('train', tr.shape, 'test', te.shape, round(time.time() - t0), 's')

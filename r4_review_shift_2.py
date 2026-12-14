import json, time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.special import logsumexp, log_expit
from sklearn.metrics import roc_auc_score
import feats
import s3kit

# Review of the shift claim, part 2 (read-only, nothing saved):
#  A. test row alignment of the l4 data parts (polars left join without sort in r4_shift_data.py)
#  B. song features: recompute from the stored features (no shift_* intermediate) and compare with the export
#  C. independent recompute of the l4 data parts from cache_day at a few cuts + test, and a leaky variant (day T included)
#  D. how big is the shift: standardised llr / song features, N scaler -> test, T scaler -> eval cuts
#  E. per-cut AUC delta song - raw over all 37 cuts (N and T), slope vs history
t0 = time.time()
js = json.load(open('scratch/s3/latent_l4_params.json'))
pi4, r4 = np.array(js['pi']), np.array(js['r'])
prior = json.load(open('scratch/s4/shift_r2_priors.json'))
st = pl.read_parquet('scratch/s4/shift_train.parquet')
ste = pl.read_parquet('scratch/s4/shift_test.parquet')
sf = pl.read_parquet('scratch/s4/shift_song_feats_train.parquet')
sfe = pl.read_parquet('scratch/s4/shift_song_feats_test.parquet')


def arr(f, c):
    return f[c].cast(pl.Float64).to_numpy()


# ---------- A. test alignment: llr_l4 rebuilt from D_l4 must match the stored llr_l4 (which came with an asserted userId order)
for name, f in (('train', st), ('test', ste)):
    Dm = np.column_stack([arr(f, f'D_l4_{j}') for j in range(4)])
    ll = np.log(pi4)[None, :] + Dm
    lg = ll - logsumexp(ll, 1)[:, None]
    llr = lg[:, 1:] - np.log(np.clip(-np.expm1(lg[:, 1:]), 1e-300, None))
    stored = np.column_stack([arr(f, f'llr_l4_{j}') for j in (1, 2, 3)])
    d = np.abs(llr - stored)
    print(f'A {name}: max |llr from D - stored llr_l4| {np.nanmax(d):.2e}, rows > 1e-3: {(d > 1e-3).any(1).sum()}', flush=True)
# test llr_ of the round-2 groups straight from test_feats (by userId)
tf = pl.read_parquet('test_feats.parquet', columns=['userId', 'llr_happy', 'llr_adh', 'llr_angry', 'song_all'])
assert (tf['userId'] == ste['userId']).all()
for g in ('happy', 'adh', 'angry'):
    print(f'A test D_{g} + prior vs test_feats llr_{g}: max diff {np.max(np.abs(arr(ste, f"D_{g}") + prior[g] - arr(tf, f"llr_{g}"))):.2e}')

# ---------- B. song features from the stored round-2 llr / song_all and from the stored l4 llr (log posteriors)
for name, f, s, src in (('train', st, sf, 'train_feats_s1.parquet'), ('test', ste, sfe, 'test_feats.parquet')):
    raw = pl.read_parquet(src, columns=['userId', 'llr_happy', 'llr_adh', 'llr_angry', 'song_all'])
    lat = pl.read_parquet(f'scratch/s3/latent_feats_{name}.parquet', columns=['userId', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3'])
    assert (raw['userId'] == s['userId']).all() and (lat['userId'] == s['userId']).all()
    n = 1 + arr(raw, 'song_all') / 100
    for g in ('happy', 'adh', 'angry'):
        mine = (arr(raw, f'llr_{g}') - prior[g]) / n
        print(f'B {name} llr_ps_{g}: max |mine - export| {np.max(np.abs(mine - arr(s, f"llr_ps_{g}"))):.2e}')
    # log p_k from the stored llr (float32), log p_0 = log(1 - sum p_k); D_k - D_0 = log p_k - log p_0 - log(pi_k / pi_0)
    L = np.column_stack([arr(lat, f'llr_l4_{j}') for j in (1, 2, 3)])
    lp = log_expit(L)
    p0 = 1 - np.exp(lp).sum(1)
    ok = p0 > 1e-3
    for j in (1, 2, 3):
        mine = (lp[:, j - 1] - np.log(np.clip(p0, 1e-300, None)) - np.log(pi4[j] / pi4[0])) / n
        e = arr(s, f'llr_ps_l4_{j}')
        rel = np.abs(mine - e)[ok]
        print(f'B {name} llr_ps_l4_{j}: rows checked {ok.sum()}/{len(ok)}, max |mine - export| {rel.max():.2e}, 99.9% {np.quantile(rel, .999):.2e}')

# ---------- C. independent l4 data parts from cache_day, a few cuts + test; leaky variant includes day T
P = [p for p in feats.pnames if p != 'song']
day_tr = pl.read_parquet('scratch/cache_day_train.parquet')
day_te = pl.read_parquet('scratch/cache_day_test.parquet')
bse = feats.base_rates(day_tr)


def dpart(day, T, leaky=False):
    x = day.filter(pl.col('date') <= T.date()) if leaky else day.filter(pl.col('date') < T.date())
    a = [pl.col('c_' + p).sum().alias('o_' + p) for p in feats.pnames] + [pl.col('cp_' + p).sum().alias('op_' + p) for p in feats.pnames]
    c = x.group_by('userId').agg(a)
    sp = arr(c, 'op_song'); sfree = arr(c, 'o_song') - sp
    O, E = [], []
    for p in P:
        o, op = arr(c, 'o_' + p), arr(c, 'op_' + p)
        if bse[p][0] > 1e-4:
            O.append(op); E.append(sp * bse[p][0])
        if bse[p][1] > 1e-4:
            O.append(o - op); E.append(sfree * bse[p][1])
    O, E = np.column_stack(O), np.column_stack(E)
    Dm = O @ np.log(r4).T - E @ r4.T
    return pl.DataFrame({'userId': c['userId'], **{f'X_{j}': Dm[:, j] for j in range(4)}, 'song_x': arr(c, 'o_song')})


for T in [datetime(2018, 10, 8), datetime(2018, 10, 31), datetime(2018, 11, 6), datetime(2018, 11, 13)]:
    ref = st.filter(pl.col('cut') == T).select(['userId', 'song_all'] + [f'D_l4_{j}' for j in range(4)])
    for leaky in (False, True):
        g = ref.join(dpart(day_tr, T, leaky), on='userId', how='left')
        dd = max(np.nanmax(np.abs(arr(g, f'D_l4_{j}') - arr(g, f'X_{j}')) / (1 + np.abs(arr(g, f'D_l4_{j}')))) for j in range(4))
        ds = np.nanmax(np.abs(arr(g, 'song_all') - arr(g, 'song_x')))
        print(f'C cut {T.date()} {"leaky (date <= T)" if leaky else "clean (date < T) "}: rows {g.height}, missing {g["X_0"].null_count()}, '
              f'max rel |D - mine| {dd:.2e}, max |song_all - mine| {ds:.0f}', flush=True)
T = datetime(2018, 11, 20)
for leaky in (False, True):
    g = ste.select(['userId', 'song_all'] + [f'D_l4_{j}' for j in range(4)]).join(dpart(day_te, T, leaky), on='userId', how='left')
    dd = max(np.nanmax(np.abs(arr(g, f'D_l4_{j}') - arr(g, f'X_{j}')) / (1 + np.abs(arr(g, f'D_l4_{j}')))) for j in range(4))
    print(f'C test 11-20 {"leaky" if leaky else "clean"}: rows {g.height}, missing {g["X_0"].null_count()}, max rel |D - mine| {dd:.2e}, '
          f'max |song_all - mine| {np.nanmax(np.abs(arr(g, "song_all") - arr(g, "song_x"))):.0f}', flush=True)
del day_tr, day_te
print(f'{time.time() - t0:.0f}s', flush=True)

# ---------- D. size of the shift (prep_lr transform: llr_ raw clip +-30, scaler, clip +-5)
cut = st['cut'].to_numpy()
LAST, TXL = np.datetime64(datetime(2018, 11, 6)), np.datetime64(datetime(2018, 10, 24))
ev = (cut >= np.datetime64(datetime(2018, 10, 31))) & (cut <= LAST)
late = cut > LAST
rawc = ['llr_happy', 'llr_adh', 'llr_angry', 'llr_l4_1', 'llr_l4_2', 'llr_l4_3']
songc = ['llr_ps_happy', 'llr_ps_adh', 'llr_ps_angry', 'llr_ps_l4_1', 'llr_ps_l4_2', 'llr_ps_l4_3']
XR, XRt = np.column_stack([arr(st, c) for c in rawc]), np.column_stack([arr(ste, c) for c in rawc])
XS, XSt = np.column_stack([arr(sf, c) for c in songc]), np.column_stack([arr(sfe, c) for c in songc])
song_all, song_t = arr(st, 'song_all'), arr(ste, 'song_all')
print(f'D song_all median: train N rows {np.median(song_all[cut <= LAST]):.0f}, train T rows {np.median(song_all[cut <= TXL]):.0f}, '
      f'eval cuts {np.median(song_all[ev]):.0f}, late cuts {np.median(song_all[late]):.0f}, test {np.median(song_t):.0f}')
print(f'D log-ratio of median songs: eval/T-train {np.log(np.median(song_all[ev]) / np.median(song_all[cut <= TXL])):.2f}, '
      f'late/T-train {np.log(np.median(song_all[late]) / np.median(song_all[cut <= TXL])):.2f}, '
      f'late/N-train {np.log(np.median(song_all[late]) / np.median(song_all[cut <= LAST])):.2f}, '
      f'test/N-train {np.log(np.median(song_t) / np.median(song_all[cut <= LAST])):.2f}')
for lab, XA, XAt, nm in (('raw', XR, XRt, rawc), ('song', XS, XSt, songc)):
    for desc, trm, tgt in (('N scaler -> test', cut <= LAST, None), ('N scaler -> late', cut <= LAST, late),
                           ('T scaler -> eval', cut <= TXL, ev), ('T scaler -> late', cut <= TXL, late)):
        A = XA[trm]
        Bt = XAt if tgt is None else XA[tgt]
        Az, Bz = s3kit.prep_lr(A, Bt, nm)
        print(f'D {lab:4s} {desc:17s} ' + ' '.join(f'{c[4:]}: {Bz[:, j].mean():+.2f}/{Bz[:, j].std():.2f}' for j, c in enumerate(nm))
              + f' | at +-5 clip {np.mean(np.abs(Bz) >= 4.999):.3f}', flush=True)

# ---------- E. per-cut AUC S3 delta song - raw on every cut (y14 for cuts <= 11-06, y7 later)
y7, y14 = arr(st, 'y7'), arr(st, 'y14')
a7, a14 = st['a7'].to_numpy() == 1, st['a14'].to_numpy() == 1
NZ = {v: np.load(f'scratch/s4/shift_oof_{v}.npz') for v in ('song', 'raw')}
cuts = np.unique(cut)
for d in ('N', 'T'):
    out = []
    for c in cuts:
        if c <= LAST:
            y, m = y14, (cut == c) & ((y14 == 1) | (a14 & (y14 == 0)))
        else:
            y, m = y7, (cut == c) & ((y7 == 1) | (a7 & (y7 == 0)))
        s_, r_ = NZ['song'][d][m].astype(np.float64), NZ['raw'][d][m].astype(np.float64)
        out.append(roc_auc_score(y[m], s_) - roc_auc_score(y[m], r_))
    out = np.array(out)
    days = np.array([(c - np.datetime64(datetime(2018, 10, 1))) / np.timedelta64(1, 'D') for c in cuts])
    sl = np.polyfit(days, out, 1)
    print(f'E [{d}] delta AUC S3 song - raw by history (days): ' + ' '.join(f'{int(x)}:{v:+.4f}' for x, v in zip(days, out)))
    print(f'E [{d}] linear fit delta = {sl[1]:+.4f} + {sl[0]:+.5f} * days -> at 50 days {sl[1] + 50 * sl[0]:+.4f}', flush=True)
print(f'done {time.time() - t0:.0f}s')

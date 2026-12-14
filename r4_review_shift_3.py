import json, time
import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
import feats
import s3kit

# Review of the shift claim, part 3 (read-only, nothing saved):
#  A. independent rebuild of shift_song: song features built here from train_feats_s1 / latent_feats / cache_day
#     (no shift_* file), LR C=0.01 + s3kit.prep_lr, folds userId % 5, cuts <= 11-06, y14; compare OOF and test
#  B. S1 side and the q=.40 operating point for the N / T / U OOFs (user-cluster bootstrap, 200 reps)
t0 = time.time()
js = json.load(open('scratch/s3/latent_l4_params.json'))
pi4, r4 = np.array(js['pi']), np.array(js['r'])
prior = json.load(open('scratch/s4/shift_r2_priors.json'))
top30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
L4P, L4L, L4X = [f'pp_l4_{j}' for j in (1, 2, 3)], [f'llr_l4_{j}' for j in (1, 2, 3)], [f'pp_l4xp_{j}' for j in (1, 2, 3)]
names = top30 + L4P + L4L + L4X

tr, te, _ = s3kit.load(feats=sorted(set(top30 + ['song_all'])))
k = s3kit.Kit(tr)
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4P + L4X)
lt = tr.select('userId', 'cut').join(lt, on=['userId', 'cut'], how='left', maintain_order='left')
lte = te.select('userId').join(pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + L4P + L4X),
                               on='userId', how='left', maintain_order='left')
assert (lt['userId'] == tr['userId']).all() and (lte['userId'] == te['userId']).all()
print('A missing latent rows', lt['pp_l4_1'].null_count(), lte['pp_l4_1'].null_count(), flush=True)

# l4 data parts from cache_day, events before each cut only
P = [p for p in feats.pnames if p != 'song']
day_tr = pl.read_parquet('scratch/cache_day_train.parquet')
day_te = pl.read_parquet('scratch/cache_day_test.parquet')
bse = feats.base_rates(day_tr)


def dpart(day, T):
    x = day.filter(pl.col('date') < T.date())
    c = x.group_by('userId').agg([pl.col('c_' + p).sum().alias('o_' + p) for p in feats.pnames] +
                                 [pl.col('cp_' + p).sum().alias('op_' + p) for p in feats.pnames])
    g = lambda n: c[n].cast(pl.Float64).to_numpy()
    sp = g('op_song'); sfree = g('o_song') - sp
    O, E = [], []
    for p in P:
        if bse[p][0] > 1e-4:
            O.append(g('op_' + p)); E.append(sp * bse[p][0])
        if bse[p][1] > 1e-4:
            O.append(g('o_' + p) - g('op_' + p)); E.append(sfree * bse[p][1])
    Dm = np.column_stack(O) @ np.log(r4).T - np.column_stack(E) @ r4.T
    return pl.DataFrame({'userId': c['userId'], **{f'X_{j}': Dm[:, j] for j in range(4)}}).with_columns(pl.lit(T).alias('cut'))


cuts = sorted(set(tr['cut'].to_list()))
dl = pl.concat([dpart(day_tr, T) for T in cuts])
dl = tr.select('userId', 'cut').join(dl, on=['userId', 'cut'], how='left', maintain_order='left')
dlt = te.select('userId').join(dpart(day_te, datetime(2018, 11, 20)).drop('cut'), on='userId', how='left', maintain_order='left')
assert (dl['userId'] == tr['userId']).all() and (dlt['userId'] == te['userId']).all()
del day_tr, day_te


def build(f, latent, dparts):
    X = np.column_stack([(latent if c in L4P + L4X else f)[c].cast(pl.Float64).to_numpy() if c not in L4L else np.zeros(f.height)
                         for c in names])
    n = 1 + f['song_all'].cast(pl.Float64).to_numpy() / 100
    for g in ('happy', 'adh', 'angry'):
        X[:, names.index(f'llr_{g}')] = (f[f'llr_{g}'].cast(pl.Float64).to_numpy() - prior[g]) / n
    D0 = dparts['X_0'].to_numpy()
    for j in (1, 2, 3):
        X[:, names.index(f'llr_l4_{j}')] = (dparts[f'X_{j}'].to_numpy() - D0) / n
    return X


X, Xt = build(tr, lt, dl), build(te, lte, dlt)
print('A matrices', X.shape, Xt.shape, 'nan', np.isnan(X).sum(), np.isnan(Xt).sum(), f'{time.time() - t0:.0f}s', flush=True)
y = k.y14
oof = np.zeros(k.n)
pt = np.zeros(te.height)
for f in range(5):
    a, b = k.fo != f, k.fo == f
    A, Bm = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), names)
    m = LogisticRegression(C=0.01, max_iter=3000).fit(A, y[a])
    p = m.predict_proba(Bm)[:, 1]
    oof[b] = p[:b.sum()]
    pt += p[b.sum():] / 5
print(f'A refit done {time.time() - t0:.0f}s', flush=True)
k.report(oof, 'independent refit song')
so, ste = np.load('scratch/s3/shift_song_oof.npy'), np.load('scratch/s3/shift_song_te.npy')
k.report(so, 'saved shift_song')
print(f'A max |refit - saved| OOF {np.max(np.abs(oof - so)):.2e}, test {np.max(np.abs(pt - ste)):.2e}, '
      f'Spearman test {spearmanr(pt, ste).correlation:.6f}', flush=True)

# ---------- B. S1 side and the q = .40 operating point, designs N / T / U (agent's npz OOFs on all 37 cuts)
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14'])
cut = full['cut'].to_numpy()
uid = full['userId'].cast(pl.Int64).to_numpy()
y7, y14 = full['y7'].cast(pl.Float64).to_numpy(), full['y14'].cast(pl.Float64).to_numpy()
a7, a14 = full['a7'].to_numpy() == 1, full['a14'].to_numpy() == 1
LAST = np.datetime64(datetime(2018, 11, 6))
ev = (cut >= np.datetime64(datetime(2018, 10, 31))) & (cut <= LAST)
late = cut > LAST
masks = {'ev_S3': (ev & ((y14 == 1) | (a14 & (y14 == 0))), y14), 'ev_S1': (ev & ~np.isnan(y14), y14),
         'late_S3': (late & ((y7 == 1) | (a7 & (y7 == 0))), y7), 'late_S1': (late & ~np.isnan(y7), y7)}


def per_cut(score, key):
    m0, yy = masks[key]
    out = []
    for c in np.unique(cut[m0]):
        idx = np.where(m0 & (cut == c))[0]
        o = np.argsort(-score[idx], kind='stable')
        out.append((idx[o], yy[idx][o]))
    return out


def stats(parts, w):
    """weighted AUC (no ties expected) and acc at pi=q=.40 and mean over .35/.40/.45"""
    au, ac40, ac = [], [], []
    for io, yd in parts:
        ww = w[io]
        # AUC from the descending order: each positive beats the negatives ranked below it
        wn, wp = ww * (yd == 0), ww * (yd == 1)
        neg_below = wn.sum() - np.cumsum(wn)
        au.append((wp * neg_below).sum() / (wp.sum() * wn.sum()))
        p1 = wp.sum() / ww.sum()
        r = []
        for pi in (0.35, 0.40, 0.45):
            w2 = ww * np.where(yd == 1, pi / p1, (1 - pi) / (1 - p1))
            cw = np.cumsum(w2) / w2.sum()
            tp = np.cumsum(w2 * yd) / w2.sum()
            i = min(np.searchsorted(cw, pi), len(cw) - 1)
            r.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
        ac40.append(r[1]); ac.append(np.mean(r))
    return np.array([np.mean(au), np.mean(ac40), np.mean(ac)])


_, inv = np.unique(uid, return_inverse=True)
nU = inv.max() + 1
NZ = {v: np.load(f'scratch/s4/shift_oof_{v}.npz') for v in ('song', 'raw')}
UZ = {v: np.load(f'scratch/s4/shift_oof_{v}_U.npz') for v in ('song', 'raw')}
for d in ('N', 'T', 'U'):
    src = UZ if d == 'U' else NZ
    sn, sr = src['song'][d].astype(np.float64), src['raw'][d].astype(np.float64)
    for key in masks:
        pn, pr = per_cut(sn, key), per_cut(sr, key)
        one = np.ones(len(cut))
        pt_ = stats(pn, one) - stats(pr, one)
        rng = np.random.default_rng(11)
        bb = []
        for b in range(200):
            w = np.bincount(rng.integers(0, nU, nU), minlength=nU).astype(np.float64)[inv]
            bb.append(stats(pn, w) - stats(pr, w))
        bb = np.array(bb)
        print(f'B [{d}] {key:8s} song - raw: ' + ' | '.join(
            f'{n} {pt_[j]:+.4f} [{np.quantile(bb[:, j], .025):+.4f}, {np.quantile(bb[:, j], .975):+.4f}]'
            for j, n in enumerate(['AUC', 'acc@.40', 'acc mean'])), flush=True)
print(f'done {time.time() - t0:.0f}s')

import json, time
import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import spearmanr
import s3kit

# Review of the shift claim (shift_song). Read-only: nothing is saved.
#  A. integrity of the saved OOF / test arrays, and are they the same as the npz OOFs used in the agent's bootstraps
#  B. metrics of the saved arrays (s3kit report) and the 0.5/0.5 rank blend with the round-2 blend
#  C. per-cut deltas song - l4x
#  D. user-cluster bootstrap (resample users with replacement, 200 reps): AUC S3, AUC S1, acc S3 (pi=q=.35/.40/.45)
#  E. the same for the time-extrapolation designs (T: train cuts <= 10-24, U: <= 10-17), eval and late cuts
#  F. test predictions
t0 = time.time()
D = 'scratch/s3/'
B = 200

# all 37-cut keys (same row order as train_feats_s1 / shift_train)
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14'])
cut = full['cut'].to_numpy()
uid = full['userId'].cast(pl.Int64).to_numpy()
y7 = full['y7'].cast(pl.Float64).to_numpy()
y14 = full['y14'].cast(pl.Float64).to_numpy()
a7 = full['a7'].to_numpy() == 1
a14 = full['a14'].to_numpy() == 1
LAST = np.datetime64(datetime(2018, 11, 6))
h = cut <= LAST
hidx = np.where(h)[0]
tr = full.filter(pl.col('cut') <= datetime(2018, 11, 6))
k = s3kit.Kit(tr)
print('rows all', len(cut), 'harness rows', k.n, 'S3 eval rows', int((k.ev & k.s3).sum()), 'S1 eval rows', int((k.ev & ~np.isnan(k.y14)).sum()))

# ---------- A. integrity
song = np.load(D + 'shift_song_oof.npy'); song_te = np.load(D + 'shift_song_te.npy')
l4x = np.load(D + 'latent_lr30_l4x_oof.npy'); l4x_te = np.load(D + 'latent_lr30_l4x_te.npy')
base = np.load(D + 'base_r2blend_oof.npy'); base_te = np.load(D + 'base_r2blend_te.npy')
pp = np.load(D + 'shift_pp_oof.npy'); pp_te = np.load(D + 'shift_pp_te.npy')
for n, a in [('song', song), ('l4x', l4x), ('base', base), ('pp', pp)]:
    print(f'A {n:5s} oof len {len(a)} nan {np.isnan(a).sum()} min {a.min():.4f} max {a.max():.4f}')
nz = {v: np.load(f'scratch/s4/shift_oof_{v}.npz') for v in ('song', 'raw', 'pp')}
for v in nz:
    print(f'A npz {v}: designs {list(nz[v].keys())}, len {len(nz[v]["N"])}')
print('A max |npz song N - shift_song_oof| %.2e' % np.max(np.abs(nz['song']['N'][hidx].astype(np.float64) - song)))
print('A max |npz raw N - latent_lr30_l4x_oof| %.2e' % np.max(np.abs(nz['raw']['N'][hidx].astype(np.float64) - l4x)))
print('A max |npz pp N - shift_pp_oof| %.2e' % np.max(np.abs(nz['pp']['N'][hidx].astype(np.float64) - pp)))

# ---------- B. metrics
r_song = k.report(song, 'shift_song')
r_l4x = k.report(l4x, 'latent_lr30_l4x (ref)')
r_pp = k.report(pp, 'shift_pp')
r_base = k.report(base, 'base r2 blend')
bs = 0.5 * k.rk(song) + 0.5 * k.rk(base)
bl = 0.5 * k.rk(l4x) + 0.5 * k.rk(base)
k.report(bs, 'song 0.5 + base 0.5')
k.report(bl, 'l4x 0.5 + base 0.5')

# ---------- C. per-cut deltas
m3 = k.ev & k.s3
from sklearn.metrics import roc_auc_score
dc = []
for c in k.ev_cuts:
    m = m3 & (k.cut == c)
    dc.append(roc_auc_score(k.y14[m], song[m]) - roc_auc_score(k.y14[m], l4x[m]))
print('C per-cut AUC S3 song - l4x: ' + ' '.join(f'{x:+.4f}' for x in dc) + f' | wins {(np.array(dc) > 0).sum()}/7')


# ---------- D/E. user-cluster bootstrap helpers
class CutEval:
    """per-cut sorted data of one score for weighted AUC / acc with bootstrap weights"""

    def __init__(self, score, y, mask, cuts):
        self.parts = []
        for c in cuts:
            idx = np.where(mask & (cut_cur == c))[0]
            s = score[idx]
            o = np.argsort(s, kind='mergesort')           # ascending for AUC
            ss = s[o]
            starts = np.r_[0, np.where(np.diff(ss) != 0)[0] + 1]
            od = np.argsort(-s, kind='stable')             # descending for acc (as s3kit)
            self.parts.append((idx[o], y[idx][o], starts, idx[od], y[idx][od]))

    def auc(self, w):
        out = []
        for io, yo, st, _, _ in self.parts:
            ww = w[io]
            wn, wp = ww * (yo == 0), ww * (yo == 1)
            gn, gp = np.add.reduceat(wn, st), np.add.reduceat(wp, st)
            below = np.cumsum(gn) - gn
            out.append((gp * (below + 0.5 * gn)).sum() / (wp.sum() * wn.sum()))
        return float(np.mean(out))

    def acc(self, w, pis=(0.35, 0.40, 0.45)):
        out = []
        for _, _, _, idd, yd in self.parts:
            wb = w[idd]
            p1 = (wb * yd).sum() / wb.sum()
            for pi in pis:
                ww = wb * np.where(yd == 1, pi / p1, (1 - pi) / (1 - p1))
                cw = np.cumsum(ww) / ww.sum()
                tp = np.cumsum(ww * yd) / ww.sum()
                i = min(np.searchsorted(cw, pi), len(cw) - 1)
                out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
        return float(np.mean(out))


def boot(evals_new, evals_ref, uidx, nU, seed=7):
    """evals_*: dict name -> (CutEval, kind 'auc'|'acc'); returns name -> (point, mean, lo, hi, P>0)"""
    one = np.ones(len(uidx))
    pt = {n: getattr(evals_new[n][0], evals_new[n][1])(one) - getattr(evals_ref[n][0], evals_ref[n][1])(one) for n in evals_new}
    rng = np.random.default_rng(seed)
    Dm = {n: [] for n in evals_new}
    for b in range(B):
        cnt = np.bincount(rng.integers(0, nU, nU), minlength=nU).astype(np.float64)
        w = cnt[uidx]
        for n in evals_new:
            Dm[n].append(getattr(evals_new[n][0], evals_new[n][1])(w) - getattr(evals_ref[n][0], evals_ref[n][1])(w))
    return {n: (pt[n], np.mean(v), np.quantile(v, .025), np.quantile(v, .975), np.mean(np.array(v) > 0)) for n, v in Dm.items()}


def show(tag, r):
    for n, v in r.items():
        print(f'{tag:28s} {n:10s} point {v[0]:+.4f} | boot mean {v[1]:+.4f} [{v[2]:+.4f}, {v[3]:+.4f}] P>0 {v[4]:.2f}', flush=True)


# D. normal CV on the harness rows (cuts <= 11-06)
cut_cur = k.cut
_, uinv_h = np.unique(tr['userId'].cast(pl.Int64).to_numpy(), return_inverse=True)
nU_h = uinv_h.max() + 1
s1m = k.ev & ~np.isnan(k.y14)
ev_cuts = k.ev_cuts


def make(score):
    return {'auc_s3': (CutEval(score, k.y14, m3, ev_cuts), 'auc'), 'auc_s1': (CutEval(score, k.y14, s1m, ev_cuts), 'auc'),
            'acc_s3': (CutEval(score, k.y14, m3, ev_cuts), 'acc')}


E_song, E_l4x = make(song), make(l4x)
one = np.ones(k.n)
print('D check unit weights: auc_s3 %.4f acc %.4f (s3kit %.4f %.4f)' % (E_song['auc_s3'][0].auc(one), E_song['acc_s3'][0].acc(one), r_song['auc_s3'], r_song['acc_s3']))
show('N: song - l4x', boot(E_song, E_l4x, uinv_h, nU_h))
show('N: pp - l4x', boot(make(pp), E_l4x, uinv_h, nU_h))
show('N: blend song - blend l4x', boot(make(bs), make(bl), uinv_h, nU_h))
show('N: song - base', boot(E_song, make(base), uinv_h, nU_h))
print(f'{time.time() - t0:.0f}s', flush=True)

# E. time-extrapolation designs from the agent's npz files, on all 37-cut rows
cut_cur = cut
_, uinv_a = np.unique(uid, return_inverse=True)
nU_a = uinv_a.max() + 1
ev_m = np.zeros(len(cut), bool); ev_m[hidx] = k.ev & k.s3
late = cut > LAST
late_cuts = np.unique(cut[late])
s3_7 = late & ((y7 == 1) | (a7 & (y7 == 0)))


def make_all(score):
    return {'ev_auc': (CutEval(score, y14, ev_m, ev_cuts), 'auc'), 'ev_acc': (CutEval(score, y14, ev_m, ev_cuts), 'acc'),
            'late_auc': (CutEval(score, y7, s3_7, late_cuts), 'auc'), 'late_acc': (CutEval(score, y7, s3_7, late_cuts), 'acc')}


uu = {v: np.load(f'scratch/s4/shift_oof_{v}_U.npz')['U'].astype(np.float64) for v in ('song', 'raw')}
for d in ('N', 'T', 'U'):
    if d == 'U':
        sn, sr = uu['song'], uu['raw']
    else:
        sn, sr = nz['song'][d].astype(np.float64), nz['raw'][d].astype(np.float64)
    En, Er = make_all(sn), make_all(sr)
    oneA = np.ones(len(cut))
    print(f'E [{d}] song: ' + ' '.join(f'{n} {getattr(En[n][0], En[n][1])(oneA):.4f}' for n in En) +
          ' | raw: ' + ' '.join(f'{n} {getattr(Er[n][0], Er[n][1])(oneA):.4f}' for n in Er), flush=True)
    show(f'[{d}] song - raw', boot(En, Er, uinv_a, nU_a))
    print(f'{time.time() - t0:.0f}s', flush=True)

# ---------- F. test predictions
print('F test len', len(song_te), 'nan', np.isnan(song_te).sum(), 'std %.4f' % song_te.std(), 'unique', len(np.unique(song_te)))
print('F Spearman test song vs base %.4f, vs l4x %.4f, l4x vs base %.4f' % (spearmanr(song_te, base_te).correlation,
      spearmanr(song_te, l4x_te).correlation, spearmanr(l4x_te, base_te).correlation))
te_ids = pl.read_parquet('test_feats.parquet', columns=['userId'])['userId']
st_ids = pl.read_parquet('scratch/s4/shift_test.parquet', columns=['userId'])['userId']
print('F shift_test userId order == test_feats order:', bool((te_ids == st_ids).all()))
for q in (0.35, 0.40, 0.45):
    a = song_te >= np.quantile(song_te, 1 - q)
    for n, ref in (('l4x', l4x_te), ('base', base_te)):
        c = ref >= np.quantile(ref, 1 - q)
        print(f'F q={q:.2f}: labels changed vs {n}: {int((a != c).sum())} ({np.mean(a != c):.3f})')
bt = 0.5 * s3kit.rankdata(song_te) / len(song_te) + 0.5 * s3kit.rankdata(base_te) / len(base_te)
bt0 = 0.5 * s3kit.rankdata(l4x_te) / len(l4x_te) + 0.5 * s3kit.rankdata(base_te) / len(base_te)
a, c = bt >= np.quantile(bt, 0.6), bt0 >= np.quantile(bt0, 0.6)
print(f'F blends with base at q=.40: labels changed {int((a != c).sum())} ({np.mean(a != c):.3f})')
print(f'done {time.time() - t0:.0f}s')

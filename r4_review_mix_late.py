import json, time
import numpy as np
import polars as pl
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import s3kit

# Review check 3 (mix agent): does the sessionId-band gain hold closer to test conditions?
# Same LR as the saved models (top-30 + group, C=0.01, prep_lr, label y14, trained on cuts <= 11-06, folds userId%5),
# but the held-out fold is also scored at the LATE cuts 11-07..11-13 (43-49 days of history, closer to 11-20),
# evaluated with the 7-day label y7 (complete up to 11-13). Groups: l4x (reference), mixsid (static), mixsid3.
t0 = time.time()
OUTD = '/private/tmp/claude-501/s/887093804486/scratchpad'
LATE = datetime(2018, 11, 13)
rank30 = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(max_cut=LATE, feats=rank30)
uid = tr['userId'].cast(pl.Int64).to_numpy()
fo, cut = uid % 5, tr['cut'].to_numpy()
y14, y7 = tr['y14'].cast(pl.Float64).to_numpy(), tr['y7'].cast(pl.Float64).to_numpy()
a7 = tr['a7'].to_numpy() == 1
hm = cut <= np.datetime64(s3kit.LAST)
G = {'l4x': [f'{p}_l4_{c}' for c in (1, 2, 3) for p in ('pp', 'llr')] + [f'pp_l4xp_{c}' for c in (1, 2, 3)],
     'mixsid': [f'{p}_{c}' for c in (1, 2, 3) for p in ('pp_mixsid', 'llr_mixsid', 'pp_mixsidxp')],
     'mixsid3': [f'{p}_{c}' for c in (1, 2, 3) for p in ('pp_mixsid3', 'llr_mixsid3', 'pp_mixsid3xp')]}
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + G['l4x']).filter(pl.col('cut') <= LATE)
mf = pl.read_parquet('scratch/s4/mix_feats_train.parquet').filter(pl.col('cut') <= LATE)
for x in (lt, mf):
    assert (x['userId'] == tr['userId']).all() and (x['cut'] == tr['cut']).all()
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + G['l4x'])
mte = pl.read_parquet('scratch/s4/mix_feats_test.parquet')
assert (lte['userId'] == te['userId']).all() and (mte['userId'] == te['userId']).all()
Xb, Xbt = tr.select(rank30).to_numpy().astype(np.float64), te.select(rank30).to_numpy().astype(np.float64)
res = {}
for g, cols in G.items():
    src, srt = (lt, lte) if g == 'l4x' else (mf, mte)
    X = np.hstack([Xb, src.select(cols).to_numpy().astype(np.float64)])
    Xt = np.hstack([Xbt, srt.select(cols).to_numpy().astype(np.float64)])
    oof, pt = np.full(len(X), np.nan), np.zeros(len(Xt))
    for f in range(5):
        a, b = hm & (fo != f), fo == f
        A, B = s3kit.prep_lr(X[a], np.vstack([X[b], Xt]), rank30 + cols)
        p = LogisticRegression(C=0.01, max_iter=3000).fit(A, y14[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    res[g] = (oof, pt)
    print(g, 'done', round(time.time() - t0), 's', flush=True)
np.savez(f'{OUTD}/review_mix_late.npz', **{f'{g}_oof': v[0] for g, v in res.items()}, **{f'{g}_te': v[1] for g, v in res.items()})

# sanity: harness rows reproduce the saved OOF files
for g, n in [('l4x', 'latent_lr30_l4x'), ('mixsid', 'mixsidk4'), ('mixsid3', 'mixsid3k4')]:
    print(f'{g}: max |oof - saved {n}| on harness rows %.2e, test %.2e' % (
        np.abs(res[g][0][hm] - np.load(f'scratch/s3/{n}_oof.npy')).max(), np.abs(res[g][1] - np.load(f'scratch/s3/{n}_te.npy')).max()))

# late-cut evaluation with y7
late_cuts = np.unique(cut[(cut > np.datetime64(s3kit.LAST))])
ev_cuts = np.unique(cut[(cut >= np.datetime64(s3kit.EV_FIRST)) & hm])
s3_7 = (y7 == 1) | (a7 & (y7 == 0))
s1_7 = ~np.isnan(y7)


def aucs(s, cuts, pop):
    return np.array([roc_auc_score(y7[pop & (cut == c)], s[pop & (cut == c)]) for c in cuts])


for nm, cuts in [('eval cuts 10-31..11-06, label y7', ev_cuts), ('late cuts 11-07..11-13, label y7', late_cuts)]:
    print('\n' + nm)
    for g in G:
        a3, a1 = aucs(res[g][0], cuts, s3_7), aucs(res[g][0], cuts, s1_7)
        print(f'  {g:8s} AUC S3(y7) {a3.mean():.4f}  S1(y7) {a1.mean():.4f}   per cut S3 {np.round(a3, 4)}')
    d3 = aucs(res['mixsid3'][0], cuts, s3_7) - aucs(res['l4x'][0], cuts, s3_7)
    print(f'  mixsid3 - l4x per cut S3: {np.round(d3, 4)} mean {d3.mean():+.4f}')
    print('  Spearman mixsid3 vs l4x per cut:', [round(spearmanr(res['mixsid3'][0][cut == c], res['l4x'][0][cut == c])[0], 3) for c in cuts])
print('test Spearman mixsid3 vs l4x %.3f' % spearmanr(res['mixsid3'][1], res['l4x'][1])[0])

# user-cluster bootstrap of the late-cut gain (multinomial over users)
_, inv = np.unique(uid, return_inverse=True)
nu = inv.max() + 1


def wauc(y, s, w):
    o = np.argsort(s, kind='stable')
    y, s, w = y[o], s[o], w[o]
    st = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
    gn, gp = np.add.reduceat(w * (y == 0), st), np.add.reduceat(w * (y == 1), st)
    return (gp * (np.cumsum(gn) - gn + 0.5 * gn)).sum() / (gp.sum() * gn.sum())


rng = np.random.default_rng(3)
D = []
for b in range(200):
    w = np.bincount(rng.integers(0, nu, nu), minlength=nu).astype(float)[inv]
    row = []
    for pop in (s3_7, s1_7):
        dd = []
        for c in late_cuts:
            m = pop & (cut == c)
            dd.append(wauc(y7[m], res['mixsid3'][0][m], w[m]) - wauc(y7[m], res['l4x'][0][m], w[m]))
        row.append(np.mean(dd))
    D.append(row)
D = np.array(D)
for j, n in enumerate(['S3(y7)', 'S1(y7)']):
    print(f'late-cut bootstrap mixsid3 - l4x AUC {n}: mean {D[:, j].mean():+.4f} 95% CI [{np.quantile(D[:, j], .025):+.4f}, {np.quantile(D[:, j], .975):+.4f}] P>0 {np.mean(D[:, j] > 0):.2f}')
print(round(time.time() - t0), 's')

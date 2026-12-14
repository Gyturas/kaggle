import sys
import numpy as np
import polars as pl
from scipy.stats import rankdata, norm
from datetime import datetime, timedelta

# how many test users to label 1.
# 1) the public score of the old file (top 50% of the old model) was 0.69: for each guess of
#    (share of churners pi, metric) we know what the old model should score, so that number
#    tells us which guesses are believable.
# 2) for the new model, average the score over the believable guesses for every labelled share q.
lr_name = sys.argv[1] if len(sys.argv) > 1 else '3_lr20'
w_lr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
tr = pl.read_parquet('train_feats_s1.parquet', columns=['cut', 'y7', 'y14'])
cut = tr['cut'].to_numpy()
Y = {W: tr[f'y{W}'].cast(pl.Float64).to_numpy() for W in (7, 14)}
end = datetime(2018, 11, 20)


def rk(p):
    r = np.zeros(len(p))
    for c in np.unique(cut):
        m = cut == c
        r[m] = rankdata(p[m]) / m.sum()
    return r


old = rk(np.load('scratch/oof2_old.npy'))
new = w_lr * rk(np.load(f'scratch/oof{lr_name}.npy')) + (1 - w_lr) * rk(np.load('scratch/oof4_lgb7.npy'))
qs = np.round(np.arange(0.20, 0.801, 0.01), 2)
pis = [0.34, 0.38, 0.42, 0.46, 0.50]
metrics = ['acc', 'f1', 'bacc']
pm = [float(v) for v in sys.argv[4].split(':')] if len(sys.argv) > 4 else [0.55, 0.35, 0.10]
prior_m = dict(zip(['acc', 'f1', 'bacc'], pm))
pi_c = float(sys.argv[3]) if len(sys.argv) > 3 else 0.42
prior_pi = norm.pdf(pis, pi_c, 0.04)  # from the score-mixture fit on the test (0.40-0.43, 95% 0.36-0.47)
prior_pi = dict(zip(pis, prior_pi / prior_pi.sum()))


def curves(score, W, pi):
    out = {m: [] for m in metrics}
    last = end - timedelta(days=W)
    for c in np.unique(cut):
        if not (np.datetime64(last - timedelta(days=6)) <= c <= np.datetime64(last)):
            continue
        m = (cut == c) & ~np.isnan(Y[W])
        ys = Y[W][m][np.argsort(-score[m])]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = np.minimum(np.searchsorted(cw, qs), len(cw) - 1)
        TP, FP = tp[i], cw[i] - tp[i]
        FN, TN = pi - TP, 1 - pi - FP
        out['acc'].append(TP + TN)
        out['f1'].append(2 * TP / (2 * TP + FP + FN))
        out['bacc'].append(0.5 * (TP / pi + TN / (1 - pi)))
    return {m: np.mean(v, 0) for m, v in out.items()}


i50 = list(qs).index(0.5)
post, rows = {}, []
for pi in pis:
    for W in (7, 14):
        co, cn = curves(old, W, pi), curves(new, W, pi)
        for m in metrics:
            exp_old = co[m][i50]
            like = norm.pdf(0.69, exp_old, 0.016)
            post[(pi, W, m)] = prior_pi[pi] * prior_m[m] * 0.5 * like
            rows.append((pi, W, m, exp_old, cn[m]))
Z = sum(post.values())
post = {k: v / Z for k, v in post.items()}

print('scenario            old@50%  new@50%  new best (q)   post')
for pi, W, m, eo, cn in rows:
    b = cn.argmax()
    print(f'pi={pi:.2f} W{W:<2d} {m:5s}   {eo:.3f}    {cn[i50]:.3f}    {cn[b]:.3f} ({qs[b]:.2f})   {post[(pi, W, m)]:.3f}')

print('\nposterior over metric:', {m: round(sum(v for k, v in post.items() if k[2] == m), 3) for m in metrics})
print('posterior over pi:', {pi: round(sum(v for k, v in post.items() if k[0] == pi), 3) for pi in pis})
E = sum(post[(pi, W, m)] * cn for pi, W, m, eo, cn in rows)
worst = np.min([cn - cn.max() for pi, W, m, eo, cn in rows], axis=0)
print('\n  q    expected   worst regret')
for j, q in enumerate(qs):
    if j % 2 == 0 or q == 0.5:
        print(f'{q:.2f}   {E[j]:.4f}     {worst[j]:.3f}')
print('best expected q:', qs[E.argmax()], round(E.max(), 4), '| at 0.50:', round(E[i50], 4))

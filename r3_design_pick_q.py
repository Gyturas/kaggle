import sys, json
import numpy as np

# expected public score vs share q of test users labelled 1, under the design posterior of r3_design_post.py
# usage: uv run python r3_design_pick_q.py <oof.npy aligned with s3kit.load() rows> [test_scores.npy]
# for every posterior cell (design S1/S2/S3, window 7/11/14, churner share pi, metric) the score of labelling
# the top q is computed on the 7 eval cuts 10-31..11-06 (classes reweighted to pi, like s3kit.Kit.acc),
# then averaged with the posterior weights.
d = np.load('scratch/s3/design_data.npz')
keep = d['cut'] <= np.datetime64('2018-11-06')  # s3kit.load() = full table rows with cut <= 11-06, same order
cut = d['cut'][keep]
Y = {W: d[f'y{W}'][keep] for W in (7, 11, 14)}
AC = {W: d[f'a{W}'][keep] for W in (7, 11, 14)}
EV = np.unique(cut[cut >= np.datetime64('2018-10-31')])
post = json.load(open('scratch/s3/design_posterior.json'))['posterior']
QS = np.round(np.arange(0.20, 0.701, 0.01), 2)

# collapse the posterior over kappa (only used for the test-side analysis)
cells = {}
for c in post:
    k = (c['design'], c['W'], round(c['pi'], 2), c['metric'])
    cells[k] = cells.get(k, 0) + c['w']


def curve(score, D, W, pi):
    """metric curves over QS for one (design, window, pi), averaged over the eval cuts"""
    out = {m: np.zeros(len(QS)) for m in ('acc', 'f1', 'bacc', 'mf1')}
    for c in EV:
        y = Y[W]
        m = (cut == c) & ~np.isnan(y)
        neg = (y == 0) & (AC[W] == 1 if D == 'S3' else AC[7] == 1 if D == 'S2' else True)
        m &= (y == 1) | neg
        ys = y[m][np.argsort(-score[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = np.minimum(np.searchsorted(cw, QS), len(cw) - 1)
        TP, FP = tp[i], cw[i] - tp[i]
        FN, TN = pi - TP, 1 - pi - FP
        f1 = 2 * TP / (2 * TP + FP + FN)
        out['acc'] += (TP + TN) / len(EV)
        out['f1'] += f1 / len(EV)
        out['bacc'] += 0.5 * (TP / pi + TN / (1 - pi)) / len(EV)
        out['mf1'] += 0.5 * (f1 + 2 * TN / (2 * TN + FN + FP)) / len(EV)
    return out


def expected(score):
    E = np.zeros(len(QS))
    Ea, za = np.zeros(len(QS)), 0.0
    cache = {}
    for (D, W, pi, m), w in cells.items():
        if (D, W, pi) not in cache:
            cache[(D, W, pi)] = curve(score, D, W, pi)
        cv = cache[(D, W, pi)][m]
        E += w * cv
        if m == 'acc':
            Ea += w * cv
            za += w
    return E / sum(cells.values()), Ea / za


if __name__ == '__main__':
    oof = np.load(sys.argv[1]).astype(float)
    assert len(oof) == keep.sum(), f'OOF has {len(oof)} rows, s3kit.load() has {keep.sum()}'
    E, Ea = expected(oof)
    print(' q     E[score], metric mixed by posterior   E[accuracy], if the metric is accuracy')
    for j, q in enumerate(QS):
        if q <= 0.56:
            print(f'{q:.2f}  {E[j]:.4f}{" <" if j == E.argmax() else "  "}                                {Ea[j]:.4f}{" <" if j == Ea.argmax() else ""}')
    # recommended q: smallest worst-case regret over the two curves (metric = accuracy / metric mixed),
    # then SHIFT: on the real test users (r3_design_post.py, churn posteriors per test user) the best q for the
    # round-2 blend is 0.04-0.07 lower than on the reweighted train cuts (test risk posteriors are less extreme),
    # -0.03 makes the pick the minimax-regret q over all four curves (train-cut / test-side x accuracy / mixed metric)
    SHIFT = -0.03
    regret = np.maximum(Ea.max() - Ea, E.max() - E)
    q_a = QS[regret.argmin()]
    q_rec = round(q_a + SHIFT, 2)
    j = list(QS).index(q_rec)
    print(f'best q mixed {QS[E.argmax()]:.2f} | best q accuracy {QS[Ea.argmax()]:.2f} | min-regret q on train cuts {q_a:.2f}'
          f' | recommended q = {q_rec:.2f} (train-cut E[score] {E[j]:.4f}, E[acc] {Ea[j]:.4f};'
          f' regret there {Ea.max() - Ea[j]:.4f} / {E.max() - E[j]:.4f})')
    if len(sys.argv) > 2:
        te = np.load(sys.argv[2])
        k = int(round(q_rec * len(te)))
        thr = np.sort(te)[::-1][k - 1]
        print(f'test: label the top {k} of {len(te)} users as 1 (score >= {thr:.6f}); the guest user 1261737 stays 0')

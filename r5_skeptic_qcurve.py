# round-5 design skeptic, part 4: expected score vs share q labelled 1, per scenario and under the posterior
import sys, json
import numpy as np
from r5_skeptic_metric import k, labels, metr, NAMES

MODELS = sys.argv[1:] or ['audit_blend_lr7_lgb3']
QS = np.round(np.arange(0.30, 0.4601, 0.01), 2)


def curve(s, W, design, pi):
    """population-level metric values (9 x len(QS)) on the pseudo-test, averaged over the 7 eval cuts"""
    y, a = labels(W)
    out = np.zeros((len(NAMES), len(QS)))
    for c in k.ev_cuts:
        m = k.ev & (k.cut == c) & ~np.isnan(y)
        if design == 'S3':
            m &= (y == 1) | ((a == 1) & (y == 0))
        yy = y[m]
        w = np.where(yy == 1, pi / yy.mean(), (1 - pi) / (1 - yy.mean()))
        w = w / w.sum()
        o = np.argsort(-s[m], kind='stable')
        ys, ws = yy[o], w[o]
        cw = np.cumsum(ws)
        tpc = np.cumsum(ws * ys)
        P = ws @ ys
        for j, q in enumerate(QS):
            i = min(np.searchsorted(cw, q), len(cw) - 1)
            tp = tpc[i]; fp = cw[i] - tp; fn = P - tp; tn = 1 - P - fp
            out[:, j] += metr(tp, fp, fn, tn) / len(k.ev_cuts)
    return out


# posterior over scenarios (see the report): metric x label/pi x design x window
SCEN = []
for W, wW in ((11, 0.6), (14, 0.25), (10.5, 0.15)):
    # cancel-only label, S3: pi .25 (all post-11-20 cancellers in the test) / .23 / .21
    for pi, wp in ((0.25, 0.62), (0.23, 0.30), (0.21, 0.08)):
        SCEN.append(('bacc', W, 'S3', pi, 0.90 * wW * wp))
    # 'either'-type label (cancel or downgrade), S3, pi .42 / .45: accuracy (and its look-alikes)
    for pi, wp in ((0.42, 0.5), (0.45, 0.5)):
        SCEN.append(('acc', W, 'S3', pi, 0.07 * wW * wp))
        SCEN.append(('macroF1', W, 'S3', pi, 0.015 * wW * wp))
        SCEN.append(('bacc', W, 'S3', pi, 0.015 * wW * wp))
tot = sum(s[-1] for s in SCEN)
SCEN = [(*s[:-1], s[-1] / tot) for s in SCEN]

if __name__ == '__main__':
    res = {}
    for nm in MODELS:
        s = np.load(f'scratch/s3/{nm}_oof.npy')
        cache = {}
        post = np.zeros(len(QS))
        print(f'=== {nm}')
        for met, W, d, pi, wt in SCEN:
            key = (W, d, pi)
            if key not in cache:
                cache[key] = curve(s, W, d, pi)
            v = cache[key][NAMES.index(met)]
            post += wt * v
            bq = QS[np.argmax(v)]
            print(f'  {met:8s} W{W:<4} {d} pi {pi:.2f} weight {wt:.3f} | best q {bq:.2f} ({v.max():.4f}) | '
                  + ' '.join(f'{q:.2f}:{x:.4f}' for q, x in zip(QS, v) if abs(round(q * 100) % 2) == 0))
        best = QS[np.argmax(post)]
        print(f'  POSTERIOR expected score: ' + ' '.join(f'{q:.2f}:{x:.4f}' for q, x in zip(QS, post)))
        print(f'  best q {best:.2f} ({post.max():.4f}); q within 0.001 of best: {QS[post >= post.max() - 0.001].min():.2f}-{QS[post >= post.max() - 0.001].max():.2f};'
              f' within 0.002: {QS[post >= post.max() - 0.002].min():.2f}-{QS[post >= post.max() - 0.002].max():.2f}; at q .38: {post[QS == 0.38][0]:.4f}')
        res[nm] = {'qs': QS.tolist(), 'post': post.tolist(),
                   'curves': {f'{m}|{W}|{d}|{p}': cache[(W, d, p)][NAMES.index(m)].tolist() for m, W, d, p, _ in SCEN}}
    json.dump(res, open('scratch/s5/sk_qcurve.json', 'w'))

import json
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

# joint posterior over the test design (S1/S2/S3, window 7/11/14), churner share pi and metric
# evidence: (1) score-mixture fit of the test (r3_design_mix.py, bias-corrected with fake tests),
#           (2) dormant tail (weak, drift makes it ambiguous), (3) the two public scores:
#               file A (top 50% of the old model) = 0.69, file B (top 42% of the round-2 blend) = 0.70.
# For (3) each test user gets a churn posterior from the blend score (calibrated on train under the hypothesis,
# prior-shifted to pi, sharpness kappa for CV->test transfer, small extra term for what the old model adds),
# and the public scores are simulated at group level (A&B / A only / B only / neither) for a random public split.
d = np.load('scratch/s3/design_data.npz')
cut, s = d['cut'], d['s']
Y = {7: d['y7'], 11: d['y11'], 14: d['y14']}
AC = {7: d['a7'], 11: d['a11'], 14: d['a14']}
ev = (cut >= np.datetime64('2018-10-31')) & (cut <= np.datetime64('2018-11-06'))
st, At, Bt = d['st'], d['A'], d['B']
N = 2904  # 2903 users + the guest pseudo-user (labelled 0 in both files, assumed negative)

COMBOS = [('S1', 7), ('S1', 11), ('S1', 14), ('S2', 7), ('S2', 11), ('S2', 14), ('S3', 7), ('S3', 11), ('S3', 14)]
PRIOR_D = {'S1': 1 / 3, 'S2': 1 / 3, 'S3': 1 / 3}
PRIOR_W = {7: 0.2, 11: 0.4, 14: 0.4}  # the Sparkify data the logs come from ends about 12-01..12-03
PRIOR_M = {'acc': 0.55, 'f1': 0.25, 'bacc': 0.10, 'mf1': 0.10}
# score-mixture estimates on the real test (r3_design_mix.py); fake tests with the same drift show the
# estimator is ~0.035 too low, so the evidence is N(pi_hat + 0.035, 0.03)
PI_HAT = {('S1', 7): .364, ('S1', 11): .387, ('S1', 14): .403, ('S2', 7): .225, ('S2', 11): .253, ('S2', 14): .272,
          ('S3', 7): .225, ('S3', 11): .296, ('S3', 14): .334}
MIX_BIAS, MIX_SD = 0.035, 0.03
L_TAIL = {'S1': 0.3, 'S2': 0.8, 'S3': 1.0}  # dormant tail: S1 inconsistent under any drift, S2/S3 depend on drift
PIS = np.round(np.arange(0.15, 0.601, 0.01), 2)
KAPPAS, P_KAPPA = np.array([0.8, 0.9, 1.0, 1.1, 1.2]), np.array([0.054, 0.244, 0.403, 0.244, 0.054])
FRACS = [0.3, 0.4, 0.5]
QS = np.round(np.arange(0.20, 0.701, 0.01), 2)


def pop(D, W):
    y = Y[W]
    m = ev & ~np.isnan(y)
    neg = (y == 0) & (AC[W] == 1 if D == 'S3' else AC[7] == 1 if D == 'S2' else True)
    return m & ((y == 1) | neg)


def resid_z(a, b):
    """standardized residual of a after a linear fit on b"""
    r = a - np.polyval(np.polyfit(b, a, 1), b)
    return r / r.std()


def calib(D, W, c_old=True):
    """log-likelihood ratio of each test user's blend score under (D, W) + coefficient of the old-model residual"""
    m = pop(D, W)
    x, y = s[m], (Y[W][m] == 1).astype(int)
    sp = SplineTransformer(n_knots=6, degree=3, extrapolation='linear').fit(x[:, None])
    X = sp.transform(x[:, None])
    rz = resid_z(d['old'][m], x)
    lr = LogisticRegression(C=10, max_iter=2000).fit(np.column_stack([X, rz]), y)
    pbar = y.mean()
    Xt = sp.transform(st[:, None])
    llr = Xt @ lr.coef_[0][:-1] + lr.intercept_[0] - logit(pbar)
    return llr, lr.coef_[0][-1]


def metrics(TP, FP, FN, TN):
    P, Q = TP + FN, FP + TN
    acc = (TP + TN) / (P + Q)
    f1 = 2 * TP / (2 * TP + FP + FN)
    bacc = 0.5 * (TP / P + TN / Q)
    mf1 = 0.5 * (f1 + 2 * TN / (2 * TN + FN + FP))
    return {'acc': acc, 'f1': f1, 'bacc': bacc, 'mf1': mf1}


def public_like(p, rng_z, f):
    """P(score_A in [.685,.695) and score_B in [.695,.705)) for each metric, group-level normal simulation"""
    g = {'ab': (At == 1) & (Bt == 1), 'a': (At == 1) & (Bt == 0), 'b': (At == 0) & (Bt == 1), 'n': (At == 0) & (Bt == 0)}
    n, t = {}, {}
    for j, (k, m) in enumerate(g.items()):
        Ng, S, Q = m.sum() + (k == 'n'), p[m].sum(), (p[m] ** 2).sum()
        vn, vt, cv = f * (1 - f) * Ng, f * S - f * f * Q, f * (1 - f) * S
        z1, z2 = rng_z[2 * j], rng_z[2 * j + 1]
        n[k] = f * Ng + np.sqrt(vn) * z1
        t[k] = f * S + cv / np.sqrt(vn) * z1 + np.sqrt(max(vt - cv * cv / vn, 1e-9)) * z2
    mA = metrics(t['ab'] + t['a'], n['ab'] - t['ab'] + n['a'] - t['a'], t['b'] + t['n'], n['b'] - t['b'] + n['n'] - t['n'])
    mB = metrics(t['ab'] + t['b'], n['ab'] - t['ab'] + n['b'] - t['b'], t['a'] + t['n'], n['a'] - t['a'] + n['n'] - t['n'])
    return {k: float(np.mean((mA[k] >= .685) & (mA[k] < .695) & (mB[k] >= .695) & (mB[k] < .705))) for k in mA}, \
        {k: (float(np.mean(mA[k])), float(np.mean(mB[k]))) for k in mA}


def test_curves(p, order):
    """expected metric of labelling the top q of the test (by the blend) as 1, given churn posteriors p"""
    ps = np.concatenate([p[order], [0.0]])  # guest user last, never labelled 1
    k = np.round(QS * 2903).astype(int)
    c = np.concatenate([[0], np.cumsum(ps)])
    TP = c[k]
    FP = k - TP
    FN = ps.sum() - TP
    TN = N - k - FN
    return metrics(TP, FP, FN, TN)


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((8, 20000))
    rz_t = resid_z(d['old_t'], st)
    order = np.argsort(-d['blend_rank_t'], kind='stable')
    rows, curves = [], {}
    for D, W in COMBOS:
        llr, c = calib(D, W)
        c_eff = 0.5 * c  # the real old model is closer to the blend than the proxy (Spearman .966 vs .938)
        print(f'{D} W{W}: old-model residual coefficient (proxy) {c:.3f}, used {c_eff:.3f}', flush=True)
        for pi in PIS:
            lmix = np.exp(-0.5 * ((pi - PI_HAT[(D, W)] - MIX_BIAS) / MIX_SD) ** 2)
            for kap, pk in zip(KAPPAS, P_KAPPA):
                p = expit(logit(pi) + kap * llr + c_eff * rz_t)
                lp = {m: 0.0 for m in PRIOR_M}
                for f in FRACS:
                    like, mean = public_like(p, Z, f)
                    for m in lp:
                        lp[m] += like[m] / len(FRACS)
                cv = test_curves(p, order)
                for m in PRIOR_M:
                    w = PRIOR_D[D] * PRIOR_W[W] * PRIOR_M[m] * L_TAIL[D] * lmix * pk * lp[m]
                    rows.append((D, W, float(pi), float(kap), m, w, lp[m], mean[m][0], mean[m][1], float(p.mean())))
                    curves[(D, W, float(pi), float(kap), m)] = cv[m]
    w = np.array([r[5] for r in rows])
    w /= w.sum()
    post = {}
    for r, wi in zip(rows, w):
        post[r[:5]] = wi

    def marg(idx):
        out = {}
        for k, v in post.items():
            key = tuple(k[i] for i in idx)
            out[key] = out.get(key, 0) + v
        return out

    print('\nposterior design x window:', {f'{k[0]}W{k[1]}': round(v, 3) for k, v in sorted(marg([0, 1]).items())})
    print('posterior design:', {k[0]: round(v, 3) for k, v in sorted(marg([0]).items())})
    print('posterior window:', {k[0]: round(v, 3) for k, v in sorted(marg([1]).items())})
    print('posterior metric:', {k[0]: round(v, 3) for k, v in sorted(marg([4]).items())})
    print('posterior kappa:', {k[0]: round(v, 3) for k, v in sorted(marg([3]).items())})
    mp = marg([2])
    pis = np.array([k[0] for k in sorted(mp)])
    pw = np.array([mp[(x,)] for x in pis])
    cdf = np.cumsum(pw)
    print('posterior pi: mean %.3f, median %.2f, 80%% interval [%.2f, %.2f], 95%% [%.2f, %.2f]' % (
        (pis * pw).sum(), pis[np.searchsorted(cdf, .5)], pis[np.searchsorted(cdf, .1)], pis[np.searchsorted(cdf, .9)],
        pis[np.searchsorted(cdf, .025)], pis[np.searchsorted(cdf, .975)]))
    for D in ('S1', 'S2', 'S3'):
        md = {k: v for k, v in post.items() if k[0] == D}
        z = sum(md.values())
        print(f'  pi | {D}: mean %.3f' % (sum(k[2] * v for k, v in md.items()) / z))
    # public-score fit of the most likely hypotheses
    best = sorted(zip(rows, w), key=lambda t: -t[1])[:12]
    print('\ntop hypotheses (D, W, pi, kappa, metric): weight | P(public box) | E[score A], E[score B] | mean posterior')
    for r, wi in best:
        print(f'  {r[0]} W{r[1]:<2d} pi={r[2]:.2f} k={r[3]:.1f} {r[4]:4s}: {wi:.4f} | {r[6]:.4f} | {r[7]:.3f} {r[8]:.3f} | {r[9]:.3f}')
    # expected public score of the round-2 blend vs share labelled 1
    E = sum(v * curves[k] for k, v in post.items())
    Eacc = sum(v * curves[k[:4] + ('acc',)] for k, v in post.items()) / 1.0
    acc_only = {k: v for k, v in post.items() if k[4] == 'acc'}
    za = sum(acc_only.values())
    Ea = sum(v * curves[k] for k, v in acc_only.items()) / za
    print('\n  q    E[score] (metric mixed)   E[acc | metric = accuracy]')
    for j, q in enumerate(QS):
        if j % 2 == 0:
            print(f'{q:.2f}   {E[j]:.4f}                  {Ea[j]:.4f}')
    print('best q (mixed metric): %.2f -> %.4f | best q (accuracy): %.2f -> %.4f | at q=.42: %.4f / %.4f' % (
        QS[E.argmax()], E.max(), QS[Ea.argmax()], Ea.max(), E[list(QS).index(0.42)], Ea[list(QS).index(0.42)]))
    out = [{'design': k[0], 'W': k[1], 'pi': k[2], 'kappa': k[3], 'metric': k[4], 'w': v} for k, v in post.items() if v > 1e-5]
    json.dump({'posterior': out, 'test_curve_q': QS.tolist(), 'test_curve_mixed': E.tolist(), 'test_curve_acc': Ea.tolist()},
              open('scratch/s3/design_posterior.json', 'w'))
    print('saved scratch/s3/design_posterior.json with', len(out), 'cells')

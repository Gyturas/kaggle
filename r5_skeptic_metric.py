# round-5 design skeptic, part 3/4: which metric (and pi, design, window) explains the public pair A = 0.69, B = 0.70?
#  - pseudo-test on the s3kit eval cuts (10-31 .. 11-06), reweighted to a churner share pi, design S1 or S3, window 14 or 11 days
#  - A = top 50% of the file-A model, B = top 42% of the round-2 blend (both exactly as on the real test)
#  - likelihood: real test groups (both 1: 1208, A only: 244, B only: 11, neither: 1441 incl. the guest row),
#    positive rate per group from the pseudo-test (common logit shift so the test has share pi, sharpness kappa),
#    random public subset of 30/40/50%, scores rounded to 2 decimals: A in [.685, .695), B in [.695, .705)
import sys, json
import numpy as np
import s3kit
from scipy.optimize import brentq

A_NAME = sys.argv[1] if __name__ == '__main__' and len(sys.argv) > 1 else 'faithful'
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
L = np.load('scratch/s5/sk_labels_w.npz')
SCORES = {'faithful': lambda: np.load('scratch/s5/oofA_faithful.npy'), 'proxy': lambda: s3kit.old_oof('scratch/oof2_old.npy')}
sA = SCORES[A_NAME]()
sB = np.load('scratch/s3/base_r2blend_oof.npy')
NG = np.array([1208, 244, 11, 1441])            # groups: 11, 10, 01, 00 (A label, B label)
GA = np.array([1, 1, 0, 0]); GB = np.array([1, 0, 1, 0])
NAMES = ['acc', 'bacc', 'F1', 'macroF1', 'wF1', 'MCC', 'prec', 'rec', 'kappa']


def labels(W):
    if W == 14:
        return k.y14, k.a14.astype(float)
    return L[f'y{float(W)}'], L[f'a{float(W)}']


def top_q(s, w, q):
    o = np.argsort(-s, kind='stable')
    cw = np.cumsum(w[o]) / w.sum()
    i = min(np.searchsorted(cw, q), len(cw) - 1)
    lab = np.zeros(len(s), bool); lab[o[:i + 1]] = True
    return lab


def pseudo(W, design, pi, scores_q):
    """per eval cut: reweight to pi, label each score's top q; returns weighted shares and the per-row pieces"""
    y, a = labels(W)
    res = []
    for c in k.ev_cuts:
        m = k.ev & (k.cut == c) & ~np.isnan(y)
        if design == 'S3':
            m &= (y == 1) | ((a == 1) & (y == 0))
        yy = y[m]
        w = np.where(yy == 1, pi / yy.mean(), (1 - pi) / (1 - yy.mean()))
        labs = [top_q(s[m], w, q) for s, q in scores_q]
        res.append((yy, w / w.sum(), labs))
    return res


def metr(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    with np.errstate(divide='ignore', invalid='ignore'):
        acc = (tp + tn) / n
        tpr = tp / (tp + fn); tnr = tn / (tn + fp)
        f1 = 2 * tp / (2 * tp + fp + fn); f1n = 2 * tn / (2 * tn + fn + fp)
        p1 = (tp + fn) / n
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        prec = tp / (tp + fp)
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        kap = (acc - pe) / (1 - pe)
    return np.stack([acc, (tpr + tnr) / 2, f1, (f1 + f1n) / 2, p1 * f1 + (1 - p1) * f1n, mcc, prec, tpr, kap])


def group_rates(W, design, pi):
    """P(y=1 | group) and group shares in the pseudo-test (averaged over cuts)"""
    P = np.zeros((4, 2))
    for yy, w, (la, lb) in pseudo(W, design, pi, [(sA, 0.50), (sB, 0.42)]):
        g = np.where(la & lb, 0, np.where(la & ~lb, 1, np.where(~la & lb, 2, 3)))
        for j in range(4):
            P[j, 1] += w[(g == j) & (yy == 1)].sum() / len(k.ev_cuts)
            P[j, 0] += w[(g == j) & (yy == 0)].sum() / len(k.ev_cuts)
    return P


def calibrate(r0, pi, kap):
    lo = np.log(np.clip(r0, 1e-4, 1 - 1e-4) / (1 - np.clip(r0, 1e-4, 1 - 1e-4)))
    base = (NG * lo).sum() / NG.sum()
    f = lambda c: (NG / (1 + np.exp(-(c + kap * (lo - base))))).sum() / NG.sum() - pi
    c = brentq(f, -20, 20)
    return 1 / (1 + np.exp(-(c + kap * (lo - base))))


def mc(r, frac, rng, D, box):
    K = rng.binomial(NG, r, size=(D, 4))
    npub = int(round(frac * NG.sum()))
    npg = rng.multivariate_hypergeometric(NG, npub, size=D)
    kp = rng.hypergeometric(np.maximum(K, 0), NG - K, npg) if True else None
    neg = npg - kp
    out = []
    for G in (GA, GB):
        tp = (kp * G).sum(1); fp = (neg * G).sum(1); fn = (kp * (1 - G)).sum(1); tn = (neg * (1 - G)).sum(1)
        out.append(metr(tp.astype(float), fp.astype(float), fn.astype(float), tn.astype(float)))
    a, b = out
    (alo, ahi), (blo, bhi) = box
    hit = (a >= alo) & (a < ahi) & (b >= blo) & (b < bhi)
    return hit.mean(1), a.mean(1), b.mean(1), (b - a).mean(1), (b - a).std(1)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    KAPS = [(0.8, .1), (0.9, .2), (1.0, .4), (1.1, .2), (1.2, .1)]
    FRACS = [0.3, 0.4, 0.5]
    D = 4000
    BOXES = {'round': ((0.685, 0.695), (0.695, 0.705)), 'trunc': ((0.69, 0.70), (0.70, 0.71))}
    PIS = [0.20, 0.23, 0.25, 0.27, 0.30, 0.35, 0.40, 0.42, 0.45, 0.50]
    rows = []
    for W in (11, 14):
        for design in ('S3', 'S1'):
            for pi in PIS:
                P = group_rates(W, design, pi)
                share_pseudo = P.sum(1)
                r0 = P[:, 1] / P.sum(1)
                # population-level expected scores in the pseudo-test itself
                ea = metr(P[:2, 1].sum(), P[:2, 0].sum(), P[2:, 1].sum(), P[2:, 0].sum())
                eb = metr(P[[0, 2], 1].sum(), P[[0, 2], 0].sum(), P[[1, 3], 1].sum(), P[[1, 3], 0].sum())
                lik = {b: np.zeros(len(NAMES)) for b in BOXES}
                ma = np.zeros(len(NAMES)); mb = np.zeros(len(NAMES)); md = np.zeros(len(NAMES)); sd = np.zeros(len(NAMES))
                for kap, wk in KAPS:
                    r = calibrate(r0, pi, kap)
                    for fr in FRACS:
                        for bn, box in BOXES.items():
                            h, a_, b_, d_, s_ = mc(r, fr, rng, D, box)
                            lik[bn] += wk / len(FRACS) * h
                            if bn == 'round':
                                ma += wk / len(FRACS) * a_; mb += wk / len(FRACS) * b_; md += wk / len(FRACS) * d_; sd += wk / len(FRACS) * s_
                rows.append(dict(W=W, design=design, pi=pi, share_pseudo=share_pseudo.tolist(), r0=r0.tolist(),
                                 pseudoA=ea.tolist(), pseudoB=eb.tolist(), mcA=ma.tolist(), mcB=mb.tolist(), mcD=md.tolist(), mcDsd=sd.tolist(),
                                 lik_round=lik['round'].tolist(), lik_trunc=lik['trunc'].tolist()))
                print(f'W{W} {design} pi {pi:.2f} | pseudo groups 11/10/01/00 {share_pseudo.round(3).tolist()} pos rate {r0.round(3).tolist()}', flush=True)
                for i, nm in enumerate(NAMES):
                    print(f'      {nm:8s} pseudo A {ea[i]:.3f} B {eb[i]:.3f} | test-calibrated A {ma[i]:.3f} B {mb[i]:.3f} B-A {md[i]:+.3f}+-{sd[i]:.3f}'
                          f' | P(box) round {lik["round"][i]:.4f} trunc {lik["trunc"][i]:.4f}', flush=True)
    json.dump(rows, open(f'scratch/s5/sk_metric_{A_NAME}.json', 'w'))

import sys
import numpy as np
from r4_mix_lib import *

# Variants of the level-split K-class Poisson mixture, each evaluated like l4x:
# LR C=0.01 on the round-2 top-30 + pp / llr / pp x paid of the new classes, bootstrap against l4x.
#   l4    : refit of the round-3 model (train users at 11-20), sanity check
#   td    : transductive fit, train users + test users at 11-20 (unsupervised)
#   sv    : l4 classes, posteriors also use "still subscribed at the cut": - m_c * exposure, m_c fitted fold-wise
#   tdsv  : td classes + the same survival term
#   ss    : semi-supervised EM, the cancel outcome (cancel flag ~ Poisson(m_c * exposure)) is a 29th column,
#           fitted fold-wise on training-fold users only; posteriors = behaviour + survival
#   sst   : ss + the test users (not cancelled by 11-20) as extra fit rows
#   sstn  : sst classes, posteriors from behaviour only (no survival term)
# usage: r4_mix_run.py l4,td,sv K a   (K classes, a = MAP pseudo-counts)
VAR = sys.argv[1].split(',')
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
A = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
SAVE = len(sys.argv) > 4 and sys.argv[4] == 'save'
Oh, Eh, Sh, ph = O_all[h], E_all[h], S_all[h], paid_all[h]

# reference classes for the order: the l4 fit (K = 4) or a plain fit with K classes
if K == 4 and A == 0:
    pi_ref, r_ref = np.array(L4['pi']), np.array(L4['r'])
else:
    pi_ref, r_ref, _ = em(O20, E20, K, a=A)
print(f'K={K} a={A} reference pi', pi_ref.round(3), flush=True)


def fit_m(lb, cancel, S, iters=100):
    """survival multipliers m_c with the classes fixed: cancel ~ Poisson(m_c * S), lb = behaviour log-lik"""
    m = np.ones(lb.shape[1])
    for it in range(iters):
        ll = lb + np.outer(cancel, np.log(m)) - np.outer(S, m)
        g = np.exp(ll - logsumexp(ll, 1)[:, None])
        m = (g.T @ cancel) / (g.T @ S)
    return m


def show_classes(pi, r, m=None, tag=''):
    g = np.exp(logpost(O20, E20, pi, r))
    churn = (g * cancel20[:, None]).sum(0) / g.sum(0)
    print(f'  {tag} pi', pi.round(3), 'churn', churn.round(3), '' if m is None else f'm {np.round(m, 2)}', flush=True)


def const(F, Ft):
    return lambda f: (F, Ft)


results = {}
for v in VAR:
    tag = f'mix{v}' + ('' if K == 4 else f'k{K}') + ('' if A == 0 else f'a{A:g}')
    if v in ('l4', 'td', 'sv', 'tdsv'):
        if v in ('l4', 'sv'):
            pi, r, _ = em(O20, E20, K, a=A)
        else:
            pi, r, _ = em(np.vstack([O20, O_te]), np.vstack([E20, E_te]), K, a=A)
        p = align(r, r_ref)
        pi, r = pi[p], r[p]
        if v == 'l4' and K == 4 and A == 0:
            print('  max |pi - stored|, |r - stored|: %.2e %.2e' % (np.abs(pi - pi_ref).max(), np.abs(r - r_ref).max()))
        if v in ('l4', 'td'):
            show_classes(pi, r, tag=v)
            F, fn = feats_from(logpost(Oh, Eh, pi, r), ph, tag)
            Ft, _ = feats_from(logpost(O_te, E_te, pi, r), paid_te, tag)
            fn_ = const(F, Ft)
        else:
            lb20 = O20 @ np.log(r).T - E20 @ r.T + np.log(pi)[None, :]
            ms = [fit_m(lb20[fo20 != f], cancel20[fo20 != f], S20[fo20 != f]) for f in range(5)]
            show_classes(pi, r, ms[0], tag=v + ' fold0')

            def fn_(f, pi=pi, r=r, ms=ms):
                F, _ = feats_from(logpost(Oh, Eh, pi, r, Sh, ms[f]), ph, tag)
                Ft, _ = feats_from(logpost(O_te, E_te, pi, r, S_te, ms[f]), paid_te, tag)
                return F, Ft
            _, fn = feats_from(np.zeros((2, K)), np.zeros(2), tag)
    elif v in ('ss', 'sst', 'sstn'):
        fits = []
        for f in range(5):
            t = fo20 != f
            Of = np.column_stack([O20[t], cancel20[t]])
            Ef = np.column_stack([E20[t], S20[t]])
            if v != 'ss':
                Of = np.vstack([Of, np.column_stack([O_te, np.zeros(len(O_te))])])
                Ef = np.vstack([Ef, np.column_stack([E_te, S_te])])
            pi, r, _ = em(Of, Ef, K, a=A)
            p = align(r, r_ref)
            fits.append((pi[p], r[p]))
            show_classes(pi[p], r[p], r[p][:, -1], tag=f'{v} fold{f}')

        def fn_(f, fits=fits, v=v):
            pi, r = fits[f]
            m = None if v == 'sstn' else r[:, -1]
            F, _ = feats_from(logpost(Oh, Eh, pi, r, None if m is None else Sh, m), ph, tag)
            Ft, _ = feats_from(logpost(O_te, E_te, pi, r, None if m is None else S_te, m), paid_te, tag)
            return F, Ft
        _, fn = feats_from(np.zeros((2, K)), np.zeros(2), tag)
    oof, pt, met = lr_cv(fn_, fn, f'lr30 + {tag}')
    boot(oof)
    results[tag] = (oof, pt, met)
    if SAVE:
        s3kit.save(tag, oof, pt, met)

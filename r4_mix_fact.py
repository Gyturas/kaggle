import sys
import itertools
import numpy as np
from r4_mix_lib import *

# Factorial latent model: every user has 3 binary traits (happy, angry, ad-heavy) that can co-occur,
#   O[page, level] ~ Poisson(E * exp(b0 + sum_t z_t * b_t))   (log-additive trait effects per dimension)
# The prior over the 8 trait combinations is free (traits may be correlated). EM, the M-step is a small
# Poisson GLM per dimension (Newton). Started from the l4 classes (normal, happy, angry, ad-heavy).
# Features: posterior P(trait) , its log-odds and P(trait) x paid for the 3 traits (+ optional combos).
# usage: r4_mix_fact.py [save] [surv]
SAVE = 'save' in sys.argv
Z = np.array(list(itertools.product([0, 1], repeat=3)))     # 8 combos, columns = happy, angry, ad-heavy
X = np.column_stack([np.ones(8), Z])


def em_fact(O, E, iters=300, a=0.0):
    r4 = np.array(L4['r'])
    beta = np.vstack([np.log(r4[0]), np.log(r4[1:]) - np.log(r4[0])])     # (4, d)
    pi4 = np.array(L4['pi'])
    w = np.array([pi4[0], pi4[3], pi4[2], 0.01, pi4[1], 0.01, 0.01, 0.005])   # order of Z rows: 000,001,010,...
    w /= w.sum()
    for it in range(iters):
        lr = X @ beta
        ll = O @ lr.T - E @ np.exp(lr).T + np.log(w)[None, :]
        lz = logsumexp(ll, 1)
        g = np.exp(ll - lz[:, None])
        w = np.clip(g.mean(0), 1e-5, None)
        w /= w.sum()
        A, B = g.T @ O + a / 8, g.T @ E + a / 8                    # (8, d) sufficient statistics (+ prior)
        for nt in range(2):
            mu = B * np.exp(X @ beta)
            grad = X.T @ (A - mu)
            H = np.einsum('zi,zj,zd->dij', X, X, mu) + 1e-6 * np.eye(4)[None]
            beta = beta + np.linalg.solve(H, grad.T[:, :, None])[:, :, 0].T
    return w, beta, float(lz.sum())


def post_fact(O, E, w, beta, S=None, m=None):
    lr = X @ beta
    ll = O @ lr.T - E @ np.exp(lr).T + np.log(w)[None, :]
    if S is not None:
        ll = ll - np.outer(S, m)
    return ll - logsumexp(ll, 1)[:, None]


def feats_fact(lg, paid, tag):
    g = np.exp(lg)
    out, fn = [], []
    for t, nm in enumerate(['h', 'a', 'd']):
        pt = np.clip(g[:, Z[:, t] == 1].sum(1), 1e-12, 1 - 1e-12)
        out += [pt, np.log(pt) - np.log1p(-pt), pt * paid]
        fn += [f'pp_{tag}_{nm}', f'llr_{tag}_{nm}', f'pp_{tag}xp_{nm}']
    return np.column_stack(out), fn


w, beta, L = em_fact(O20, E20)
print('combo prior (happy, angry, adheavy):')
g20 = np.exp(post_fact(O20, E20, w, beta))
for j, z in enumerate(Z):
    print('  ', z, 'share %.3f' % w[j], 'churn %.3f' % ((g20[:, j] * cancel20).sum() / g20[:, j].sum()))
for t, nm in enumerate(['happy', 'angry', 'adheavy']):
    big = [(names[j], np.exp(beta[t + 1, j])) for j in range(len(names)) if abs(beta[t + 1, j]) > np.log(1.25)]
    print(f'  {nm}: ' + ' '.join(f'{n}x{v:.2f}' for n, v in big))
print('loglik factorial %.1f' % L, '| l4 %.1f' % em(O20, E20, 4, init=(np.array(L4['pi']), np.array(L4['r'])), iters=1)[2])

Oh, Eh, ph = O_all[h], E_all[h], paid_all[h]
F, fn = feats_fact(post_fact(Oh, Eh, w, beta), ph, 'fx')
Ft, _ = feats_fact(post_fact(O_te, E_te, w, beta), paid_te, 'fx')
oof, pt, met = lr_cv(lambda f: (F, Ft), fn, 'lr30 + factorial traits (fx)')
boot(oof)
if SAVE:
    s3kit.save('mixfx', oof, pt, met)
# factorial traits together with the l4 classes
pi4, r4 = np.array(L4['pi']), np.array(L4['r'])
G, gn = feats_from(logpost(Oh, Eh, pi4, r4), ph, 'l4')
Gt, _ = feats_from(logpost(O_te, E_te, pi4, r4), paid_te, 'l4')
oof2, pt2, met2 = lr_cv(lambda f: (np.hstack([G, F]), np.hstack([Gt, Ft])), gn + fn, 'lr30 + l4x + fx')
boot(oof2)
if SAVE:
    s3kit.save('mixl4fx', oof2, pt2, met2)
np.savez('scratch/s4/mix_fact_params.npz', w=w, beta=beta)

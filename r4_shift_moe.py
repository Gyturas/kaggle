import sys, time
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from r4_shift_common import *

# shift agent, step 3: structural model that cannot over-extrapolate in the type evidence
#   P(churn | x) = sum_k P(k | x) * sigmoid(w_k . z)
#   gates P(k | x) = posteriors of the level-split K=4 mixture (fixed, no labels used),
#   experts = LR on the non-type features z, one per class, fitted by EM with the gates fixed:
#     iteration 0: weights = gates; then weights = responsibilities  g_k p_k(y|z) / sum_j g_j p_j(y|z)
# argv: zset (A = top-30 without type / evidence-scaled features, B = A + round-2 pp_), C, EM iterations, designs,
#       optional 'temp<n>' = gates from tempered posteriors (data part x min(1, n / songs))
ZSET = sys.argv[1] if len(sys.argv) > 1 else 'A'
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
NIT = int(sys.argv[3]) if len(sys.argv) > 3 else 3
DES = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('N', 'T')
GATE = sys.argv[5] if len(sys.argv) > 5 else 'raw'
SAVE = len(sys.argv) > 6 and sys.argv[6] == 'save'

TYPE = ['pp_adh', 'llr_adh', 'pp_happy', 'llr_happy', 'llr_angry', 'pp_angry', 'z_ad', 'z_down']
z_names = [c for c in top30 if c not in TYPE]
if ZSET == 'B':
    z_names += ['pp_adh', 'pp_happy', 'pp_angry']


def gates(frame):
    if GATE == 'raw':
        s = np.ones(frame.height)
    else:
        s = np.minimum(1.0, float(GATE[4:]) / np.maximum(frame['song_all'].to_numpy().astype(np.float64), 1.0))
    return np.exp(l4_logpost(frame, s))


G, Gt = gates(tr), gates(te)
Z, Zt = cols(tr, z_names), cols(te, z_names)
print('z features', len(z_names), z_names, flush=True)
print('gate means train eval cuts', G[np.isin(cut, k.ev_cuts)].mean(0).round(3), 'test', Gt.mean(0).round(3),
      '| mean max gate: eval %.3f test %.3f' % (G[np.isin(cut, k.ev_cuts)].max(1).mean(), Gt.max(1).mean()), flush=True)


def fit_predict_all(a, b_rows_list):
    """fit the experts on rows a (EM), return predictions per iteration for each matrix in b_rows_list"""
    A, Bs = s3kit.prep_lr(Z[a], np.vstack([Z[r] if isinstance(r, np.ndarray) and r.dtype == bool else r for r in b_rows_list]), z_names)
    y = y14[a]
    g = G[a]
    hresp = g.copy()
    models = [LogisticRegression(C=C, max_iter=2000, warm_start=True) for _ in range(4)]
    preds = []
    for it in range(NIT + 1):
        P = np.zeros((len(y), 4))
        for j in range(4):
            keep = hresp[:, j] > 1e-4
            models[j].fit(A[keep], y[keep], sample_weight=hresp[keep, j])
            P[:, j] = models[j].predict_proba(A)[:, 1]
        lik = np.where(y[:, None] == 1, P, 1 - P)
        hresp = g * lik
        ll = np.log(hresp.sum(1)).mean()
        hresp /= hresp.sum(1, keepdims=True)
        PB = np.column_stack([m.predict_proba(Bs)[:, 1] for m in models])
        preds.append(PB)
    return preds, ll


res = {}
for d in DES:
    oofs = [np.full(len(cut), np.nan) for _ in range(NIT + 1)]
    pts = [np.zeros(te.height) for _ in range(NIT + 1)]
    for f in range(5):
        a, b = train_mask(d, f), fo == f
        preds, ll = fit_predict_all(a, [b, Zt])
        nb = b.sum()
        for it, PB in enumerate(preds):
            gb = np.vstack([G[b], Gt])
            p = (gb * PB).sum(1)
            oofs[it][b] = p[:nb]
            pts[it] += p[nb:] / 5
        print(f'  design {d} fold {f} train ll {ll:.4f} | {time.time() - T0:.0f}s', flush=True)
    for it in range(NIT + 1):
        metrics(oofs[it], f'moe {ZSET} C={C} {GATE} it{it} [{d}]')
    res[d] = (oofs[-1], pts[-1], oofs[0], pts[0])
np.savez(f'scratch/s4/shift_oof_moe{ZSET}_C{C}_{GATE}.npz', **{d: res[d][0].astype(np.float32) for d in DES},
         **{d + '_it0': res[d][2].astype(np.float32) for d in DES})
if SAVE and 'N' in res:
    np.save(f'scratch/s4/shift_te_moe{ZSET}_C{C}_{GATE}.npy', res['N'][1])
    np.save(f'scratch/s4/shift_te_moe{ZSET}_C{C}_{GATE}_it0.npy', res['N'][3])
    oof = res['N'][0][hidx]
    r = k.report(oof, f'shift_moe{ZSET} (EM {NIT} it)')
    base_oof = np.load('scratch/s3/base_r2blend_oof.npy')
    b = k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base_oof), '   + 0.5 base blend')
    r['blend_auc_s3'], r['blend_acc_s3'] = b['auc_s3'], b['acc_s3']
    s3kit.save(f'shift_moe{ZSET}', oof, res['N'][1], r)

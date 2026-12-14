import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from r4_shift_common import *

# shift agent, step 3b: "gated LR" = logit P = sum_k P(k|x) * (b_k + w_k . z)
# the class posteriors only enter through bounded products, so a sharper posterior (more history) can only move a user
# towards one class expert, never past it. One LR on the products g_k * z_j (z prepped with s3kit.prep_lr).
# argv: zset (A / B as in r4_shift_moe.py), C, designs, 'save' -> also fit test predictions (design N)
ZSET = sys.argv[1] if len(sys.argv) > 1 else 'B'
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
DES = tuple(sys.argv[3].split(',')) if len(sys.argv) > 3 else ('N', 'T')
SAVE = len(sys.argv) > 4 and sys.argv[4] == 'save'
TYPE = ['pp_adh', 'llr_adh', 'pp_happy', 'llr_happy', 'llr_angry', 'pp_angry', 'z_ad', 'z_down']
z_names = [c for c in top30 if c not in TYPE] + (['pp_adh', 'pp_happy', 'pp_angry'] if ZSET == 'B' else [])
G, Gt = np.exp(l4_logpost(tr, np.ones(tr.height))), np.exp(l4_logpost(te, np.ones(te.height)))
Z, Zt = cols(tr, z_names), cols(te, z_names)


def expand(A, g):
    return np.hstack([g] + [A * g[:, [j]] for j in range(4)])


def fp(X_, a, b, Xt, y):
    BB = Z[b] if Xt is None else np.vstack([Z[b], Zt])
    gb = G[b] if Xt is None else np.vstack([G[b], Gt])
    A, B = s3kit.prep_lr(Z[a], BB, z_names)
    m = LogisticRegression(C=C, max_iter=3000).fit(expand(A, G[a]), y[a])
    p = m.predict_proba(expand(B, gb))[:, 1]
    return [p[:b.sum()], None if Xt is None else p[b.sum():]]


res = cv(fp, Z, Zt if SAVE else None, DES)
out = {d: metrics(res[d][0], f'gated LR {ZSET} C={C} [{d}]') for d in DES}
if 'N' in out and 'T' in out:
    print(f'{"":34s} loss N->T: eval S3 {out["N"]["auc_s3"] - out["T"]["auc_s3"]:+.4f}  tw {out["N"]["auc_s3_tw"] - out["T"]["auc_s3_tw"]:+.4f}'
          f'  late S3 {out["N"]["late_s3"] - out["T"]["late_s3"]:+.4f}', flush=True)
np.savez(f'scratch/s4/shift_oof_gx{ZSET}_C{C}.npz', **{d: res[d][0].astype(np.float32) for d in DES})
if SAVE:
    np.save(f'scratch/s4/shift_te_gx{ZSET}_C{C}.npy', res['N'][1])

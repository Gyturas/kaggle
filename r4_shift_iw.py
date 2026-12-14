import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from r4_shift_common import *
from r4_shift_reps import build

# shift agent: covariate-shift weights for the LR. The test users are heavier (median 679 songs at 11-20 against
# 268-313 at the eval cuts), so training rows get weight = test share / train share of their song_all decile
# (test deciles, no labels used), clipped at CLIP and normalised to mean 1.  argv: representation, C, clip, designs
REP = sys.argv[1] if len(sys.argv) > 1 else 'song'
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
CLIP = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
DES = tuple(sys.argv[4].split(',')) if len(sys.argv) > 4 else ('N', 'T')
X, Xt, names, tf = build(REP)
b_all = np.digitize(song, edges)


def fp(X_, a, b, Xt_, y):
    sh = np.bincount(b_all[a], minlength=10) / a.sum()
    w = np.clip(share_te[b_all[a]] / np.maximum(sh[b_all[a]], 1e-9), 0, CLIP)
    w = w / w.mean()
    Xa, Xb = X_[a], X_[b]
    if tf is not None:
        Xa, Xb = tf(Xa, Xb)
    A, B = s3kit.prep_lr(Xa, Xb, names)
    m = LogisticRegression(C=C, max_iter=3000).fit(A, y[a], sample_weight=w)
    return [m.predict_proba(B)[:, 1], None]


res = cv(fp, X, None, DES)
for d in DES:
    metrics(res[d][0], f'{REP} iw clip{CLIP} C={C} [{d}]')
np.savez(f'scratch/s4/shift_oof_{REP}_iw{CLIP:g}.npz', **{d: res[d][0].astype(np.float32) for d in DES})

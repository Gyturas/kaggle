import sys
import numpy as np
import lightgbm as lgb
from r4_shift_common import *

# shift agent, step 4: LightGBM vs LR under the history-length shift (trees saturate instead of extrapolating)
# same features as the l4x LR (top-30 + pp_l4 + llr_l4 + pp_l4xp), normal CV 'N' vs time-extrapolation CV 'T'
DES = tuple(sys.argv[1].split(',')) if len(sys.argv) > 1 else ('N', 'T')
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
REP = sys.argv[3] if len(sys.argv) > 3 else 'raw'      # feature representation from r4_shift_reps.build
if REP == 'raw':
    names = top30 + L4P + L4L + L4X
    X = cols(tr, names).astype(np.float32)
else:
    from r4_shift_reps import build
    X, _, names, _ = build(REP)
    X = X.astype(np.float32)
params = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=2, seed=0)


def fp(X_, a, b, Xt, y):
    m = lgb.train(params, lgb.Dataset(X_[a], y[a]), ROUNDS)
    return [m.predict(X_[b]), None]


res = cv(fp, X, None, DES)
out = {d: metrics(res[d][0], f'lgb top30+l4x {REP} [{d}]') for d in DES}
if 'N' in out and 'T' in out:
    print(f'{"":34s} loss N->T: eval S3 {out["N"]["auc_s3"] - out["T"]["auc_s3"]:+.4f}  tw {out["N"]["auc_s3_tw"] - out["T"]["auc_s3_tw"]:+.4f}'
          f'  late S3 {out["N"]["late_s3"] - out["T"]["late_s3"]:+.4f}', flush=True)
np.savez('scratch/s4/shift_oof_lgb.npz' if REP == 'raw' else f'scratch/s4/shift_oof_lgb_{REP}.npz', **{d: res[d][0].astype(np.float32) for d in DES})

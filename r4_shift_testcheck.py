import sys
import numpy as np
from scipy.stats import spearmanr
from r4_shift_common import *
from r4_shift_reps import build

# shift agent: how far does the test sit outside the training range, per feature, after the LR preprocessing?
# prep_lr fitted on all harness rows (cuts <= 11-06); compare eval rows (10-31..11-06), late rows (11-13) and the test
V = sys.argv[1] if len(sys.argv) > 1 else 'raw'
X, Xt, names, _ = build(V)
print('representation', V)
A, B = s3kit.prep_lr(X[h], np.vstack([X[np.isin(cut, k.ev_cuts)], X[cut == late_cuts[-1]], Xt]), names)
ne = np.isin(cut, k.ev_cuts).sum()
nl = (cut == late_cuts[-1]).sum()
E, Lt, T = B[:ne], B[ne:ne + nl], B[ne + nl:]
print(f'{"feature":14s} {"eval mean/sd":>14s} {"11-13 mean/sd":>14s} {"test mean/sd":>14s}  test |x|=5 share')
for j, n in enumerate(names):
    if n.startswith(('llr_', 'z_', 'pp_')) or n in ('sess_per_day', 'hz_all', 'risk_per_day', 'active_frac', 'paid'):
        print(f'{n:14s} {E[:, j].mean():+6.2f}/{E[:, j].std():5.2f}  {Lt[:, j].mean():+6.2f}/{Lt[:, j].std():5.2f}  '
              f'{T[:, j].mean():+6.2f}/{T[:, j].std():5.2f}   {np.mean(np.abs(T[:, j]) >= 4.999):.3f}')

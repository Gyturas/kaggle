import numpy as np
import sys
sys.path.insert(0, 'scratch')
from r5_metric import metrics, k  # noqa: E402  (reuses the pseudo-test code; prints its own tables first)

# expected public score vs share q under the round-5 scenario weights:
#   balanced accuracy, S3 design, pi .23/.26/.29 (weights .2/.35/.2); accuracy, S3 design, pi .42/.46 (.125/.125)
SC = [('bacc', 0.23, 0.20), ('bacc', 0.26, 0.35), ('bacc', 0.29, 0.20), ('acc', 0.42, 0.125), ('acc', 0.46, 0.125)]
qs = np.round(np.arange(0.32, 0.46, 0.02), 2)
for nm in ['base_r2blend', 'audit_lr30_l4chxp', 'audit_blend_lr7_lgb3', 'audit_hedge_blend']:
    s = np.load(f'scratch/s3/{nm}_oof.npy')
    tab = {}
    for q in qs:
        v = 0
        for met, pi, w in SC:
            if met == 'bacc':
                v += w * metrics(s, pi, q, 'S3')[1]
            else:
                v += w * k.acc(s, pi, q, 'S3')
        tab[q] = v
    print(f'{nm:22s} ' + ' '.join(f'{q:.2f}:{v:.4f}' for q, v in tab.items()) + f' | best {max(tab, key=tab.get):.2f}')

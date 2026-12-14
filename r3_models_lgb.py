import sys
import numpy as np
from r3_models_common import *

# LightGBM variants on label ym14 (all 37 cuts), all features unless stated; several round counts per run
setups = {
    'base': (BASE, None, [300, 450]),
    'smooth': (dict(BASE, num_leaves=5, min_child_samples=1000, learning_rate=0.05, feature_fraction=0.3, lambda_l2=30), None, [400, 700]),
    'xt': (dict(BASE, extra_trees=True, min_child_samples=500, learning_rate=0.05), rank[:120], [300, 450]),
    'top120': (BASE, rank[:120], [300, 450]),
}
y = lab['ym14']
rows = train_rows(y)
for name in sys.argv[1:]:
    params, feats, rl = setups[name]
    out = cv_lgb(params, max(rl), y, rows, feats=feats, rounds_list=rl)
    best = None
    for r, (oof, pt) in out.items():
        res = show(oof, f'lgb {name} ym14 {r} rounds')
        if best is None or res['auc_s3'] > best[0]['auc_s3']:
            best = (res, oof, pt)
    s3kit.save(f'models_lgb_{name}', best[1], best[2], best[0])

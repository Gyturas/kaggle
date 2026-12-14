import numpy as np
from r3_models_common import *

# LightGBM (base params) on the top-120 features: which label / which training rows?
#   y14  = cancel within 14 days, harness cuts only (<= 11-06)
#   ym14 = same, plus the late cuts 11-07..11-13 with the window cut at 11-20 (7-13 days)
#   ym21 = 21-day window (cut at 11-20), all 37 cuts
#   y7   = round-2 style: 7-day label, all 37 cuts
feats = rank[:120]
setups = [('y14', lab['y14'], h), ('ym14', lab['ym14'], None), ('ym21', lab['ym21'], None), ('y7', lab['y7'], None)]
for name, y, extra in setups:
    rows = train_rows(y, extra)
    out = cv_lgb(BASE, 450, y, rows, feats=feats, rounds_list=[200, 300, 450])
    for r, (oof, pt) in out.items():
        res = show(oof, f'lgb120 {name} {r} rounds')
        if r == 300:
            s3kit.save(f'models_lgb120_{name}', oof, pt, res)

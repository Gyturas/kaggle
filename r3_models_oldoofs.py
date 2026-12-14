import numpy as np
import polars as pl
from r3_models_common import *

# score the OOF files left from round 2 on the S3 harness (free blend candidates)
full_cut = meta['cut'].to_numpy()
for f in ['oof3_lr20', 'oof3_lr30', 'oof3_lr45', 'oof3_lr60', 'oof4_lr20', 'oof4_lr25', 'oof4_lr30', 'oof4_lr45',
          'oof4_lgb7', 'oof4_lgb14', 'oof5_lgb600', 'oof5_lgb31', 'oof5_cat60', 'oof5_lr20bal',
          'oof6_spline_0.01', 'oof6_spline_0.003', 'oof6_spline+paid_0.01', 'oof2_s1_y7', 'oof2_s1_y14', 'oof2_s1_y21']:
    p = np.load(f'scratch/{f}.npy')[h]
    r = k.report(p, f)

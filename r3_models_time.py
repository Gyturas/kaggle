import time
import numpy as np
import lightgbm as lgb
from r3_models_common import *

# timing check: one fold of the base LightGBM with 2 threads
y = lab['y14']
a = np.where((fo != 0) & ~np.isnan(y) & h)[0]
t = time.time()
Xa = X[a]
ds = lgb.Dataset(Xa, y[a])
ds.construct()
print('rows', len(a), 'dataset', round(time.time() - t, 1), 's', flush=True)
t = time.time()
m = lgb.train(BASE, ds, 100)
print('100 rounds', round(time.time() - t, 1), 's', flush=True)

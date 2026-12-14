import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from datetime import datetime, timedelta
from sklearn.metrics import roc_auc_score, average_precision_score

# usage: exp.py W min_cut(YYYY-MM-DD) [feature set]
W = int(sys.argv[1])
min_cut = datetime.fromisoformat(sys.argv[2])
fs = sys.argv[3] if len(sys.argv) > 3 else 'all'

tr = pl.read_parquet('train_feats.parquet').filter(pl.col(f'y{W}').is_not_null())
drop = ['userId', 'cut', 'y7', 'y10', 'y14', 'state', 'plat', 'browser']
cols = [c for c in tr.columns if c not in drop]
if fs == 'old':
    cols = [c for c in cols if not (c.startswith('oe') or c.startswith('z_') or c.endswith('_allp') or c == 'paid_song_frac')]
if fs == 'trait':
    keep = ('oe_', 'z_', 'oep_', 'oef_', 'r_')
    cols = [c for c in cols if c.startswith(keep)] + ['paid', 'paid_song_frac', 'paid_frac_7', 'tenure', 'span', 'n_per_day', 'song_per_day',
                                                     'active_frac', 'sess_per_day', 'h_last', 'n_7', 'n_14', 'song_7', 'risk_7', 'risk_14',
                                                     'risk_per_day', 's_n_mean', 's_dur_mean', 'hour_mean', 'male']

params = dict(objective='binary', learning_rate=0.02, num_leaves=15, min_child_samples=200,
              feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
              verbose=-1, n_jobs=8)

va_start = datetime(2018, 11, 20) - timedelta(days=W + 6)  # last 7 cut dates are validation
va = tr.filter(pl.col('cut') >= va_start)
trn = tr.filter(pl.col('cut') + timedelta(days=W) <= va_start, pl.col('cut') >= min_cut)
X, y = trn.select(cols).to_numpy(), trn[f'y{W}'].to_numpy()
Xv, yv = va.select(cols).to_numpy(), va[f'y{W}'].to_numpy()
m = lgb.train(params, lgb.Dataset(X, y, feature_name=cols), 2500, valid_sets=[lgb.Dataset(Xv, yv)],
              callbacks=[lgb.early_stopping(300, verbose=False)])
p = m.predict(Xv, num_iteration=m.best_iteration)
vc = va['cut'].to_numpy()
pc = [roc_auc_score(yv[vc == c], p[vc == c]) for c in np.unique(vc)]
print(f'W={W} min_cut={min_cut.date()} fs={fs} nfeat={len(cols)} train {len(y)} rows ({int(y.sum())} pos) '
      f'| val cuts {len(pc)} per-cut AUC {np.mean(pc):.4f} ± {np.std(pc):.4f} pooled AUC {roc_auc_score(yv, p):.4f} AP {average_precision_score(yv, p):.4f} it {m.best_iteration}')
if '-v' in sys.argv:
    imp = sorted(zip(m.feature_importance('gain'), cols), reverse=True)
    print('top:', ', '.join(f'{c} {g:.0f}' for g, c in imp[:40]))

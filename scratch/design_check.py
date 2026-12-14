import numpy as np, polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from datetime import datetime
# what would the two submitted files score under each test design? (old: S2 model top 50% -> 0.69, new: blend E top 42% -> 0.70)
tr = pl.read_parquet('train_feats_s1.parquet', columns=['cut', 'y7', 'y14', 'a7', 'a14'])
cut = tr['cut'].to_numpy()
y7, y14 = tr['y7'].cast(pl.Float64).to_numpy(), tr['y14'].cast(pl.Float64).to_numpy()
a7, a14 = tr['a7'].to_numpy() == 1, tr['a14'].to_numpy() == 1
L = lambda f: np.load(f'scratch/{f}.npy')
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
old = L('oof2_old')
E = {'lr': (L('oof3_lr20'), .2), 'spl': (L('oof6_spline_0.01'), .3), 'g7': (L('oof4_lgb7'), .2), 'g31': (L('oof5_lgb31'), .15), 'cat': (L('oof5_cat60'), .15)}
new_logit = sum(w * lg(p) for p, w in E.values())
d = lambda s: np.datetime64(datetime(2018, 11, s) if s < 32 else None)
win7 = (cut >= np.datetime64(datetime(2018, 11, 7))) & (cut <= np.datetime64(datetime(2018, 11, 13)))
win14 = (cut >= np.datetime64(datetime(2018, 10, 31))) & (cut <= np.datetime64(datetime(2018, 11, 6)))
designs = {
    'S1 W7 (all alive)': (win7, y7, np.ones(len(cut), bool)),
    'S2 W7 (active 7d)': (win7, y7, a7),
    'S1 W14 (all alive)': (win14, y14, np.ones(len(cut), bool)),
    'S3 W14 (active 14d)': (win14, y14, a14),
    'S2 W14 (active 7d)': (win14, y14, a7),
}
def acc_at(score, m, y, pi, q):
    out = []
    for c in np.unique(cut[m]):
        mm = m & (cut == c)
        ys = y[mm][np.argsort(-score[mm])]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum(); tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)
print(f'{"design":22s} {"AUC old/new":14s} | old@.50 / new@.42 for pi = .30 .35 .40 .45 .50')
for name, (win, y, negok) in designs.items():
    m = win & ~np.isnan(y) & ((y == 1) | negok)
    auc = [np.mean([roc_auc_score(y[m & (cut == c)], s[m & (cut == c)]) for c in np.unique(cut[m])]) for s in (old, new_logit)]
    row = []
    for pi in (0.30, 0.35, 0.40, 0.45, 0.50):
        row.append(f'{acc_at(old, m, y, pi, 0.50):.3f}/{acc_at(new_logit, m, y, pi, 0.42):.3f}')
    print(f'{name:22s} {auc[0]:.3f}/{auc[1]:.3f}   | ' + '  '.join(row))

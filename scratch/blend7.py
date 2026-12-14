import numpy as np
import cv2
from scipy.stats import rankdata
cut, Y = cv2.cut, cv2.Y
def rk(p):
    r = np.zeros(len(p))
    for c in np.unique(cut):
        m = cut == c
        r[m] = rankdata(p[m]) / m.sum()
    return r
def acc_at(pred, W, pi, q):
    out = []
    mk = cv2.ev_mask(W)
    for c in np.unique(cut[mk]):
        m = mk & (cut == c)
        ys = Y[W][m][np.argsort(-pred[m])]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum(); tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = np.searchsorted(cw, q)
        out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)
R = {n: rk(np.load(f'scratch/{f}.npy')) for n, f in [('lr', 'oof3_lr20'), ('spl', 'oof6_spline_0.01'), ('spl3', 'oof6_spline_0.003'),
     ('g7', 'oof4_lgb7'), ('g31', 'oof5_lgb31'), ('cat', 'oof5_cat60'), ('g14', 'oof4_lgb14')]}
blends = {
    'A 0.5 lr + 0.5 g7': {'lr': .5, 'g7': .5},
    'B 0.5 spl + 0.5 g7': {'spl': .5, 'g7': .5},
    'C .25 lr .25 spl .3 g7 .2 cat': {'lr': .25, 'spl': .25, 'g7': .3, 'cat': .2},
    'D .25 lr .25 spl .25 g7 .25 g31': {'lr': .25, 'spl': .25, 'g7': .25, 'g31': .25},
    'E .2 lr .3 spl .2 g7 .15 g31 .15 cat': {'lr': .2, 'spl': .3, 'g7': .2, 'g31': .15, 'cat': .15},
    'F .25 spl .25 spl3 .25 g7 .25 cat': {'spl': .25, 'spl3': .25, 'g7': .25, 'cat': .25},
}
print(f'{"blend":40s} acc@q.42 for pi=.38/.42/.46 (y7)   (y14)')
for name, w in blends.items():
    p = sum(v * R[k] for k, v in w.items())
    cv2.report(p, name)
    a7 = [acc_at(p, 7, pi, 0.42) for pi in (0.38, 0.42, 0.46)]
    a14 = [acc_at(p, 14, pi, 0.42) for pi in (0.38, 0.42, 0.46)]
    print(f'{"":34s} y7 ' + ' '.join(f'{a:.4f}' for a in a7) + '  | y14 ' + ' '.join(f'{a:.4f}' for a in a14) + f'  | mean {np.mean(a7 + a14):.4f}', flush=True)

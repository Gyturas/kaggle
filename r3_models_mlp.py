import numpy as np
from sklearn.neural_network import MLPClassifier
from r3_models_common import *

# small MLP on the prep_lr top-60 features, for diversity in the blend
# trained on every 2nd cut (consecutive cuts are nearly the same rows), label ym14
names = rank[:60]
fi = [cols.index(c) for c in names]
y = lab['ym14']
day = ((cut - cut.min()) // np.timedelta64(1, 'D')).astype(int)
rows = train_rows(y) & (day % 2 == 0)
for hid, alpha in [((32, 16), 1e-3)]:
    oof, pt = np.full(len(hidx), np.nan), np.zeros(len(Xt))
    for f in range(5):
        a = np.where((fo != f) & rows)[0]
        b = fo[hidx] == f
        A, B = s3kit.prep_lr(X[a][:, fi], np.vstack([X[hidx[b]][:, fi], Xt[:, fi]]), names)
        p = 0
        for seed in range(1):
            m = MLPClassifier(hidden_layer_sizes=hid, alpha=alpha, batch_size=1024, learning_rate_init=1e-3,
                              max_iter=25, early_stopping=True, n_iter_no_change=4, random_state=seed)
            p = p + m.fit(A, y[a]).predict_proba(B)[:, 1]
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
        print('fold', f, 'done', flush=True)
    r = show(oof, f'mlp {hid} alpha {alpha}')
    s3kit.save(f'models_mlp{hid[0]}', oof, pt, r)

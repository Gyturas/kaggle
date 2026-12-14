# 'either' label (cancel OR Submit Downgrade in the window): does the public pair fit, and where is the best q?
import numpy as np
import polars as pl
from datetime import datetime
import r5_skeptic_metric as M
from r5_skeptic_lib import hbin
from r5_skeptic_qcurve import QS

k, tr = M.k, M.tr
Bn = pl.read_parquet('scratch/s5/sk_bins.parquet', columns=['userId', 'bin', 'sdg'])
keys = tr.select('userId', 'cut').with_row_index('r')
L = np.load('scratch/s5/sk_labels_w.npz')
YE = {}
for W in (11.0, 14.0):
    dg = np.zeros(k.n)
    for c in k.ev_cuts:
        cd = datetime.fromisoformat(str(c.astype('datetime64[s]')))
        cb = hbin(cd); nb = int(round(2 * W))
        u = Bn.filter((pl.col('bin') >= cb) & (pl.col('bin') < cb + nb) & (pl.col('sdg') > 0))['userId'].unique()
        rows = keys.filter(pl.col('cut') == cd)
        dg[rows['r'].to_numpy()] = rows['userId'].is_in(u.implode()).to_numpy()
    y = L[f'y{W}'].copy()
    YE[W] = np.where(np.isnan(y), np.nan, np.maximum(np.nan_to_num(y), dg))
    print(f'W{W}: cancel share {np.nanmean(y[k.ev]):.4f}, either share {np.nanmean(YE[W][k.ev]):.4f}')
M.labels = lambda W: (YE[float(W)], L[f'a{float(W)}'])
rng = np.random.default_rng(0)
for W in (11, 14):
    for pi in (0.35, 0.40, 0.42, 0.45, 0.50):
        P = M.group_rates(W, 'S3', pi)
        r0 = P[:, 1] / P.sum(1)
        lik = np.zeros(len(M.NAMES)); ma = np.zeros(len(M.NAMES)); mb = np.zeros(len(M.NAMES))
        for kap, wk in [(0.8, .1), (0.9, .2), (1.0, .4), (1.1, .2), (1.2, .1)]:
            r = M.calibrate(r0, pi, kap)
            for fr in (0.3, 0.4, 0.5):
                h, a_, b_, d_, s_ = M.mc(r, fr, rng, 4000, ((0.685, 0.695), (0.695, 0.705)))
                lik += wk / 3 * h; ma += wk / 3 * a_; mb += wk / 3 * b_
        print(f'either W{W} S3 pi {pi:.2f}: ' + ' | '.join(f'{n} {ma[i]:.3f}/{mb[i]:.3f} P {1000 * lik[i]:.1f}' for i, n in enumerate(M.NAMES) if n in ('acc', 'bacc', 'macroF1', 'wF1', 'F1')), flush=True)
# q-curve of the final model under the either label (accuracy)
from r5_skeptic_qcurve import curve
s = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
import r5_skeptic_qcurve as Q
Q.labels = M.labels
for W in (11, 14):
    for pi in (0.42, 0.45):
        v = Q.curve(s, W, 'S3', pi)[M.NAMES.index('acc')]
        print(f'final model, accuracy, either label W{W} pi {pi}: best q {QS[np.argmax(v)]:.2f} | ' + ' '.join(f'{q:.2f}:{x:.4f}' for q, x in zip(QS, v)))
        v = Q.curve(s, W, 'S3', pi)[M.NAMES.index('bacc')]
        print(f'final model, bacc,     either label W{W} pi {pi}: best q {QS[np.argmax(v)]:.2f} | ' + ' '.join(f'{q:.2f}:{x:.4f}' for q, x in zip(QS, v)))

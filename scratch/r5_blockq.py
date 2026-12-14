import numpy as np
import polars as pl
from scipy.optimize import minimize
from datetime import datetime, timedelta
import s3kit

# round 5, last check: does the final file label the right share of each simulator run (block)?
# (1) churner share per block in the test, from the make-up fit (all post-11-20 cancellers are in the test)
# (2) pseudo-test on the eval cuts (S3, 11-day labels) weighted to the test's block counts and those shares:
#     best global share q vs best share per block (bacc is a sum over blocks, so each block can be tuned on its own)
# (3) compare with the shares per block in submission_final.csv

src = open('scratch/r5_cellfit.py').read()
exec(src[src.index('# ---------- (2) test make-up'):src.index("for nm, y in labs.items():")])
ae = emu['act_post'].to_numpy()
yc, yd = labs['cancel'], labs['downgrade only'] & ~labs['cancel']
hc = np.zeros(len(cells)); hd = np.zeros(len(cells)); a = np.zeros(len(cells))
for i, c in enumerate(cells):
    m = ce == c
    if m.sum() < 30:
        m = (ce // 5) == (c // 5)
    hc[i], hd[i] = yc[m].mean(), yd[m].mean()
    a[i] = ae[m & ~yc & ~yd].mean()
PC, PD = hc * N, hd * N
NA, NI = (1 - hc - hd) * a * N, (1 - hc - hd) * (1 - a) * N


def nll4(p):
    lam = np.exp(p[0]) * PC + np.exp(p[1]) * PD + np.exp(p[2]) * NA + np.exp(p[3]) * NI
    return (lam - T * np.log(lam)).sum()


r = min((minimize(nll4, x0, method='Nelder-Mead', options={'maxiter': 8000}) for x0 in ([0, -2, -2, -4], [-0.3, -1, -1.8, -3])), key=lambda r: r.fun)
sc = np.exp(r.x[0])
blk_c = cells // 10
n_b = np.array([T[blk_c == b].sum() for b in range(4)])
canc_fit = np.array([(sc * PC)[blk_c == b].sum() for b in range(4)])
# alternative: hazards per block from 11-09 -> 11-20, scaled so the total is the 732 known cancellations
haz = np.array([yc[emu['block'].to_numpy() == b].mean() for b in range(4)])
alive = np.array([N[blk_c == b].sum() for b in range(4)])
canc_732 = haz * alive * 732 / (haz * alive).sum()
print('test users per block', n_b.tolist())
print('cancellers in test, make-up fit:', np.round(canc_fit).astype(int).tolist(), 'share', np.round(canc_fit / n_b, 3).tolist())
print('cancellers in test, hazard x 732:', np.round(canc_732).astype(int).tolist(), 'share', np.round(canc_732 / n_b, 3).tolist())

# (3) the final file
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select(pl.col('userId').cast(pl.Int64).alias('id'), 'chunk')
sub = pl.read_csv('submission_final.csv').join(uc, on='id', how='left').filter(pl.col('id') != 1261737)
file_share = sub.group_by('chunk').agg(pl.col('target').mean()).sort('chunk')['target'].to_numpy()
print('final file: labelled share per block', np.round(file_share, 3).tolist(), '| overall', round(sub['target'].mean(), 3))

# (2) pseudo-test
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet')
lab = tr.select('userId', 'cut').join(lab, on=['userId', 'cut'], how='left')
assert (lab['userId'] == tr['userId']).all()
y11, a11 = lab['y11'].to_numpy(), lab['a11'].to_numpy()
ch = tr.select('userId').join(uc.select(pl.col('id').cast(pl.String).alias('userId'), 'chunk'), on='userId', how='left')['chunk'].to_numpy()
s = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
pop = k.ev & ~np.isnan(y11) & ((y11 == 1) | ((a11 == 1) & (y11 == 0)))
QS = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def per_block_curves(pi_b, rows):
    """for each block, TP/P and FP/N (global P, N of the weighted pseudo-test) when its top share q is labelled 1;
    averaged over the eval cuts"""
    gain = np.zeros((4, len(QS)))
    cuts = np.unique(k.cut[rows])
    for c in cuts:
        m = rows & (k.cut == c)
        P = (n_b * pi_b).sum(); Nn = (n_b * (1 - pi_b)).sum()
        for b in range(4):
            mb = m & (ch == b)
            yy = y11[mb][np.argsort(-s[mb], kind='stable')]
            wp = n_b[b] * pi_b[b] / max(yy.sum(), 1)
            wn = n_b[b] * (1 - pi_b[b]) / (len(yy) - yy.sum())
            w = np.where(yy == 1, wp, wn)
            cw = np.cumsum(w) / w.sum()
            tp = np.concatenate([[0], np.cumsum(w * (yy == 1))])
            fp = np.concatenate([[0], np.cumsum(w * (yy == 0))])
            for j, q in enumerate(QS):
                i = 0 if q == 0 else min(np.searchsorted(cw, q), len(cw) - 1) + 1
                gain[b, j] += 0.5 * (tp[i] / P - fp[i] / Nn) / len(cuts)
    return gain  # bacc = 0.5 + sum over blocks of gain at each block's share


def evaluate(pi_b, tag, rows=pop):
    g = per_block_curves(pi_b, rows)
    # global top-q needs the score order across blocks; do it directly
    best_glob = None
    for q in np.round(np.arange(0.30, 0.4601, 0.01), 2):
        vals, shares = [], np.zeros(4)
        for c in np.unique(k.cut[rows]):
            m = rows & (k.cut == c)
            w = np.zeros(m.sum())
            yy, bb = y11[m], ch[m]
            for b in range(4):
                mb = bb == b
                w[mb & (yy == 1)] = n_b[b] * pi_b[b] / max((mb & (yy == 1)).sum(), 1)
                w[mb & (yy == 0)] = n_b[b] * (1 - pi_b[b]) / (mb & (yy == 0)).sum()
            o = np.argsort(-s[m], kind='stable')
            cw = np.cumsum(w[o]) / w.sum()
            lab1 = np.zeros(m.sum(), bool)
            lab1[o[:min(np.searchsorted(cw, q), len(cw) - 1) + 1]] = True
            tpr = (w * lab1 * (yy == 1)).sum() / (w * (yy == 1)).sum()
            tnr = (w * ~lab1 * (yy == 0)).sum() / (w * (yy == 0)).sum()
            vals.append((tpr + tnr) / 2)
            shares += np.array([(w * lab1)[bb == b].sum() / w[bb == b].sum() for b in range(4)]) / len(np.unique(k.cut[rows]))
        v = np.mean(vals)
        if best_glob is None or v > best_glob[0]:
            best_glob = (v, q, shares)
    jb = g.argmax(1)
    v_blk = 0.5 + g[np.arange(4), jb].sum()
    # the final file's per-block shares applied in the pseudo-test
    jf = [int(np.argmin(np.abs(QS - fs))) for fs in file_share]
    v_file = 0.5 + g[np.arange(4), jf].sum()
    print(f'{tag}: global best q {best_glob[1]:.2f} bacc {best_glob[0]:.4f} (shares per block {np.round(best_glob[2], 2).tolist()}) | '
          f'per-block best shares {QS[jb].tolist()} bacc {v_blk:.4f} | file shares {np.round(file_share, 2).tolist()} bacc {v_file:.4f}')
    return g


for nm, cb in [('make-up fit', canc_fit), ('hazard x 732', canc_732)]:
    evaluate(cb / n_b, f'pi_b from {nm}')

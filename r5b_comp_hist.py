# round 5b, lens "test composition": what may 50 days of history (test) do to the within-block ranking, and so to
# the value of the candidate's per-block shares?
# (a) within-block AUC (S3-11) by cut for the 11-day blend with OOF to 11-09 (history 7..39 days), linear trend -> 50 days
# (b) binormal ROC per block fitted to the held-out cuts (probit-probit), then shifted to the extrapolated AUC:
#     candidate - current BA over pi_2 x AUC shift, with pi_0, pi_1, pi_3 at this lens's posterior mean
# (c) external total: cancellers among users who first appear after 11-20 (not in the test), from the arrival rate
import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

T_b = np.array([2077, 243, 300, 283])
CUR = np.array([651, 243, 195, 14]) / T_b
CAND = np.array([651, 238, 225, 6]) / T_b
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).filter(pl.col('cut') <= datetime(2018, 11, 9))
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet').filter(pl.col('cut') <= datetime(2018, 11, 9))
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = full.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
y, a = lab['y11'].to_numpy(), lab['a11'].to_numpy()
pop = ~np.isnan(y) & ((y == 1) | ((a == 1) & (y == 0)))
cut = full['cut'].to_numpy()
s = np.load('scratch/s5/r5_s3m_blend_b11_lgbym11_ns_oof9.npy')
hist = (cut - np.datetime64('2018-10-01')).astype('timedelta64[D]').astype(float)  # days of history at the cut

print('(a) within-block AUC by cut, 11-day blend (S3-11)')
rows = []
for c in np.unique(cut):
    m = pop & (cut == c)
    r = [roc_auc_score(y[m & (ch == b)], s[m & (ch == b)]) for b in range(4)]
    rows.append([float((c - np.datetime64('2018-10-01')).astype('timedelta64[D]').astype(float))] + r)
R = np.array(rows)
for b in range(4):
    sel = R[:, 0] >= 14
    sl, ic = np.polyfit(R[sel, 0], R[sel, 1 + b], 1)
    last = R[R[:, 0] >= 37, 1 + b].mean()
    print(f'  block {b}: AUC at 14-20 d {R[(R[:, 0] >= 14) & (R[:, 0] <= 20), 1 + b].mean():.3f} | 21-29 d {R[(R[:, 0] >= 21) & (R[:, 0] <= 29), 1 + b].mean():.3f}'
          f' | 30-36 d {R[(R[:, 0] >= 30) & (R[:, 0] <= 36), 1 + b].mean():.3f} | 37-39 d {last:.3f} | trend {100 * sl:+.2f} per 100 days... '
          f'per 10 days {10 * sl:+.4f} -> at 50 d {ic + sl * 50:.3f}')


# (b) binormal ROC per block from the held-out cuts: probit(TPR) = A + B probit(FPR)
def fit_binormal(b, lo, hi):
    A_, B_ = [], []
    for c in np.unique(cut[(cut >= np.datetime64(lo)) & (cut <= np.datetime64(hi))]):
        m = pop & (cut == c) & (ch == b)
        ss, yy = s[m], y[m]
        th = np.quantile(ss, np.linspace(0.03, 0.97, 40))
        tpr = np.array([(ss[yy == 1] > t).mean() for t in th]); fpr = np.array([(ss[yy == 0] > t).mean() for t in th])
        ok = (tpr > 0.005) & (tpr < 0.995) & (fpr > 0.005) & (fpr < 0.995)
        Bb, Aa = np.polyfit(norm.ppf(fpr[ok]), norm.ppf(tpr[ok]), 1)
        A_.append(Aa); B_.append(Bb)
    return np.mean(A_), np.mean(B_)


def auc_binormal(A, B):
    return norm.cdf(A / np.sqrt(1 + B ** 2))


def tf_binormal(A, B, pi, q):
    """TPR, FPR at block share q: solve on a fine grid of FPR"""
    f = np.linspace(1e-6, 1 - 1e-6, 200001)
    t = norm.cdf(A + B * norm.ppf(f))
    sh = pi * t + (1 - pi) * f
    i = np.searchsorted(sh, q)
    i = np.clip(i, 0, len(f) - 1)
    return t[i], f[i]


def ba_bin(params, shares, pi):
    C = pi * T_b; P = C.sum(); N = (T_b - C).sum()
    g = 0.5
    for b in range(4):
        A, B = params[b]
        tpr, fpr = tf_binormal(A, B, pi[b], shares[b])
        g += 0.5 * (C[b] * tpr / P - (T_b[b] - C[b]) * fpr / N)
    return g


par = {b: fit_binormal(b, '2018-11-07', '2018-11-09') for b in range(4)}
par_ev = {b: fit_binormal(b, '2018-10-31', '2018-11-06') for b in range(4)}
print('\n(b) binormal fits (held-out 11-07..11-09): ' + ' | '.join(f'b{b} A {par[b][0]:.3f} B {par[b][1]:.3f} AUC {auc_binormal(*par[b]):.3f}' for b in range(4)))
print('    binormal fits (eval 10-31..11-06):     ' + ' | '.join(f'b{b} A {par_ev[b][0]:.3f} B {par_ev[b][1]:.3f} AUC {auc_binormal(*par_ev[b]):.3f}' for b in range(4)))
POST = np.array([451.0, 137.0, 114.0, 21.5]) / T_b
for nm, P0 in (('held-out fit', par), ('eval fit', par_ev)):
    print(f'  candidate - current (BA points), {nm}; rows pi_2, cols: within-block AUC shift (all blocks) 0 / +0.01 / +0.02 / +0.03 / +0.04')
    for p2 in (0.32, 0.35, 0.38, 0.41, 0.44):
        row = []
        for dauc in (0.0, 0.01, 0.02, 0.03, 0.04):
            pp = {}
            for b in range(4):
                A, B = P0[b]
                target = auc_binormal(A, B) + dauc
                A2 = norm.ppf(target) * np.sqrt(1 + B ** 2)
                pp[b] = (A2, B)
            pv = POST.copy(); pv[2] = p2
            row.append(ba_bin(pp, CAND, pv) - ba_bin(pp, CUR, pv))
        print(f'    pi_2 {p2:.2f}: ' + ' '.join(f'{x:+.4f}' for x in row))
    # per block at the posterior mean and +0.02
    for dauc in (0.0, 0.02):
        pp = {b: (norm.ppf(auc_binormal(*P0[b]) + dauc) * np.sqrt(1 + P0[b][1] ** 2), P0[b][1]) for b in range(4)}
        C = POST * T_b; Pp = C.sum(); Nn = (T_b - C).sum()
        parts, opt = [], []
        for b in (1, 2, 3):
            t1, f1 = tf_binormal(*pp[b], POST[b], CAND[b]); t0, f0 = tf_binormal(*pp[b], POST[b], CUR[b])
            parts.append(f'b{b} {0.5 * (C[b] * (t1 - t0) / Pp - (T_b[b] - C[b]) * (f1 - f0) / Nn):+.4f}')
            qs = np.linspace(0.0 if b == 3 else 0.5, 0.12 if b == 3 else 1.0, 241)
            v = [0.5 * (C[b] * tf_binormal(*pp[b], POST[b], q)[0] / Pp - (T_b[b] - C[b]) * tf_binormal(*pp[b], POST[b], q)[1] / Nn) for q in qs]
            opt.append(f'b{b} {qs[int(np.argmax(v))]:.3f}')
        print(f'    posterior-mean pi, AUC shift {dauc:+.2f}: per block ' + ' '.join(parts) + ' | optimal shares ' + ' '.join(opt))

# (c) users first appearing after 11-20 and their cancellations
U = pl.read_parquet('scratch/s5/sk_users.parquet')
d = U.with_columns(fday=pl.col('first').dt.date()).group_by('fday').len().sort('fday')
arr = d['len'].to_numpy()
new = U.filter(pl.col('first') >= datetime(2018, 10, 20))
c11 = new.filter(pl.col('first') < datetime(2018, 11, 9)).select(n=pl.len(), c=((pl.col('cancel') - pl.col('first')).dt.total_seconds() < 11 * 86400).sum())
print(f'\n(c) first appearances/day, last 14 days mean {arr[-14:].mean():.1f} -> ~{11 * arr[-14:].mean():.0f} new users in 11-20..12-01 '
      f'(external 22,278 - 22,044 = 234); share cancelling within 11 days of first appearance (10-20..11-08 arrivals): '
      f'{c11["c"][0]}/{c11["n"][0]} = {c11["c"][0] / c11["n"][0]:.3f}; half-window exposure -> ~{234 * c11["c"][0] / c11["n"][0] * 0.5:.0f}'
      f'-{234 * c11["c"][0] / c11["n"][0]:.0f} of the 732 are not test users')

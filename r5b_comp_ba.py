# round 5b, lens "test composition": expected balanced accuracy of the current file's per-block shares vs the candidate's
# (and the per-block optimum) when pi_b is uncertain and the within-block ROC comes from the pseudo-test (S3-11)
#   ROC sources: final blend OOF on cut groups 10-15..10-21 / 10-22..10-30 / 10-31..11-06 (history ~17 / ~26 / ~33 days)
#                and the equivalent 11-day blend on 10-31..11-06 and the held-out 11-07..11-09 (~38 days)
#   BA on the test = 0.5 + 0.5 * sum_b [C_b TPR_b / P - (T_b - C_b) FPR_b / N],  C_b = pi_b T_b
#   TPR_b, FPR_b at the block share q_b: solve q_b = pi_b TPR + (1 - pi_b) FPR on each cut's block ROC (interpolated), mean over cuts
import numpy as np
import polars as pl
from datetime import datetime

T_b = np.array([2077, 243, 300, 283])
CUR = np.array([651, 243, 195, 14]) / T_b
CAND = np.array([651, 238, 225, 6]) / T_b
LEAD_PI = {'make-up (lead)': np.array([0.227, 0.55, 0.427, 0.079]), 'hazard x 732 (lead)': np.array([0.214, 0.561, 0.428, 0.079])}
# posterior for the number of test cancellers per block (this lens): normal approximations, see the log of r5b_comp_fit.py
POST_MEAN = np.array([451.0, 137.0, 114.0, 21.5])
POST_SD = np.array([22.0, 10.5, 10.5, 6.5])

full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).filter(pl.col('cut') <= datetime(2018, 11, 9))
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet').filter(pl.col('cut') <= datetime(2018, 11, 9))
assert (full['userId'] == lab['userId']).all() and (full['cut'] == lab['cut']).all()
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = full.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
y, a = lab['y11'].to_numpy(), lab['a11'].to_numpy()
pop = ~np.isnan(y) & ((y == 1) | ((a == 1) & (y == 0)))
cut = full['cut'].to_numpy()
uid = full['userId'].cast(pl.Int64).to_numpy()
uu, uinv = np.unique(uid, return_inverse=True)
H = int((cut <= np.datetime64('2018-11-06')).sum())
s_aud = np.full(len(cut), np.nan); s_aud[:H] = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
s_s3m = np.load('scratch/s5/r5_s3m_blend_b11_lgbym11_ns_oof9.npy')
assert len(s_s3m) == len(cut)
D = lambda s: np.datetime64(s)
GROUPS = {
    'audit 10-15..10-21': (s_aud, D('2018-10-15'), D('2018-10-21')),
    'audit 10-22..10-30': (s_aud, D('2018-10-22'), D('2018-10-30')),
    'audit 10-31..11-06 (eval)': (s_aud, D('2018-10-31'), D('2018-11-06')),
    's3m 10-31..11-06': (s_s3m, D('2018-10-31'), D('2018-11-06')),
    's3m 11-07..11-09 (held-out)': (s_s3m, D('2018-11-07'), D('2018-11-09')),
}


class ROC:
    """per cut x block: rows sorted by score (desc), cumulative positive / negative weights"""

    def __init__(self, s, lo, hi):
        self.parts = {b: [] for b in range(4)}
        for c in np.unique(cut[(cut >= lo) & (cut <= hi)]):
            for b in range(4):
                idx = np.where(pop & (cut == c) & (ch == b))[0]
                idx = idx[np.argsort(-s[idx], kind='stable')]
                self.parts[b].append(idx)

    def tf(self, b, pi, q, w=None):
        """mean over cuts of (TPR, FPR) when the top share q of the block (class mix pi) is labelled 1"""
        tp, fp = [], []
        for idx in self.parts[b]:
            ww = np.ones(len(idx)) if w is None else w[idx]
            yy = y[idx]
            cp = np.concatenate([[0], np.cumsum(ww * yy)]); cn = np.concatenate([[0], np.cumsum(ww * (1 - yy))])
            tpr, fpr = cp / cp[-1], cn / cn[-1]
            sh = pi * tpr + (1 - pi) * fpr
            tp.append(np.interp(q, sh, tpr)); fp.append(np.interp(q, sh, fpr))
        return np.mean(tp), np.mean(fp)


def ba(roc, shares, pi, w=None):
    C = pi * T_b; P = C.sum(); N = (T_b - C).sum()
    g = 0.5
    for b in range(4):
        tpr, fpr = roc.tf(b, pi[b], shares[b], w)
        g += 0.5 * (C[b] * tpr / P - (T_b[b] - C[b]) * fpr / N)
    return g


QG = {1: np.round(np.arange(0.90, 1.0001, 0.01), 2), 2: np.round(np.arange(0.55, 0.9001, 0.01), 2), 3: np.round(np.arange(0.0, 0.1001, 0.005), 3)}


def best_shares(roc, pi, w=None):
    """per-block optimum (blocks 1..3; block 0 kept at the file share): BA is additive over blocks given pi"""
    out = CUR.copy()
    C = pi * T_b; P = C.sum(); N = (T_b - C).sum()
    for b in (1, 2, 3):
        vals = []
        for q in QG[b]:
            tpr, fpr = roc.tf(b, pi[b], q, w)
            vals.append(C[b] * tpr / P - (T_b[b] - C[b]) * fpr / N)
        out[b] = QG[b][int(np.argmax(vals))]
    return out


rocs = {k: ROC(*v) for k, v in GROUPS.items()}
print('within-block optimum shares (blocks 1/2/3) and BA difference candidate - current, by ROC source and pi_b')
for nm, pi in list(LEAD_PI.items()) + [('this lens, posterior mean', POST_MEAN / T_b)]:
    for g, roc in rocs.items():
        bs = best_shares(roc, pi)
        d = ba(roc, CAND, pi) - ba(roc, CUR, pi)
        dbest = ba(roc, bs, pi) - ba(roc, CUR, pi)
        print(f'  pi {nm:26s} {np.round(pi, 3).tolist()} | ROC {g:28s}: best shares {bs[1]:.2f}/{bs[2]:.2f}/{bs[3]:.3f} | '
              f'cand - cur {d:+.4f} | best - cur {dbest:+.4f}', flush=True)

# per-block decomposition of cand - cur at the posterior mean (which block's change helps or hurts)
print('\nper-block contribution of cand - cur (BA points) at the posterior-mean pi_b')
pi = POST_MEAN / T_b
C = pi * T_b; P = C.sum(); N = (T_b - C).sum()
for g, roc in rocs.items():
    parts = []
    for b in (1, 2, 3):
        t1, f1 = roc.tf(b, pi[b], CAND[b]); t0, f0 = roc.tf(b, pi[b], CUR[b])
        dtp, dfp = C[b] * (t1 - t0), (T_b[b] - C[b]) * (f1 - f0)
        n_changed = abs(CAND[b] - CUR[b]) * T_b[b]
        parts.append(f'block {b}: {0.5 * (dtp / P - dfp / N):+.4f} (churners among the {n_changed:.0f} changed users {abs(dtp):.1f}, '
                     f'implied posterior {abs(dtp) / n_changed:.2f})')
    print(f'  {g:28s} ' + ' | '.join(parts))

# sensitivity grid over pi_2 and pi_3 (pi_0, pi_1 at the posterior mean), eval ROC and held-out ROC
print('\nsensitivity: cand - cur over pi_2 (rows) x pi_3 (cols); pi_0, pi_1 at posterior mean')
for g in ('audit 10-31..11-06 (eval)', 's3m 11-07..11-09 (held-out)'):
    roc = rocs[g]
    print(f'  ROC {g}: pi_3 = ' + ' '.join(f'{x:7.3f}' for x in (0.04, 0.06, 0.08, 0.10, 0.12)))
    for p2 in (0.32, 0.35, 0.38, 0.41, 0.44):
        row = []
        for p3 in (0.04, 0.06, 0.08, 0.10, 0.12):
            pv = POST_MEAN / T_b; pv[2], pv[3] = p2, p3
            row.append(ba(roc, CAND, pv) - ba(roc, CUR, pv))
        print(f'    pi_2 {p2:.2f}: ' + ' '.join(f'{x:+.4f}' for x in row))

# posterior expectation: draws of C_b x user bootstrap of the ROC (Poisson weights), eval ROC and held-out ROC
print('\nposterior expectation of cand - cur and of (per-draw-optimal) best - cur; 300 draws (pi_b draw x user bootstrap)')
rng = np.random.default_rng(5)
VECS = {'candidate': CAND, 'moderate-lower b2 (0.31,0.98,0.70,0.03)': np.array([651 / 2077, 0.98, 0.70, 0.03]),
        'b2 only 0.70 (1.00,0.70,0.049)': np.array([651 / 2077, 1.0, 0.70, 14 / 283]),
        'b3 only 0.02 (1.00,0.65,0.02)': np.array([651 / 2077, 1.0, 0.65, 0.02])}
for g in ('audit 10-31..11-06 (eval)', 's3m 11-07..11-09 (held-out)', 'audit 10-22..10-30'):
    roc = rocs[g]
    res = {k: [] for k in VECS}
    for r in range(300):
        Cd = np.maximum(rng.normal(POST_MEAN, POST_SD), [50, 30, 30, 2])
        pv = Cd / T_b
        w = rng.poisson(1.0, len(uu)).astype(float)[uinv]
        base = ba(roc, CUR, pv, w)
        for kname, v in VECS.items():
            res[kname].append(ba(roc, v, pv, w) - base)
    for kname, L in res.items():
        L = np.array(L)
        print(f'  ROC {g:28s} {kname:40s}: mean {L.mean():+.4f} sd {L.std():.4f} 90% [{np.percentile(L, 5):+.4f}, {np.percentile(L, 95):+.4f}] P>0 {np.mean(L > 0):.2f}', flush=True)

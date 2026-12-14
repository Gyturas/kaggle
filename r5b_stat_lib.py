# round 5b, statistical-validity lens: independent pseudo-test library (does not import the lead's scripts)
# pseudo-test at one train cut: S3-11 rows of block b get weight n_b*pi_b/P_bc (cancellers) or n_b*(1-pi_b)/N_bc (others),
# so block b holds exactly n_b test users with churner share pi_b. Balanced accuracy = 0.5 + sum_b g_b(q_b),
# g_b(q) = 0.5*n_b*(pi_b*TPR_b(q)/P - (1-pi_b)*FPR_b(q)/N), P = sum_b n_b*pi_b, N = 2903 - P,
# where (TPR_b, FPR_b) are the within-block rates when the top share q of block b's test users is labelled 1
# (boundary row included fractionally). Row multiplicities (bootstrap counts) enter through the per-user count array.
import numpy as np
import polars as pl
from datetime import datetime

NB = np.array([2077, 243, 300, 283], dtype=float)
NT = NB.sum()
Q_FILE = np.array([651 / 2077, 243 / 243, 195 / 300, 14 / 283])
Q_CAND = np.array([651 / 2077, 238 / 243, 225 / 300, 6 / 283])
PI_MK = np.array([0.227, 0.55, 0.427, 0.079])
PI_HZ = np.array([0.214, 0.561, 0.428, 0.079])
QG = np.round(np.arange(0.0, 1.00001, 0.01), 2)


def d(s):
    return np.datetime64(datetime.strptime(s, '%Y-%m-%d'))


def load(model='oof9'):
    """S3-11 rows (cuts 10-08..11-09) with block, label, score, user index"""
    t = pl.read_parquet('scratch/s5/r5b_stat_rows.parquet')
    if model == 'audit':  # final model OOF, only on rows with cut <= 11-06 (prefix of the table)
        a = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
        t = t.filter(pl.col('r') < len(a))
        assert (t['cut'] <= datetime(2018, 11, 6)).all()
        t = t.with_columns(pl.Series('s', a[t['r'].to_numpy()]))
    cut = t['cut'].to_numpy().astype('datetime64[D]')
    uid = t['userId'].cast(pl.Int64).to_numpy()
    uu, uidx = np.unique(uid, return_inverse=True)
    ublk = np.zeros(len(uu), int)
    ublk[uidx] = t['blk'].to_numpy()
    return dict(cut=cut, blk=t['blk'].to_numpy(), y=t['y11'].to_numpy().astype(float), s=t['s'].to_numpy(),
                uidx=uidx, nu=len(uu), ublk=ublk, uid=uu)


def PN(pi):
    P = (NB * pi).sum()
    return P, NT - P


class Curves:
    """per (cut, block): labels and user indices sorted by score descending"""

    def __init__(self, D, cuts, blocks=(0, 1, 2, 3)):
        self.cuts = list(cuts)
        self.blocks = list(blocks)
        self.parts = {}
        for ci, c in enumerate(self.cuts):
            mc = D['cut'] == c
            for b in self.blocks:
                m = mc & (D['blk'] == b)
                o = np.argsort(-D['s'][m], kind='stable')
                self.parts[(ci, b)] = (D['y'][m][o], D['uidx'][m][o])

    def rates(self, ci, b, cnt=None):
        y, u = self.parts[(ci, b)]
        if cnt is not None:
            m = cnt[u]
            k = m > 0
            y, m = y[k], m[k]
        else:
            m = np.ones(len(y))
        cp = np.concatenate([[0.0], np.cumsum(m * y)])
        cn = np.concatenate([[0.0], np.cumsum(m * (1 - y))])
        return cp / cp[-1], cn / cn[-1], cp[-1], cn[-1]

    def g(self, q, pi, cnt=None, cis=None, blocks=None):
        """g_b(q) per cut (rows) and block (cols); q: scalar or array over the grid -> shape (ncut, nblk, len(q))"""
        cis = range(len(self.cuts)) if cis is None else cis
        blocks = self.blocks if blocks is None else blocks
        P, N = PN(pi)
        q = np.atleast_1d(q)
        out = np.zeros((len(cis), len(blocks), len(q)))
        for i, ci in enumerate(cis):
            for j, b in enumerate(blocks):
                tpr, fpr, _, _ = self.rates(ci, b, cnt)
                F = pi[b] * tpr + (1 - pi[b]) * fpr
                tq, fq = np.interp(q, F, tpr), np.interp(q, F, fpr)
                out[i, j] = 0.5 * NB[b] * (pi[b] * tq / P - (1 - pi[b]) * fq / N)
        return out

    def diff(self, qa, qb, pi, cnt=None, cis=None, blocks=(1, 2, 3)):
        """per-cut, per-block g_b(qa_b) - g_b(qb_b) for a share vector pair"""
        cis = range(len(self.cuts)) if cis is None else cis
        P, N = PN(pi)
        out = np.zeros((len(cis), len(blocks)))
        for i, ci in enumerate(cis):
            for j, b in enumerate(blocks):
                tpr, fpr, _, _ = self.rates(ci, b, cnt)
                F = pi[b] * tpr + (1 - pi[b]) * fpr
                qq = np.array([qa[b], qb[b]])
                tq, fq = np.interp(qq, F, tpr), np.interp(qq, F, fpr)
                gg = 0.5 * NB[b] * (pi[b] * tq / P - (1 - pi[b]) * fq / N)
                out[i, j] = gg[0] - gg[1]
        return out


def sample_pi(rng, n):
    """block churner shares from the plausible ranges; block 0 so that the overall share is U(0.24, 0.26)"""
    p1, p2, p3 = rng.uniform(0.50, 0.65, n), rng.uniform(0.37, 0.46, n), rng.uniform(0.05, 0.10, n)
    tot = rng.uniform(0.24, 0.26, n)
    p0 = (tot * NT - NB[1] * p1 - NB[2] * p2 - NB[3] * p3) / NB[0]
    return np.stack([p0, p1, p2, p3], 1)

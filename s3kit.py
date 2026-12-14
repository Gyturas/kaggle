import os
import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# Shared CV harness for the round-3 design ("S3"):
#   test positives = users who cancel after the cut,
#   test negatives = users still subscribed at the cut who are ACTIVE after it (any event in the window).
# In the train table: y14 = cancels within 14 days of the cut, a14 = any event within 14 days.
# Both are complete only for cuts <= 11-06, so evaluation uses the 7 cuts 10-31 .. 11-06.
# Folds are userId % 5, the same as every earlier OOF file, so OOFs can be blended.

DROP = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14', 'state', 'plat', 'browser']
LAST = datetime(2018, 11, 6)
EV_FIRST = datetime(2018, 10, 31)
OUT = 'scratch/s3'


def load(max_cut=LAST, feats=None):
    """train rows with cut <= max_cut, the test rows, and the feature list (same order for both).
    feats: optional list of feature names to load (saves memory); default = all ~336 features"""
    keys = ['userId', 'cut', 'y7', 'y14', 'y21', 'y28', 'a7', 'a14']
    tr = pl.read_parquet('train_feats_s1.parquet', columns=None if feats is None else keys + list(feats))
    tr = tr.filter(pl.col('cut') <= max_cut)
    te = pl.read_parquet('test_feats.parquet', columns=None if feats is None else ['userId', 'cut'] + list(feats))
    cols = [c for c in te.columns if c not in DROP]
    return tr, te, cols


class Kit:
    def __init__(self, tr):
        self.n = tr.height
        self.cut = tr['cut'].to_numpy()
        self.fo = tr['userId'].cast(pl.Int64).to_numpy() % 5
        self.y7 = tr['y7'].cast(pl.Float64).to_numpy()
        self.y14 = tr['y14'].cast(pl.Float64).to_numpy()
        self.a7 = tr['a7'].to_numpy() == 1
        self.a14 = tr['a14'].to_numpy() == 1
        # S3 population with 14-day windows (only exact for cuts <= 11-06)
        self.s3 = (self.y14 == 1) | (self.a14 & (self.y14 == 0))
        self.ev = (self.cut >= np.datetime64(EV_FIRST)) & (self.cut <= np.datetime64(LAST))
        self.ev_cuts = np.unique(self.cut[self.ev])

    def pop(self, name):
        return self.s3 if name == 'S3' else ~np.isnan(self.y14)

    def auc(self, score, pop='S3'):
        m = self.ev & self.pop(pop)
        return float(np.mean([roc_auc_score(self.y14[m & (self.cut == c)], score[m & (self.cut == c)]) for c in self.ev_cuts]))

    def acc(self, score, pi, q, pop='S3'):
        """accuracy on a test with a share pi of churners (rest = negatives of the population) when the top q is labelled 1"""
        m0 = self.ev & self.pop(pop)
        out = []
        for c in self.ev_cuts:
            m = m0 & (self.cut == c)
            ys = self.y14[m][np.argsort(-score[m], kind='stable')]
            w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
            cw = np.cumsum(w) / w.sum()
            tp = np.cumsum(w * (ys == 1)) / w.sum()
            i = min(np.searchsorted(cw, q), len(cw) - 1)
            out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
        return float(np.mean(out))

    def report(self, score, tag=''):
        r = {'auc_s3': self.auc(score, 'S3'), 'auc_s1': self.auc(score, 'S1')}
        for pi in (0.35, 0.40, 0.45):
            r[f'acc_s3_{int(pi * 100)}'] = self.acc(score, pi, pi, 'S3')
        r['acc_s3'] = float(np.mean([r['acc_s3_35'], r['acc_s3_40'], r['acc_s3_45']]))
        print(f'{tag:40s} AUC S3 {r["auc_s3"]:.4f} S1 {r["auc_s1"]:.4f} | acc S3 (pi=q=.35/.40/.45) '
              f'{r["acc_s3_35"]:.4f} {r["acc_s3_40"]:.4f} {r["acc_s3_45"]:.4f} mean {r["acc_s3"]:.4f}', flush=True)
        return r

    def rk(self, p):
        """rank within each cut, scaled to (0, 1]: use this before averaging scores of different models"""
        r = np.zeros(len(p))
        for c in np.unique(self.cut):
            m = self.cut == c
            r[m] = rankdata(p[m]) / m.sum()
        return r


def old_oof(path, max_cut=LAST):
    """load an OOF array saved on the full train_feats_s1 table (all 37 cuts) and keep the rows with cut <= max_cut"""
    full_cut = pl.read_parquet('train_feats_s1.parquet', columns=['cut'])['cut'].to_numpy()
    return np.load(path)[full_cut <= np.datetime64(max_cut)]


def prep_lr(A, B, names):
    """standard LR preprocessing: signed log1p (llr_/z_/pp_ clipped raw instead), median impute, scale, clip +-5"""
    raw = np.array([c.startswith(('llr_', 'z_', 'pp_')) for c in names])
    t = lambda x: np.sign(x) * np.log1p(np.abs(x))
    A, B = A.astype(np.float64), B.astype(np.float64)
    A[:, ~raw], B[:, ~raw] = t(A[:, ~raw]), t(B[:, ~raw])
    A[:, raw], B[:, raw] = np.clip(A[:, raw], -30, 30), np.clip(B[:, raw], -30, 30)
    med = np.nanmedian(A, 0)
    A = np.where(np.isnan(A), med, A)
    B = np.where(np.isnan(B), med, B)
    sc = StandardScaler().fit(A)
    return np.clip(sc.transform(A), -5, 5), np.clip(sc.transform(B), -5, 5)


def save(name, oof, te_pred, metrics):
    """oof: one score per train row of load() (cut <= 11-06 unless stated), te_pred: one score per test_feats row"""
    os.makedirs(OUT, exist_ok=True)
    np.save(f'{OUT}/{name}_oof.npy', np.asarray(oof, dtype=np.float64))
    np.save(f'{OUT}/{name}_te.npy', np.asarray(te_pred, dtype=np.float64))
    with open(f'{OUT}/results.tsv', 'a') as f:
        f.write(name + '\t' + '\t'.join(f'{k}={v:.4f}' for k, v in metrics.items()) + '\n')

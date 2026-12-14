import sys, time
import numpy as np
from scipy.special import expit
from r4_shift_common import *

# shift agent, step 2: LR (C=0.01) on top-30 + l4 features with different representations of the
# evidence-dependent features (llr_ grows with the number of songs), in the normal CV ('N') and the
# time-extrapolation CV ('T': train on cuts <= 10-24 only).  argv[1] = comma list of variants, argv[2] = designs
# OOFs -> scratch/s4/shift_oof_<variant>.npz (one array per design, all 37-cut rows)
ZC = ['z_ad', 'z_down']
LLR = R2L + L4L


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def tempered(frame, nref):
    """posteriors recomputed as if the user had at most nref songs: data part x min(1, nref / songs)"""
    s = np.minimum(1.0, nref / np.maximum(frame['song_all'].to_numpy().astype(np.float64), 1.0))
    lg = l4_logpost(frame, s)
    pp = np.exp(lg[:, 1:])
    llr = lg[:, 1:] - np.log(np.clip(-np.expm1(lg[:, 1:]), 1e-300, None))
    pd = frame['paid'].to_numpy().astype(np.float64)
    out = {f'pp_l4_{j}': pp[:, j - 1] for j in (1, 2, 3)}
    out.update({f'llr_l4_{j}': llr[:, j - 1] for j in (1, 2, 3)})
    out.update({f'pp_l4xp_{j}': pp[:, j - 1] * pd for j in (1, 2, 3)})
    for g in ['happy', 'angry', 'adh']:
        l = prior2[g] + frame[f'D_{g}'].to_numpy().astype(np.float64) * s
        out[f'llr_{g}'], out[f'pp_{g}'] = l, expit(l)
    return out


def build(v):
    """returns X (all train rows), Xt, names, transform.  v = tokens joined by '+':
    feature set: raw (default) / pp (no llr at all) / r2pp (no round-2 llr) / noz (no z_)
    value changes: cap, clipq, clipqz, sqrt, song, temp<n>, win"""
    tok = v.split('+')
    names = top30 + L4P + L4L + L4X
    tf = None
    if 'pp' in tok:
        names = [c for c in names if c not in LLR]
    if 'r2pp' in tok:
        names = [c for c in names if c not in R2L]
    if 'noz' in tok:
        names = [c for c in names if c not in ZC]
    for t in tok:
        if t.startswith('clipq'):     # clip at the training-fold quantiles (fold-wise, inside the CV)
            cl = [c for c in LLR + (ZC if t == 'clipqz' else []) if c in names]
            idx = [names.index(c) for c in cl]

            def tf(A, B):
                lo, hi = np.nanquantile(A[:, idx], 0.01, 0), np.nanquantile(A[:, idx], 0.99, 0)
                A, B = A.copy(), B.copy()
                A[:, idx], B[:, idx] = np.clip(A[:, idx], lo, hi), np.clip(B[:, idx], lo, hi)
                return A, B
    X, Xt = cols(tr, names), cols(te, names)
    for t in tok:
        if t.startswith('temp'):        # tempered posteriors, nref songs (before the llr changes below)
            nref = float(t[4:])
            for fr, M in ((tr, X), (te, Xt)):
                for c, val in tempered(fr, nref).items():
                    if c in names:
                        M[:, names.index(c)] = val
    if 'cap' in tok:                  # log-odds of a posterior capped at [0.01, 0.99]
        for c in [c for c in LLR if c in names]:
            j = names.index(c)
            X[:, j], Xt[:, j] = np.clip(X[:, j], -np.log(99), np.log(99)), np.clip(Xt[:, j], -np.log(99), np.log(99))
    if 'sqrt' in tok or 'song' in tok:       # data part of the llr per sqrt(evidence) or per 100 songs
        for fr, M in ((tr, X), (te, Xt)):
            n = 1 + fr['song_all'].to_numpy().astype(np.float64) / 100
            nn = np.sqrt(n) if 'sqrt' in tok else n
            for g in ['happy', 'angry', 'adh']:
                if f'llr_{g}' in names:
                    M[:, names.index(f'llr_{g}')] = fr[f'D_{g}'].to_numpy() / nn
            D = cols(fr, DL4)
            for j in (1, 2, 3):
                if f'llr_l4_{j}' in names:
                    M[:, names.index(f'llr_l4_{j}')] = (D[:, j] - D[:, 0]) / nn
    if 'win' in tok:
        X, Xt = window_fix(tr, X, names), window_fix(te, Xt, names)
    return X, Xt, names, tf


if __name__ == '__main__':
    VAR = sys.argv[1].split(',')
    DES = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('N', 'T')
    for v in VAR:
        X, Xt, names, tf = build(v)
        res = cv(lr_fit_predict(names, transform=tf), X, None, DES)
        out = {}
        for d in DES:
            out[d] = metrics(res[d][0], f'{v} [{d}] ({len(names)})')
        if 'N' in out and 'T' in out:
            print(f'{"":34s} loss N->T: eval S3 {out["N"]["auc_s3"] - out["T"]["auc_s3"]:+.4f}  tw {out["N"]["auc_s3_tw"] - out["T"]["auc_s3_tw"]:+.4f}'
                  f'  late S3 {out["N"]["late_s3"] - out["T"]["late_s3"]:+.4f}', flush=True)
        np.savez(f'scratch/s4/shift_oof_{v}.npz', **{d: res[d][0].astype(np.float32) for d in DES})

# audit: LR on the round-2 top-30 (+ latent l4x) plus the chunk of the organisers' row index
# chunk = which time-sorted block of __index_level_0__ the user's rows sit in (4 separate simulation runs)
# usage: uv run python r4_audit_lr.py V1,V2,...   (variants below)
import sys, json, time
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
import s3kit

t0 = time.time()
rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=rank)
k = s3kit.Kit(tr)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()

# latent l4x group (same as r3_latent_lr.py 'l4x')
L4X = [f'{p}_l4_{c}' for p in ('pp', 'llr') for c in (1, 2, 3)] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4X).filter(pl.col('cut') <= s3kit.LAST)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + L4X)
assert (lte['userId'] == te['userId']).all()

Xb = tr.select(rank).to_numpy().astype(np.float64)
Xbt = te.select(rank).to_numpy().astype(np.float64)
Xl = lt.select(L4X).to_numpy().astype(np.float64)
Xlt = lte.select(L4X).to_numpy().astype(np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(np.float64)
Dt = np.column_stack([(cht == c) for c in (1, 2, 3)]).astype(np.float64)
paid = tr['paid'].to_numpy().astype(np.float64)
paidt = te['paid'].to_numpy().astype(np.float64)
base_oof = np.load('scratch/s3/base_r2blend_oof.npy')
del tr, lt


def design(v):
    """feature matrix (train, test) and names for a variant"""
    parts = [(Xb, Xbt, rank)]
    if 'l4' in v:
        parts.append((Xl, Xlt, L4X))
    if 'ch' in v:
        parts.append((D, Dt, ['ch_1', 'ch_2', 'ch_3']))
    if 'xp' in v:   # chunk x paid
        parts.append((D * paid[:, None], Dt * paidt[:, None], ['chp_1', 'chp_2', 'chp_3']))
    A = np.hstack([p[0] for p in parts])
    B = np.hstack([p[1] for p in parts])
    names = sum([p[2] for p in parts], [])
    return A, B, names


def fit_lr(A, At, names, C, rows=None):
    """5-fold LR with the fixed folds; rows = optional mask of training rows (used for per-chunk models)"""
    rows = np.ones(k.n, bool) if rows is None else rows
    oof, pt = np.full(k.n, np.nan), np.zeros(len(At))
    for f in range(5):
        a, b = (k.fo != f) & rows, (k.fo == f) & rows
        P, Q = s3kit.prep_lr(A[a], np.vstack([A[b], At]), names)
        m = LogisticRegression(C=C, max_iter=3000).fit(P, k.y14[a])
        p = m.decision_function(Q)
        oof[b] = p[:b.sum()]
        pt += p[b.sum():] / 5
    return oof, pt


variants = sys.argv[1].split(',')
C = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
for v in variants:
    if v.startswith('sep'):
        # separate LR per chunk (full interaction); test rows of other chunks are dropped afterwards
        A, At, names = design(v.replace('sep', ''))
        oof, pt = np.full(k.n, np.nan), np.full(len(At), np.nan)
        for c in range(4):
            o, p = fit_lr(A, At, names, C, rows=(ch == c))
            oof[ch == c] = o[ch == c]
            pt[cht == c] = p[cht == c]
    else:
        A, At, names = design(v)
        oof, pt = fit_lr(A, At, names, C)
    tag = f'audit_lr30_{v}' + ('' if C == 0.01 else f'_C{C}')
    r = k.report(oof, tag)
    rb = k.report(0.5 * k.rk(oof) + 0.5 * k.rk(base_oof), '   + 0.5 base blend')
    r['blend_auc_s3'], r['blend_acc_s3'] = rb['auc_s3'], rb['acc_s3']
    s3kit.save(tag, oof, pt, r)
    print(f'{round(time.time() - t0)} s', flush=True)

# round 5, 11-day S3 modeller: LR variants of the audit l4chxp recipe (r4_audit_lr.py) for the 11-day S3 test design
# usage: r5_s3m_lr.py NAME:FEATSET:LABEL[:C] ...
#   FEATSET  l4      top-30 + l4x latent group + 3 chunk dummies + chunk x paid  (= audit_lr30_l4chxp)
#            song    same, with every llr_ feature replaced by its per-100-songs version (scratch/s4/shift_song_feats_*):
#                    llr_happy/adh/angry -> llr_ps_happy/adh/angry, llr_l4_k -> llr_ps_l4_k
#            songl4  only llr_l4_k -> llr_ps_l4_k
#   LABEL    y14   cancel within 14 days, all rows alive at the cut (S1)   (= the audit recipe)
#            y11   cancel within 11 days, S1 rows
#            s3    cancel within 11 days, S3-11 rows only (cancel or active in the 11 days)
#            act   active within 11 days, rows that do not cancel within 11 days (for the two-model score)
# training rows: cut <= 11-06 of the other folds (folds userId % 5), C = 0.01, s3kit.prep_lr; predictions (decision
# function) for every row with cut <= 11-09 of the held-out fold and for the test (5 fold models kept, mean = test score)
# out: scratch/s5/s3m_lr_<NAME>.npz (oof: length N9 rows, te: fold mean, te_f: per fold)
import sys, json
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
import s3kit
from r5_s3m_common import *

rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(max_cut=LAST9, feats=rank)
assert tr.height == N9 and (tr['userId'] == uid_str).all() and (tr['cut'].to_numpy() == cut).all()
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
assert not np.isnan(ch.astype(float)).any() and not np.isnan(cht.astype(float)).any()
L4X = [f'{p}_l4_{c}' for p in ('pp', 'llr') for c in (1, 2, 3)] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4X).filter(pl.col('cut') <= LAST9)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
lte = pl.read_parquet('scratch/s3/latent_feats_test.parquet', columns=['userId'] + L4X)
assert (lte['userId'] == te['userId']).all()
SONG = ['llr_ps_happy', 'llr_ps_adh', 'llr_ps_angry', 'llr_ps_l4_1', 'llr_ps_l4_2', 'llr_ps_l4_3']
sg = pl.read_parquet('scratch/s4/shift_song_feats_train.parquet').filter(pl.col('cut') <= LAST9)
assert (sg['userId'] == tr['userId']).all() and (sg['cut'] == tr['cut']).all()
sgt = pl.read_parquet('scratch/s4/shift_song_feats_test.parquet')
assert (sgt['userId'] == te['userId']).all()
full = pl.concat([tr.select(rank), lt.select(L4X), sg.select(SONG)], how='horizontal')
fullt = pl.concat([te.select(rank), lte.select(L4X), sgt.select(SONG)], how='horizontal')
paid, paidt = tr['paid'].to_numpy().astype(np.float64), te['paid'].to_numpy().astype(np.float64)
D = np.column_stack([(ch == c) for c in (1, 2, 3)]).astype(np.float64)
Dt = np.column_stack([(cht == c) for c in (1, 2, 3)]).astype(np.float64)
NT = te.height
del tr, lt, sg


def design(fs):
    names = rank + L4X
    if fs == 'song':
        rep = {'llr_happy': 'llr_ps_happy', 'llr_adh': 'llr_ps_adh', 'llr_angry': 'llr_ps_angry',
               'llr_l4_1': 'llr_ps_l4_1', 'llr_l4_2': 'llr_ps_l4_2', 'llr_l4_3': 'llr_ps_l4_3'}
        names = [rep.get(c, c) for c in names]
    elif fs == 'songl4':
        names = [c.replace('llr_l4_', 'llr_ps_l4_') for c in names]
    else:
        assert fs == 'l4'
    A = np.column_stack([full.select(names).to_numpy().astype(np.float64), D, D * paid[:, None]])
    At = np.column_stack([fullt.select(names).to_numpy().astype(np.float64), Dt, Dt * paidt[:, None]])
    return A, At, names + ['ch_1', 'ch_2', 'ch_3', 'chp_1', 'chp_2', 'chp_3']


def label(lab):
    """(target, extra training-row mask) on the N9 rows"""
    if lab == 'y14':
        return y14, np.ones(N9, bool)
    if lab == 'y11':
        return y11, np.ones(N9, bool)
    if lab == 's3':
        return y11, pop11
    if lab == 'act':
        return a11, (y11 == 0)
    raise ValueError(lab)


for spec in sys.argv[1:]:
    parts = spec.split(':')
    name, fs, lab = parts[:3]
    C = float(parts[3]) if len(parts) > 3 else 0.01
    A, At, names = design(fs)
    y, extra = label(lab)
    oof, te_f = np.full(N9, np.nan), np.zeros((5, NT))
    for f in range(5):
        a = (fo != f) & (cut <= LAST6) & extra & ~np.isnan(y)
        b = fo == f
        P, Q = s3kit.prep_lr(A[a], np.vstack([A[b], At]), names)
        m = LogisticRegression(C=C, max_iter=3000).fit(P, y[a])
        p = m.decision_function(Q)
        oof[b] = p[:b.sum()]
        te_f[f] = p[b.sum():]
    np.savez(f'scratch/s5/s3m_lr_{name}.npz', oof=oof, te=te_f.mean(0), te_f=te_f)
    print(f'{name}: feats {fs} ({len(names)}), label {lab}, C {C}, train rows per fold ~{a.sum()}', flush=True)
    if lab == 'act':
        from sklearn.metrics import roc_auc_score
        for cs, nm in ((EV_CUTS, 'eval'), (HO_CUTS, 'held-out')):
            r = [roc_auc_score(a11[(cut == c) & (y11 == 0)], oof[(cut == c) & (y11 == 0)]) for c in cs]
            print(f'   activity model AUC (a11 among non-cancellers), {nm} cuts: {np.mean(r):.4f}', flush=True)
    else:
        show(oof, name)

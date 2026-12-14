# round 5, 11-day S3 modeller: LightGBM counterparts in the r4_audit_lgb.py style
# (top-60 of feat_rank_s1 + chunk as a categorical, BASE params of r3_models_common, 300 / 450 / 600 rounds)
# usage: r5_s3m_lgb.py MODE[,MODE...]
#   ref   label ym14 on all 37 cuts (exactly r4_audit_lgb.py: reproduces audit_lgb60_chunk, adds held-out-cut predictions)
#   ym11  cancel within 11 days (window cut at 11-20 for the late cuts), all 37 cuts (the 11-day analogue of ref)
#   y11   cancel within 11 days, all rows alive at the cut, cuts <= 11-06
#   s3    cancel within 11 days, S3-11 rows only, cuts <= 11-06
#   act   active within 11 days among rows that do not cancel within 11 days, cuts <= 11-06
# predictions: probability for every row with cut <= 11-09 of the held-out fold, and the test (5 fold models kept)
# a suffix '-nospan' drops 'span' (= min(tenure, days since 10-01): the same value for ~99% of the users of a cut, so it
# identifies the cut; with ym14 / ym11 the late cuts have shorter label windows, and the test has span 50, never seen)
# out: scratch/s5/s3m_lgb_<MODE>.npz with oof_<r>, te_<r>, te_f_<r> for r in 300 / 450 / 600
import sys
import numpy as np
import polars as pl
import lightgbm as lgb
from r3_models_common import X, Xt, meta, cols, lab, rank, BASE
from r5_s3m_common import *

cut37 = meta['cut'].to_numpy()
fo37 = meta['userId'].cast(pl.Int64).to_numpy() % 5
assert (meta['userId'][:N9] == uid_str).all() and (cut37[:N9] == cut).all() and (cut37[N9:] > np.datetime64(LAST9)).all()
te_ids = pl.read_parquet('test_feats.parquet', columns=['userId'])
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
chf = meta.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy().astype(np.float32)
cht = te_ids.join(uc, on='userId', how='left')['chunk'].to_numpy().astype(np.float32)
assert not np.isnan(chf).any() and not np.isnan(cht).any() and len(cht) == len(Xt)
NF = 60
fi = [cols.index(c) for c in rank[:NF]]
A = np.column_stack([X[:, fi], chf]).astype(np.float32)
At = np.column_stack([Xt[:, fi], cht]).astype(np.float32)
names = rank[:NF] + ['chunk']
L37 = pl.read_parquet('scratch/s5/s3m_labels.parquet')
assert (L37['userId'] == meta['userId']).all() and (L37['cut'] == meta['cut']).all()
y11_37, a11_37 = L37['y11'].to_numpy(), L37['a11'].to_numpy()
pop11_37 = (y11_37 == 1) | ((a11_37 == 1) & (y11_37 == 0))
early = cut37 <= LAST6
rl = [300, 450, 600]

for mode_full in sys.argv[1].split(','):
    mode, _, opt = mode_full.partition('-')
    keep = [j for j, c in enumerate(names) if not (opt == 'nospan' and c == 'span')]
    assert opt in ('', 'nospan') and len(keep) == len(names) - (opt == 'nospan')
    if mode == 'ref':
        y = lab['ym14']
        rows = ~np.isnan(y)
    elif mode == 'ym11':
        # r4_audit_lgb style on all 37 cuts: cancel in [cut, min(cut + 11 days, 11-20)); for cuts >= 11-09 that window
        # is [cut, 11-20), the same as ym14's, so ym11 = y11 up to 11-09 and ym14 after
        y = np.where(cut37 <= np.datetime64(LAST9), y11_37, lab['ym14'])
        assert not np.isnan(y).any()
        rows = ~np.isnan(y)
    elif mode == 'y11':
        y, rows = y11_37, early & ~np.isnan(y11_37)
    elif mode == 's3':
        y, rows = y11_37, early & pop11_37
    elif mode == 'act':
        y, rows = a11_37, early & (y11_37 == 0)
    else:
        raise ValueError(mode)
    out = {r: (np.full(N9, np.nan), np.zeros((5, len(At)))) for r in rl}
    for f in range(5):
        a = np.where((fo37 != f) & rows)[0]
        ds = lgb.Dataset(A[a][:, keep], y[a], feature_name=[names[j] for j in keep], categorical_feature=['chunk'],
                         free_raw_data=True)
        m = lgb.train(BASE, ds, max(rl))
        b = np.where(fo37[:N9] == f)[0]
        for r in rl:
            out[r][0][b] = m.predict(A[b][:, keep], num_iteration=r)
            out[r][1][f] = m.predict(At[:, keep], num_iteration=r)
        print(mode_full, 'fold', f, 'done, train rows', len(a), 'features', len(keep), f'{time.time() - T0:.0f}s', flush=True)
    np.savez(f'scratch/s5/s3m_lgb_{mode_full}.npz', **{f'oof_{r}': out[r][0] for r in rl}, **{f'te_{r}': out[r][1].mean(0) for r in rl},
             **{f'te_f_{r}': out[r][1] for r in rl})
    if mode_full == 'ref':
        saved = np.load('scratch/s3/audit_lgb60_chunk_oof.npy')
        saved_te = np.load('scratch/s3/audit_lgb60_chunk_te.npy')
        for r in rl:
            print(f'   ref rounds {r}: max |oof - saved audit_lgb60_chunk| {np.abs(out[r][0][:H] - saved).max():.2e}, '
                  f'test {np.abs(out[r][1].mean(0) - saved_te).max():.2e}', flush=True)
    if mode != 'act':
        for r in rl:
            show(out[r][0], f'lgb {mode_full} {r} rounds')

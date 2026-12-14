# round 5, 11-day S3 modeller: share labelled 1 (q) under the S3-11 design for the reference blend and the closest
# alternatives: balanced accuracy at pi .23 / .26 / .29 and plain accuracy at pi .42 / .46 (the lead's scenarios and
# weights .2 / .35 / .2 / .125 / .125), on the eval cuts 10-31 .. 11-06 and the held-out cuts 11-07 .. 11-09.
# Also checks that the test arrays follow the test_feats.parquet userId order (chunk join, LR / LGB inputs).
import numpy as np
import polars as pl
from r5_s3m_common import *

# --- test order check: chunk by dict lookup vs the polars left join used in the model scripts
te_ids = pl.read_parquet('test_feats.parquet', columns=['userId'])
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
d = dict(zip(uc['userId'].to_list(), uc['chunk'].to_list()))
j = te_ids.join(uc, on='userId', how='left')
assert (j['userId'] == te_ids['userId']).all() and j['chunk'].to_list() == [d[u] for u in te_ids['userId'].to_list()]
print('test chunk join keeps the test_feats order: ok |', te_ids.height, 'test users | chunks', np.bincount(j['chunk'].to_numpy()))

lr = lambda n: np.load(f'scratch/s5/s3m_lr_{n}.npz')['oof']
lg = lambda n, r=300: np.load(f'scratch/s5/s3m_lgb_{n}.npz')[f'oof_{r}']
S = {'ref_blend (audit_blend_lr7_lgb3)': 0.7 * rk(lr('ref14')) + 0.3 * rk(lg('ref')),
     'blend_b11_lgbym11': 0.7 * rk(lr('b11')) + 0.3 * rk(lg('ym11')),
     'blend_b11_lgbym11_ns': 0.7 * rk(lr('b11')) + 0.3 * rk(lg('ym11-nospan')),
     'lr_ref14 (LR alone)': lr('ref14')}
saved = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy')
assert np.abs(S['ref_blend (audit_blend_lr7_lgb3)'][:H] - saved).max() < 1e-12


def acc_curve(ev, pr, pi):
    """plain accuracy with the top q labelled 1, pseudo-test with churner share pi (same pseudo-test as bacc)"""
    out = []
    for ia, st, idd in pr.parts:
        yd = ev.y[idd]
        P, N = yd.sum(), (1 - yd).sum()
        w = np.where(yd == 1, pi / P, (1 - pi) / N)
        cw = np.cumsum(w)
        i = np.minimum(np.searchsorted(cw, QGRID), len(cw) - 1)
        tp = np.cumsum(w * yd)[i]
        out.append(tp + (1 - pi) - (cw[i] - tp))
    return np.mean(out, 0)


SC = [('bacc', 0.23, 0.20), ('bacc', 0.26, 0.35), ('bacc', 0.29, 0.20), ('acc', 0.42, 0.125), ('acc', 0.46, 0.125)]
for nm, s in S.items():
    for tag, ev in (('eval', EV11), ('held-out', HO11)):
        pr = ev.prepare(s)
        rows = {}
        for met, pi, w in SC:
            rows[(met, pi)] = ev.stats(pr, pi=pi)[1] if met == 'bacc' else acc_curve(ev, pr, pi)
        exp = sum(w * rows[(met, pi)] for met, pi, w in SC)
        print(f'\n{nm} | S3-11 {tag} cuts | q: ' + ' '.join(f'{q:.2f}' for q in QGRID[::2]))
        for (met, pi), v in rows.items():
            print(f'   {met:4s} pi {pi:.2f}: ' + ' '.join(f'{x:.4f}' for x in v[::2]) + f' | best q {QGRID[v.argmax()]:.2f}')
        print(f'   expected (lead weights): ' + ' '.join(f'{x:.4f}' for x in exp[::2]) + f' | best q {QGRID[exp.argmax()]:.2f}'
              f' | at .38 {exp[IQ]:.4f}, max {exp.max():.4f}')

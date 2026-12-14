# round 5, 11-day S3 modeller: score every variant on S3-11 (eval cuts 10-31 .. 11-06 and held-out cuts 11-07 .. 11-09),
# user-cluster bootstrap of the differences against the reference audit_blend_lr7_lgb3 (rebuilt on the cut <= 11-09 rows),
# and save the promising variants with s3kit.save('r5_s3m_<name>').   argv[1] (optional) = comma list of names to save
import sys
import numpy as np
from scipy.stats import spearmanr, rankdata
import s3kit
from r5_s3m_common import *

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
assert tr.height == H and (tr['userId'] == uid_str[:H]).all()
te_uid = te['userId']
NT = te.height


def lrz(n):
    z = np.load(f'scratch/s5/s3m_lr_{n}.npz')
    return z['oof'], z['te'], z['te_f']


def lgbz(mode, r):
    z = np.load(f'scratch/s5/s3m_lgb_{mode}.npz')
    return z[f'oof_{r}'], z[f'te_{r}'], z[f'te_f_{r}']


def nlogsig(x):
    """-log(sigmoid(x))"""
    return np.logaddexp(0, -x)


V = {}   # name -> (score on the N9 rows, test score)
for n in ['ref14', 'b11', 'c11s3', 'e14song', 'e11song', 'e11songl4']:
    o, t, _ = lrz(n)
    V[f'lr_{n}'] = (o, t)
# d: odds of 'canceller' vs 'active non-canceller' = c / ((1 - c) a): logit(c) - log(a) = dec_c + softplus(-dec_a)
ob, _, tbf = lrz('b11')
oa, _, taf = lrz('dact')
V['lr_d_b11_act'] = (ob + nlogsig(oa), (tbf + nlogsig(taf)).mean(0))

# reference LR rerun == saved audit_lr30_l4chxp ?
sv_o, sv_t = np.load('scratch/s3/audit_lr30_l4chxp_oof.npy'), np.load('scratch/s3/audit_lr30_l4chxp_te.npy')
print(f'rerun ref LR vs saved audit_lr30_l4chxp: max |oof diff| {np.abs(V["lr_ref14"][0][:H] - sv_o).max():.2e}, '
      f'max |test diff| {np.abs(V["lr_ref14"][1] - sv_t).max():.2e}')

# LightGBM: reference rerun (pick the rounds that reproduce audit_lgb60_chunk) and the 11-day counterpart
sv_o, sv_t = np.load('scratch/s3/audit_lgb60_chunk_oof.npy'), np.load('scratch/s3/audit_lgb60_chunk_te.npy')
best = None
for r in (300, 450, 600):
    o, t, _ = lgbz('ref', r)
    d = np.abs(o[:H] - sv_o).max()
    print(f'rerun ref LGB {r} rounds vs saved audit_lgb60_chunk: max |oof diff| {d:.2e}, max |test diff| {np.abs(t - sv_t).max():.2e}')
    if best is None or d < best[0]:
        best = (d, r, o, t)
print(f'   -> reference LGB = {best[1]} rounds')
V['lgb_ref'] = (best[2], best[3])
import os
for mode in ['ym11', 'ref-nospan', 'ym11-nospan']:
    if not os.path.exists(f'scratch/s5/s3m_lgb_{mode}.npz'):
        continue
    sel = None
    for r in (300, 450, 600):
        o, t, _ = lgbz(mode, r)
        e = EV11.summary(o)
        print(f'lgb {mode} {r} rounds: S3-11 eval AUC {e["auc"]:.4f} bacc@.38 {e["bacc38"]:.4f}')
        if sel is None or e['auc'] > sel[0]:
            sel = (e['auc'], r, o, t)
    print(f'   -> lgb {mode} = {sel[1]} rounds (best S3-11 eval AUC, same rule as r4_audit_lgb.py on S3-14)')
    V['lgb_' + mode.replace('-nospan', '_ns')] = (sel[2], sel[3])


def blend(a, b, wa=0.7):
    return (wa * rk(V[a][0]) + (1 - wa) * rk(V[b][0]), wa * rk_te(V[a][1]) + (1 - wa) * rk_te(V[b][1]))


V['ref_blend'] = blend('lr_ref14', 'lgb_ref')
sv_o, sv_t = np.load('scratch/s3/audit_blend_lr7_lgb3_oof.npy'), np.load('scratch/s3/audit_blend_lr7_lgb3_te.npy')
print(f'rebuilt reference blend vs saved audit_blend_lr7_lgb3: max |oof diff| {np.abs(V["ref_blend"][0][:H] - sv_o).max():.2e}, '
      f'max |test diff| {np.abs(V["ref_blend"][1] - sv_t).max():.2e}')
V['blend_b11_lgbym11'] = blend('lr_b11', 'lgb_ym11')
V['blend_b11_lgbref'] = blend('lr_b11', 'lgb_ref')
V['blend_ref14_lgbym11'] = blend('lr_ref14', 'lgb_ym11')
if 'lgb_ref_ns' in V:
    V['blend_ref14_lgbref_ns'] = blend('lr_ref14', 'lgb_ref_ns')
    V['blend_b11_lgbref_ns'] = blend('lr_b11', 'lgb_ref_ns')
if 'lgb_ym11_ns' in V:
    V['blend_b11_lgbym11_ns'] = blend('lr_b11', 'lgb_ym11_ns')

print('\n=== S3-11 metrics (pseudo-test pi .26; bacc = balanced accuracy with the top q labelled 1)')
M = {n: show(s, n) for n, (s, t) in V.items()}

# test-side checks: same length / order as test_feats, rank agreement with the reference, label changes at q .38
print('\n=== test predictions vs the reference blend (q .38 -> top 1103 of 2903 labelled 1)')
ref_t = V['ref_blend'][1]
top = lambda t: rankdata(-t, method='ordinal') <= 1103
for n, (s, t) in V.items():
    assert len(t) == NT and not np.isnan(t).any()
    print(f'{n:22s} Spearman with ref {spearmanr(t, ref_t).correlation:.4f} | top-1103 labels changed {int((top(t) != top(ref_t)).sum()):4d}')

# does a model rank the test like it ranks the eval rows? (Spearman between two models on eval S3-11 rows vs on the test)
evm = np.isin(cut, EV_CUTS) & pop11
hom = np.isin(cut, HO_CUTS) & pop11
print('\n=== agreement between model pairs: Spearman on eval S3-11 rows / held-out S3-11 rows / test')
for a_, b_ in [('lgb_ref', 'lr_ref14'), ('lgb_ref_ns', 'lr_ref14'), ('lgb_ref', 'lgb_ref_ns'), ('lgb_ym11', 'lgb_ym11_ns'),
               ('lgb_ym11_ns', 'lr_b11'), ('lr_b11', 'lr_ref14'), ('lr_e11songl4', 'lr_b11')]:
    if a_ in V and b_ in V:
        print(f'{a_:14s} vs {b_:14s} {spearmanr(V[a_][0][evm], V[b_][0][evm]).correlation:.4f} / '
              f'{spearmanr(V[a_][0][hom], V[b_][0][hom]).correlation:.4f} / {spearmanr(V[a_][1], V[b_][1]).correlation:.4f}')

print('\n=== user-cluster bootstrap (200 reps), variant - ref_blend')
names = [n for n in V if n != 'ref_blend']
bt = boot({n: V[n][0] for n in V}, 'ref_blend', B=200, seed=0)
for n in names:
    print(n)
    print(fmt_boot(bt[n]))

# sensitivity of the main metric to pi
print('\n=== bacc@.38 on S3-11 eval cuts at pi .23 / .26 / .29')
for n in [n for n in V if n.startswith(('ref_blend', 'blend_')) or n in ('lr_ref14', 'lr_b11')]:
    vals = [EV11.summary(V[n][0], pi=p)['bacc38'] for p in (0.23, 0.26, 0.29)]
    print(f'{n:22s} ' + ' '.join(f'{v:.4f}' for v in vals))

# save the requested variants (OOF on the s3kit.load() rows = first H rows, test in test_feats order)
if len(sys.argv) > 1:
    for n in sys.argv[1].split(','):
        s, t = V[n]
        r = k.report(s[:H], f'r5_s3m_{n} (S3-14 report)')
        r.update({f's3_11_{kk}': v for kk, v in M[n].items() if not kk.startswith('s14')})
        b = bt.get(n)
        if b is not None:
            r.update({'boot_ev_bacc38_diff': b['ev_bacc38'][0], 'boot_ev_bacc38_lo': b['ev_bacc38'][2],
                      'boot_ev_bacc38_hi': b['ev_bacc38'][3], 'boot_ev_auc_diff': b['ev_auc'][0]})
        s3kit.save(f'r5_s3m_{n}', s[:H], t, r)
        np.save(f'scratch/s5/r5_s3m_{n}_oof9.npy', s)
        print('saved', f'r5_s3m_{n}', flush=True)

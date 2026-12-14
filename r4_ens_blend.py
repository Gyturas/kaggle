import os, sys, json, time
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import s3kit
import r3_design_pick_q as dq   # expected score vs q under the round-3 design posterior

# round 4 (tag ens): fixed-weight rank blends of model families (equal weights inside a family, nothing fitted),
# AUC S3 / AUC S1 / acc S3, expected accuracy under the design posterior, per-cut wins and a user-cluster
# bootstrap (Poisson(1) weight per user, same weights for all scores) against the round-2 blend and the
# round-3 best (0.5 latent_lr30_l4x + 0.5 round-2 blend). usage: r4_ens_blend.py [save <blend name>] [B]
t0 = time.time()
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
k = s3kit.Kit(meta)
uid = meta['userId'].cast(pl.Int64).to_numpy()
nt = 2903
fs = pl.read_csv('scratch/final_scores.csv')
R, RT = {}, {}
# round-2 parts: OOF from the round-2 CV files, test scores from the full refits (as the round-2 blend)
for name, path, col in [('r2_lr', 'oof3_lr20', 'lr'), ('r2_spline', 'oof6_spline_0.01', 'spline'), ('r2_lgb', 'oof4_lgb7', 'lgb'),
                        ('r2_lgb31', 'oof5_lgb31', 'lgb31'), ('r2_cat', 'oof5_cat60', 'cat')]:
    R[name] = k.rk(s3kit.old_oof(f'scratch/{path}.npy'))
    RT[name] = rankdata(fs[col].to_numpy()) / fs.height


def exists(n):
    return n in R or os.path.exists(f'scratch/s3/{n}_oof.npy')


def get(name):
    if name not in R:
        p, pt = np.load(f'scratch/s3/{name}_oof.npy'), np.load(f'scratch/s3/{name}_te.npy')
        assert len(p) == k.n and len(pt) == nt and not np.isnan(p).any() and not np.isnan(pt).any(), name
        R[name], RT[name] = k.rk(p), rankdata(pt) / nt
    return R[name]


# model families (equal weights inside a family; r2 keeps its round-2 weights)
FAM = {
    'r2': {'r2_lr': .2, 'r2_spline': .3, 'r2_lgb': .2, 'r2_lgb31': .15, 'r2_cat': .15},
    'lrl_s1': ['ens_lr20_k_s1', 'ens_lr30_k_s1', 'ens_lr20_m_s1', 'ens_lr30_m_s1'],
    'lrl_s3': ['ens_lr20_k_s3', 'ens_lr30_k_s3', 'ens_lr20_m_s3', 'ens_lr30_m_s3'],
    'spl': ['ens_spll20_m_s1', 'ens_spll30_m_s1'],
    'gbm': ['ens_lgbbaser60300_m_s1', 'ens_cat_m_s1', 'ens_lgbbaseall300_m_s1_e2', 'ens_lgbbigr60700_m_s1_e2'],
    'r3lin': ['models_lr20_ym14', 'models_spline20_C0.01', 'models_lrint20', 'models_lrint12'],
    'r3best': {'latent_lr30_l4x': .5, 'base_r2blend': .5},
}
FAM['lrl'] = FAM['lrl_s1'] + FAM['lrl_s3']
FAM = {f: ({n: w for n, w in v.items() if exists(n)} if isinstance(v, dict) else {n: 1.0 for n in v if exists(n)})
       for f, v in FAM.items()}
for f, v in FAM.items():
    print(f'family {f}: ' + ', '.join(f'{n} {w:g}' for n, w in v.items()))


def fam_score(f, test=False):
    D = RT if test else R
    for n in FAM[f]:
        get(n)
    return sum(w * D[n] for n, w in FAM[f].items()) / sum(FAM[f].values())


BLENDS = {
    # LR + l4x alone (S1 rows / S3 rows / both)
    'lrl_s1': {'lrl_s1': 1},
    'lrl_s3': {'lrl_s3': 1},
    'lrl': {'lrl': 1},
    # with the round-2 blend, the new trees and the spline LR (S1-row LR family)
    'lrl_s1+r2': {'lrl_s1': .5, 'r2': .5},
    'lrl+r2': {'lrl': .5, 'r2': .5},
    'lrl_s1+gbm': {'lrl_s1': .5, 'gbm': .5},
    'lrl_s1+spl+gbm': {'lrl_s1': 1 / 3, 'spl': 1 / 3, 'gbm': 1 / 3},
    'lrl_s1+spl+gbm+r2': {'lrl_s1': .25, 'spl': .25, 'gbm': .25, 'r2': .25},
    'lin_heavy': {'lrl_s1': .5, 'spl': .25, 'gbm': .25},
    'r2_struct_new': {'lrl_s1': .2, 'spl': .3, 'gbm': .5},
    'lrl_s1+r2+r3lin': {'lrl_s1': 1 / 3, 'r2': 1 / 3, 'r3lin': 1 / 3},
}
BLENDS = {b: w for b, w in BLENDS.items() if all(len(FAM[f]) > 0 for f in w)}


def blend(w, test=False):
    return sum(v * fam_score(f, test) for f, v in w.items()) / sum(w.values())


# the r2 family rebuilt from its parts must equal the saved round-2 blend
assert np.abs(fam_score('r2') - np.load('scratch/s3/base_r2blend_oof.npy')).max() < 1e-9
assert np.abs(fam_score('r2', True) - np.load('scratch/s3/base_r2blend_te.npy')).max() < 1e-9

print('\n== single parts')
for n in [n for f in ('lrl', 'spl', 'gbm') for n in FAM[f]]:
    k.report(get(n), n)
print('\n== blends   (E acc: expected accuracy under the design posterior at q = .40 / best q)')
S = {'base': fam_score('r2'), 'r3best': fam_score('r3best')}
ST = {'base': fam_score('r2', True), 'r3best': fam_score('r3best', True)}
for name, w in BLENDS.items():
    S[name], ST[name] = blend(w), blend(w, True)
EA = {}
for name in S:
    k.report(S[name], name)
    E, Ea = dq.expected(S[name])
    j = list(dq.QS).index(0.40)
    EA[name] = (Ea[j], Ea.max(), dq.QS[Ea.argmax()], E[j])
    print(f'{"":40s} E acc q=.40 {Ea[j]:.4f} | best {Ea.max():.4f} at q={dq.QS[Ea.argmax()]:.2f} | E mixed-metric q=.40 {E[j]:.4f}', flush=True)

m3 = k.ev & k.s3
m1 = k.ev & ~np.isnan(k.y14)


def percut(s, m):
    return np.array([roc_auc_score(k.y14[m & (k.cut == c)], s[m & (k.cut == c)]) for c in k.ev_cuts])


pb3, pb1 = percut(S['base'], m3), percut(S['base'], m1)
print('\n== per-cut AUC differences vs base, test labels changed vs base at q = .40')
qn = int(round(0.40 * nt))
top_b = set(np.argsort(-ST['base'])[:qn])
for name in S:
    if name == 'base':
        continue
    d3, d1 = percut(S[name], m3) - pb3, percut(S[name], m1) - pb1
    ch = len(set(np.argsort(-ST[name])[:qn]) - top_b)
    print(f'{name:16s} S3 wins {int((d3 > 0).sum())}/7 {np.round(d3, 4)} | S1 wins {int((d1 > 0).sum())}/7 | '
          f'test top-40% changed {ch} of {qn} | test Spearman {np.corrcoef(ST[name], ST["base"])[0, 1]:.4f}', flush=True)

# ---- user-cluster bootstrap
users, ui = np.unique(uid, return_inverse=True)
PIS = (0.35, 0.40, 0.45)
prep = {}
for name, s in S.items():
    for pop, m in (('S3', m3), ('S1', m1)):
        for c in k.ev_cuts:
            ii = np.where(m & (k.cut == c))[0]
            _, inv = np.unique(s[ii], return_inverse=True)
            prep[(name, pop, c)] = (ii, inv, inv.max() + 1, ii[np.argsort(-s[ii], kind='stable')])


def wauc(name, pop, c, w):
    ii, inv, ng, _ = prep[(name, pop, c)]
    y, ww = k.y14[ii], w[ii]
    P = np.bincount(inv, weights=ww * y, minlength=ng)
    N = np.bincount(inv, weights=ww * (1 - y), minlength=ng)
    return (P * (np.cumsum(N) - 0.5 * N)).sum() / (P.sum() * N.sum())


def wacc(name, c, w, pi):
    order = prep[(name, 'S3', c)][3]
    ys, ws = k.y14[order], w[order]
    p1 = (ws * ys).sum() / ws.sum()
    ww = ws * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    cw = np.cumsum(ww) / ww.sum()
    tp = np.cumsum(ww * (ys == 1)) / ww.sum()
    i = min(np.searchsorted(cw, pi), len(cw) - 1)
    return tp[i] + (1 - pi) - (cw[i] - tp[i])


def stats(name, w):
    return np.array([np.mean([wauc(name, 'S3', c, w) for c in k.ev_cuts]),
                     np.mean([wauc(name, 'S1', c, w) for c in k.ev_cuts]),
                     np.mean([wacc(name, c, w, pi) for c in k.ev_cuts for pi in PIS])])


B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
full = {n: stats(n, np.ones(k.n)) for n in S}
print(f'\ncheck: base unweighted AUC S3 {full["base"][0]:.4f} S1 {full["base"][1]:.4f} acc S3 {full["base"][2]:.4f}')
rng = np.random.default_rng(0)
boot = {n: [] for n in S}
for b in range(B):
    w = rng.poisson(1.0, len(users)).astype(float)[ui]
    for n in S:
        boot[n].append(stats(n, w))
boot = {n: np.array(v) for n, v in boot.items()}
summary = {}
for ref in ('base', 'r3best'):
    print(f'\n== user-cluster bootstrap vs {ref} ({B} reps): full-sample diff [2.5%, 97.5%] P(<=0)   ({round(time.time() - t0)}s)')
    for n in S:
        if n in ('base', ref):
            continue
        d = boot[n] - boot[ref]
        lo, hi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
        print(f'{n:16s} ' + ' | '.join(f'{lab} {full[n][j] - full[ref][j]:+.4f} [{lo[j]:+.4f}, {hi[j]:+.4f}] P {np.mean(d[:, j] <= 0):.2f}'
                                       for j, lab in enumerate(['AUC S3', 'AUC S1', 'acc S3'])), flush=True)
        summary[f'{n}_vs_{ref}'] = {'diff': (full[n] - full[ref]).tolist(), 'lo': lo.tolist(), 'hi': hi.tolist(),
                                    'boot_mean': d.mean(0).tolist(), 'p_le0': np.mean(d <= 0, 0).tolist()}
summary['E_acc'] = {n: [float(x) for x in v] for n, v in EA.items()}
summary['families'] = FAM
summary['blends'] = BLENDS
json.dump(summary, open('scratch/s4/ens_blend_summary.json', 'w'), indent=1)

if len(sys.argv) > 2 and sys.argv[1] == 'save':
    name = sys.argv[2]
    r = k.report(S[name], 'ens_blend = ' + name)
    rb = k.report(0.5 * k.rk(S[name]) + 0.5 * S['base'], '  0.5 rk(ens_blend) + 0.5 round-2 blend')
    r['blend_auc_s3'], r['blend_acc_s3'] = rb['auc_s3'], rb['acc_s3']
    s3kit.save('ens_blend', S[name], ST[name], r)
    parts = {}
    for f, v in BLENDS[name].items():
        for n, w in FAM[f].items():
            parts[n] = parts.get(n, 0) + v / sum(BLENDS[name].values()) * w / sum(FAM[f].values())
    json.dump({'blend': name, 'families': {f: FAM[f] for f in BLENDS[name]}, 'family_weights': BLENDS[name],
               'part_weights': parts}, open('scratch/s4/ens_blend_weights.json', 'w'), indent=1)
    print('saved ens_blend =', name, '| part weights:', {n: round(w, 4) for n, w in parts.items()})

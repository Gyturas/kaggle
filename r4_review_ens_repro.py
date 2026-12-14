import json
import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr
import s3kit

# review of the 'ens' claim: recompute the headline numbers from the saved files,
# rebuild ens_blend from its parts and weights, and check the test scores and the candidate submission
meta = pl.read_parquet('scratch/s3/models_meta.parquet').filter(pl.col('cut') <= s3kit.LAST)
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut']).filter(pl.col('cut') <= s3kit.LAST)
assert (keys['userId'] == meta['userId']).all() and (keys['cut'] == meta['cut']).all()
k = s3kit.Kit(meta)
NT = 2903
L = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
T = lambda n: np.load(f'scratch/s3/{n}_te.npy')

ens, ens_t = L('ens_blend'), T('ens_blend')
base, base_t = L('base_r2blend'), T('base_r2blend')
lat, lat_t = L('latent_lr30_l4x'), T('latent_lr30_l4x')
print('rows: harness', k.n, '| ens oof', len(ens), 'NaN', np.isnan(ens).sum(), '| ens te', len(ens_t), 'NaN', np.isnan(ens_t).sum())

print('\n== headline numbers')
k.report(ens, 'ens_blend')
k.report(base, 'base_r2blend')
k.report(0.5 * k.rk(ens) + 0.5 * k.rk(base), '0.5 rk(ens) + 0.5 rk(base)')
r3 = 0.5 * k.rk(lat) + 0.5 * k.rk(base)
k.report(r3, 'r3best = 0.5 latent_lr30_l4x + 0.5 base')

print('\n== rebuild ens_blend from the part files and the weights json')
W = json.load(open('scratch/s4/ens_blend_weights.json'))['part_weights']
print('weights sum', round(sum(W.values()), 6))
oof, te = np.zeros(k.n), np.zeros(NT)
for n, w in W.items():
    p, pt = L(n), T(n)
    assert len(p) == k.n and len(pt) == NT, n
    print(f'  {n:28s} w {w:.4f} | oof NaN {np.isnan(p).sum()} | te NaN {np.isnan(pt).sum()} min {pt.min():.4f} max {pt.max():.4f} '
          f'| test Spearman with base {spearmanr(pt, base_t)[0]:.4f}')
    oof += w * k.rk(p)
    te += w * rankdata(pt) / NT
print('max |rebuilt - saved| oof', np.abs(oof - ens).max(), '| test', np.abs(te - ens_t).max())

print('\n== test scores')
print('ens te: len', len(ens_t), 'unique', len(np.unique(ens_t)), 'std', ens_t.std().round(4))
print('Spearman test: ens vs base %.4f | ens vs latent_lr30_l4x %.4f | r3best vs base %.4f' % (
    spearmanr(ens_t, base_t)[0], spearmanr(ens_t, lat_t)[0], spearmanr(0.5 * rankdata(lat_t) + 0.5 * rankdata(base_t), base_t)[0]))
# the same comparison on the OOF rows (S1 rows of each eval cut, averaged), to see if the test agrees
m1 = k.ev & ~np.isnan(k.y14)
so = np.mean([spearmanr(ens[m1 & (k.cut == c)], base[m1 & (k.cut == c)])[0] for c in k.ev_cuts])
print('Spearman OOF (eval S1 rows) ens vs base %.4f' % so)

print('\n== candidate submission scratch/s4/ens_submission_ens_blend_q0.37.csv')
sub = pl.read_csv('scratch/s4/ens_submission_ens_blend_q0.37.csv')
ex = pl.read_csv('example_submission.csv')
tid = pl.read_parquet('test_feats.parquet', columns=['userId'])['userId'].cast(pl.Int64).to_numpy()
print('rows', sub.height, 'ids equal example:', sub['id'].to_list() == ex['id'].to_list(), '| ones', sub['target'].sum(),
      '| test ids unique', len(np.unique(tid)), '| ids not in test_feats:', sorted(set(sub['id'].to_list()) - set(tid.tolist())))
nq = int(round(0.37 * NT))
top = set(tid[np.argsort(-ens_t, kind='stable')[:nq]].tolist())
ones = set(sub.filter(pl.col('target') == 1)['id'].to_list())
print('top', nq, 'of ens_blend_te == ones in file:', top == ones, '| ties at the threshold:',
      int((ens_t == np.sort(ens_t)[::-1][nq - 1]).sum()))
for f in ['old_submissions/submission_final_v2_top42_r2blend.csv', 'submission_final.csv']:
    prev = pl.read_csv(f)
    j = sub.join(prev, on='id', suffix='_prev')
    print(f'  vs {f}: ones {prev["target"].sum()} | changed {j.filter(pl.col("target") != pl.col("target_prev")).height}')

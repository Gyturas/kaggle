# round 5b stat lens, step 8: the block-2-only change (blocks 1 and 3 kept as in the current file) vs pi_2;
# block-2 optimal share vs pi_2; writes scratch/s5/r5b_stat_other_b2only.csv (current file + next 30 block-2 users)
import numpy as np
import polars as pl
from r5b_stat_lib import *

B2 = np.array([Q_FILE[0], 1.0, 0.75, Q_FILE[3]])
for model in ('audit', 'oof9'):
    D = load(model)
    cs = list(np.unique(D['cut']))
    C = Curves(D, cs, blocks=(2,))
    per = {'early': [i for i, c in enumerate(cs) if c <= d('2018-10-19')], 'mid': [i for i, c in enumerate(cs) if d('2018-10-20') <= c <= d('2018-10-30')],
           'late': [i for i, c in enumerate(cs) if c >= d('2018-10-31')], 'all': list(range(len(cs)))}
    print(f'model {model}: block-2 gain of 0.65 -> 0.75 (x1e4) and block-2 best share, by pi_2 (overall share .25)')
    for p2 in (0.33, 0.37, 0.40, 0.427, 0.46):
        pi = PI_MK.copy(); pi[2] = p2; pi[0] = (0.25 * NT - (NB[1:] * pi[1:]).sum()) / NB[0]
        line = []
        for pn, cis in per.items():
            g = C.diff(B2, Q_FILE, pi, cis=cis, blocks=(2,)).mean()
            G = C.g(QG, pi, cis=cis, blocks=[2]).mean(0)[0]
            line.append(f'{pn} {g * 1e4:+5.1f} best {QG[G.argmax()]:.2f} (gain at best {(G.max() - np.interp(Q_FILE[2], QG, G)) * 1e4:+5.1f})')
        print(f'  pi_2 {p2:.3f}: ' + ' | '.join(line))

# the block-2-only file
t = pl.read_parquet('scratch/s5/r5b_stat_test.parquet')
t = t.with_columns(pl.col('userId').cast(pl.Int64).alias('id'))
add = t.filter(pl.col('blk') == 2).sort('s', descending=True).head(225)['id']
cur = pl.read_csv('submission_final.csv')
new = cur.with_columns(pl.when(pl.col('id').is_in(add.implode())).then(1).otherwise(pl.col('target')).alias('target'))
cand = pl.read_csv('scratch/r5_candidate_blockshares.csv')
j = cur.join(new, on='id', suffix='_new').join(cand, on='id', suffix='_cand')
assert new['id'].to_list() == cur['id'].to_list()
ch = j.filter(pl.col('target') != pl.col('target_new'))
print('b2-only file: labels', int(new['target'].sum()), '| changed vs current', ch.height, '(all 0->1:', bool((ch['target_new'] == 1).all()), ') | all of them also flipped in the candidate:',
      bool((ch['target_cand'] == 1).all()), '| guest', new.filter(pl.col('id') == 1261737)['target'].to_list())
bb = t.select('id', 'blk').join(new, on='id')
print('per block labelled:', bb.group_by('blk').agg(pl.col('target').sum(), pl.len()).sort('blk').to_dicts())
new.write_csv('scratch/s5/r5b_stat_other_b2only.csv')

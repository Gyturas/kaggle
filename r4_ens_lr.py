import sys
from r4_ens_common import *

# LR C=0.01 on the round-2 top-k features + the l4x latent features (pp_l4, llr_l4, pp_l4 x paid)
# row sets: m_s1 / m_s3 = label ym14 on all 37 cuts (all alive rows / S3 rows),
#           k_s1 / k_s3 = label y14 on cuts <= 11-06 (all alive rows / S3 rows)
# mode: lr (default) | spline (every feature splined) | splinelin (top-k splined, l4x linear)
# usage: r4_ens_lr.py 20,30 m_s1,m_s3,k_s1,k_s3 [mode]
tops = [int(x) for x in sys.argv[1].split(',')]
row_sets = sys.argv[2].split(',')
mode = sys.argv[3] if len(sys.argv) > 3 else 'lr'
for n in tops:
    names = rank[:n] + L4X
    F, Ft = matrix(names)
    for rs in row_sets:
        if mode == 'lr':
            oof, pt = cv_lr(F, Ft, names, rs)
            tag = f'ens_lr{n}_{rs}'
        else:
            oof, pt = cv_spline(F, Ft, names, rs, lin=L4X if mode == 'splinelin' else ())
            tag = f'ens_{"spl" if mode == "spline" else "spll"}{n}_{rs}'
        r = show(oof, tag)
        s3kit.save(tag, oof, pt, r)
    del F, Ft

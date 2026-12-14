# audit: churner share of the test by chunk, from a score-mixture fit inside each chunk
# (class score densities from the OOF on the eval cuts, S1 or S3 rows, label y14; test = mixture with weight pi_c)
import sys
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
import s3kit

name = sys.argv[1] if len(sys.argv) > 1 else 'audit_lr30_l4chxp'
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
oof = np.load(f'scratch/s3/{name}_oof.npy')
pt = np.load(f'scratch/s3/{name}_te.npy')
if oof.min() >= 0 and oof.max() <= 1:   # probabilities -> logits
    oof, pt = np.log(oof / (1 - oof)), np.log(pt / (1 - pt))
print(name, 'test n by chunk', [int((cht == c).sum()) for c in range(4)])
for pop in ('S1', 'S3'):
    m = k.ev & k.pop(pop)
    out, tot = [], 0
    for c in list(range(4)) + ['all']:
        mc = m if c == 'all' else m & (ch == c)
        tc = np.ones(len(pt), bool) if c == 'all' else cht == c
        edges = np.quantile(oof[mc], np.linspace(0, 1, 21))
        edges[0], edges[-1] = -np.inf, np.inf
        f1 = np.histogram(oof[mc & (k.y14 == 1)], edges)[0] + 0.5
        f0 = np.histogram(oof[mc & (k.y14 == 0)], edges)[0] + 0.5
        f1, f0 = f1 / f1.sum(), f0 / f0.sum()
        nt = np.histogram(pt[tc], edges)[0]
        nll = lambda p: -(nt * np.log(p * f1 + (1 - p) * f0)).sum()
        r = minimize_scalar(nll, bounds=(0.001, 0.999), method='bounded')
        out.append(round(r.x, 3))
        if c != 'all':
            tot += r.x * tc.sum()
    print(f'{pop}: churner share by chunk 0/1/2/3/all {out} | chunk-weighted total {tot / len(pt):.3f}')
    # test mean score vs train classes, per chunk (sanity)
    print('   mean test logit by chunk', [round(pt[cht == c].mean(), 2) for c in range(4)],
          ' churner/non-churner OOF mean', [(round(oof[m & (ch == c) & (k.y14 == 1)].mean(), 2), round(oof[m & (ch == c) & (k.y14 == 0)].mean(), 2)) for c in range(4)])

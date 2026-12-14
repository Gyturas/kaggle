import numpy as np, polars as pl
from datetime import datetime, timedelta
# like mix2.py, plus a middle design: negatives = active at some point in the next 14 days (a14)
tr = pl.read_parquet('train_feats_s1.parquet', columns=['cut','y7','y14','a7','a14','h_last'])
te = pl.read_parquet('test_feats.parquet', columns=['h_last'])
lo = lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
cut = tr['cut'].to_numpy()
print('a14 null share by cut (last 10):', tr.group_by('cut').agg(pl.col('a14').is_null().mean()).sort('cut').tail(10)['a14'].to_list())
Y = {W: tr[f'y{W}'].cast(pl.Float64).to_numpy() for W in (7, 14)}
a7 = tr['a7'].to_numpy() == 1
a14 = tr['a14'].fill_null(-1).to_numpy() == 1
grid = np.linspace(0.001, 0.999, 999)
for name in ['lgb7', 'lr45']:
    s, st = lo(np.load(f'scratch/oof4_{name}.npy')), lo(np.load(f'scratch/te4_{name}.npy'))
    e_s = np.quantile(st, np.linspace(0, 1, 11)[1:-1])
    B = dict(score=np.digitize(s, e_s), rec=np.digitize(tr['h_last'].to_numpy(), [12,24,48,96,168,336]))
    Bt = dict(score=np.digitize(st, e_s), rec=np.digitize(te['h_last'].to_numpy(), [12,24,48,96,168,336]))
    B['joint'], Bt['joint'] = B['score']*7+B['rec'], Bt['score']*7+Bt['rec']
    end = datetime(2018, 11, 20)
    for W in (7, 14):
        last = np.datetime64(datetime(2018, 11, 6))
        m = (cut >= last - np.timedelta64(6, 'D')) & (cut <= last) & ~np.isnan(Y[W])
        for tag, neg in [('S1 all alive', m & (Y[W]==0)), ('S3 active 14d', m & (Y[W]==0) & a14), ('S2 active 7d', m & (Y[W]==0) & a7)]:
            out = []
            for k, K in [('score',10),('rec',7),('joint',70)]:
                c1 = np.bincount(B[k][m & (Y[W]==1)], minlength=K)+0.5; c0 = np.bincount(B[k][neg], minlength=K)+0.5
                n = np.bincount(Bt[k], minlength=K)
                p1, p0 = c1/c1.sum(), c0/c0.sum()
                L = (n[None]*np.log(grid[:,None]*p1[None]+(1-grid[:,None])*p0[None])).sum(1)
                q = grid[L.argmax()]*p1+(1-grid[L.argmax()])*p0
                G = 2*(n[n>0]*np.log(n[n>0]/(n.sum()*q[n>0]))).sum()
                out.append(f'{k} {grid[L.argmax()]:.2f}' + (f' G={G:.0f}' if k=='joint' else ''))
            print(f'{name} W{W} cuts 10-31..11-06  {tag:14s} ' + ' | '.join(out))

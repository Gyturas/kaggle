import numpy as np
exec(open('scratch/r5_blocktrend.py').read().split("ev = s3 &")[0].replace("print(", "(lambda *a, **k: None)("))
ev = s3 & (cut >= np.datetime64('2018-10-31')) & (cut <= np.datetime64('2018-11-06'))
ho = s3 & (cut >= np.datetime64('2018-11-07')) & (cut <= np.datetime64('2018-11-09'))
users = lab['userId'].to_numpy()
uid, inv = np.unique(users, return_inverse=True)
CAND = {'file-like global (0.31,1.00,0.65,0.05)': (0.31, 1.00, 0.65, 0.05),
        'global as pseudo-test (0.32,0.99,0.64,0.03)': (0.32, 0.99, 0.64, 0.03),
        'moderate (0.31,0.98,0.75,0.02)': (0.31, 0.98, 0.75, 0.02),
        'tuned (0.32,0.97,0.80,0.01)': (0.32, 0.97, 0.80, 0.01)}
for tag, pib in [('make-up', np.array([0.227, 0.55, 0.427, 0.079])), ('haz x 732', np.array([0.214, 0.561, 0.428, 0.079]))]:
    for nm, rows in [('eval', ev), ('held-out', ho)]:
        g = gains(rows, pib)
        base = None
        line = []
        for cn, sh in CAND.items():
            j = [int(np.argmin(np.abs(QS - x))) for x in sh]
            v = 0.5 + g[np.arange(4), j].sum()
            base = v if base is None else base
            line.append(f'{cn.split(" (")[0]} {v:.4f} ({v - base:+.4f})')
        print(f'{tag:9s} {nm:8s}: ' + ' | '.join(line))
# user-cluster bootstrap of moderate - file-like on held-out + eval pooled (make-up pi_b)
pib = np.array([0.22, 0.555, 0.428, 0.079])
rng = np.random.default_rng(0)
both = ev | ho
diffs = []
for rep in range(100):
    wu = rng.poisson(1.0, len(uid)).astype(float)
    keep = both & (wu[inv] > 0)
    # approximate: resample by dropping users with weight 0 and duplicating via repeat is costly; use keep mask only (half-sample style)
    g = gains(keep, pib)
    v = lambda sh: 0.5 + g[np.arange(4), [int(np.argmin(np.abs(QS - x))) for x in sh]].sum()
    diffs.append((v((0.31, 0.98, 0.75, 0.02)) - v((0.31, 1.00, 0.65, 0.05)), v((0.32, 0.97, 0.80, 0.01)) - v((0.31, 1.00, 0.65, 0.05))))
d = np.array(diffs)
for i, nm in enumerate(['moderate - file', 'tuned - file']):
    print(f'{nm}: mean {d[:, i].mean():+.4f}  90% [{np.percentile(d[:, i], 5):+.4f}, {np.percentile(d[:, i], 95):+.4f}]  P>0 {np.mean(d[:, i] > 0):.2f}')

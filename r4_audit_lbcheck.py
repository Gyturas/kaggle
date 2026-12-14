# audit: expected accuracy of the two public files (A = old model top 50%, B = round-2 blend top 42%) for a range of pi,
# to see whether the cancel-only cap (pi <= ~0.25) can explain the public scores A = 0.69, B = 0.70
import numpy as np
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
old = s3kit.old_oof('scratch/oof2_old.npy')
base = np.load('scratch/s3/base_r2blend_oof.npy')
new = np.load('scratch/s3/audit_lr30_l4chxp_oof.npy')
for pop in ('S1', 'S3'):
    print(pop)
    for pi in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        a = k.acc(old, pi, 0.50, pop)
        b = k.acc(base, pi, 0.42, pop)
        best_q = max(np.arange(0.10, 0.56, 0.02), key=lambda q: k.acc(base, pi, q, pop))
        n_best = max(np.arange(0.10, 0.56, 0.02), key=lambda q: k.acc(new, pi, q, pop))
        print(f'  pi {pi:.2f}: A(old, q=.50) {a:.3f}  B(blend, q=.42) {b:.3f} | blend best q {best_q:.2f} -> {k.acc(base, pi, best_q, pop):.3f}'
              f' | chunk model q=.42 {k.acc(new, pi, 0.42, pop):.3f}, q=.40 {k.acc(new, pi, 0.40, pop):.3f}, best q {n_best:.2f} -> {k.acc(new, pi, n_best, pop):.3f}', flush=True)

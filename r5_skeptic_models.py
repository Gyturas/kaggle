# does the make-up-matched pseudo-test change the model ranking?  posterior-expected score per model (plain and matched)
import types
import numpy as np
from r5_skeptic_qcurve import QS

QB = types.ModuleType('QB')          # the helpers of r5_skeptic_qboot.py without its bootstrap run
exec(open('r5_skeptic_qboot.py').read().split('p0, c0 = posterior()')[0], QB.__dict__)
names = ['audit_blend_lr7_lgb3', 'audit_lr30_l4chxp', 'audit_lgb60_chunk', 'audit_hedge_blend', 'ens_blend', 'base_r2blend', 'mixsid3k4']
j = int(np.where(QS == 0.38)[0][0])
for nm in names:
    QB.s = np.load(f'scratch/s3/{nm}_oof.npy')
    p0, _ = QB.posterior()
    pm, _ = QB.posterior(match=True)
    i0, im = np.argmax(p0), np.argmax(pm)
    print(f'{nm:24s} plain: best q {QS[i0]:.2f} {p0[i0]:.4f} (q.38 {p0[j]:.4f}) | matched: best q {QS[im]:.2f} {pm[im]:.4f} (q.38 {pm[j]:.4f})', flush=True)

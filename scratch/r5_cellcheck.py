import numpy as np
from scipy.optimize import minimize
import sys
sys.argv = ['x']
exec(open('scratch/r5_cellfit.py').read().split('# ---------- (1) public scores')[0])  # imports only
src = open('scratch/r5_cellfit.py').read()
# rerun the make-up part (2) and the four-component setup (4) without the public-score part
exec(src[src.index('# ---------- (2) test make-up'):src.index("for nm, y in labs.items():")])
ae = emu['act_post'].to_numpy()
yc, yd = labs['cancel'], labs['downgrade only'] & ~labs['cancel']
hc = np.zeros(len(cells)); hd = np.zeros(len(cells)); a = np.zeros(len(cells))
for i, c in enumerate(cells):
    m = ce == c
    if m.sum() < 30:
        m = (ce // 5) == (c // 5)
    hc[i], hd[i] = yc[m].mean(), yd[m].mean()
    a[i] = ae[m & ~yc & ~yd].mean()
PC, PD = hc * N, hd * N
NA, NI = (1 - hc - hd) * a * N, (1 - hc - hd) * (1 - a) * N
def fit(tie):
    def nll(p):
        sc, sd, sa = np.exp(p[:3]); si = sa if tie else np.exp(p[3])
        lam = sc * PC + sd * PD + sa * NA + si * NI
        return (lam - T * np.log(lam)).sum()
    r = min((minimize(nll, x0, method='Nelder-Mead', options={'maxiter': 8000}) for x0 in ([0, -2, -2, -4], [-0.5, -2, -2, -3])), key=lambda r: r.fun)
    sc, sd, sa = np.exp(r.x[:3]); si = sa if tie else np.exp(r.x[3])
    return sc, sd, sa, si, sc * PC + sd * PD + sa * NA + si * NI
act = cells % 5
blk = cells // 10
for tie in (False, True):
    sc, sd, sa, si, lam = fit(tie)
    print(f"{'S1 (s_active = s_inactive)' if tie else 'free (S3-like)'}: s_c {sc:.2f} s_d {sd:.3f} s_a {sa:.3f} s_i {si:.3f} pi {sc * PC.sum() / lam.sum():.3f} chi2 {((T - lam) ** 2 / lam).sum():.1f}")
    print('   by activity bin (0 / 1-59 / 60-199 / 200-499 / 500+ events in last 11 days): obs ' +
          ' '.join(f'{T[act == b].sum():5d}' for b in range(5)) + ' | exp ' + ' '.join(f'{lam[act == b].sum():5.0f}' for b in range(5)))
    print('   by block: obs ' + ' '.join(f'{T[blk == b].sum():5d}' for b in range(4)) + ' | exp ' + ' '.join(f'{lam[blk == b].sum():5.0f}' for b in range(4)))
print('emulation (11-09) share with 0 events in the prior 11 days: cancellers %.3f, active non-cancel %.3f, inactive non-cancel %.3f' % (
    (emu['n_pre'].to_numpy()[yc] == 0).mean(), (emu['n_pre'].to_numpy()[~yc & ae] == 0).mean(), (emu['n_pre'].to_numpy()[~yc & ~ae] == 0).mean()))

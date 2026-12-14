import numpy as np
import polars as pl
from datetime import datetime, timedelta
from scipy.optimize import minimize
import s3kit

# round 5: two independent checks of the label definition
#   H_cancel: label = Cancellation Confirmation after 11-20
#   H_either: label = Cancellation Confirmation OR Submit Downgrade after 11-20
# (1) the public scores of the two files we submitted (A = old model top 50% -> 0.69, B = round-2 blend top 42% -> 0.70)
# (2) the make-up of the test users (block x paid x activity) vs what label-based sampling would give under each label

# ---------- (1) public scores ----------
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date', 'c_sub_down']).filter(pl.col('c_sub_down') > 0)
keys = tr.select('userId', 'cut').with_row_index('r')
j = keys.join(day, on='userId', how='inner').filter((pl.col('date') >= pl.col('cut').cast(pl.Date)) &
                                                    (pl.col('date') < (pl.col('cut') + timedelta(days=14)).cast(pl.Date)))
dn = np.zeros(k.n, bool)
dn[j['r'].unique().to_numpy()] = True
ye = np.where(np.isnan(k.y14), np.nan, np.maximum(np.nan_to_num(k.y14), dn))


def acc_y(y, s, pi, q, m0):
    out = []
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        ys = y[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        tp = np.cumsum(w * (ys == 1)) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        out.append(tp[i] + (1 - pi) - (cw[i] - tp[i]))
    return np.mean(out)


old = s3kit.old_oof('scratch/oof2_old.npy')
base = np.load('scratch/s3/base_r2blend_oof.npy')
pops = {
    'cancel S1': (k.y14, k.ev & ~np.isnan(k.y14)),
    'cancel S3': (k.y14, k.ev & k.s3),
    'either S1': (ye, k.ev & ~np.isnan(ye)),
    'either S3': (ye, k.ev & ((ye == 1) | (k.a14 & (ye == 0)))),
}
print('expected public accuracy of file A (old model, q .50) and B (round-2 blend, q .42); observed A 0.69, B 0.70')
for nm, (y, m) in pops.items():
    row = []
    for pi in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        a, b = acc_y(y, old, pi, 0.50, m), acc_y(y, base, pi, 0.42, m)
        row.append(f'pi {pi:.2f}: {a:.3f}/{b:.3f}')
    print(f'  {nm}: ' + ' | '.join(row))

# ---------- (2) test make-up ----------
STARTS = np.array([0, 19878692, 21111305, 22859862])
GUEST = '1261737'
COLS = ['userId', 'time', 'page', 'level', '__index_level_0__']
lf = pl.concat([pl.scan_parquet('train.parquet').select(COLS).with_columns(te=pl.lit(False)),
                pl.scan_parquet('test.parquet').select(COLS).with_columns(te=pl.lit(True))]).filter(pl.col('userId') != GUEST)
u = lf.group_by('userId').agg(idx=pl.col('__index_level_0__').min(), te=pl.col('te').first(), first=pl.col('time').min(),
                              cancel=pl.col('time').filter(pl.col('page') == 'Cancellation Confirmation').min()).collect()
u = u.with_columns(pl.Series('block', np.searchsorted(STARTS, u['idx'].to_numpy(), side='right') - 1))


def snapshot(c):
    """users alive at c (first event before c, no cancel before c) with block, paid at c, events in the 11 days before c,
    and what they do in the 11 days after c"""
    pre = lf.filter((pl.col('time') >= c - timedelta(days=11)) & (pl.col('time') < c)).group_by('userId').agg(n_pre=pl.len()).collect()
    lvl = lf.filter(pl.col('time') < c).group_by('userId').agg(paid=pl.col('level').sort_by('time').last() == 'paid').collect()
    post = lf.filter((pl.col('time') >= c) & (pl.col('time') < c + timedelta(days=11))).group_by('userId').agg(
        cc=(pl.col('page') == 'Cancellation Confirmation').any(), dg=(pl.col('page') == 'Submit Downgrade').any(), act_post=pl.len() > 0).collect()
    a = u.filter((pl.col('first') < c) & (pl.col('cancel').is_null() | (pl.col('cancel') >= c)))
    a = a.join(pre, on='userId', how='left').join(lvl, on='userId', how='left').join(post, on='userId', how='left')
    a = a.with_columns(pl.col('n_pre').fill_null(0), pl.col('cc').fill_null(False), pl.col('dg').fill_null(False), pl.col('act_post').fill_null(False))
    act = np.digitize(a['n_pre'].to_numpy(), [1, 60, 200, 500])  # 0 / 1-59 / 60-199 / 200-499 / 500+ events
    cell = a['block'].to_numpy() * 10 + a['paid'].to_numpy().astype(int) * 5 + act
    return a.with_columns(pl.Series('cell', cell))


emu = snapshot(datetime(2018, 11, 9))   # labels known: hazards per cell
now = snapshot(datetime(2018, 11, 20))  # population at 11-20 (train alive + test), make-up of the test
labs = {'cancel': emu['cc'].to_numpy(), 'either': emu['cc'].to_numpy() | emu['dg'].to_numpy(), 'downgrade only': emu['dg'].to_numpy()}
cells = np.unique(now['cell'].to_numpy())
N = np.array([(now['cell'].to_numpy() == c).sum() for c in cells])
T = np.array([((now['cell'].to_numpy() == c) & now['te'].to_numpy()).sum() for c in cells])
print(f'\n11-20 population {N.sum()}, test {T.sum()}, cells {len(cells)}')
ce = emu['cell'].to_numpy()
for nm, y in labs.items():
    # hazard per cell from 11-09 -> 11-20 (pooled to block x paid when a cell has < 30 users)
    h = np.zeros(len(cells))
    for i, c in enumerate(cells):
        m = ce == c
        if m.sum() < 30:
            m = (ce // 5) == (c // 5)
        h[i] = y[m].mean()
    P = h * N  # expected positives after 11-20 if the hazards carry over

    def nll(p):
        s1, s0 = np.exp(p)
        lam = s1 * P + s0 * (N - P)
        return (lam - T * np.log(lam)).sum()

    best = min((minimize(nll, x0, method='Nelder-Mead') for x0 in ([0.0, -2.0], [-1.0, -2.0], [-0.3, -2.5])), key=lambda r: r.fun)
    s1, s0 = np.exp(best.x)
    lam = s1 * P + s0 * (N - P)
    chi2 = ((T - lam) ** 2 / lam).sum()
    # same fit with every positive in the test (s1 = 1)
    r1 = minimize(lambda p: nll(np.array([0.0, p[0]])), [-2.0], method='Nelder-Mead')
    lam1 = P + np.exp(r1.x[0]) * (N - P)
    chi21 = ((T - lam1) ** 2 / lam1).sum()
    print(f'{nm:15s} expected positives after 11-20: {P.sum():6.0f} | free fit: s1 {s1:.2f} s0 {s0:.3f} pi {s1 * P.sum() / lam.sum():.3f} '
          f'chi2 {chi2:6.1f} | s1=1: pi {P.sum() / lam1.sum():.3f} chi2 {chi21:6.1f} (dof {len(cells) - 2} / {len(cells) - 1})')
    # where the misfit is
    if nm != 'downgrade only':
        bad = np.argsort(-((T - lam) ** 2 / lam))[:5]
        print('   worst cells (block, paid, act): ' + ', '.join(f'{cells[i] // 10}{(cells[i] % 10) // 5}{cells[i] % 5} obs {T[i]} exp {lam[i]:.0f}' for i in bad))

# ---------- (3) three components: positives / negatives active after the cut / negatives inactive after it ----------
# S1 design: both kinds of negatives sampled at the same rate; S3 design: only active negatives
print('\nthree-component fit (rates for positives, active negatives, inactive negatives)')
ae = emu['act_post'].to_numpy()
for nm, y in labs.items():
    if nm == 'downgrade only':
        continue
    h = np.zeros(len(cells)); a = np.zeros(len(cells))
    for i, c in enumerate(cells):
        m = ce == c
        if m.sum() < 30:
            m = (ce // 5) == (c // 5)
        h[i] = y[m].mean()
        a[i] = ae[m & ~y].mean()
    P, NA, NI = h * N, (1 - h) * a * N, (1 - h) * (1 - a) * N

    def nll3(p):
        s1, sa, si = np.exp(p)
        lam = s1 * P + sa * NA + si * NI
        return (lam - T * np.log(lam)).sum()

    for tag, fix in [('free', None), ('s1<=1 (all positives at most)', 1.0)]:
        if fix is None:
            r = min((minimize(nll3, x0, method='Nelder-Mead', options={'maxiter': 4000}) for x0 in ([0, -2, -2], [-0.5, -2, -4], [0.3, -2.2, -3])), key=lambda r: r.fun)
            s1, sa, si = np.exp(r.x)
        else:
            r = minimize(lambda p: nll3(np.array([0.0, p[0], p[1]])), [-2, -3], method='Nelder-Mead')
            s1, (sa, si) = 1.0, np.exp(r.x)
        lam = s1 * P + sa * NA + si * NI
        chi2 = ((T - lam) ** 2 / lam).sum()
        print(f'{nm:8s} {tag:30s} s1 {s1:.2f} s_active {sa:.3f} s_inactive {si:.3f} (ratio {si / sa:.2f}) | pi {s1 * P.sum() / lam.sum():.3f} chi2 {chi2:6.1f}')

# ---------- (4) are future downgraders over-sampled into the test? ----------
# components: cancellers / downgraders who do not cancel / other active / other inactive, each with its own rate.
# cancel label -> downgraders sampled like other active users (s_dg ~ s_act); either label -> like cancellers (s_dg ~ s_cc)
print('\nfour-component fit')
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


def nll4(p):
    lam = np.exp(p[0]) * PC + np.exp(p[1]) * PD + np.exp(p[2]) * NA + np.exp(p[3]) * NI
    return (lam - T * np.log(lam)).sum()


r = min((minimize(nll4, x0, method='Nelder-Mead', options={'maxiter': 8000, 'xatol': 1e-6, 'fatol': 1e-8})
         for x0 in ([0, -2, -2, -4], [0, -0.5, -2, -4], [-0.3, -1, -1.8, -3])), key=lambda r: r.fun)
sc, sd, sa, si = np.exp(r.x)
lam = sc * PC + sd * PD + sa * NA + si * NI
print(f's_cancel {sc:.3f}  s_downgrade {sd:.3f}  s_active {sa:.3f}  s_inactive {si:.4f} | chi2 {((T - lam) ** 2 / lam).sum():.1f} '
      f'| test share: cancellers {sc * PC.sum() / lam.sum():.3f}, downgraders {sd * PD.sum() / lam.sum():.3f}')
# profile likelihood of s_downgrade: refit the rest with s_downgrade fixed
for fd in (sa, 0.3, 0.5, sc):
    rr = minimize(lambda p: nll4(np.array([p[0], np.log(fd), p[1], p[2]])), [0, -2, -4], method='Nelder-Mead', options={'maxiter': 6000})
    print(f'   s_downgrade fixed at {fd:.3f}: deviance +{2 * (rr.fun - r.fun):.1f}')

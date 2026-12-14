# round 5b, lens "test composition": does per-user activity drift by block towards 11-20?
# (a) events per alive user per day by block (all alive users, from the 12-hour bins)
# (b) class-conditional means (S3-11) of the history-free activity features by cut, block, extrapolated to 11-20,
#     and the pi_b they imply for the test after the drift correction
# (c) validation: same method on the held-out cut 11-09 (true pi known) using cuts <= 11-02 only
import numpy as np
import polars as pl
from datetime import datetime, timedelta
import s3kit

U = pl.read_parquet('scratch/s5/sk_users.parquet').select('userId', 'block', 'first', 'cancel', 'te')
B = pl.read_parquet('scratch/s5/sk_bins.parquet', columns=['userId', 'bin', 'n', 'nsess'])
B = B.join(U.select('userId', 'block'), on='userId')
T0 = datetime(2018, 10, 1)
print('(a) events per alive user per day, by block (alive = first event before the day, no cancel before the day)')
days = [T0 + timedelta(days=d) for d in range(7, 50)]
ev = B.with_columns(day=pl.col('bin') // 2).group_by('block', 'day').agg(n=pl.col('n').sum(), s=pl.col('nsess').sum(), u=pl.col('userId').n_unique())
rows = []
for d in days:
    di = (d - T0).days
    a = U.filter((pl.col('first') < d) & (pl.col('cancel').is_null() | (pl.col('cancel') >= d))).group_by('block').len().sort('block')
    e = ev.filter(pl.col('day') == di).sort('block')
    for b in range(4):
        nb = a.filter(pl.col('block') == b)['len'][0]
        eb = e.filter(pl.col('block') == b)
        rows.append(dict(day=d, block=b, alive=nb, ev_per_user=eb['n'][0] / nb, act_share=eb['u'][0] / nb))
R = pl.DataFrame(rows)
for b in range(4):
    d = R.filter(pl.col('block') == b)
    print(f'  block {b}: ' + ' '.join(f'{x:%m-%d}:{v:.1f}/{s:.2f}' for x, v, s in zip(d['day'].to_list()[::3], d['ev_per_user'].to_list()[::3], d['act_share'].to_list()[::3])))
# weekly means, relative to the week 10-24..10-30
print('  weekly mean events per alive user per day (relative to 10-24..10-30):')
for b in range(4):
    d = R.filter(pl.col('block') == b)
    v = d['ev_per_user'].to_numpy(); dd = d['day'].to_list()
    wk = [(dd[i], v[i:i + 7].mean()) for i in range(0, len(v) - 6, 7)]
    base = [m for (x, m) in wk if x == datetime(2018, 10, 24)]
    base = base[0] if base else wk[0][1]
    print(f'    block {b}: ' + ' '.join(f'{x:%m-%d}:{m / base:.3f}' for x, m in wk))

# ---------- (b) class-conditional drift of activity features ----------
F = ['n_7', 'n_28', 'days_7', 'days_28', 'paid']
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'] + F).filter(pl.col('cut') <= datetime(2018, 11, 9))
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet').filter(pl.col('cut') <= datetime(2018, 11, 9))
assert (full['userId'] == lab['userId']).all()
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = full.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
te = pl.read_parquet('test_feats.parquet', columns=['userId'] + F)
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
y, a = lab['y11'].to_numpy(), lab['a11'].to_numpy()
pop = ~np.isnan(y) & ((y == 1) | ((a == 1) & (y == 0)))
cut = full['cut'].to_numpy()
tday = (cut - np.datetime64('2018-11-20')).astype('timedelta64[D]').astype(float)
ucut = np.unique(cut)
print('\n(b) class-conditional means by cut (S3-11), linear trend over cuts 10-20..11-09 extrapolated to 11-20; implied test pi_b')


def implied(f, b, lo, hi, target=None):
    """fit mean_pos(t), mean_neg(t) linearly on cuts in [lo, hi]; return extrapolated means at target day offset and implied pi"""
    x = full[f].cast(pl.Float64).to_numpy()
    cs = ucut[(ucut >= np.datetime64(lo)) & (ucut <= np.datetime64(hi))]
    mp, mn, tt = [], [], []
    for c in cs:
        m = pop & (cut == c) & (ch == b)
        mp.append(x[m & (y == 1)].mean()); mn.append(x[m & (y == 0)].mean())
        tt.append((c - np.datetime64('2018-11-20')).astype('timedelta64[D]').astype(float))
    tt = np.array(tt)
    t_target = 0.0 if target is None else target
    pp = np.polyval(np.polyfit(tt, mp, 1), t_target); pn = np.polyval(np.polyfit(tt, mn, 1), t_target)
    return pp, pn, np.mean(mp), np.mean(mn)


for f in F:
    xt = te[f].cast(pl.Float64).to_numpy()
    line = []
    for b in range(4):
        pp, pn, mp0, mn0 = implied(f, b, '2018-10-20', '2018-11-09')
        xb = xt[cht == b].mean()
        se = xt[cht == b].std() / np.sqrt((cht == b).sum())
        line.append(f'b{b}: test {xb:7.2f}±{se:5.2f} | pos {pp:7.2f} neg {pn:7.2f} (flat {mp0:7.2f}/{mn0:7.2f}) -> pi {(xb - pn) / (pp - pn):.3f} (flat {(xb - mn0) / (mp0 - mn0):.3f})')
    print(f'  {f:8s} ' + ' || '.join(line))

# ---------- (c) validation on the held-out cut 11-09 ----------
print('\n(c) validation: implied pi at cut 11-09 (true S3-11 pi known) from trends fitted on cuts 10-20..10-29 (11 days earlier)')
for f in F:
    x = full[f].cast(pl.Float64).to_numpy()
    line = []
    for b in range(4):
        m = pop & (cut == np.datetime64('2018-11-09')) & (ch == b)
        xb = x[m].mean(); true = y[m].mean()
        pp, pn, mp0, mn0 = implied(f, b, '2018-10-20', '2018-10-29', target=-11.0)
        line.append(f'b{b}: true {true:.3f} trend {(xb - pn) / (pp - pn):.3f} flat {(xb - mn0) / (mp0 - mn0):.3f}')
    print(f'  {f:8s} ' + ' || '.join(line))

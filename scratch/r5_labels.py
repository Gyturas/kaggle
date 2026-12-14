import polars as pl
import numpy as np
from datetime import datetime, timedelta

# round 5 check: which label definition fits the test?
# block (eventsim run) of a user = which of the 4 index ranges its rows fall in
STARTS = [0, 19878692, 21111305, 22859862]
GUEST = '1261737'
END = datetime(2018, 11, 20)
COLS = ['userId', 'time', 'page', 'level', '__index_level_0__']


def block_of(idx):
    return np.searchsorted(np.array(STARTS), idx, side='right') - 1


def users(path):
    lf = pl.scan_parquet(path).select(COLS).filter(pl.col('userId') != GUEST)
    u = lf.group_by('userId').agg(
        idx=pl.col('__index_level_0__').min(),
        idx_max=pl.col('__index_level_0__').max(),
        first=pl.col('time').min(),
        last=pl.col('time').max(),
        cancel=pl.col('time').filter(pl.col('page') == 'Cancellation Confirmation').min(),
        level_last=pl.col('level').sort_by('time').last(),
    ).collect()
    b0 = block_of(u['idx'].to_numpy())
    b1 = block_of(u['idx_max'].to_numpy())
    assert (b0 == b1).all(), 'user spans two blocks'
    return lf, u.with_columns(pl.Series('block', b0))


def window(lf, c, days):
    w = lf.filter((pl.col('time') >= c) & (pl.col('time') < c + timedelta(days=days)))
    return w.group_by('userId').agg(
        n_ev=pl.len(),
        dg=(pl.col('page') == 'Submit Downgrade').any(),
        dgpage=(pl.col('page') == 'Downgrade').any(),
        cc=(pl.col('page') == 'Cancellation Confirmation').any(),
        paid=(pl.col('level') == 'paid').any(),
    ).collect()


trl, tru = users('train.parquet')
tel, teu = users('test.parquet')
print('train users', tru.height, '| test users', teu.height)
print('cancel inside the train file only:', tru['cancel'].is_not_null().sum(), '| test cancels:', teu['cancel'].is_not_null().sum())

# 1) churn by block in the train window
g = tru.group_by('block').agg(n=pl.len(), churn=pl.col('cancel').is_not_null().mean()).sort('block')
t = teu.group_by('block').agg(n_test=pl.len()).sort('block')
print(g.join(t, on='block'))

# 2) test users vs train users alive at 11-20
alive = tru.filter(pl.col('cancel').is_null())
for name, d in [('train alive 11-20', alive), ('test', teu)]:
    gap = (END - d['last'].to_numpy().astype('datetime64[us]').astype(object)) if False else None
    days = ((np.datetime64(END) - d['last'].to_numpy()) / np.timedelta64(1, 'D'))
    print(f'{name:18s} n {d.height:6d} | last event gap days: p10 {np.percentile(days, 10):.2f} p50 {np.percentile(days, 50):.2f} '
          f'p90 {np.percentile(days, 90):.2f} share>7d {np.mean(days > 7):.3f} | paid at last event {np.mean(d["level_last"].to_numpy() == "paid"):.3f}')

# 3) label events in an 11-day window, by block, among users alive at the window start
for c in [datetime(2018, 10, 29), datetime(2018, 11, 9)]:
    days = 11
    wt = window(trl, c, days)
    we = window(tel, c, days)
    a_tr = tru.filter((pl.col('first') < c) & (pl.col('cancel').is_null() | (pl.col('cancel') >= c))).select('userId', 'block')
    a_te = teu.filter(pl.col('first') < c).select('userId', 'block')
    a = pl.concat([a_tr.with_columns(src=pl.lit('tr')), a_te.with_columns(src=pl.lit('te'))])
    w = pl.concat([wt, we])
    a = a.join(w, on='userId', how='left').with_columns(
        pl.col('n_ev').fill_null(0), pl.col('dg').fill_null(False), pl.col('cc').fill_null(False), pl.col('paid').fill_null(False))
    a = a.with_columns(
        cancel=pl.col('cc'),
        either=pl.col('cc') | pl.col('dg'),
        inactive=(pl.col('n_ev') == 0),
    ).with_columns(cancel_or_inactive=pl.col('cancel') | pl.col('inactive'),
                   either_or_inactive=pl.col('either') | pl.col('inactive'))
    print(f'\nwindow {c:%m-%d} + {days}d, users alive at start by block (train+test):')
    print(a.group_by('block').agg(
        n=pl.len(),
        cancel=pl.col('cancel').sum(), dg=pl.col('dg').sum(), either=pl.col('either').sum(),
        inactive=pl.col('inactive').sum(), cancel_or_inactive=pl.col('cancel_or_inactive').sum(),
        dg_test=(pl.col('dg') & (pl.col('src') == 'te')).sum(),
        paid_in_w=pl.col('paid').mean(),
    ).sort('block'))
    if c == datetime(2018, 11, 9):
        a.write_parquet('scratch/r5_window_1109.parquet')

# 4) test vs train-alive: downgrade / activity in the last 11 days before 11-20
c = datetime(2018, 11, 9)
for name, lf, d in [('train alive 11-20', trl, alive), ('test', tel, teu)]:
    w = window(lf, c, 11)
    x = d.select('userId', 'block').join(w, on='userId', how='left').with_columns(
        pl.col('n_ev').fill_null(0), pl.col('dg').fill_null(False), pl.col('dgpage').fill_null(False), pl.col('paid').fill_null(False))
    print(f'{name:18s} last 11d: no events {np.mean(x["n_ev"].to_numpy() == 0):.3f} | submit downgrade {x["dg"].mean():.3f} '
          f'| downgrade page {x["dgpage"].mean():.3f} | paid in window {x["paid"].mean():.3f}')
    print(x.group_by('block').agg(n=pl.len(), noev=(pl.col('n_ev') == 0).mean(), dg=pl.col('dg').mean(), paid=pl.col('paid').mean()).sort('block'))

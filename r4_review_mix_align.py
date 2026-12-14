import numpy as np
import polars as pl
from datetime import datetime, timedelta

# Review check 1 (mix agent): are the sid3 q-bin counts aligned with the right users and cut in time?
#  a) recompute the sid3 counts with an explicit row order (no reliance on join order) and compare to mix_counts_sid3.npz
#  b) raw-log spot check of session starts / counts before a cut for 300 random train users
#  c) sessionId bands on one day for train vs test users
END = datetime(2018, 11, 20)
EDGES = [0, 0.04, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.25, 0.4, 0.7, 0.9, 1.0001]
PER = [(datetime(2018, 10, 8) + timedelta(days=7 * i)).date() for i in range(6)]
NB = len(EDGES) - 1
NQ = NB * (len(PER) + 1)
Q = np.load('scratch/s4/mix_counts_sid3.npz')
D = np.load('scratch/s4/mix_counts.npz', allow_pickle=True)
cols = list(Q['cols'])


def starts(name):
    s = pl.read_parquet(f'scratch/cache_sp_{name}.parquet', columns=['userId', 'sessionId', 's0'])
    return s.group_by('userId', 'sessionId').agg(pl.col('s0').min()).with_columns(pl.col('s0').dt.date().alias('date'))


s_tr, s_te = starts('train'), starts('test')
cmax = pl.concat([s_tr, s_te]).group_by('date').agg(pl.col('sessionId').max().alias('cmax'))
edges = np.array(EDGES[1:-1])
per = np.array(PER, dtype='datetime64[D]')


def bins(s):
    s = s.join(cmax, on='date', how='left')
    q = (s['sessionId'] / s['cmax']).to_numpy()
    d = s['date'].to_numpy().astype('datetime64[D]')
    qb = np.searchsorted(edges, q, side='right') + np.searchsorted(per, d, side='right') * NB
    return s.with_columns(pl.Series('qb', qb))


b_tr, b_te = bins(s_tr), bins(s_te)


def mat(b, T, uids):
    """q-bin counts per user (rows in the order of uids) of sessions with start date < T"""
    x = b.filter(pl.col('date') < T.date())
    pos = {u: i for i, u in enumerate(uids)}
    M = np.zeros((len(uids), NQ))
    r = np.array([pos.get(u, -1) for u in x['userId'].to_list()])
    ok = r >= 0
    np.add.at(M, (r[ok], x['qb'].to_numpy()[ok]), 1)
    return M


ute = pl.read_parquet('test_feats.parquet', columns=['userId'])['userId'].to_list()
Mte = mat(b_te, END, ute)
print('test rows: max |diff| vs saved O_te %.1f, rows differing %d / %d' % (
    np.abs(Mte - Q['O_te'][:, :NQ]).max(), (np.abs(Mte - Q['O_te'][:, :NQ]).sum(1) > 0).sum(), len(ute)))
u20 = [str(x) for x in D['uid20']]
M20 = mat(b_tr, END, u20)
print('fit rows : max |diff| vs saved O20 %.1f, rows differing %d / %d' % (
    np.abs(M20 - Q['O20'][:, :NQ]).max(), (np.abs(M20 - Q['O20'][:, :NQ]).sum(1) > 0).sum(), len(u20)))
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
for c in ['2018-10-08', '2018-10-31', '2018-11-06', '2018-11-13']:
    m = (keys['cut'] == datetime.fromisoformat(c)).to_numpy()
    Mc = mat(b_tr, datetime.fromisoformat(c), keys.filter(pl.col('cut') == datetime.fromisoformat(c))['userId'].to_list())
    dd = np.abs(Mc - Q['O'][m][:, :NQ])
    print(f'train cut {c}: rows {m.sum()}, max |diff| {dd.max():.1f}, rows differing {(dd.sum(1) > 0).sum()}, '
          f'any session in a period starting on/after the cut: {Mc.reshape(len(Mc), -1, NB).sum(2)[:, np.searchsorted(per, np.datetime64(c, "D"), side="right") + 0:].sum() if False else "n/a"}')
# page counts / sessions of the fit set and of the test rows must belong to the same users as the q counts:
# compare total sessions from the q bins with the page-count cache (sessions per user from cache_day is not stored,
# so use songs > 0 <=> sessions > 0 as a weak check)
print('fit  rows: users with q sessions but 0 songs+pages %d, with pages but 0 q sessions %d' % (
    ((M20.sum(1) > 0) & (D['O20'].sum(1) + D['sp20'] + D['sf20'] == 0)).sum(), ((M20.sum(1) == 0) & (D['O20'].sum(1) + D['sp20'] + D['sf20'] > 0)).sum()))
print('test rows: users with q sessions but 0 songs+pages %d, with pages but 0 q sessions %d' % (
    ((Mte.sum(1) > 0) & (D['O_te'].sum(1) + D['sp_te'] + D['sf_te'] == 0)).sum(), ((Mte.sum(1) == 0) & (D['O_te'].sum(1) + D['sp_te'] + D['sf_te'] > 0)).sum()))
# correlation of sessions (q) with songs per user: should be high if aligned, ~0 if shuffled
print('corr(log sessions, log songs) fit %.3f test %.3f' % (
    np.corrcoef(np.log1p(M20.sum(1)), np.log1p(D['sp20'] + D['sf20']))[0, 1],
    np.corrcoef(np.log1p(Mte.sum(1)), np.log1p(D['sp_te'] + D['sf_te']))[0, 1]))

# b) raw-log spot check
rng = np.random.default_rng(1)
u_all = keys.filter(pl.col('cut') == datetime(2018, 10, 31))['userId'].unique().to_list()
samp = list(rng.choice(u_all, 300, replace=False))
raw = (pl.scan_parquet('train.parquet').select(['userId', 'sessionId', 'time', 'auth', 'page'])
       .filter(pl.col('userId').is_in(samp), pl.col('auth') == 'Logged In',
               ~pl.col('page').is_in(['Cancel', 'Cancellation Confirmation']))
       .group_by('userId', 'sessionId').agg(pl.col('time').min().alias('t0'), pl.col('time').max().alias('t1')).collect())
T = datetime(2018, 10, 31)
rawc = raw.filter(pl.col('t0') < T).group_by('userId').agg(pl.len().alias('ns_raw'))
m31 = (keys['cut'] == T).to_numpy()
k31 = keys.filter(pl.col('cut') == T).with_columns(pl.Series('ns_saved', Q['O'][m31][:, cols.index('ns')]))
chk = k31.filter(pl.col('userId').is_in(samp)).join(rawc, on='userId', how='left').with_columns(pl.col('ns_raw').fill_null(0))
print('raw spot check at 10-31 (300 users): sessions before cut, saved vs raw: max |diff| %d, users differing %d' % (
    (chk['ns_saved'] - chk['ns_raw']).abs().max(), ((chk['ns_saved'] - chk['ns_raw']).abs() > 0).sum()))
print('   sessions that start before the cut and end after it (spanning midnight):',
      raw.filter((pl.col('t0') < T) & (pl.col('t1') >= T)).height)

# c) bands on 11-10: sessionId ranges of sessions started that day, train vs test
for nm, s in [('train', s_tr), ('test', s_te)]:
    x = s.filter(pl.col('date') == datetime(2018, 11, 10).date())['sessionId'].to_numpy()
    h, _ = np.histogram(x, bins=[0, 15000, 17500, 21000, 26000, 32500, 140000, 185000, 10 ** 7])
    print(f'{nm:5s} 11-10 sessions {len(x)}: share by id range [0,15k) [15k,17.5k) [17.5k,21k) [21k,26k) [26k,32.5k) [32.5k,140k) [140k,185k) [185k,+)',
          (h / len(x)).round(4))

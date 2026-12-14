# numbers for the 4-page report (report_en/report.tex) -> report_en/numbers.json
# only the behaviour logs and the saved model scores are used here
# run from the project folder: PYTHONPATH=. uv run python report_en/make_numbers.py
import json
import numpy as np
import polars as pl
from datetime import datetime, timedelta, date
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import s3kit
from feats import make_feats, base_rates, fit_mix, add_llr

out = {}
END = datetime(2018, 11, 20)
GUEST = '1261737'   # the one test id with no logged-in events

# ---------------------------------------------------------------- 1. data facts
day = pl.read_parquet('scratch/cache_day_train.parquet')
sp = pl.read_parquet('scratch/cache_sp_train.parquet')
st = pl.read_parquet('scratch/cache_static_train.parquet')
ct = pl.read_parquet('scratch/cache_ct_train.parquet')
day_te = pl.read_parquet('scratch/cache_day_test.parquet')

last_tr = day.group_by('userId').agg(pl.col('date').max().alias('last'))
last_te = day_te.group_by('userId').agg(pl.col('date').max().alias('last'))
churned = last_tr['userId'].is_in(ct['userId'].implode())
d30 = date(2018, 10, 30)
ev = pl.scan_parquet('train.parquet').select(pl.len().alias('n'), pl.col('time').min().alias('t0'), pl.col('time').max().alias('t1')).collect()
ev_te = pl.scan_parquet('test.parquet').filter(pl.col('userId') != GUEST).select(
    pl.len().alias('n'), (pl.col('page') == 'Cancellation Confirmation').sum().alias('cc')).collect()
out['data'] = {
    'train_users': last_tr.height, 'train_cancel': ct.height, 'train_alive': last_tr.height - ct.height,
    'test_users': last_te.height, 'train_events': int(ev['n'][0]), 'test_events': int(ev_te['n'][0]),
    'test_cancel_events': int(ev_te['cc'][0]), 't0': str(ev['t0'][0]), 't1': str(ev['t1'][0]),
    'cancel_before_1030': float((ct['ct'] < datetime(2018, 10, 30)).mean()),
    'cancel_before_1030_of_users': float((ct['ct'] < datetime(2018, 10, 30)).sum() / last_tr.height),
    'quiet_train_all': float((last_tr['last'] < d30).mean()),
    'quiet_train_stay': float((last_tr.filter(~churned)['last'] < d30).mean()),
    'quiet_test': float((last_te['last'] < d30).mean()),
}


def per_user(d):
    """one row per user from the cleaned per-day table: page views, days with activity, songs, plan at the last event"""
    return d.group_by('userId').agg(pl.col('n').sum().alias('n'), pl.len().alias('days'), pl.col('c_song').sum().alias('songs'),
                                    pl.col('lev_last').sort_by('date').last().alias('paid'))


pu_tr, pu_te = per_user(day), per_user(day_te)
raw_te = pl.scan_parquet('test.parquet').select(pl.col('userId').n_unique().alias('ids'), (pl.col('userId') == GUEST).sum().alias('guest_rows'),
                                                pl.len().alias('rows')).collect()
sub0 = pl.read_csv('example_submission.csv')
out['data'].update({
    'test_ids': int(raw_te['ids'][0]), 'test_rows_all': int(raw_te['rows'][0]), 'guest_rows': int(raw_te['guest_rows'][0]),
    'submission_rows': sub0.height, 'guest_in_submission': bool((sub0['id'] == int(GUEST)).any()),
    'views_train': int(pu_tr['n'].sum()), 'views_test': int(pu_te['n'].sum()),
    'views_per_user_median_train': float(pu_tr['n'].median()), 'views_per_user_median_test': float(pu_te['n'].median()),
    'days_per_user_median_train': float(pu_tr['days'].median()), 'days_per_user_median_test': float(pu_te['days'].median()),
    'songs_share_train': float(pu_tr['songs'].sum() / pu_tr['n'].sum()), 'songs_share_test': float(pu_te['songs'].sum() / pu_te['n'].sum()),
    'paid_last_train': float(pu_tr['paid'].mean()), 'paid_last_test': float(pu_te['paid'].mean()),
})
print(out['data'])

# ---------------------------------------------------------------- 2. who is in the test set?
# everybody still subscribed on 11-20 (train users who have not cancelled + test users), in cells
# paid/free x number of events in the last W days. the cancel rate and the share of users who stay active
# come from the same cells W days earlier, where the next W days are observed. W (the label window) is not known:
# try 7 and 14 days, the two label windows used for the models.
COLS = ['userId', 'time', 'page', 'level']
lf = pl.concat([pl.scan_parquet('train.parquet').select(COLS).with_columns(te=pl.lit(False)),
                pl.scan_parquet('test.parquet').select(COLS).with_columns(te=pl.lit(True))]).filter(pl.col('userId') != GUEST)
u = lf.group_by('userId').agg(te=pl.col('te').first(), first=pl.col('time').min(),
                              cancel=pl.col('time').filter(pl.col('page') == 'Cancellation Confirmation').min()).collect()


def snapshot(c, W):
    pre = lf.filter((pl.col('time') >= c - timedelta(days=W)) & (pl.col('time') < c)).group_by('userId').agg(n_pre=pl.len()).collect()
    lvl = lf.filter(pl.col('time') < c).group_by('userId').agg(paid=pl.col('level').sort_by('time').last() == 'paid').collect()
    post = lf.filter((pl.col('time') >= c) & (pl.col('time') < c + timedelta(days=W))).group_by('userId').agg(
        cc=(pl.col('page') == 'Cancellation Confirmation').any(), act_post=pl.len() > 0).collect()
    a = u.filter((pl.col('first') < c) & (pl.col('cancel').is_null() | (pl.col('cancel') >= c)))
    a = a.join(pre, on='userId', how='left').join(lvl, on='userId', how='left').join(post, on='userId', how='left')
    a = a.with_columns(pl.col('n_pre').fill_null(0), pl.col('cc').fill_null(False), pl.col('act_post').fill_null(False))
    act = np.digitize(a['n_pre'].to_numpy(), [1, 60, 200, 500])   # 0 / 1-59 / 60-199 / 200-499 / 500+ events
    return a.with_columns(pl.Series('cell', a['paid'].to_numpy().astype(int) * 5 + act))


def makeup(W):
    emu = snapshot(END - timedelta(days=W), W)   # outcome known
    now = snapshot(END, W)                       # train users still subscribed + test users
    cells = np.unique(now['cell'].to_numpy())
    nc, te_flag = now['cell'].to_numpy(), now['te'].to_numpy()
    N = np.array([(nc == c).sum() for c in cells])
    T = np.array([((nc == c) & te_flag).sum() for c in cells])
    ce, y, ae = emu['cell'].to_numpy(), emu['cc'].to_numpy(), emu['act_post'].to_numpy()
    h = np.array([y[ce == c].mean() for c in cells])
    a = np.array([ae[(ce == c) & ~y].mean() for c in cells])
    P, NA, NI = h * N, (1 - h) * a * N, (1 - h) * (1 - a) * N   # expected churners / active stayers / quiet stayers

    def nll3(p):
        lam = np.exp(p[0]) * P + np.exp(p[1]) * NA + np.exp(p[2]) * NI
        return (lam - T * np.log(lam)).sum()

    chi2 = lambda lam: float(((T - lam) ** 2 / lam).sum())
    fits = {}
    # three free rates
    r = min((minimize(nll3, x0, method='Nelder-Mead', options={'maxiter': 6000, 'xatol': 1e-8, 'fatol': 1e-10})
             for x0 in ([0, -2, -2], [-0.5, -2, -4], [0.3, -2.2, -3], [0, -1.8, -6])), key=lambda r: r.fun)
    s1, sa, si = np.exp(r.x)
    lam = s1 * P + sa * NA + si * NI
    fits['free'] = {'s_churn': float(s1), 's_active': float(sa), 's_quiet': float(si), 'pi': float(s1 * P.sum() / lam.sum()), 'chi2': chi2(lam)}
    # every future churner in the test, no quiet user
    r1 = minimize(lambda p: nll3(np.array([0.0, p[0], -30.0])), [-2.0], method='Nelder-Mead')
    lam1 = P + np.exp(r1.x[0]) * NA
    fits['all_churners'] = {'s_active': float(np.exp(r1.x[0])), 'pi': float(P.sum() / lam1.sum()), 'chi2': chi2(lam1)}
    # a random sample of the subscribed users
    fits['random'] = {'pi': float(P.sum() / N.sum()), 'chi2': chi2(N * T.sum() / N.sum())}
    # a random sample of the users who do not go quiet (churners not over-sampled)
    r2 = minimize(lambda p: nll3(np.array([p[0], p[0], -30.0])), [-2.0], method='Nelder-Mead')
    fits['random_active'] = {'pi': float(P.sum() / (P + NA).sum()), 'chi2': chi2(np.exp(r2.x[0]) * (P + NA))}
    tr_now, te_now = now.filter(~pl.col('te')), now.filter(pl.col('te'))
    res = {'cells': len(cells), 'pop': int(N.sum()), 'test': int(T.sum()), 'expected_churners': float(P.sum()), 'rate': float(y.mean()),
           'fits': fits, 'paid_test': float(te_now['paid'].mean()), 'paid_train': float(tr_now['paid'].mean()),
           'zero_test': float((te_now['n_pre'] == 0).mean()), 'zero_train': float((tr_now['n_pre'] == 0).mean())}
    print('window', W, {a_: (round(b_, 4) if isinstance(b_, float) else b_) for a_, b_ in res.items() if a_ != 'fits'})
    for n_, f_ in fits.items():
        print('   ', n_, {a_: round(b_, 3) for a_, b_ in f_.items()})
    return res


out['makeup'] = {f'w{W}': makeup(W) for W in (7, 14)}
del lf

# ---------------------------------------------------------------- 3. validation of the models
rank = json.load(open('scratch/feat_rank_s1.json'))[:30]
tr, te, _ = s3kit.load(feats=rank)
k = s3kit.Kit(tr)
uid = tr['userId'].cast(pl.Int64).to_numpy()
QS = np.round(np.arange(0.10, 0.7001, 0.01), 2)


def one_cut(ys, s, pi, qs, w=None, metric='bacc'):
    """one cut-off: churners re-weighted to a share pi, the top q of the scores labelled 1"""
    o = np.argsort(-s, kind='stable')
    ys = ys[o]
    w = np.ones(len(ys)) if w is None else w[o]
    p1 = (w * (ys == 1)).sum() / w.sum()
    w = w * np.where(ys == 1, pi / p1, (1 - pi) / (1 - p1))
    w = w / w.sum()
    cw, tpc, fpc = np.cumsum(w), np.cumsum(w * (ys == 1)), np.cumsum(w * (ys == 0))
    res = np.zeros(len(qs))
    for j, q in enumerate(qs):
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        tp, fp = tpc[i], fpc[i]
        res[j] = 0.5 * (tp / pi + (1 - pi - fp) / (1 - pi)) if metric == 'bacc' else tp + (1 - pi) - fp
    return res


def bacc(s, pi, qs, w0=None, metric='bacc'):
    """mean over the 7 validation cut-offs (churners + users who stay active)"""
    res = np.zeros(len(qs))
    for c in k.ev_cuts:
        m = k.ev & k.s3 & (k.cut == c)
        res += one_cut(k.y14[m], s[m], pi, qs, None if w0 is None else w0[m], metric) / len(k.ev_cuts)
    return res


oof = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
models = {
    'v1': oof('r5_skeptic_fileA'),          # first submission: earlier blend
    'lr30': oof('latent_lr30_base'),        # logistic regression, 30 features
    'lr30_latent': oof('latent_lr30_l4x'),  # + 9 type features (main model)
    'ens5': oof('base_r2blend'),            # five-model ensemble (second submission)
}
models['final'] = 0.5 * k.rk(models['lr30_latent']) + 0.5 * k.rk(models['ens5'])
val = {}
for n, s in models.items():
    b = bacc(s, 0.25, np.array([0.50, 0.42, 0.38]))
    val[n] = {'auc': k.auc(s, 'S3'), 'auc_all': k.auc(s, 'S1'), 'bacc50': float(b[0]), 'bacc42': float(b[1]), 'bacc38': float(b[2])}
    print(n, {a_: round(b_, 4) for a_, b_ in val[n].items()})
out['models'] = val
# 14-day cancellation rate of the training rows by plan
paid_ = tr['paid'].to_numpy()
out['plan'] = {'y14_paid': float(np.nanmean(k.y14[paid_ == 1])), 'y14_free': float(np.nanmean(k.y14[paid_ == 0])),
               'rows_paid': int((paid_ == 1).sum()), 'rows_free': int((paid_ == 0).sum())}
print('14-day cancellation rate by plan', out['plan'])
# the five models of the ensemble one by one (7-day label, saved on all 37 cut-offs)
parts = {'lr20': 'oof3_lr20', 'spline_lr30': 'oof6_spline_0.01', 'lgb': 'oof4_lgb7', 'lgb31': 'oof5_lgb31', 'catboost60': 'oof5_cat60'}
out['ens_parts'] = {}
for n, f_ in parts.items():
    s_ = s3kit.old_oof(f'scratch/{f_}.npy')
    out['ens_parts'][n] = {'auc': k.auc(s_, 'S3'), 'bacc38': float(bacc(s_, 0.25, np.array([0.38]))[0])}
    print(n, {a_: round(b_, 4) for a_, b_ in out['ens_parts'][n].items()})

# the two submitted files as the validation scores them, for several shares of churners:
# A = first submission (v1, top 50%, public 0.69), B = second (five-model ensemble, top 42%, public 0.70)
lb = {}
for pi in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
    lb[f'pi{int(round(pi * 100))}'] = {
        'A_bacc': float(bacc(models['v1'], pi, np.array([0.50]))[0]), 'A_acc': float(bacc(models['v1'], pi, np.array([0.50]), metric='acc')[0]),
        'B_bacc': float(bacc(models['ens5'], pi, np.array([0.42]))[0]), 'B_acc': float(bacc(models['ens5'], pi, np.array([0.42]), metric='acc')[0]),
        'zeros_acc': 1 - pi}
    print('pi', pi, {a_: round(b_, 4) for a_, b_ in lb[f'pi{int(round(pi * 100))}'].items()})
out['lb'] = lb

# share labelled 1 for the final model
curve, best = {}, {}
for pi in (0.04, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
    key = f'pi{int(round(pi * 100))}'
    for metric in ('bacc', 'acc'):
        v = bacc(models['final'], pi, QS, metric=metric)
        ok = QS[v >= v.max() - 0.002]
        best[f'{key}_{metric}'] = {'best_q': float(QS[v.argmax()]), 'best': float(v.max()), 'at38': float(v[QS == 0.38][0]),
                                   'loss38': float(v.max() - v[QS == 0.38][0]), 'within002': [float(ok.min()), float(ok.max())]}
        if metric == 'bacc':
            curve[key] = [float(x) for x in v]
    print(key, 'bacc', {a_: (round(b_, 4) if isinstance(b_, float) else b_) for a_, b_ in best[f'{key}_bacc'].items()},
          '| acc', {a_: (round(b_, 4) if isinstance(b_, float) else b_) for a_, b_ in best[f'{key}_acc'].items()})
out['curve'] = {'qs': [float(q) for q in QS], **curve}
out['best_share'] = best

# ---------------------------------------------------------------- 4. logistic regression variants (same folds, C, preprocessing)
L4X = [f'{p}_l4_{c}' for p in ('pp', 'llr') for c in (1, 2, 3)] + [f'pp_l4xp_{c}' for c in (1, 2, 3)]
TWO = ['pp_adh', 'llr_adh', 'pp_happy', 'llr_happy', 'llr_angry', 'pp_angry']   # two-class mixtures, already among the 30
lt = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['userId', 'cut'] + L4X).filter(pl.col('cut') <= s3kit.LAST)
assert (lt['userId'] == tr['userId']).all() and (lt['cut'] == tr['cut']).all()
X = np.hstack([tr.select(rank).to_numpy().astype(np.float64), lt.select(L4X).to_numpy().astype(np.float64)])
names = rank + L4X


def fit_lr(use, rows=None, label=None):
    """out-of-fold scores of the validation rows; rows = training rows to use, label = training label"""
    idx = [names.index(c) for c in use]
    lab = k.y14 if label is None else label
    s = np.full(k.n, -1e9)
    for f in range(5):
        a_ = (k.fo != f) & ~np.isnan(lab) if rows is None else (k.fo != f) & rows & ~np.isnan(lab)
        b_ = (k.fo == f) & k.ev
        A, Bm = s3kit.prep_lr(X[a_][:, idx], X[b_][:, idx], use)
        m = LogisticRegression(C=0.01, max_iter=3000).fit(A, lab[a_])
        s[b_] = m.decision_function(Bm)
    return s


summ = lambda s: {'auc': k.auc(s, 'S3'), 'bacc38': float(bacc(s, 0.25, np.array([0.38]))[0])}
var, sc = {}, {}
sc['full'] = fit_lr(names)
var['full'] = summ(sc['full'])
m_ev = k.ev
print('refit of the saved LR: rank corr on the validation rows',
      np.corrcoef(s3kit.rankdata(sc['full'][m_ev]), s3kit.rankdata(models['lr30_latent'][m_ev]))[0, 1], var['full'])
# one cut-off only instead of all thirty
for c in ('2018-10-17', '2018-10-31', '2018-11-06'):
    sc[f'one_cut_{c}'] = fit_lr(names, rows=k.cut == np.datetime64(datetime.strptime(c, '%Y-%m-%d')))
    var[f'one_cut_{c}'] = summ(sc[f'one_cut_{c}'])
    print('one cut-off', c, var[f'one_cut_{c}'])
sc['y7'] = fit_lr(names, label=k.y7)
var['y7'] = summ(sc['y7'])
print('7-day label', var['y7'])
var['active_only'] = summ(fit_lr(names, rows=k.s3))
print('trained on churners + users who stay active only', var['active_only'])
# feature groups
groups = {
    'activity': ['sess_per_day', 'active_frac', 's_gap_mean', 's_gap_med', 's_n_mean', 's_dur_mean', 'hour_mean'],
    'paid': ['paid'],
    'hazard': ['hz_all', 'hz_28', 'hz_per100', 'hz_14', 'risk_per_day', 'risk_28'],
    'pages': ['z_ad', 'oep_up', 'oe_ad', 'oep_ad', 'down_28', 'r_down_all', 'oef_down', 'oef_ad', 'z_down', 'oe_down'],
    'latent': TWO + L4X,
}
assert sorted(sum(groups.values(), [])) == sorted(names)
for g, cols in groups.items():
    var['no_' + g] = summ(fit_lr([c for c in names if c not in cols]))
    var['only_' + g] = summ(fit_lr(cols))
    print(g, len(cols), 'without', var['no_' + g], 'alone', var['only_' + g])
out['groups'] = {g: len(c) for g, c in groups.items()}
# the two kinds of type features: 24 other features + the 9 four-class features (without the 6 two-class ones)
var['no_twoclass'] = summ(fit_lr([c for c in names if c not in TWO]))
print('without the six two-class features', var['no_twoclass'])
# feature ranking redone without the users of the validation fold (report_en/nested_rank/: the cv3.py recipe run on the other four folds)
nest = {f: json.load(open(f'report_en/nested_rank/rank_fold_{f}.json'))[:30] for f in range(5)}
need = sorted(set(sum(nest.values(), [])))
big = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'] + need).filter(pl.col('cut') <= s3kit.LAST)
assert (big['userId'] == tr['userId']).all() and (big['cut'] == tr['cut']).all()
Xl = lt.select(L4X).to_numpy().astype(np.float64)
s_n = np.full(k.n, -1e9)
for f in range(5):
    a_, b_ = (k.fo != f) & ~np.isnan(k.y14), (k.fo == f) & k.ev
    Xn = np.hstack([big.select(nest[f]).to_numpy().astype(np.float64), Xl])
    A, Bm = s3kit.prep_lr(Xn[a_], Xn[b_], nest[f] + L4X)
    s_n[b_] = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a_]).decision_function(Bm)
var['nested_rank'] = summ(s_n)
var['nested_rank']['overlap30'] = [len(set(nest[f]) & set(rank)) for f in range(5)]
print('nested ranking', var['nested_rank'])
del big

# user bootstrap: sd of the balanced accuracy (top 38%, 25% churners) and of the differences quoted in the report
rng = np.random.default_rng(0)
users = np.unique(uid)
pos = np.searchsorted(users, uid)
B = 300
allsc = {**models, 'one_cut': sc['one_cut_2018-10-31'], 'y7': sc['y7']}
bs = {n: np.zeros(B) for n in allsc}
for b in range(B):
    w = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users))[pos].astype(float)
    for n, s in allsc.items():
        bs[n][b] = bacc(s, 0.25, np.array([0.38]), w0=w)[0]
sd = lambda a_, b_: float((bs[a_] - bs[b_]).std())
out['boot'] = {'sd_final': float(bs['final'].std()), 'sd_final_minus_lr30': sd('final', 'lr30'), 'sd_final_minus_v1': sd('final', 'v1'),
               'sd_final_minus_ens5': sd('final', 'ens5'), 'sd_latent_minus_lr30': sd('lr30_latent', 'lr30'),
               'sd_final_minus_latent': sd('final', 'lr30_latent'), 'sd_latent_minus_one_cut': sd('lr30_latent', 'one_cut'),
               'sd_y7_minus_latent': sd('y7', 'lr30_latent')}
print({a_: round(b_, 4) for a_, b_ in out['boot'].items()})

# ---------------------------------------------------------------- 5. the usual set-up: whole-log features, label = cancelled during the log
base = base_rates(day)
mix = fit_mix(make_feats(day, sp, st, END, base), base)
allf = add_llr(make_feats(day, sp, st, END, base), base, mix)
yb = allf['userId'].is_in(ct['userId'].implode()).to_numpy().astype(float)
fb = allf['userId'].cast(pl.Int64).to_numpy() % 5
Xb = allf.select(rank).to_numpy().astype(np.float64)
Xv = tr.select(rank).to_numpy().astype(np.float64)
s = np.full(k.n, -1e9)
own = np.full(len(yb), np.nan)
for f in range(5):
    b_ = (k.fo == f) & k.ev
    A, Bm = s3kit.prep_lr(Xb[fb != f], np.vstack([Xv[b_], Xb[fb == f]]), rank)
    p = LogisticRegression(C=0.01, max_iter=3000).fit(A, yb[fb != f]).decision_function(Bm)
    s[b_] = p[:b_.sum()]
    own[fb == f] = p[b_.sum():]
var['whole_log'] = summ(s)
var['whole_log'].update({'users': int(len(yb)), 'churn_rate': float(yb.mean()), 'auc_own_label': float(roc_auc_score(yb, own)),
                         'auc_time_since_last_event': float(roc_auc_score(yb, allf['h_last'].to_numpy()))})
print('whole-log set-up', var['whole_log'])
out['variants'] = var

# ---------------------------------------------------------------- 6. the four behavioural types (most likely type of each row)
pp = pl.read_parquet('scratch/s3/latent_feats_train.parquet', columns=['cut', 'pp_l4_1', 'pp_l4_2', 'pp_l4_3']).filter(pl.col('cut') <= s3kit.LAST)
pp = pp.select('pp_l4_1', 'pp_l4_2', 'pp_l4_3').to_numpy()
assert pp.min() >= 0 and pp.sum(1).max() <= 1 + 1e-6
typ = np.argmax(np.column_stack([1 - pp.sum(1), pp]), 1)
m = k.ev & ~np.isnan(k.y14)
types = []
for c in range(4):
    mc = m & (typ == c)
    types.append({'type': c, 'share': float(mc.sum() / m.sum()), 'cancel14': float(k.y14[mc].mean()), 'paid': float(tr['paid'].to_numpy()[mc].mean())})
    print({a_: (round(b_, 3) if isinstance(b_, float) else b_) for a_, b_ in types[-1].items()})
out['types'] = types
out['types_all_cancel14'] = float(k.y14[m].mean())

# ---------------------------------------------------------------- 7. how much does leaving the test users out of the validation matter?
# the test users were all still subscribed on 11-20, so at every validation cut-off they are known non-churners.
# add those who stay active (30-feature LR, scored by the model of their own fold) and compare.
sp_te = pl.read_parquet('scratch/cache_sp_test.parquet')
st_te = pl.read_parquet('scratch/cache_static_test.parquet')
s_tr = np.full(k.n, np.nan)
s_te = {}
for f in range(5):
    a_ = (k.fo != f) & ~np.isnan(k.y14)
    b_ = (k.fo == f) & k.ev
    blocks, keys = [Xv[b_]], []
    for c in k.ev_cuts:
        T_ = datetime.utcfromtimestamp(c.astype('datetime64[s]').astype(int))
        ft = add_llr(make_feats(day_te, sp_te, st_te, T_, base), base, mix)
        ft = ft.filter(pl.col('userId').cast(pl.Int64) % 5 == f)
        act = day_te.filter(pl.col('date') >= T_.date(), pl.col('date') < (T_ + timedelta(days=14)).date())['userId'].unique()
        blocks.append(ft.select(rank).to_numpy().astype(np.float64))
        keys.append((c, ft.height, ft['userId'].is_in(act.implode()).to_numpy()))
    A, Bm = s3kit.prep_lr(Xv[a_], np.vstack(blocks), rank)
    p = LogisticRegression(C=0.01, max_iter=3000).fit(A, k.y14[a_]).decision_function(Bm)
    s_tr[b_] = p[:b_.sum()]
    pos_ = b_.sum()
    for c, n_, act_ in keys:
        s_te.setdefault(c, []).append((p[pos_:pos_ + n_], act_))
        pos_ += n_
sel = {'auc_train_only': [], 'auc_with_test_users': [], 'bacc_train_only': [], 'bacc_with_test_users': [], 'added': []}
for c in k.ev_cuts:
    mc = k.ev & k.s3 & (k.cut == c)
    extra = np.concatenate([x[0][x[1]] for x in s_te[c]])   # test users active in the 14 days after the cut-off
    y2, s2 = np.concatenate([k.y14[mc], np.zeros(len(extra))]), np.concatenate([s_tr[mc], extra])
    sel['auc_train_only'].append(roc_auc_score(k.y14[mc], s_tr[mc]))
    sel['auc_with_test_users'].append(roc_auc_score(y2, s2))
    sel['bacc_train_only'].append(one_cut(k.y14[mc], s_tr[mc], 0.25, np.array([0.38]))[0])
    sel['bacc_with_test_users'].append(one_cut(y2, s2, 0.25, np.array([0.38]))[0])
    sel['added'].append(len(extra))
out['selection'] = {a_: float(np.mean(b_)) for a_, b_ in sel.items()}
print(out['selection'])

# ---------------------------------------------------------------- 8. sizes and the submission file
out['sizes'] = {'rows': int(k.n), 'cuts': int(len(np.unique(k.cut))), 'pos_rate_y14': float(np.nanmean(k.y14)),
                'val_rows': int((k.ev & k.s3).sum()), 'val_pos': int((k.y14[k.ev & k.s3] == 1).sum()),
                'val_users': int(len(np.unique(uid[k.ev & k.s3])))}
sub = pl.read_csv('report_en/submission_top38.csv')
out['file'] = {'ones': int(sub['target'].sum()), 'rows': sub.height}
print(out['sizes'], out['file'])
json.dump(out, open('report_en/numbers.json', 'w'), indent=1)
print('saved report_en/numbers.json')

import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta

# behaviour / content features (what the user does), one row per (userId, cut)
# train cuts 10-08 .. 11-13, test cut 11-20; only events before the cut are used
# input: scratch/s3/fbeh_ev_{train,test}.parquet from r3_fbeh_events.py (logged-in events, page codes)
PAGES = ['song', 'up', 'down', 'playlist', 'friend', 'ad', 'home', 'logout', 'downgrade', 'upgrade', 'settings',
         'save', 'help', 'about', 'error', 'sub_up', 'sub_down']
P = {k: i for i, k in enumerate(PAGES)}
# cancel chance per visit (paid, free) of the pages that lead to Cancel, measured on train (same as feats.py)
HZ = {'downgrade': (0.01439, 0.0), 'settings': (0.00674, 0.00796), 'ad': (0.02111, 0.00363), 'down': (0.00216, 0.00480)}
RISK = list(HZ)
OE_PAGES = ['ad', 'down', 'downgrade', 'settings', 'up', 'help', 'error', 'about', 'friend', 'playlist', 'upgrade',
            'save', 'home', 'logout']
# page transitions inside a session piece (same session and same day): name -> (from page, to page or -1 = end)
TRANS = {'dg_sub': ('downgrade', 'sub_down'), 'dg_home': ('downgrade', 'home'), 'dg_end': ('downgrade', -1),
         'dg_dg': ('downgrade', 'downgrade'), 'up_sub': ('upgrade', 'sub_up'), 'set_save': ('settings', 'save'),
         'set_set': ('settings', 'settings'), 'ad_ad': ('ad', 'ad'), 'ad_end': ('ad', -1),
         'err_err': ('error', 'error'), 'help_help': ('help', 'help'), 'down_end': ('down', -1)}
TRAIN_CUTS = [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]
TEST_CUT = datetime(2018, 11, 20)


def day_tables(ev):
    """per (user, day) page counts by level, exact hazard, transitions, level changes; per session piece summaries"""
    ev = ev.filter(pl.col('pc') <= 16).with_columns(pl.col('time').dt.date().alias('date'))
    hz = pl.lit(0.0)
    for k, (hp, hf) in HZ.items():
        hz = hz + pl.when(pl.col('pc') == P[k]).then(pl.when(pl.col('paid') == 1).then(hp).otherwise(hf)).otherwise(0.0)
    same = (pl.col('uid').shift(-1) == pl.col('uid')) & (pl.col('sid').shift(-1) == pl.col('sid')) & \
           (pl.col('date').shift(-1) == pl.col('date'))
    chg = (pl.col('uid').shift(1) == pl.col('uid')) & (pl.col('paid').shift(1) != pl.col('paid'))
    ev = ev.with_columns(hz.alias('hz'), pl.when(same).then(pl.col('pc').shift(-1)).otherwise(-1).alias('nx'),
                         chg.fill_null(False).alias('chg'))
    a = [pl.len().alias('n'), pl.col('hz').sum().alias('hz')]
    for k in PAGES:
        for lv in (0, 1):
            a.append(((pl.col('pc') == P[k]) & (pl.col('paid') == lv)).sum().alias(f'{k}_{lv}'))
    for name, (src, dst) in TRANS.items():
        a.append(((pl.col('pc') == P[src]) & (pl.col('nx') == (P[dst] if dst != -1 else -1))).sum().alias('t_' + name))
    a += [pl.col('chg').sum().alias('n_chg'), (pl.col('chg') & (pl.col('paid') == 0)).sum().alias('n_chg_down'),
          pl.col('time').filter(pl.col('chg')).max().alias('t_chg'),
          (pl.col('paid').sort_by('time').last()).alias('lev_last')]
    day = ev.group_by('uid', 'date').agg(a)
    s = ev.group_by('uid', 'sid', 'date').agg(
        pl.col('time').min().alias('s0'), pl.col('time').max().alias('s1'), pl.len().alias('sn'),
        (pl.col('pc') == 0).sum().alias('ss'), pl.col('hz').sum().alias('shz'),
        pl.col('pc').is_in([P[k] for k in RISK]).sum().alias('srisk'),
        pl.col('pc').sort_by('time').last().alias('slast'))
    return day, s


def base_rates(day):
    t = day.select([pl.col(c).sum() for c in day.columns if c[-2:] in ('_0', '_1')]).row(0, named=True)
    return {k: (t[f'{k}_1'] / t['song_1'], t[f'{k}_0'] / t['song_0']) for k in PAGES}


def feats_at(day, s, T, base, a_shrink=300.0):
    Td = T.date()
    x = day.filter(pl.col('date') < Td).with_columns((pl.lit(Td) - pl.col('date')).dt.total_days().alias('ago'))
    a = [pl.col('n').sum().alias('n_all'), pl.len().alias('days_all'), pl.col('date').min().alias('d_first'),
         pl.col('hz').sum().alias('hz_all'), pl.col('n_chg').sum().alias('b_n_chg'),
         pl.col('n_chg_down').sum().alias('b_n_chg_down'), pl.col('t_chg').max().alias('t_chg'),
         pl.col('lev_last').sort_by('date').last().alias('paid')]
    for k in PAGES:
        for lv in (0, 1):
            a.append(pl.col(f'{k}_{lv}').sum().alias(f'{k}_{lv}_all'))
    for name in TRANS:
        a.append(pl.col('t_' + name).sum().alias(f't_{name}_all'))
    for w in [1, 3, 7, 14]:
        m = pl.col('ago') <= w
        a += [pl.col('hz').filter(m).sum().alias(f'b_hz_{w}'), pl.col('n').filter(m).sum().alias(f'n_{w}')]
        for k in PAGES:
            for lv in (0, 1):
                a.append(pl.col(f'{k}_{lv}').filter(m).sum().alias(f'{k}_{lv}_{w}'))
    for name in ['dg_sub', 'dg_home', 'set_save', 'ad_ad']:
        a.append(pl.col('t_' + name).filter(pl.col('ago') <= 14).sum().alias(f't_{name}_14'))
    f = x.group_by('uid').agg(a)

    col = lambda k, lv, w: pl.col(f'{k}_{lv}_{w}')
    cnt = lambda k, w: col(k, 0, w) + col(k, 1, w)
    exp = lambda k, w: col('song', 1, w) * base[k][0] + col('song', 0, w) * base[k][1]
    span = (pl.lit(T) - pl.col('d_first').cast(pl.Datetime('us'))).dt.total_seconds() / 86400
    new = [span.alias('span_b')]
    # level-adjusted observed / expected per page in recent windows, and recent vs whole history (log ratio)
    for k in OE_PAGES:
        oe_all = (cnt(k, 'all') + 1) / (exp(k, 'all') + 1)
        for w in [7, 14]:
            oe_w = (cnt(k, w) + 1) / (exp(k, w) + 1)
            new.append(oe_w.alias(f'b_oe{w}_{k}'))
            if k in RISK + ['up', 'help', 'error']:
                new.append((oe_w.log() - oe_all.log()).alias(f'b_rr{w}_{k}'))
        new.append(((cnt(k, 3) + 1) / (exp(k, 3) + 1)).log().alias(f'b_oe3_{k}') if k in RISK + ['up'] else pl.lit(None).alias('_drop_' + k))
    # free-level ads per free song, paid-level downgrade per paid song
    for w in [7, 14, 'all']:
        new.append((col('ad', 0, w) / (col('song', 0, w) + 5)).alias(f'b_adf_{w}'))
        new.append((col('downgrade', 1, w) / (col('song', 1, w) + 5)).alias(f'b_dgp_{w}'))
    # thumbs down vs up
    for w in [3, 7, 14, 'all']:
        new.append(((cnt('down', w) + 1) / (cnt('up', w) + 1)).log().alias(f'b_ud_{w}'))
    # help / error / about / save per song
    for k in ['help', 'error', 'about', 'save', 'logout']:
        new.append((cnt(k, 14) / (cnt('song', 14) + 5)).alias(f'b_r14_{k}'))
    # exact hazard per song
    new += [(pl.col('hz_all') / (cnt('song', 'all') + 5)).alias('b_hz_song_all'),
            (pl.col('b_hz_14') / (cnt('song', 14) + 5)).alias('b_hz_song_14'),
            (pl.col('hz_all') / span).alias('b_hz_day_all')]
    # hazard per song at the CURRENT level, rates shrunk to the base rate (a_shrink songs of prior)
    hp = sum(h[0] * (col(k, 1, 'all') + a_shrink * base[k][0]) / (col('song', 1, 'all') + a_shrink) for k, h in HZ.items())
    hf = sum(h[1] * (col(k, 0, 'all') + a_shrink * base[k][1]) / (col('song', 0, 'all') + a_shrink) for k, h in HZ.items())
    hc = pl.when(pl.col('paid') == 1).then(hp).otherwise(hf)
    new += [hp.alias('b_hzs_paid'), hf.alias('b_hzs_free'), hc.alias('b_hzs_cur')]
    # level dynamics
    new += [((pl.lit(T) - pl.col('t_chg')).dt.total_seconds() / 86400).alias('b_d_lvchg'),
            ((col('song', 1, 14) + 1) / (cnt('song', 14) + 2)).alias('b_paid_frac_14'),
            ((col('song', 1, 3) + 1) / (cnt('song', 3) + 2)).alias('b_paid_frac_3'),
            ((pl.col('paid') == 0) & (col('song', 1, 'all') > 0)).cast(pl.Int8).alias('b_was_paid'),
            ((pl.col('paid') == 1) & (col('song', 0, 'all') > 0)).cast(pl.Int8).alias('b_was_free'),
            (cnt('upgrade', 14) / (col('song', 0, 14) + 5)).alias('b_upg_free_14')]
    # transition rates (smoothed) over the whole history
    tr_rate = {'dg_sub': 'downgrade', 'dg_home': 'downgrade', 'dg_end': 'downgrade', 'dg_dg': 'downgrade',
               'up_sub': 'upgrade', 'set_save': 'settings', 'set_set': 'settings', 'ad_ad': 'ad', 'ad_end': 'ad',
               'err_err': 'error', 'help_help': 'help', 'down_end': 'down'}
    for name, src in tr_rate.items():
        new.append(((pl.col(f't_{name}_all') + 0.5) / (cnt(src, 'all') + 2)).alias(f'b_tr_{name}'))
    new += [(cnt('downgrade', 14) - pl.col('t_dg_sub_14')).alias('b_dg_nosub_14'),
            (cnt('settings', 14) - pl.col('t_set_save_14')).alias('b_set_nosave_14'),
            pl.col('t_ad_ad_14').alias('b_ad_ad_14')]
    f = f.with_columns(new)
    f = f.with_columns((pl.col('b_hzs_cur') * cnt('song', 14)).alias('b_ehz_14'),
                       (pl.col('b_hzs_cur') * cnt('song', 'all') / pl.col('span_b') * 14).alias('b_ehz_all'))
    # exposure already survived (sum of cancel chances of all past risk visits) and expected exposure, on a log
    # scale: if the cancel chance per visit differs between users, surviving a lot of exposure means a low chance
    f = f.with_columns(pl.col('hz_all').alias('b_E_past'), (pl.col('hz_all') + 0.01).log().alias('b_lE_past'),
                       (pl.col('b_ehz_14') + 0.005).log().alias('b_lehz_14'),
                       (pl.col('b_ehz_all') + 0.005).log().alias('b_lehz_all'),
                       (pl.col('b_hz_day_all') + 0.0005).log().alias('b_lhz_day'))
    keep = [c for c in f.columns if c.startswith('b_')]
    f = f.select(['uid'] + keep)

    # sessions (pieces before the cut merged back by session id)
    ss = s.filter(pl.col('date') < Td).sort('s0').group_by('uid', 'sid').agg(
        pl.col('s0').min(), pl.col('s1').max(), pl.col('sn').sum(), pl.col('ss').sum(), pl.col('shz').sum(),
        pl.col('srisk').sum(), pl.col('slast').last())
    ss = ss.with_columns(((pl.lit(T) - pl.col('s0')).dt.total_seconds() / 86400).alias('ago')).sort('uid', 's0')
    m14 = pl.col('ago') <= 14
    risk_codes = [P[k] for k in RISK]
    g = ss.group_by('uid').agg(
        pl.col('shz').last().alias('b_ls_hz'), pl.col('srisk').last().alias('b_ls_risk'),
        pl.col('ss').last().alias('b_ls_song'),
        (pl.col('slast').last() == P['logout']).cast(pl.Int8).alias('b_ls_end_logout'),
        pl.col('slast').last().is_in(risk_codes).cast(pl.Int8).alias('b_ls_end_risk'),
        pl.col('slast').last().is_in([P['help'], P['error'], P['about']]).cast(pl.Int8).alias('b_ls_end_hea'),
        pl.col('shz').tail(2).sum().alias('b_l2_hz'), pl.col('srisk').tail(2).sum().alias('b_l2_risk'),
        pl.col('ss').tail(2).sum().alias('b_l2_song'),
        pl.col('shz').filter(m14).mean().alias('b_shz_mean_14'), pl.col('shz').filter(m14).max().alias('b_shz_max_14'),
        pl.col('shz').mean().alias('b_shz_mean_all'), pl.col('shz').max().alias('b_shz_max_all'),
        pl.col('srisk').mean().alias('b_srisk_mean_all'), pl.col('srisk').max().alias('b_srisk_max_all'),
        (pl.col('srisk') > 0).filter(m14).mean().alias('b_frac_risk_sess_14'),
        (pl.col('slast') == P['logout']).mean().alias('b_frac_end_logout'))
    f = f.join(g, on='uid', how='left')
    return f.with_columns(pl.col('uid').cast(pl.String).alias('userId'), pl.lit(T).alias('cut')).drop('uid')


if __name__ == '__main__':
    t0 = time.time()
    day_tr, s_tr = day_tables(pl.read_parquet('scratch/s3/fbeh_ev_train.parquet'))
    base = base_rates(day_tr)
    print('train day table', day_tr.shape, 'sessions', s_tr.shape, round(time.time() - t0), 's', flush=True)
    keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
    parts = []
    for T in TRAIN_CUTS:
        parts.append(feats_at(day_tr, s_tr, T, base))
    tr = pl.concat(parts)
    tr = keys.join(tr, on=['userId', 'cut'], how='left')
    tr.write_parquet('scratch/s3/fbeh_feats_train.parquet')
    print('train feats', tr.shape, round(time.time() - t0), 's', flush=True)
    del day_tr, s_tr
    day_te, s_te = day_tables(pl.read_parquet('scratch/s3/fbeh_ev_test.parquet'))
    te = feats_at(day_te, s_te, TEST_CUT, base)
    te = pl.read_parquet('test_feats.parquet', columns=['userId', 'cut']).join(te, on=['userId', 'cut'], how='left')
    te.write_parquet('scratch/s3/fbeh_feats_test.parquet')
    print('test feats', te.shape, round(time.time() - t0), 's', flush=True)
    print(tr.select(pl.all().null_count()).row(0, named=True))
    print(tr.describe().transpose(include_header=True).head(100))

import numpy as np
import polars as pl
from datetime import datetime, timedelta

START = datetime(2018, 10, 1)

pages = {
    'NextSong': 'song', 'Thumbs Up': 'up', 'Thumbs Down': 'down', 'Add to Playlist': 'playlist',
    'Add Friend': 'friend', 'Roll Advert': 'ad', 'Home': 'home', 'Logout': 'logout',
    'Downgrade': 'downgrade', 'Upgrade': 'upgrade', 'Settings': 'settings', 'Save Settings': 'save',
    'Help': 'help', 'About': 'about', 'Error': 'error', 'Submit Upgrade': 'sub_up',
    'Submit Downgrade': 'sub_down',
}
pnames = list(pages.values())
last_pages = ['song', 'down', 'up', 'ad', 'downgrade', 'settings', 'sub_up', 'sub_down', 'error', 'help', 'upgrade']
wins = [1, 3, 7, 14, 28]


def load(path):
    cols = ['userId', 'time', 'page', 'level', 'sessionId', 'length', 'registration', 'gender',
            'userAgent', 'location', 'auth']
    d = pl.scan_parquet(path).select(cols)
    d = d.filter(pl.col('auth') == 'Logged In', ~pl.col('page').is_in(['Cancel', 'Cancellation Confirmation']))
    d = d.with_columns(pl.col('time').dt.date().alias('date'),
                       pl.col('page').replace_strict(pages, default='other').alias('p'))
    return d


def churn_times(path):
    d = pl.scan_parquet(path).filter(pl.col('page') == 'Cancellation Confirmation')
    return d.group_by('userId').agg(pl.col('time').min().alias('ct')).collect()


def daily(d):
    aggs = [pl.len().alias('n'), pl.col('length').sum().alias('listen'),
            pl.col('time').min().alias('t_first'), pl.col('time').max().alias('t_last'),
            (pl.col('level').sort_by('time').last() == 'paid').cast(pl.Int8).alias('lev_last'),
            (pl.col('level') == 'paid').sum().alias('n_paid'),
            pl.col('time').dt.hour().mean().alias('hour_mean')]
    for k in pnames:
        aggs.append((pl.col('p') == k).sum().alias('c_' + k))
        aggs.append(((pl.col('p') == k) & (pl.col('level') == 'paid')).sum().alias('cp_' + k))
    for k in last_pages:
        aggs.append(pl.col('time').filter(pl.col('p') == k).max().alias('t_' + k))
    return d.group_by('userId', 'date').agg(aggs).collect()


def sess_parts(d):
    # session pieces split by day, so a cutoff at midnight cuts sessions the same way as the test file
    return d.group_by('userId', 'sessionId', 'date').agg(
        pl.col('time').min().alias('s0'), pl.col('time').max().alias('s1'),
        pl.len().alias('sn'), (pl.col('p') == 'song').sum().alias('ss')).collect()


def static(d):
    s = d.group_by('userId').agg(pl.col('registration').first(), pl.col('gender').first(),
                                 pl.col('userAgent').first(), pl.col('location').first()).collect()
    ua = pl.col('userAgent')
    s = s.with_columns(
        (pl.col('gender') == 'M').cast(pl.Int8).alias('male'),
        ua.str.extract(r'\(([^;\)]+)').alias('plat'),
        pl.when(ua.str.contains('Chrome')).then(pl.lit('chrome'))
          .when(ua.str.contains('Firefox')).then(pl.lit('firefox'))
          .when(ua.str.contains('Safari')).then(pl.lit('safari'))
          .otherwise(pl.lit('ie')).alias('browser'),
        pl.col('location').str.extract(r', ([A-Z]{2})').alias('state'),
    )
    return s.select('userId', 'registration', 'male', 'plat', 'browser', 'state')


def make_feats(day, sp, st, T, base):
    Td = T.date()
    x = day.filter(pl.col('date') < Td).with_columns((pl.lit(Td) - pl.col('date')).dt.total_days().alias('ago'))
    a = []
    for w in wins:
        m = pl.col('ago') <= w
        a += [pl.col('n').filter(m).sum().alias(f'n_{w}'),
              pl.col('listen').filter(m).sum().alias(f'listen_{w}'),
              m.sum().alias(f'days_{w}'),
              pl.col('n_paid').filter(m).sum().alias(f'npaid_{w}')]
        for k in pnames:
            a.append(pl.col('c_' + k).filter(m).sum().alias(f'{k}_{w}'))
    a += [pl.col('n').sum().alias('n_all'), pl.col('c_song').sum().alias('song_all'), pl.len().alias('days_all')]
    for k in pnames:
        if k != 'song':
            a.append(pl.col('c_' + k).sum().alias(f'{k}_all'))
        a.append(pl.col('cp_' + k).sum().alias(f'{k}_allp'))
    a += [pl.col('t_last').max().alias('t_last'), pl.col('t_first').min().alias('t_first'),
          pl.col('lev_last').sort_by('date').last().alias('paid'),
          pl.col('hour_mean').mean().alias('hour_mean')]
    for k in last_pages:
        a.append(pl.col('t_' + k).max().alias('tl_' + k))
    # songs per day for the last 14 days
    for i in range(1, 15):
        a.append(pl.col('c_song').filter(pl.col('ago') == i).sum().alias(f'sd_{i}'))
    f = x.group_by('userId').agg(a)

    hrs = lambda c: (pl.lit(T) - pl.col(c)).dt.total_seconds() / 3600
    f = f.with_columns(hrs('t_last').alias('h_last'), hrs('t_first').alias('h_first'))
    f = f.with_columns([hrs('tl_' + k).alias('h_' + k) for k in last_pages])
    f = f.drop(['t_last', 't_first'] + ['tl_' + k for k in last_pages])

    # sessions
    s = sp.filter(pl.col('date') < Td).group_by('userId', 'sessionId').agg(
        pl.col('s0').min(), pl.col('s1').max(), pl.col('sn').sum(), pl.col('ss').sum())
    s = s.with_columns(((pl.col('s1') - pl.col('s0')).dt.total_seconds() / 60).alias('dur'),
                       ((pl.lit(T) - pl.col('s0')).dt.total_seconds() / 86400).alias('ago'))
    s = s.sort('userId', 's0').with_columns(
        ((pl.col('s0') - pl.col('s1').shift(1).over('userId')).dt.total_seconds() / 3600).alias('between'))
    sa = [pl.len().alias('ns_all'), pl.col('sn').mean().alias('s_n_mean'), pl.col('sn').max().alias('s_n_max'),
          pl.col('dur').mean().alias('s_dur_mean'), pl.col('dur').median().alias('s_dur_med'),
          pl.col('between').mean().alias('s_gap_mean'), pl.col('between').median().alias('s_gap_med'),
          pl.col('between').last().alias('s_gap_last'),
          pl.col('sn').last().alias('s_n_last'), pl.col('dur').last().alias('s_dur_last'),
          pl.col('ss').last().alias('s_song_last')]
    for w in wins:
        m = pl.col('ago') <= w
        sa += [m.sum().alias(f'ns_{w}'), pl.col('dur').filter(m).mean().alias(f's_dur_{w}'),
               pl.col('sn').filter(m).mean().alias(f's_n_{w}')]
    sf = s.group_by('userId').agg(sa)
    f = f.join(sf, on='userId', how='left')

    f = f.join(st, on='userId', how='left')
    f = f.with_columns(((pl.lit(T) - pl.col('registration')).dt.total_seconds() / 86400).alias('tenure'))
    f = f.with_columns(pl.min_horizontal(pl.col('tenure'), pl.lit((T - START).total_seconds() / 86400)).alias('span'))
    f = f.drop('registration')

    # rates and ratios
    ex = []
    for k in pnames:
        if k != 'song':
            ex.append((pl.col(f'{k}_all') / (pl.col('song_all') + 1)).alias(f'r_{k}_all'))
            ex.append((pl.col(f'{k}_14') / (pl.col('song_14') + 1)).alias(f'r_{k}_14'))
    ex += [(pl.col('n_all') / pl.col('span')).alias('n_per_day'),
           (pl.col('song_all') / pl.col('span')).alias('song_per_day'),
           (pl.col('days_all') / pl.col('span')).alias('active_frac'),
           (pl.col('ns_all') / pl.col('span')).alias('sess_per_day'),
           (pl.col('n_7') / (pl.col('n_14') - pl.col('n_7') + 1)).alias('tr_7_14'),
           (pl.col('n_7') / (pl.col('n_28') / 4 + 1)).alias('tr_7_28'),
           (pl.col('n_3') / (pl.col('n_14') / 4.67 + 1)).alias('tr_3_14'),
           (pl.col('n_14') / (pl.col('n_28') - pl.col('n_14') + 1)).alias('tr_14_28'),
           (pl.col('npaid_7') / (pl.col('n_7') + 1)).alias('paid_frac_7'),
           ((pl.col('ad_7') + pl.col('down_7') + pl.col('downgrade_7') + pl.col('settings_7'))).alias('risk_7'),
           ((pl.col('ad_14') + pl.col('down_14') + pl.col('downgrade_14') + pl.col('settings_14'))).alias('risk_14'),
           ((pl.col('ad_28') + pl.col('down_28') + pl.col('downgrade_28') + pl.col('settings_28'))).alias('risk_28'),
           ((pl.col('ad_all') + pl.col('down_all') + pl.col('downgrade_all') + pl.col('settings_all')) / pl.col('span')).alias('risk_per_day'),
           ]
    f = f.with_columns(ex)
    # how overdue the user is compared with their own habits
    f = f.with_columns(
        (pl.col('h_last') / (pl.col('s_gap_med').fill_null(pl.col('h_first')) + 1)).alias('overdue_med'),
        (pl.col('h_last') / (pl.col('s_gap_mean').fill_null(pl.col('h_first')) + 1)).alias('overdue_mean'),
        (pl.col('h_last') / 24 * pl.col('sess_per_day')).alias('missed_sess'),
        (pl.col('ns_7').fill_null(0) / (7 * pl.col('sess_per_day') + 0.1)).alias('rate_ratio_7'),
        (pl.col('ns_14').fill_null(0) / (14 * pl.col('sess_per_day') + 0.1)).alias('rate_ratio_14'),
    )

    sp_ = pl.col('song_allp')
    sf_ = pl.col('song_all') - pl.col('song_allp')
    oe = [(sp_ / (pl.col('song_all') + 1)).alias('paid_song_frac')]
    for k in pnames:
        if k == 'song':
            continue
        e = sp_ * base[k][0] + sf_ * base[k][1]
        o = pl.col(f'{k}_all')
        oe += [((o + 3) / (e + 3)).alias(f'oe_{k}'), ((o - e) / (e + 1).sqrt()).alias(f'z_{k}')]
        oe += [((pl.col(f'{k}_allp') + 1) / (sp_ * base[k][0] + 1)).alias(f'oep_{k}'),
               ((o - pl.col(f'{k}_allp') + 1) / (sf_ * base[k][1] + 1)).alias(f'oef_{k}')]
    f = f.with_columns(oe)

    # cancel chance per visit of the pages that lead to Cancel (paid, free), measured on train
    hz = {'ad': (0.0211, 0.0036), 'downgrade': (0.0144, 0.0), 'settings': (0.0067, 0.0080), 'down': (0.0022, 0.0048)}
    e = sum(h[0] * pl.col(f'{k}_allp') + h[1] * (pl.col(f'{k}_all') - pl.col(f'{k}_allp')) for k, h in hz.items())
    hw = []
    for w in [7, 14, 28]:
        hw.append((sum(pl.when(pl.col('paid') == 1).then(h[0]).otherwise(h[1]) * pl.col(f'{k}_{w}') for k, h in hz.items()) / w).alias(f'hz_{w}'))
    f = f.with_columns([(e / pl.col('span')).alias('hz_all'), (e / (pl.col('song_all') + 1) * 100).alias('hz_per100')] + hw)
    return f.sort('userId')


def base_rates(day):
    t = day.select([pl.col(c).sum() for c in day.columns if c.startswith('c_') or c.startswith('cp_')]).row(0, named=True)
    sp_, sf_ = t['cp_song'], t['c_song'] - t['cp_song']
    return {k: (t['cp_' + k] / sp_, (t['c_' + k] - t['cp_' + k]) / sf_) for k in pnames}


def labels(day, ct, T, W):
    # users alive at T (no cancel before T), active in [T, T+W), label = cancel in [T, T+W)
    Td = T.date()
    end = T + timedelta(days=W)
    act = day.filter(pl.col('date') >= Td, pl.col('date') < end.date()).select('userId').unique()
    act = act.join(ct, on='userId', how='left')
    act = act.filter(pl.col('ct').is_null() | (pl.col('ct') >= T))
    return act.with_columns(((pl.col('ct').is_not_null()) & (pl.col('ct') < end)).cast(pl.Int8).alias('y')).select('userId', 'y')


groups = {'happy': ['up', 'downgrade', 'upgrade', 'playlist'], 'angry': ['down'], 'adh': ['ad'],
          'friend': ['friend'], 'settings': ['settings'], 'help': ['help'], 'about': ['about']}
init = {'happy': ([0.9, 1.1, 0.85, 1.0], [1.6, 0.55, 1.6, 1.1]), 'angry': ([0.9], [2.5]), 'adh': ([0.9], [1.9]),
        'friend': ([0.85], [1.2]), 'settings': ([0.92], [1.25]), 'help': ([1.05], [0.8]), 'about': ([0.88], [1.3])}


def obs_exp(f, base, ks):
    sp_ = f['song_allp'].to_numpy().astype(float)
    sf_ = f['song_all'].to_numpy().astype(float) - sp_
    O = np.column_stack([f[f'{k}_all'].to_numpy().astype(float) for k in ks])
    E = np.column_stack([sp_ * base[k][0] + sf_ * base[k][1] for k in ks])
    return O, E


def fit_mix(f, base):
    # two-class poisson mixture per group of pages, counts ~ Poisson(expected * r_class)
    mix = {}
    for name, ks in groups.items():
        O, E = obs_exp(f, base, ks)
        r0, r1 = np.array(init[name][0]), np.array(init[name][1])
        pi = 0.15
        for it in range(500):
            l0 = np.log(1 - pi) + (O * np.log(r0) - E * r0).sum(1)
            l1 = np.log(pi) + (O * np.log(r1) - E * r1).sum(1)
            g = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
            pi = np.clip(g.mean(), 1e-3, 0.5)
            r0 = (O * (1 - g)[:, None]).sum(0) / (E * (1 - g)[:, None]).sum(0)
            r1 = (O * g[:, None]).sum(0) / (E * g[:, None]).sum(0)
        mix[name] = (ks, pi, r0, r1)
    return mix


def add_llr(f, base, mix):
    new = []
    for name, (ks, pi, r0, r1) in mix.items():
        O, E = obs_exp(f, base, ks)
        llr = np.log(pi / (1 - pi)) + (O * np.log(r1 / r0) - E * (r1 - r0)).sum(1)
        new += [pl.Series('llr_' + name, llr), pl.Series('pp_' + name, 1 / (1 + np.exp(-np.clip(llr, -50, 50))))]
    return f.with_columns(new)

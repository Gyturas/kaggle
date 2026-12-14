import time
import numpy as np
import polars as pl
from datetime import datetime, timedelta

# Round 3 (tag ftime): timing / return-behaviour features at every midnight cut T.
# Only events before T are used. Most features use a fixed 28-day lookback, so train cuts
# (30-36 days of history at the eval cuts) and the test cut 11-20 (50 days) are comparable.
START = datetime(2018, 10, 1)
L = 28
H = 24.0


def feats_at(day, sp, st, T):
    Td = T.date()
    hrs = lambda e: e.dt.total_seconds() / 3600

    # ---- sessions (parts before T glued back together), sorted by start ----
    s = sp.filter(pl.col('date') < Td).group_by('userId', 'sessionId').agg(
        pl.col('s0').min(), pl.col('s1').max(), pl.col('sn').sum(), pl.col('ss').sum())
    s = s.sort('userId', 's0').with_columns(
        hrs(pl.col('s0') - pl.col('s1').shift(1).over('userId')).alias('gap'),    # idle hours before the session
        hrs(pl.col('s0') - pl.col('s0').shift(1).over('userId')).alias('sgap'),   # start to start
        hrs(pl.lit(T) - pl.col('s0')).alias('ago'),
        (hrs(pl.col('s1') - pl.col('s0')) * 60).alias('dur'),
        (pl.col('s0').dt.hour() + pl.col('s0').dt.minute() / 60).alias('hr'),
        pl.col('s0').dt.weekday().alias('wd'))
    first = s.group_by('userId').agg(pl.col('s0').min().alias('t0'), pl.len().alias('ns_hist'))
    w = s.filter(pl.col('ago') < L * H)
    g = pl.col('gap')
    ang = pl.col('hr') * (2 * np.pi / 24)
    wang = pl.col('wd') * (2 * np.pi / 7)
    a = [pl.len().alias('n28'),
         g.mean().alias('ft_gap_mean'), g.std().alias('ft_gap_std'), g.max().alias('ft_gap_max'),
         g.median().alias('ft_gap_med'), (g + 1).log().std().alias('ft_lgap_std'),
         g.sort_by('s0').tail(3).mean().alias('ft_gap_rec3'),
         g.sort_by('s0').head(pl.len() - 3).mean().alias('ft_gap_old'),
         pl.col('sgap').sort_by('s0').last().alias('ft_last2'),
         (g > 24).sum().alias('ft_brk24'), (g > 72).sum().alias('ft_brk72'),
         pl.col('ss').mean().alias('ss28'), pl.col('ss').filter(pl.col('ago') < 7 * H).mean().alias('ss7'),
         pl.col('ss').sort_by('s0').last().alias('ss_last'),
         pl.col('sn').mean().alias('sn28'), pl.col('sn').sort_by('s0').last().alias('sn_last'),
         pl.col('dur').mean().alias('dur28'), pl.col('dur').sort_by('s0').last().alias('dur_last'),
         pl.col('hr').std().alias('ft_hr_std'), (pl.col('hr') < 6).mean().alias('ft_night'),
         ((ang.cos().mean() ** 2 + ang.sin().mean() ** 2).sqrt()).alias('ft_hr_R'),
         (pl.col('wd') >= 6).mean().alias('ft_wkend'),
         ((wang.cos().mean() ** 2 + wang.sin().mean() ** 2).sqrt()).alias('ft_wd_R')]
    for k in range(4):
        m = (pl.col('ago') >= 7 * H * k) & (pl.col('ago') < 7 * H * (k + 1))
        a.append(m.sum().alias(f'wk{k + 1}'))
    f = first.join(w.group_by('userId').agg(a), on='userId', how='left')

    # ---- active days ----
    d = day.filter(pl.col('date') < Td).select('userId', 'date', 'c_song').sort('userId', 'date')
    d = d.with_columns((pl.lit(Td) - pl.col('date')).dt.total_days().alias('ago'),
                       (pl.col('date') - pl.col('date').shift(1).over('userId')).dt.total_days().alias('dg'))
    dw = d.filter(pl.col('ago') <= L).sort('userId', 'ago')
    idx = pl.int_range(pl.len())
    b = [pl.len().alias('da28'), (pl.col('ago') <= 7).sum().alias('da7'), (pl.col('ago') <= 14).sum().alias('da14'),
         pl.col('dg').max().alias('ft_dgap_max'), pl.col('dg').mean().alias('ft_dgap_mean'),
         pl.col('dg').std().alias('ft_dgap_std'),
         (pl.col('ago') == idx + 1).sum().alias('ft_streak'),
         ((pl.col('ago') - 1) // 7).n_unique().alias('act_wk')]
    for h in [3, 10]:
        b.append((pl.col('c_song') * (-(pl.col('ago') - 1) / h).exp()).sum().alias(f'ew{h}'))
    f = f.join(dw.group_by('userId').agg(b), on='userId', how='left')

    # ---- observed history (data start or registration) ----
    f = f.join(st.select('userId', 'registration'), on='userId', how='left')
    hs = pl.max_horizontal(pl.col('registration'), pl.lit(START))
    f = f.with_columns(((pl.lit(T) - hs).dt.total_seconds() / 86400).clip(0, None).alias('obs'))
    f = f.filter(pl.col('ns_hist') > 0)
    ob = lambda n: pl.col('obs').clip(0, n)
    c = lambda x: pl.col(x).fill_null(0)
    sm = lambda h: sum(np.exp(-i / h) for i in range(L))   # normaliser of the decayed sums (28 observed days)
    out = [
        (c('da7') / (ob(7) + 0.5)).alias('ft_df7'),
        (c('da14') / (ob(14) + 0.5)).alias('ft_df14'),
        (c('da28') / (ob(28) + 0.5)).alias('ft_df28'),
        (c('da7') / (ob(7) + 0.5) - (c('da28') - c('da7')) / (ob(28) - ob(7) + 0.5)).alias('ft_df_trend'),
        (c('act_wk') / (ob(28) / 7).ceil().clip(1, None)).alias('ft_act_wk'),
        (c('wk1') - c('wk4')).alias('ft_wk_d14'),
        pl.when(pl.col('obs') >= 28).then((1.5 * c('wk1') + 0.5 * c('wk2') - 0.5 * c('wk3') - 1.5 * c('wk4')) / 5)
          .alias('ft_wk_slope'),
        pl.when(pl.col('obs') >= 28).then(pl.min_horizontal(c('wk1'), c('wk2'), c('wk3'), c('wk4'))).alias('ft_wk_min'),
        pl.when(pl.col('obs') >= 28).then((c('wk1') == 0).cast(pl.Int8) + (c('wk2') == 0).cast(pl.Int8)
                                          + (c('wk3') == 0).cast(pl.Int8) + (c('wk4') == 0).cast(pl.Int8)).alias('ft_wk_zero'),
        ((c('wk1') + 1) / ((c('n28') - c('wk1')) / (ob(28) - ob(7) + 0.5) * 7 + 1)).alias('ft_wk1_rel'),
        (pl.col('ft_gap_std') / (pl.col('ft_gap_mean') + 1)).alias('ft_gap_cv'),
        ((pl.col('ft_gap_rec3') + 1) / (pl.col('ft_gap_old') + 1)).log().alias('ft_gap_trend'),
        (hrs(pl.lit(T) - pl.col('t0')) / 24 / (pl.col('obs') + 0.5)).alias('ft_hist_frac'),
        ((pl.col('ss7') + 1) / (pl.col('ss28') + 1)).alias('ft_ss_trend'),
        ((pl.col('ss_last') + 1) / (pl.col('ss28') + 1)).alias('ft_ss_last'),
        ((pl.col('sn_last') + 1) / (pl.col('sn28') + 1)).alias('ft_sn_last'),
        ((pl.col('dur_last') + 1) / (pl.col('dur28') + 1)).alias('ft_dur_last'),
        (pl.col('ft_dgap_std') / pl.col('ft_dgap_mean')).alias('ft_dgap_cv'),
        (c('ew3') / sm(3)).alias('ft_ew3'), (c('ew10') / sm(10)).alias('ft_ew10'),
        ((c('ew3') / sm(3) + 1) / (c('ew10') / sm(10) + 1)).log().alias('ft_ew_trend'),
        (pl.col('registration') >= pl.lit(START)).cast(pl.Int8).alias('ft_new'),
    ]
    f = f.with_columns(out)
    # current absence compared with the longest / typical recent gap
    hl = hrs(pl.lit(T) - pl.col('t_last'))
    lastev = s.group_by('userId').agg(pl.col('s1').max().alias('t_last'))
    f = f.join(lastev, on='userId', how='left').with_columns(
        (hl / (pl.col('ft_gap_max').fill_null(0) + 24)).alias('ft_open_max'),
        (hl / (pl.col('ft_gap_rec3').fill_null(pl.col('ft_gap_mean')).fill_null(0) + 24)).alias('ft_open_rec'))
    keep = [x for x in f.columns if x.startswith('ft_')]
    return f.select(['userId'] + keep).with_columns(pl.lit(T).alias('cut'))


if __name__ == '__main__':
    t0 = time.time()
    for name, cuts in [('train', [datetime(2018, 10, 8) + timedelta(days=i) for i in range(37)]),
                       ('test', [datetime(2018, 11, 20)])]:
        day = pl.read_parquet(f'scratch/cache_day_{name}.parquet', columns=['userId', 'date', 'c_song'])
        sp = pl.read_parquet(f'scratch/cache_sp_{name}.parquet')
        st = pl.read_parquet(f'scratch/cache_static_{name}.parquet', columns=['userId', 'registration'])
        out = pl.concat([feats_at(day, sp, st, T) for T in cuts], how='vertical_relaxed')
        out = out.with_columns([pl.col(x).cast(pl.Float32) for x in out.columns if x.startswith('ft_')])
        out.write_parquet(f'scratch/s3/ftime_feats_{name}.parquet')
        print(name, out.shape, round(time.time() - t0), 's', flush=True)
    print(out.describe().transpose(include_header=True).head(40))

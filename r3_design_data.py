import numpy as np
import polars as pl
from datetime import datetime, timedelta

# shared data for the design analysis (round 3, tag "design"):
# every row of train_feats_s1 (all 37 cuts) with labels y7/y11/y14 and activity a7/a11/a14,
# the round-2 blend as a logit average of its 5 parts (same scale on train OOF and test),
# the old-model proxy OOF, and the test side (blend, old model score, files A and B).
END = datetime(2018, 11, 20)
PARTS = {'oof3_lr20': ('lr', .2), 'oof6_spline_0.01': ('spline', .3), 'oof4_lgb7': ('lgb', .2),
         'oof5_lgb31': ('lgb31', .15), 'oof5_cat60': ('cat', .15)}


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def build():
    tr = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14', 'h_last'])
    day = pl.read_parquet('scratch/cache_day_train.parquet', columns=['userId', 'date'])
    ct = pl.read_parquet('scratch/cache_ct_train.parquet')
    # 11-day labels (the Sparkify full data ends about 12-01, i.e. 11 days after 11-20)
    y11 = np.full(tr.height, np.nan)
    a11 = np.full(tr.height, np.nan)
    cut = tr['cut'].to_numpy()
    uid = tr['userId']
    for T in sorted(set(tr['cut'].to_list())):
        if T + timedelta(days=11) > END:
            continue
        m = cut == np.datetime64(T)
        act = day.filter(pl.col('date') >= T.date(), pl.col('date') < (T + timedelta(days=11)).date())['userId'].unique()
        chn = ct.filter(pl.col('ct') >= T, pl.col('ct') < T + timedelta(days=11))['userId']
        a11[m] = uid.filter(m).is_in(act.implode()).cast(pl.Float64).to_numpy()
        y11[m] = uid.filter(m).is_in(chn.implode()).cast(pl.Float64).to_numpy()
    s = sum(w * lg(np.load(f'scratch/{f}.npy')) for f, (_, w) in PARTS.items())
    fs = pl.read_csv('scratch/final_scores.csv')
    st = sum(w * lg(fs[c].to_numpy()) for _, (c, w) in PARTS.items())
    te = pl.read_parquet('test_feats.parquet', columns=['userId', 'h_last'])
    ids = te['userId'].cast(pl.Int64)
    a = pl.read_csv('old_submissions/submission_final_v1_top50_s2model.csv')
    b = pl.read_csv('submission_final.csv')
    old = pl.read_csv('old_submissions/submission_raw.csv').rename({'target': 'p'})
    t = pl.DataFrame({'id': ids}).join(a, on='id', how='left').join(b.rename({'target': 'B'}), on='id', how='left') \
        .join(old, on='id', how='left')
    np.savez('scratch/s3/design_data.npz', cut=cut.astype('datetime64[D]'), uid=uid.cast(pl.Int64).to_numpy(),
             y7=tr['y7'].cast(pl.Float64).to_numpy(), y11=y11, y14=tr['y14'].cast(pl.Float64).to_numpy(),
             a7=tr['a7'].cast(pl.Float64).to_numpy(), a11=a11, a14=tr['a14'].cast(pl.Float64).to_numpy(),
             h=tr['h_last'].to_numpy(), s=s, old=lg(np.load('scratch/oof2_old.npy')),
             st=st, ht=te['h_last'].to_numpy(), A=t['target'].to_numpy(), B=t['B'].to_numpy(),
             old_t=lg(t['p'].to_numpy()), blend_rank_t=np.load('scratch/s3/base_r2blend_te.npy'))


if __name__ == '__main__':
    build()
    d = np.load('scratch/s3/design_data.npz')
    print({k: d[k].shape for k in d.files})
    m = d['cut'] == np.datetime64('2018-11-06')
    print('11-06: y7 %.4f y11 %.4f y14 %.4f a7 %.3f a11 %.3f a14 %.3f' % tuple(np.nanmean(d[k][m]) for k in ['y7', 'y11', 'y14', 'a7', 'a11', 'a14']))
    m = d['cut'] == np.datetime64('2018-11-09')
    print('11-09: y11 %.4f a11 %.3f' % (np.nanmean(d['y11'][m]), np.nanmean(d['a11'][m])))
    print('test: A', d['A'].sum(), 'B', d['B'].sum(), 'A only', ((d['A'] == 1) & (d['B'] == 0)).sum(), 'B only', ((d['A'] == 0) & (d['B'] == 1)).sum())
    from scipy.stats import spearmanr
    print('test spearman blend(logit) vs rank blend %.4f, vs old model %.4f' % (spearmanr(d['st'], d['blend_rank_t'])[0], spearmanr(d['st'], d['old_t'])[0]))
    ev = (d['cut'] >= np.datetime64('2018-10-31')) & (d['cut'] <= np.datetime64('2018-11-06'))
    s3 = ev & ((d['y14'] == 1) | ((d['y14'] == 0) & (d['a14'] == 1)))
    print('train S3 eval rows spearman blend vs old proxy %.4f' % spearmanr(d['s'][s3], d['old'][s3])[0])

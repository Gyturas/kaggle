import sys, json, time
import numpy as np
import polars as pl
import lightgbm as lgb
import s3kit

# faster LightGBM tests (the machine is shared and busy): round-2 top-100 features (+ new ones),
# training rows = every 2nd cut, learning rate doubled / rounds halved; base and new runs use the same setup
# usage: r3_fbeh_fast.py y14|expo base|new|sel [ntop]
target, which = sys.argv[1], sys.argv[2]
ntop = int(sys.argv[3]) if len(sys.argv) > 3 else 100
t0 = time.time()
rank = json.load(open('scratch/feat_rank_s1.json'))
base_cols = rank[:ntop]
all_new = [c for c in pl.read_parquet_schema('scratch/s3/fbeh_feats_train.parquet') if c.startswith('b_')]
SEL = ['b_adf_all', 'b_hzs_free', 'b_hz_song_all', 'b_hzs_cur', 'b_ud_all', 'b_ud_14', 'b_hz_song_14',
       'b_frac_end_logout', 'b_hzs_paid', 'b_ad_ad_14', 'b_ud_7', 'b_srisk_max_all', 'b_oe14_ad', 'b_oe14_down',
       'b_oe7_friend', 'b_rr7_ad', 'b_adf_14', 'b_srisk_mean_all', 'b_ehz_14', 'b_ehz_all', 'b_paid_frac_14',
       'b_dg_nosub_14', 'b_l2_song', 'b_shz_max_14', 'b_ls_risk']
sets = {'base': [], 'new': all_new, 'sel': SEL}
new = sets[which] if which in sets else which.split(',')
which = which if len(which) < 10 else 'x' + str(len(new))

full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
cut_all = full['cut'].to_numpy()
fo_all = full['userId'].cast(pl.Int64).to_numpy() % 5
X = pl.read_parquet('train_feats_s1.parquet', columns=base_cols).select([pl.col(c).cast(pl.Float32) for c in base_cols]).to_numpy()
Xt = pl.read_parquet('test_feats.parquet', columns=base_cols).select([pl.col(c).cast(pl.Float32) for c in base_cols]).to_numpy()
if new:
    X = np.hstack([X, pl.read_parquet('scratch/s3/fbeh_feats_train.parquet', columns=new).select([pl.col(c).cast(pl.Float32) for c in new]).to_numpy()])
    Xt = np.hstack([Xt, pl.read_parquet('scratch/s3/fbeh_feats_test.parquet', columns=new).select([pl.col(c).cast(pl.Float32) for c in new]).to_numpy()])
names = base_cols + new
day_no = ((cut_all - cut_all.min()) / np.timedelta64(1, 'D')).astype(int)
every2 = day_no % 2 == 0

params = dict(learning_rate=0.06, num_leaves=15, min_child_samples=200, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, n_jobs=2, seed=0)
if target == 'y14':
    y14 = pl.read_parquet('train_feats_s1.parquet', columns=['y14'])['y14'].cast(pl.Float64).to_numpy()
    rows = every2 & (cut_all <= np.datetime64(s3kit.LAST))
    lab, w, params['objective'], nround = y14, None, 'binary', 150
else:
    Ht = np.load('scratch/s3/fbeh_expo_target.npy')
    rows = every2
    lab, w, params['objective'], nround = Ht[:, 0] / Ht[:, 1], Ht[:, 1], 'poisson', 200
pred_rows = cut_all <= np.datetime64(s3kit.LAST)
print('X', X.shape, 'train rows', rows.sum(), round(time.time() - t0), 's', flush=True)

pred, pt, imp = np.full(len(cut_all), np.nan), np.zeros(len(Xt)), np.zeros(len(names))
for f in range(5):
    a = rows & (fo_all != f)
    ds = lgb.Dataset(X[a], lab[a], weight=None if w is None else w[a], feature_name=names)
    m = lgb.train(params, ds, nround)
    b = pred_rows & (fo_all == f)
    pred[b] = m.predict(X[b])
    pt += m.predict(Xt) / 5
    imp += m.feature_importance('gain')
    print('fold', f, round(time.time() - t0), 's', flush=True)
order = np.argsort(-imp)
print('new feats by gain rank:', [(names[i], int(np.where(order == i)[0][0])) for i in order if names[i].startswith('b_')][:30])

tr, te, _ = s3kit.load(feats=[])
k = s3kit.Kit(tr)
oof = pred[pred_rows]
name = f'fbeh_fast_{target}_{which}_{ntop}'
r = k.report(oof, name)
rb = k.rk(np.load('scratch/s3/base_r2blend_oof.npy'))
r2 = k.report(0.5 * k.rk(oof) + 0.5 * rb, '  0.5 rk(that) + 0.5 rk(base blend)')
s3kit.save(name, oof, pt, r)
print('done', round(time.time() - t0), 's')

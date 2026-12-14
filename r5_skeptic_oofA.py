# faithful OOF of the model behind file A (predict2.py, round 1): LR(top25 of feat_rank.json) .7 + LGB(top30) .1 + Cat(top60) .2,
# blended in logit space, trained on the 'active in the next 7 days' rows (a7 == 1) with label y7, folds userId % 5.
# OOF is written for every s3kit.load() row (cuts <= 11-06, all alive users); test scores from the full fit are not needed
# (file A itself is the top half of old_submissions/submission_raw.csv).
import json, time
import numpy as np
import polars as pl
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
import s3kit

t0 = time.time()
rank = json.load(open('scratch/feat_rank.json'))
feats = rank[:60]
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'a7'] + feats)
fo_full = full['userId'].cast(pl.Int64).to_numpy() % 5
trn = (full['a7'].to_numpy() == 1) & full['y7'].is_not_null().to_numpy()
y_full = full['y7'].fill_null(0).cast(pl.Float64).to_numpy()
ev = full['cut'].to_numpy() <= np.datetime64(s3kit.LAST)
X = {n: full.select(rank[:n]).to_numpy().astype(np.float64) for n in (25, 30, 60)}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
z = np.full(full.height, np.nan)
for k in range(5):
    a = trn & (fo_full != k)
    b = ev & (fo_full == k)
    A, Bm = s3kit.prep_lr(X[25][a], X[25][b], rank[:25])
    p_lr = LogisticRegression(C=0.01, max_iter=3000).fit(A, y_full[a]).predict_proba(Bm)[:, 1]
    p_lgb = np.mean([lgb.train(dict(objective='binary', learning_rate=0.015, num_leaves=15, min_child_samples=200,
                                    feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                                    verbose=-1, n_jobs=2, seed=s), lgb.Dataset(X[30][a], y_full[a]), 600).predict(X[30][b])
                     for s in range(2)], axis=0)
    p_cat = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=10, random_seed=0,
                               thread_count=2, verbose=0).fit(X[60][a], y_full[a]).predict_proba(X[60][b])[:, 1]
    z[b] = 0.7 * lg(p_lr) + 0.1 * lg(p_lgb) + 0.2 * lg(p_cat)
    np.save(f'scratch/s5/oofA_parts_fold{k}.npy', np.stack([p_lr, p_lgb, p_cat]))
    print(f'fold {k} done {time.time() - t0:.0f}s', flush=True)
oof = z[ev]
np.save('scratch/s5/oofA_faithful.npy', oof)
tr, te, _ = s3kit.load(feats=['paid'])
kit = s3kit.Kit(tr)
assert len(oof) == kit.n
kit.report(oof, 'file-A model (faithful OOF)')
kit.report(s3kit.old_oof('scratch/oof2_old.npy'), 'oof2_old proxy')
kit.report(np.load('scratch/s3/base_r2blend_oof.npy'), 'base_r2blend (file B)')
print(f'{time.time() - t0:.0f}s')

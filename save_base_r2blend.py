import numpy as np
import polars as pl
from scipy.stats import rankdata
import s3kit

# round 3: save the round-2 blend (the 0.70 file) in the s3kit format, as scratch/s3/base_r2blend_{oof,te}.npy
# (this was first done inline during round 3; this script repeats exactly the same steps)
# OOF: the five round-2 models (7-day labels, all 37 cuts), cut to the s3kit rows and ranked within each cut,
#      weights .2 / .3 / .2 / .15 / .15
# test: the same five models fitted on all the training rows, from scratch/final_scores.csv (written by predict4.py)
# usage: PYTHONPATH=. uv run python save_base_r2blend.py
PARTS = {'lr': ('scratch/oof3_lr20.npy', .2), 'spline': ('scratch/oof6_spline_0.01.npy', .3), 'lgb': ('scratch/oof4_lgb7.npy', .2),
         'lgb31': ('scratch/oof5_lgb31.npy', .15), 'cat': ('scratch/oof5_cat60.npy', .15)}


def build():
    tr, te, _ = s3kit.load(feats=['paid'])
    k = s3kit.Kit(tr)
    R = {n: k.rk(s3kit.old_oof(p)) for n, (p, w) in PARTS.items()}
    oof = sum(w * R[n] for n, (p, w) in PARTS.items())
    fs = pl.read_csv('scratch/final_scores.csv')
    assert fs['id'].to_list() == te['userId'].cast(pl.Int64).to_list()
    te_pred = sum(w * rankdata(fs[n].to_numpy()) / fs.height for n, (p, w) in PARTS.items())
    m = k.report(oof, 'base_r2blend (round-2 blend, rank average)')
    return oof, te_pred, m


if __name__ == '__main__':
    oof, te_pred, m = build()
    s3kit.save('base_r2blend', oof, te_pred, m)
    print('saved base_r2blend')

# first look: the 11-20 population (train alive + test) and the test share by block / paid / recency / activity
import numpy as np
import polars as pl
from datetime import datetime
from r5_skeptic_lib import snapshot, U

now = snapshot(datetime(2018, 11, 20))
print('11-20 population', now.height, 'test', now['te'].sum(), '| test users not alive?', U.filter(pl.col('te')).height - now['te'].sum())
now = now.with_columns(recb=pl.col('rec').cut([1, 2, 3, 5, 7, 11, 15, 21, 30], left_closed=True),
                       actb=pl.col('n_p11').cut([0.5, 60, 200, 500], left_closed=True))
for g in ['block', 'paid', 'recb', 'actb']:
    print(now.group_by(g).agg(N=pl.len(), test=pl.col('te').sum(), share=pl.col('te').mean()).sort(g))
print(now.group_by('block', 'paid').agg(N=pl.len(), test=pl.col('te').sum(), share=pl.col('te').mean()).sort('block', 'paid'))

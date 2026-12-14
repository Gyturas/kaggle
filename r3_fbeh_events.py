import time
import polars as pl

# compact event tables (int user id, time, page code, paid flag, session) for the behaviour features
# logged-in events only; Cancel / Cancellation Confirmation are kept here (code 17/18) but never used in features
PAGES = ['NextSong', 'Thumbs Up', 'Thumbs Down', 'Add to Playlist', 'Add Friend', 'Roll Advert', 'Home', 'Logout',
         'Downgrade', 'Upgrade', 'Settings', 'Save Settings', 'Help', 'About', 'Error', 'Submit Upgrade',
         'Submit Downgrade', 'Cancel', 'Cancellation Confirmation']
code = {p: i for i, p in enumerate(PAGES)}
t0 = time.time()
for name in ['train', 'test']:
    d = pl.scan_parquet(f'{name}.parquet').select('userId', 'time', 'page', 'level', 'sessionId', 'auth')
    d = d.filter(pl.col('auth').is_in(['Logged In', 'Cancelled']), pl.col('userId') != '1261737')
    d = d.select(pl.col('userId').cast(pl.Int32).alias('uid'), 'time',
                 pl.col('page').replace_strict(code, default=99, return_dtype=pl.Int8).alias('pc'),
                 (pl.col('level') == 'paid').cast(pl.Int8).alias('paid'),
                 pl.col('sessionId').cast(pl.Int32).alias('sid'))
    d = d.collect().sort('uid', 'time')
    print(name, d.shape, d['pc'].value_counts().sort('pc').to_dict(as_series=False), round(time.time() - t0), 's', flush=True)
    d.write_parquet(f'scratch/s3/fbeh_ev_{name}.parquet')

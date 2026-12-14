import numpy as np
from r4_shift_common import *
from r4_shift_reps import build

# shift agent: stronger time-extrapolation ('U': train on cuts <= 10-17, history 7-16 days) for raw (l4x) and song,
# to see whether the gain of the song representation grows with the size of the history shift
oo = {}
for v in ('raw', 'song'):
    X, Xt, names, tf = build(v)
    oo[v] = cv(lr_fit_predict(names, transform=tf), X, None, ('U',))['U'][0]
    metrics(oo[v], f'{v} [U]')
    np.savez(f'scratch/s4/shift_oof_{v}_U.npz', U=oo[v].astype(np.float32))
print('boot song - raw [U]: ' + fmt_boot(boot_diff(oo['song'], oo['raw'])), flush=True)

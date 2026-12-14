import sys
import numpy as np
from r4_shift_common import *

# shift agent: AUC by history length (= cut, all users at a cut have the same span) and by evidence (song_all)
# for saved OOFs (scratch/s4/shift_oof_<name>.npz), designs N and T, plus the user-cluster bootstrap against 'raw'
# argv[1] = comma list of names, argv[2] = 'boot' to run the bootstrap (200 reps)
NAMES = sys.argv[1].split(',')
BOOT = len(sys.argv) > 2 and sys.argv[2] == 'boot'
m_ev = np.zeros(len(cut), bool)
m_ev[hidx] = k.ev & k.s3
m_la = late & s3_7
bins = [0, 150, 400, 900, 1e9]
tq = np.quantile(song_t, [.25, .5, .75])
print('test song_all quartiles', tq.round(0), '| share of test in bins', np.histogram(song_t, bins)[0] / len(song_t))
print('eval S3 rows per bin', np.histogram(song[m_ev], bins)[0], '| late S3 rows per bin', np.histogram(song[m_la], bins)[0])

ref = np.load('scratch/s4/shift_oof_raw.npz')
for n in NAMES:
    z = np.load(f'scratch/s4/shift_oof_{n}.npz')
    for d in [d for d in ('N', 'T') if d in z.files]:
        s = z[d].astype(np.float64)
        pc = [wauc(y14[m_ev & (cut == c)], s[m_ev & (cut == c)]) for c in k.ev_cuts] + \
             [wauc(y7[m_la & (cut == c)], s[m_la & (cut == c)]) for c in late_cuts]
        bb = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            g = (song >= lo) & (song < hi)
            bb.append(np.mean([wauc(y14[m_ev & g & (cut == c)], s[m_ev & g & (cut == c)]) for c in k.ev_cuts]))
        print(f'{n:12s} [{d}] per cut (30..36 d y14 | 37..43 d y7): ' + ' '.join(f'{x:.3f}' for x in pc[:7]) + ' | ' +
              ' '.join(f'{x:.3f}' for x in pc[7:]) + ' || eval by songs <150/150-400/400-900/900+: ' + ' '.join(f'{x:.4f}' for x in bb), flush=True)
    if BOOT and n != 'raw':
        for d in [d for d in ('N', 'T') if d in z.files and d in ref.files]:
            r = boot_diff(z[d].astype(np.float64), ref[d].astype(np.float64))
            print(f'   boot {n} - raw [{d}]: ' + fmt_boot(r), flush=True)

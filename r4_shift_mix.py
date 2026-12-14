import sys
import numpy as np
from r4_shift_common import *

# shift agent: rank blends of saved OOFs (both designs), e.g. the song LR with the structural MoE
# argv: name_a,name_b[:key_b] weight_a
a, b = sys.argv[1].split(',')
wa = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
A = np.load(f'scratch/s4/shift_oof_{a}.npz')
B = np.load(f'scratch/s4/shift_oof_{b}.npz')


def rk_all(s):
    r = np.zeros(len(s))
    for c in np.unique(cut):
        m = cut == c
        r[m] = np.argsort(np.argsort(s[m])) / m.sum()
    return r


for d in ('N', 'T'):
    s = wa * rk_all(A[d].astype(np.float64)) + (1 - wa) * rk_all(B[d].astype(np.float64))
    metrics(s, f'{wa}*{a} + {1 - wa:.2f}*{b} [{d}]')

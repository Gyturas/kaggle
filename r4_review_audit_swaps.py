# review of the audit agent: how many top-40% labels does the hedge change vs the base on the eval cuts (Kit weights)
# compared with the 95 / 1161 it changes on the real test, and the accuracy gained per changed label in CV
import numpy as np
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
base, hedge = np.load('scratch/s3/base_r2blend_oof.npy'), np.load('scratch/s3/audit_hedge_blend_oof.npy')
for pop in ('S3', 'S1'):
    for pi in (0.40,):
        fr, gain = [], []
        for c in k.ev_cuts:
            m = k.ev & k.pop(pop) & (k.cut == c)
            y = k.y14[m]
            w = np.where(y == 1, pi / y.mean(), (1 - pi) / (1 - y.mean()))
            w = w / w.sum()
            tops = []
            for s in (base[m], hedge[m]):
                o = np.argsort(-s, kind='stable')
                cw = np.cumsum(w[o])
                top = np.zeros(m.sum(), bool)
                top[o[:np.searchsorted(cw, pi) + 1]] = True
                tops.append(top)
            new = tops[1] & ~tops[0]
            fr.append(w[new].sum() / w[tops[1]].sum())
            # accuracy change from the swaps: newly labelled churners minus newly labelled non-churners (both directions)
            out = tops[0] & ~tops[1]
            gain.append((w[new] * (2 * y[new] - 1)).sum() - (w[out] * (2 * y[out] - 1)).sum())
        print(f'{pop} pi=q={pi}: share of the top set changed vs base {np.mean(fr):.3f} (test: {95 / 1161:.3f}) | acc gain {np.mean(gain):+.4f}'
              f' | gain per unit of changed share {np.mean(gain) / np.mean(fr):.3f} -> scaled to the test change {np.mean(gain) / np.mean(fr) * 95 / 1161:+.4f}')

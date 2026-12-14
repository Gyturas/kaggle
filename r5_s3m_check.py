# round 5, 11-day S3 modeller: check the S3-11 evaluation code against the lead's pseudo-test code (scratch/r5_metric.py)
# on the S3-14 design, and score the saved reference models on S3-11 (eval cuts only, saved OOFs cover cut <= 11-06)
import numpy as np
import s3kit
from r5_s3m_common import *

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
assert tr.height == H and (tr['userId'] == uid_str[:H]).all()


def lead_metrics(s, pi, q):
    # copy of scratch/r5_metric.py metrics(), S3 (14-day) design, balanced accuracy only
    out = []
    m0 = k.ev & k.pop('S3')
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        ys = k.y14[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        lab = np.arange(len(ys)) <= i
        tp = (w * (lab & (ys == 1))).sum(); fp = (w * (lab & (ys == 0))).sum()
        fn = (w * (~lab & (ys == 1))).sum(); tn = (w * (~lab & (ys == 0))).sum()
        out.append((tp / (tp + fn) + tn / (tn + fp)) / 2)
    return float(np.mean(out))


for nm in ['audit_blend_lr7_lgb3', 'audit_lr30_l4chxp', 'audit_lgb60_chunk', 'base_r2blend']:
    s = np.load(f'scratch/s3/{nm}_oof.npy')
    assert len(s) == H
    mine = EV14.summary(s)
    print(f'{nm:24s} S3-14 bacc@.38 pi .26: lead {lead_metrics(s, 0.26, 0.38):.5f} mine {mine["bacc38"]:.5f} | '
          f'AUC s3kit {k.auc(s, "S3"):.5f} mine {mine["auc"]:.5f}')
    show(s, nm)

import numpy as np
import s3kit

# round 5: the test make-up says cancel label, S3 design (negatives = users active after 11-20), pi ~ 0.23-0.26.
# Which metric then gives our two public scores (A = old model top 50% -> 0.69, B = round-2 blend top 42% -> 0.70)?
tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
old = s3kit.old_oof('scratch/oof2_old.npy')
base = np.load('scratch/s3/base_r2blend_oof.npy')


def metrics(s, pi, q, pop):
    """pseudo-test on the eval cuts reweighted to a share pi of churners; label the top q as 1"""
    out = []
    m0 = k.ev & k.pop(pop)
    for c in k.ev_cuts:
        m = m0 & (k.cut == c)
        ys = k.y14[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        cw = np.cumsum(w) / w.sum()
        i = min(np.searchsorted(cw, q), len(cw) - 1)
        lab = np.arange(len(ys)) <= i
        tp = (w * (lab & (ys == 1))).sum(); fp = (w * (lab & (ys == 0))).sum()
        fn = (w * (~lab & (ys == 1))).sum(); tn = (w * (~lab & (ys == 0))).sum()
        tpr, tnr = tp / (tp + fn), tn / (tn + fp)
        prec = tp / (tp + fp)
        f1 = 2 * prec * tpr / (prec + tpr)
        f1n = 2 * (tn / (tn + fn)) * tnr / ((tn / (tn + fn)) + tnr)
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        out.append([tp + tn, (tpr + tnr) / 2, f1, (f1 + f1n) / 2, mcc])
    return np.mean(out, 0)


names = ['acc', 'bacc', 'F1', 'macroF1', 'MCC']
for pop in ('S3', 'S1'):
    print(f'--- {pop} design: file A (q .50) / file B (q .42); observed 0.69 / 0.70')
    for pi in (0.20, 0.25, 0.30, 0.40, 0.45):
        a, b = metrics(old, pi, 0.50, pop), metrics(base, pi, 0.42, pop)
        print(f'pi {pi:.2f}  ' + '  '.join(f'{n} {x:.3f}/{y:.3f}' for n, x, y in zip(names, a, b)))

# best share q under balanced accuracy for the chunk models, S3 design
print('\nbalanced accuracy vs share labelled 1 (S3 design)')
for nm in ['base_r2blend', 'audit_blend_lr7_lgb3', 'audit_hedge_blend', 'mixsid3k4']:
    s = np.load(f'scratch/s3/{nm}_oof.npy')
    for pi in (0.23, 0.26, 0.30):
        row = {q: metrics(s, pi, q, 'S3')[1] for q in np.round(np.arange(0.26, 0.52, 0.02), 2)}
        bq = max(row, key=row.get)
        print(f'{nm:22s} pi {pi:.2f}: ' + ' '.join(f'{q:.2f}:{v:.4f}' for q, v in row.items()) + f' | best q {bq:.2f}')

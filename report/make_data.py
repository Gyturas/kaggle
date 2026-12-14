# report: numbers for the tables and figures of the method write-up -> report/report_data.json
# run from the project folder: PYTHONPATH=. uv run python report/make_data.py
import json
import numpy as np
import polars as pl
import s3kit

tr, te, _ = s3kit.load(feats=['paid'])
k = s3kit.Kit(tr)
lab = pl.read_parquet('scratch/s5/s3m_labels.parquet')
lab = tr.select('userId', 'cut').join(lab, on=['userId', 'cut'], how='left')
assert (lab['userId'] == tr['userId']).all()
y11, a11 = lab['y11'].to_numpy().astype(float), lab['a11'].to_numpy() == 1
LABELS = {
    'w14': (k.y14, k.ev & k.s3),
    'w11': (y11, k.ev & ~np.isnan(y11) & ((y11 == 1) | (a11 & (y11 == 0)))),
    'w14_s1': (k.y14, k.ev & ~np.isnan(k.y14)),
}
QS = np.round(np.arange(0.10, 0.7001, 0.01), 2)


def scores(s, pi, label='w14', qs=QS):
    """pseudo-test on the 7 eval cuts, reweighted to a share pi of churners; the top q is labelled 1.
    returns {metric: array over qs}, averaged over the cuts"""
    y, pop = LABELS[label]
    res = {m: np.zeros(len(qs)) for m in ['acc', 'bacc', 'f1', 'macro_f1', 'mcc']}
    for c in k.ev_cuts:
        m = pop & (k.cut == c)
        ys = y[m][np.argsort(-s[m], kind='stable')]
        w = np.where(ys == 1, pi / ys.mean(), (1 - pi) / (1 - ys.mean()))
        w = w / w.sum()
        cw = np.cumsum(w)
        tpc, fpc = np.cumsum(w * (ys == 1)), np.cumsum(w * (ys == 0))
        P, N = tpc[-1], fpc[-1]
        for j, q in enumerate(qs):
            i = min(np.searchsorted(cw, q), len(cw) - 1)
            tp, fp = tpc[i], fpc[i]
            fn, tn = P - tp, N - fp
            f1 = 2 * tp / (2 * tp + fp + fn)
            f1n = 2 * tn / (2 * tn + fn + fp)
            res['acc'][j] += (tp + tn) / len(k.ev_cuts)
            res['bacc'][j] += 0.5 * (tp / P + tn / N) / len(k.ev_cuts)
            res['f1'][j] += f1 / len(k.ev_cuts)
            res['macro_f1'][j] += 0.5 * (f1 + f1n) / len(k.ev_cuts)
            res['mcc'][j] += (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) / len(k.ev_cuts)
    return res


oof = lambda n: np.load(f'scratch/s3/{n}_oof.npy')
out = {}

# 1. simulator runs
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet')
runs = []
for c in range(4):
    a = uc.filter(pl.col('chunk') == c, pl.col('src') == 0)
    b = uc.filter(pl.col('chunk') == c, pl.col('src') == 1, pl.col('userId') != '1261737')
    runs.append({'run': c, 'train_users': a.height, 'train_churners': int(a['churn'].sum()),
                 'train_churn': float(a['churn'].mean()), 'test_users': b.height})
out['runs'] = runs
print(runs)

# 2. the three submitted files: model, share labelled 1, predicted score under each metric
#    file A = old model top 50% (public 0.69), file B = round-2 blend top 42% (0.70),
#    file C = final blend top 38% (0.723; the extra 30 run-2 users are left out here)
files = {'A': ('r5_skeptic_fileA', 0.50), 'B': ('base_r2blend', 0.42), 'C': ('audit_blend_lr7_lgb3', 0.38)}
tab = {}
for setting, (pi, label) in {'pi25_s3_w14': (0.25, 'w14'), 'pi25_s3_w11': (0.25, 'w11'), 'pi40_s1_w14': (0.40, 'w14_s1'),
                             'pi40_s3_w14': (0.40, 'w14'), 'pi42_s3_w14': (0.42, 'w14')}.items():
    tab[setting] = {}
    for f, (n, q) in files.items():
        r = scores(oof(n), pi, label, qs=np.array([q]))
        tab[setting][f] = {m: round(float(v[0]), 4) for m, v in r.items()}
    print(setting, tab[setting])
out['metric_table'] = tab

# 3. balanced accuracy against the share labelled 1, pi = 0.25 (11-day and 14-day labels)
curves = {}
for n in ['r5_skeptic_fileA', 'base_r2blend', 'audit_blend_lr7_lgb3']:
    curves[n] = {lb: [round(float(v), 4) for v in scores(oof(n), 0.25, lb)['bacc']] for lb in ['w14', 'w11']}
out['q_curve'] = {'qs': [float(q) for q in QS], 'curves': curves}
for n, c in curves.items():
    for lb in ['w14', 'w11']:
        v = np.array(c[lb])
        print(n, lb, 'best q', QS[v.argmax()], v.max(), '| q.38', v[QS == 0.38][0], 'q.42', v[QS == 0.42][0], 'q.50', v[QS == 0.50][0])

# 4. step by step: AUC and balanced accuracy (pi .25, top 38%) of each model
steps = ['r5_skeptic_fileA', 'base_r2blend', 'audit_lr30_base', 'audit_lr30_l4', 'audit_lr30_l4ch', 'audit_lr30_l4chxp',
         'audit_lgb60_chunk', 'audit_blend_lr7_lgb3']
rows = []
for n in steps:
    s = oof(n)
    r = {'model': n, 'auc_s3': round(k.auc(s, 'S3'), 4), 'auc_s1': round(k.auc(s, 'S1'), 4)}
    for lb in ['w14', 'w11']:
        r[f'bacc38_{lb}'] = round(float(scores(s, 0.25, lb, qs=np.array([0.38]))['bacc'][0]), 4)
    rows.append(r)
    print(r)
# fallback without the run feature: 0.5 rank(latent_lr30_l4x) + 0.5 rank(base_r2blend)
s = 0.5 * k.rk(oof('latent_lr30_l4x')) + 0.5 * k.rk(oof('base_r2blend'))
r = {'model': 'fallback_no_run', 'auc_s3': round(k.auc(s, 'S3'), 4), 'auc_s1': round(k.auc(s, 'S1'), 4)}
for lb in ['w14', 'w11']:
    r[f'bacc38_{lb}'] = round(float(scores(s, 0.25, lb, qs=np.array([0.38]))['bacc'][0]), 4)
rows.append(r)
print(r)
out['steps'] = rows

# 5. eval set size
m = k.ev & k.s3
out['eval'] = {'cuts': [str(c)[:10] for c in k.ev_cuts], 'rows_s3': int(m.sum()), 'pos_s3': int((k.y14[m] == 1).sum()),
               'train_rows': int(k.n), 'train_cuts': int(len(np.unique(k.cut)))}
print(out['eval'])
json.dump(out, open('report/report_data.json', 'w'), indent=1)
print('saved report/report_data.json')

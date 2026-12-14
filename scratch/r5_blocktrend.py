import numpy as np
import polars as pl
import s3kit

# is the per-block shift real? (a) cancel rate per block in the S3-11 population by cut (trend towards 11-20)
# (b) per-block shares tuned on the eval cuts, scored on the held-out cuts 11-07..11-09 (model with OOF to 11-09)
full = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut'])
full = full.filter(pl.col('cut') <= s3kit.datetime(2018, 11, 9))
lab = full.join(pl.read_parquet('scratch/s5/s3m_labels.parquet'), on=['userId', 'cut'], how='left')
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
lab = lab.join(uc, on='userId', how='left')
y, a, ch = lab['y11'].to_numpy(), lab['a11'].to_numpy(), lab['chunk'].to_numpy()
cut = lab['cut'].to_numpy()
s3 = ~np.isnan(y) & ((y == 1) | ((a == 1) & (y == 0)))
print('cancel share in the S3-11 population by block (odds ratio vs block 0):')
for c0, c1 in [('2018-10-08', '2018-10-17'), ('2018-10-18', '2018-10-27'), ('2018-10-28', '2018-11-03'), ('2018-11-04', '2018-11-09')]:
    m = s3 & (cut >= np.datetime64(c0)) & (cut <= np.datetime64(c1))
    r = np.array([y[m & (ch == b)].mean() for b in range(4)])
    odds = r / (1 - r)
    print(f'  cuts {c0[5:]}..{c1[5:]}: ' + ' '.join(f'{x:.3f}' for x in r) + ' | OR ' + ' '.join(f'{x:.2f}' for x in odds / odds[0]))
pt = np.array([0.22, 0.555, 0.428, 0.079])
print('  test (make-up)        : ' + ' '.join(f'{x:.3f}' for x in pt) + ' | OR ' + ' '.join(f'{x:.2f}' for x in (pt / (1 - pt)) / (pt[0] / (1 - pt[0]))))

# (b) held-out check with the equivalent 11-day blend that has OOF to 11-09
s = np.load('scratch/s5/r5_s3m_blend_b11_lgbym11_ns_oof9.npy')
assert len(s) == lab.height, (len(s), lab.height)
n_b = np.array([2077, 243, 300, 283])
QS = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def gains(rows, pi_b):
    P, Nn = (n_b * pi_b).sum(), (n_b * (1 - pi_b)).sum()
    g = np.zeros((4, len(QS)))
    cs = np.unique(cut[rows])
    for c in cs:
        for b in range(4):
            mb = rows & (cut == c) & (ch == b)
            yy = y[mb][np.argsort(-s[mb], kind='stable')]
            w = np.where(yy == 1, n_b[b] * pi_b[b] / yy.sum(), n_b[b] * (1 - pi_b[b]) / (len(yy) - yy.sum()))
            cw = np.cumsum(w) / w.sum()
            tp = np.concatenate([[0], np.cumsum(w * (yy == 1))]); fp = np.concatenate([[0], np.cumsum(w * (yy == 0))])
            for j, q in enumerate(QS):
                i = 0 if q == 0 else min(np.searchsorted(cw, q), len(cw) - 1) + 1
                g[b, j] += 0.5 * (tp[i] / P - fp[i] / Nn) / len(cs)
    return g


def glob(rows, pi_b, q):
    """global top-q with the same block weights; returns bacc and per-block shares"""
    out, sh = [], np.zeros(4)
    cs = np.unique(cut[rows])
    for c in cs:
        m = rows & (cut == c)
        yy, bb = y[m], ch[m]
        w = np.zeros(m.sum())
        for b in range(4):
            mb = bb == b
            w[mb & (yy == 1)] = n_b[b] * pi_b[b] / (mb & (yy == 1)).sum()
            w[mb & (yy == 0)] = n_b[b] * (1 - pi_b[b]) / (mb & (yy == 0)).sum()
        o = np.argsort(-s[m], kind='stable')
        cw = np.cumsum(w[o]) / w.sum()
        l1 = np.zeros(m.sum(), bool); l1[o[:min(np.searchsorted(cw, q), len(cw) - 1) + 1]] = True
        out.append(0.5 * ((w * l1 * (yy == 1)).sum() / (w * (yy == 1)).sum() + (w * ~l1 * (yy == 0)).sum() / (w * (yy == 0)).sum()))
        sh += np.array([(w * l1)[bb == b].sum() / w[bb == b].sum() for b in range(4)]) / len(cs)
    return np.mean(out), sh


ev = s3 & (cut >= np.datetime64('2018-10-31')) & (cut <= np.datetime64('2018-11-06'))
ho = s3 & (cut >= np.datetime64('2018-11-07')) & (cut <= np.datetime64('2018-11-09'))
for tag, pib in [('make-up', np.array([0.227, 0.55, 0.427, 0.079])), ('haz x 732', np.array([0.214, 0.561, 0.428, 0.079]))]:
    ge, gh = gains(ev, pib), gains(ho, pib)
    jb = ge.argmax(1)  # shares tuned on eval cuts
    bq = max(np.round(np.arange(0.30, 0.4601, 0.01), 2), key=lambda q: glob(ev, pib, q)[0])
    for nm, rows, g in [('eval', ev, ge), ('held-out', ho, gh)]:
        vg, shg = glob(rows, pib, bq)
        vb = 0.5 + g[np.arange(4), jb].sum()
        jbh = g.argmax(1)
        print(f'{tag:9s} {nm:8s}: global q {bq:.2f} {vg:.4f} (shares {np.round(shg, 2).tolist()}) | eval-tuned block shares {QS[jb].tolist()} {vb:.4f} '
              f'(diff {vb - vg:+.4f}) | own best block shares {QS[jbh].tolist()} {0.5 + g[np.arange(4), jbh].sum():.4f}')

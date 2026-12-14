# round 5b, lens "test composition / test-time shift"
# (1) do test users of each block look like the pseudo-test (S3-11) users of that block? features + raw model scores,
#     class-conditional means of the pseudo-test vs the test mean, and the pi_b each feature implies (method of moments)
# (2) within-block AUC of the final blend by cut (history 7..36 days): does ranking quality change with history length?
# (3) class-conditional drift of the raw LR score across cuts (to see what 50 days of history may do)
# (4) score-mixture estimate of pi_b: test users mapped into each eval cut's score frame, ML mixture of the
#     pseudo-test positive / negative score densities of the block
import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import s3kit

F = ['paid', 'span', 'tenure', 'n_7', 'n_28', 'days_28', 'h_last', 'active_frac', 'sess_per_day', 'hz_all', 'risk_per_day',
     'llr_adh', 'llr_happy', 'llr_angry', 'n_all']
tr, te, _ = s3kit.load(feats=F)
k = s3kit.Kit(tr)
lab = tr.select('userId', 'cut').join(pl.read_parquet('scratch/s5/s3m_labels.parquet'), on=['userId', 'cut'], how='left')
y11, a11 = lab['y11'].to_numpy(), lab['a11'].to_numpy()
uc = pl.read_parquet('scratch/s4/audit_user_chunk.parquet').select('userId', 'chunk')
ch = tr.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
cht = te.select('userId').join(uc, on='userId', how='left')['chunk'].to_numpy()
pop = ~np.isnan(y11) & ((y11 == 1) | ((a11 == 1) & (y11 == 0)))
cut = k.cut
L = lambda n: (np.load(f'scratch/s3/{n}_oof.npy'), np.load(f'scratch/s3/{n}_te.npy'))
bl_o, bl_t = L('audit_blend_lr7_lgb3')
lr_o, lr_t = L('audit_lr30_l4chxp')
gb_o, gb_t = L('audit_lgb60_chunk')
EV = np.unique(cut[k.ev])
PI_LEAD = np.array([0.227, 0.55, 0.427, 0.079])

# ---------- (1) features: test vs pseudo-test classes ----------
print('(1) per block: test mean | pseudo-test S3-11 (eval cuts) positives / negatives | mixture at lead pi_b | implied pi_b')
X = {f: tr[f].cast(pl.Float64).to_numpy() for f in F}
Xt = {f: te[f].cast(pl.Float64).to_numpy() for f in F}
X['raw_lr'], Xt['raw_lr'] = lr_o, lr_t
X['raw_lgb_logit'], Xt['raw_lgb_logit'] = np.log(gb_o / (1 - gb_o)), np.log(gb_t / (1 - gb_t))
for b in range(4):
    print(f' block {b}: test n {np.sum(cht == b)}, pseudo-test rows {np.sum(k.ev & pop & (ch == b))} (pos {np.sum(k.ev & pop & (ch == b) & (y11 == 1))})')
    for f in X:
        m = k.ev & pop & (ch == b)
        xp = np.nanmean(X[f][m & (y11 == 1)]); xn = np.nanmean(X[f][m & (y11 == 0)]); xt = np.nanmean(Xt[f][cht == b])
        mix = PI_LEAD[b] * xp + (1 - PI_LEAD[b]) * xn
        imp = (xt - xn) / (xp - xn) if abs(xp - xn) > 1e-9 else np.nan
        # history-sensitive check: same means on the latest eval cut only (11-06, 36 days) vs the earliest (10-31)
        m6 = m & (cut == EV[-1]); m0 = m & (cut == EV[0])
        print(f'   {f:14s} test {xt:9.3f} | pos {xp:9.3f} neg {xn:9.3f} | mix {mix:9.3f} | implied pi {imp:6.3f} | '
              f'neg 10-31 {np.nanmean(X[f][m0 & (y11 == 0)]):9.3f} 11-06 {np.nanmean(X[f][m6 & (y11 == 0)]):9.3f}')

# ---------- (2) within-block AUC by cut ----------
print('\n(2) within-block AUC (S3-11) of the final blend and of the raw LR, by cut; and the global AUC')
for c in np.unique(cut):
    m = pop & (cut == c)
    if m.sum() == 0 or len(np.unique(y11[m])) < 2:
        continue
    row = []
    for b in range(4):
        mb = m & (ch == b)
        row.append(roc_auc_score(y11[mb], bl_o[mb]) if len(np.unique(y11[mb])) == 2 else np.nan)
    print(f'  {str(c)[:10]}: blend ' + ' '.join(f'{x:.3f}' for x in row) + f' | global {roc_auc_score(y11[m], bl_o[m]):.3f} | n_pos ' +
          ' '.join(str(int(np.sum(m & (ch == b) & (y11 == 1)))) for b in range(4)))

# ---------- (3) class-conditional drift of the raw LR score ----------
print('\n(3) mean raw LR score by cut, block x class (S3-11) -- and the test block mean')
for b in range(4):
    line = []
    for c in np.unique(cut)[::3]:
        m = pop & (cut == c) & (ch == b)
        if m.sum() == 0:
            continue
        line.append(f'{str(c)[5:10]} {np.mean(lr_o[m & (y11 == 1)]):+.2f}/{np.mean(lr_o[m & (y11 == 0)]):+.2f}')
    print(f'  block {b}: ' + ' | '.join(line) + f' || test {np.mean(lr_t[cht == b]):+.2f} (sd {np.std(lr_t[cht == b]):.2f})')

# ---------- (4) score-mixture estimate of pi_b ----------
# map test users into each eval cut's frame: rank of the raw LR / LGB within all S1 rows of the cut, blended 0.7/0.3
# (the same construction as the OOF blend), then ML of pi in f = pi f1 + (1 - pi) f0 with histogram densities
print('\n(4) score-mixture ML estimate of pi_b (test users in each eval cut frame)')
edges = np.linspace(0, 1, 41)


def mix_ml(v, s1, s0):
    h1, _ = np.histogram(s1, edges); h0, _ = np.histogram(s0, edges)
    f1 = (h1 + 0.5) / (h1 + 0.5).sum(); f0 = (h0 + 0.5) / (h0 + 0.5).sum()
    ix = np.clip(np.searchsorted(edges, v, side='right') - 1, 0, len(edges) - 2)
    grid = np.linspace(0.001, 0.999, 999)
    ll = np.array([np.log(p * f1[ix] + (1 - p) * f0[ix]).sum() for p in grid])
    j = ll.argmax()
    ok = grid[ll > ll[j] - 1.92]
    return grid[j], ok.min(), ok.max()


res = np.zeros((len(EV), 4, 3))
for i, c in enumerate(EV):
    mc = cut == c
    lr_sorted = np.sort(lr_o[mc]); gb_sorted = np.sort(gb_o[mc])
    vt = 0.7 * np.searchsorted(lr_sorted, lr_t, side='right') / mc.sum() + 0.3 * np.searchsorted(gb_sorted, gb_t, side='right') / mc.sum()
    for b in range(4):
        m = mc & pop & (ch == b)
        res[i, b] = mix_ml(vt[cht == b], bl_o[m & (y11 == 1)], bl_o[m & (y11 == 0)])
    if i == len(EV) - 1:
        # share of test users above the pseudo-test global q=.38 threshold (test-weighted) in this frame, per block
        pass
for b in range(4):
    print(f'  block {b}: per eval cut ' + ' '.join(f'{r[0]:.3f}' for r in res[:, b]) + f' | mean {res[:, b, 0].mean():.3f}'
          f' | mean 95% interval [{res[:, b, 1].mean():.3f}, {res[:, b, 2].mean():.3f}] | lead {PI_LEAD[b]:.3f}')
# same with the raw LR alone (no rank transform): histogram on standardized LR
print('  raw-LR-only mixture (pseudo-test LR densities, test LR values):')
for b in range(4):
    est = []
    for c in EV:
        m = (cut == c) & pop & (ch == b)
        lo, hi = np.percentile(lr_o[m], [0.5, 99.5])
        z = lambda x: np.clip((x - lo) / (hi - lo), 0, 1 - 1e-9)
        est.append(mix_ml(z(lr_t[cht == b]), z(lr_o[m & (y11 == 1)]), z(lr_o[m & (y11 == 0)]))[0])
    print(f'    block {b}: ' + ' '.join(f'{x:.3f}' for x in est) + f' | mean {np.mean(est):.3f}')
np.save('scratch/s5/r5b_comp_mixpi.npy', res)

import numpy as np
import polars as pl
from datetime import datetime
from scipy.special import logsumexp
from scipy.stats import spearmanr

# Review check 5 (mix agent):
#  A) why do mixsid3 and l4x agree more on the test (Spearman 0.954) than on train cuts (0.89-0.90)?
#     -> recompute the train-cut Spearman on subsamples with a churner share of 0.40 (like the test, pi ~ 0.4)
#  B) test class mix vs train: with near-certain run classes, the test class shares tell us about the test design.
#     Train users get their class posterior at 11-20 (static run identity, sharpest estimate); churners / negatives
#     at a cut are described by their class mix; fit test mix = pi * churners + (1 - pi) * negatives (S1 or S3).
SP = '/private/tmp/claude-501/s/887093804486/scratchpad'
R = np.load(f'{SP}/review_mix_late.npz')
keys = pl.read_parquet('train_feats_s1.parquet', columns=['userId', 'cut', 'y7', 'y14', 'a7', 'a14']).filter(pl.col('cut') <= datetime(2018, 11, 13))
cut = keys['cut'].to_numpy()
rng = np.random.default_rng(0)
print('A) Spearman(mixsid3, l4x) on train cuts: all rows vs subsamples with churner share 0.40')
for c, W in [('2018-10-31', 14), ('2018-11-06', 14), ('2018-11-13', 7)]:
    m = cut == np.datetime64(c)
    y = keys[f'y{W}'].to_numpy()[m]
    a = keys[f'a{W}'].to_numpy()[m] == 1
    s3, s4 = R['mixsid3_oof'][m], R['l4x_oof'][m]
    out = [spearmanr(s3[~np.isnan(y)], s4[~np.isnan(y)])[0]]
    for nm, neg in [('S1', y == 0), ('S3', (y == 0) & a)]:
        pos = np.where(y == 1)[0]
        ng = np.where(neg)[0]
        v = []
        for rep in range(20):
            sel = np.r_[pos, rng.choice(ng, int(len(pos) * 0.6 / 0.4), replace=False)]
            v.append(spearmanr(s3[sel], s4[sel])[0])
        out.append(np.mean(v))
    print(f'  cut {c} (y{W}): all {out[0]:.3f} | pi=0.40 subsample S1 {out[1]:.3f} S3 {out[2]:.3f}')
print('  test: %.3f' % spearmanr(R['mixsid3_te'], R['l4x_te'])[0])

# B) class posteriors at 11-20 for every train user (fit set) and test user, sid3 model
D = np.load('scratch/s4/mix_counts.npz', allow_pickle=True)
Q = np.load('scratch/s4/mix_counts_sid3.npz')
P = np.load('scratch/s4/mixsid3k4_params.npz')
pi, r = P['pi'], P['r']
nq = 140
share = Q['O20'][:, :nq].astype(np.float64).sum(0)
share /= share.sum()


def post(O, sp, sf, Oq):
    E = np.outer(sp, D['bp']) + np.outer(sf, D['bf'])
    Oq = Oq.astype(np.float64)[:, :nq]
    ll = O.astype(np.float64) @ np.log(r[:, :28]).T - E @ r[:, :28].T + Oq @ np.log(r[:, 28:]).T \
        - np.outer(Oq.sum(1), share @ r[:, 28:].T) + np.log(pi)[None, :]
    return np.exp(ll - logsumexp(ll, 1)[:, None])


g20 = post(D['O20'], D['sp20'], D['sf20'], Q['O20'])
gte = post(D['O_te'], D['sp_te'], D['sf_te'], Q['O_te'])
alive20 = D['cancel20'] == 0
gmap = dict(zip([str(u) for u in D['uid20']], g20))
print('\nB) class shares (normal, happy, angry, adheavy), posteriors at 11-20')
print('  train all users        ', g20.mean(0).round(4), ' n', len(g20))
print('  train alive at 11-20   ', g20[alive20].mean(0).round(4), ' n', alive20.sum())
print('  test                   ', gte.mean(0).round(4), ' n', len(gte), ' (SE per share ~ %.4f)' % np.sqrt(0.1 * 0.9 / len(gte)))
rows = []
for c, W in [('2018-10-31', 14), ('2018-11-06', 14), ('2018-11-13', 7)]:
    kc = keys.filter(pl.col('cut') == datetime.fromisoformat(c))
    G = np.array([gmap[u] for u in kc['userId'].to_list()])
    y = kc[f'y{W}'].to_numpy()
    a = kc[f'a{W}'].to_numpy() == 1
    mp, m1, m3 = G[y == 1].mean(0), G[y == 0].mean(0), G[(y == 0) & a].mean(0)
    print(f'  cut {c} y{W}: alive {G.mean(0).round(4)} | churners {mp.round(4)} (n {int((y == 1).sum())}) | S1 neg {m1.round(4)} | S3 neg {m3.round(4)} | inactive neg {G[(y == 0) & ~a].mean(0).round(4)}')
    print(f'      churn rate by class (y{W}): ' + ' '.join(f'{(G[:, j] * (y == 1)).sum() / G[:, j][~np.isnan(y)].sum():.4f}' for j in range(4)))
    rows.append((c, W, mp, m1, m3, int((y == 1).sum())))

print('\n  fit of test mix = pi * churners + (1 - pi) * negatives (weighted LS, var = test + train sampling)')
mt = gte.mean(0)
for c, W, mp, m1, m3, npos in rows:
    for nm, mn in [('S1', m1), ('S3', m3)]:
        best = None
        for p in np.arange(0.0, 1.0001, 0.01):
            mix = p * mp + (1 - p) * mn
            var = mt * (1 - mt) / len(gte) + p ** 2 * mp * (1 - mp) / npos
            chi = ((mt - mix) ** 2 / var).sum()
            if best is None or chi < best[1]:
                best = (p, chi, mix)
        print(f'  cut {c} y{W} {nm}: best pi {best[0]:.2f} chi2 {best[1]:.1f} (2 df) fitted mix {best[2].round(4)}')

import numpy as np
from r4_mix_lib import *

# Review check 4 (mix agent): the sid3 bins are (7 weekly periods x 20 q-bins) with exposure = sessions * base share,
# so the class likelihood also contains each class's share of sessions per PERIOD (fitted at 11-20, i.e. it knows that
# high-churn classes lose sessions in the late periods). Remove that part (condition on the period of each session:
# rates renormalised within each period) and see whether the sid3 gain survives. Also: sharpness of the class
# posteriors for train users alive at 11-20 vs the test users, and the LR input ranges (eval rows vs test).
Q = np.load('scratch/s4/mix_counts_sid3.npz')
nq = 140
share = Q['O20'][:, :nq].astype(np.float64).sum(0)
share /= share.sum()
P = np.load('scratch/s4/mixsid3k4_params.npz')
pi, r = P['pi'], P['r']
rq = r[:, 28:28 + nq].reshape(4, 7, 20)
sh = share.reshape(7, 20)
Z = (rq * sh[None]).sum(2) / sh.sum(1)[None]
print('class mass per period relative to all sessions (rows: normal, happy, angry, adheavy; cols: 7 periods)\n', Z.round(3))
r2 = r.copy()
r2[:, 28:28 + nq] = (rq / Z[:, :, None]).reshape(4, nq)


def lpost(Op, Ep, Oq, rr):
    """log posterior; q part uses exposure = sessions * share (as the mix code), computed without building E_q"""
    Oq = Oq.astype(np.float64)[:, :nq]
    ll = Op @ np.log(rr[:, :28]).T - Ep @ rr[:, :28].T + Oq @ np.log(rr[:, 28:28 + nq]).T \
        - np.outer(Oq.sum(1), share @ rr[:, 28:28 + nq].T) + np.log(pi)[None, :]
    return ll - logsumexp(ll, 1)[:, None]


new = np.load('scratch/s3/mixsid3k4_oof.npy')
Oqh = Q['O'][h]
for tag, rr in [('orig', r), ('period-conditional', r2)]:
    lg = lpost(O_all[h], E_all[h], Oqh, rr)
    lgt = lpost(O_te, E_te, Q['O_te'], rr)
    lg20 = lpost(O20, E20, Q['O20'], rr)
    alive = cancel20 == 0
    print(f'\n[{tag}] sharp share (max posterior > 0.9): train users alive at 11-20 %.3f | all fit users %.3f | test %.3f'
          % ((np.exp(lg20).max(1)[alive] > 0.9).mean(), (np.exp(lg20).max(1) > 0.9).mean(), (np.exp(lgt).max(1) > 0.9).mean()))
    print('   class shares (mean posterior): train alive at 11-20 %s | test %s' % (np.exp(lg20)[alive].mean(0).round(3), np.exp(lgt).mean(0).round(3)))
    F, fn = feats_from(lg, paid_all[h], 'mixsid3')
    Ft, _ = feats_from(lgt, paid_te, 'mixsid3')
    if tag == 'orig':
        print('   max |F - saved feature file| check skipped; llr range eval rows [%.1f, %.1f], test [%.1f, %.1f]; share |llr|>=30: eval %.3f test %.3f' % (
            F[k.ev][:, 1::3].min(), F[k.ev][:, 1::3].max(), Ft[:, 1::3].min(), Ft[:, 1::3].max(),
            (np.abs(F[k.ev][:, 1::3]) >= 30).mean(), (np.abs(Ft[:, 1::3]) >= 30).mean()))
        continue
    oof, pt, met = lr_cv(lambda f: (F, Ft), fn, f'lr30 + mixsid3 {tag}')
    boot(oof, ref=new, label=f'{tag} vs mixsid3k4')
    boot(oof, label=f'{tag} vs l4x')
    np.save('/private/tmp/claude-501/s/887093804486/scratchpad/review_mix_period_oof.npy', oof)
    np.save('/private/tmp/claude-501/s/887093804486/scratchpad/review_mix_period_te.npy', pt)
    from scipy.stats import spearmanr
    print('   test Spearman with mixsid3k4 %.4f' % spearmanr(pt, np.load('scratch/s3/mixsid3k4_te.npy'))[0])

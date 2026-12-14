# audit: per-chunk churner-like shares of the test (score-mixture, r4_audit_pimix.py) against label-based sampling
# under two label definitions. Natural 11-day rates by chunk from train users alive at 11-09 (r4_audit_label.py).
import numpy as np

T = np.array([2077, 243, 300, 283])
mix = {'S1': np.array([0.353, 0.601, 0.494, 0.277]), 'S3': np.array([0.243, 0.513, 0.380, 0.191])}
rates = {'cancel only': np.array([0.0395, 0.1720, 0.0846, 0.0103]),
         'cancel or downgrade': np.array([0.0907, 0.2266, 0.1385, 0.0408])}
for pop, m in mix.items():
    for lab, f in rates.items():
        best = None
        for kappa in np.exp(np.linspace(0, 5, 501)):   # odds multiplier of label-based sampling
            o = kappa * f / (1 - f)
            p = o / (1 + o)
            sse = (T * (p - m) ** 2).sum() / T.sum()
            if best is None or sse < best[0]:
                best = (sse, kappa, p)
        print(f'{pop} {lab:20s}: kappa {best[1]:5.1f} predicted shares {np.round(best[2], 3)} vs mixture {m} | rmse {np.sqrt(best[0]):.3f}')

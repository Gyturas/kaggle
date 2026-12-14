import json, sys
import numpy as np
NAMES = ['acc', 'bacc', 'F1', 'macroF1', 'wF1', 'MCC', 'prec', 'rec', 'kappa']
for tag in ['faithful', 'proxy']:
    rows = json.load(open(f'scratch/s5/sk_metric_{tag}.json'))
    print(f'=== A model OOF: {tag}.  P(A in [.685,.695), B in [.695,.705)) x 1000; expected test A/B in brackets for acc and bacc')
    for W in (11, 14):
        for d in ('S3', 'S1'):
            rr = [r for r in rows if r['W'] == W and r['design'] == d]
            print(f'  W{W} {d}  pi:   ' + ' '.join(f'{r["pi"]:6.2f}' for r in rr))
            for i, nm in enumerate(NAMES):
                print(f'     {nm:8s}   ' + ' '.join(f'{1000 * r["lik_round"][i]:6.1f}' for r in rr))
            print('     acc A/B    ' + ' '.join(f'{r["mcA"][0]:.3f}/{r["mcB"][0]:.3f}' for r in rr))
            print('     bacc A/B   ' + ' '.join(f'{r["mcA"][1]:.3f}/{r["mcB"][1]:.3f}' for r in rr))

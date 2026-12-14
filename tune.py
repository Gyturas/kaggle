import sys, json, time
import numpy as np
import cv

rank = json.load(open('scratch/feat_rank.json'))[:60]
cv.X = cv.X[:, [cv.cols.index(c) for c in rank]]
b = cv.base
grid = [
    ('leaves7 500r', dict(b, num_leaves=7), 500),
    ('leaves31 mcs400 200r', dict(b, num_leaves=31, min_child_samples=400), 200),
    ('mcs1000 400r', dict(b, min_child_samples=1000), 400),
    ('ff0.3 300r', dict(b, feature_fraction=0.3), 300),
    ('lr.015 600r', dict(b, learning_rate=0.015), 600),
    ('depth3 600r', dict(b, num_leaves=8, max_depth=3), 600),
]
for tag, p, r in grid:
    t = time.time()
    cv.run(7, p, r, tag=tag)
    print('   ', round(time.time() - t), 's', flush=True)

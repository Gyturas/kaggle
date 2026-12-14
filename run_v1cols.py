# run cv2.py's __main__ block or cv3.py on the 328 columns that scratch/feat_rank_s1.json was ranked on
# (the table before feats.py gained the 5 overdue columns; build2.py now makes 333 feature columns).
# cv3.py run on all 333 columns gives a different ranking, so the reproduction runs it through this wrapper.
# usage: PYTHONPATH=. uv run python run_v1cols.py cv2.py|cv3.py
import sys, runpy, textwrap
import cv2
LATE = ['overdue_med', 'overdue_mean', 'missed_sess', 'rate_ratio_7', 'rate_ratio_14']
keep = [i for i, c in enumerate(cv2.cols) if c not in LATE]
assert len(cv2.cols) == 333 and len(keep) == 328, (len(cv2.cols), len(keep))
cv2.X = cv2.X[:, keep]
cv2.cols = [cv2.cols[i] for i in keep]
if sys.argv[1] == 'cv2.py':
    exec(textwrap.dedent(open('cv2.py').read().split("if __name__ == '__main__':\n", 1)[1]), vars(cv2))
else:
    runpy.run_path(sys.argv[1], run_name='__main__')

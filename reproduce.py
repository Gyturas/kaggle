import argparse
import fcntl
import filecmp
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

# one-click rebuild of the final submission (and the no-run fallback) from the raw logs
# usage, from the project folder:
#   uv run python reproduce.py                 # run (or resume) every step in ./repro_run, then compare with the saved files
#   uv run python reproduce.py --with-report   # also rebuild the report data, figures and PDF (needs Google Chrome)
#   uv run python reproduce.py --list          # show the steps
#   uv run python reproduce.py --redo cv4      # run that step and every later one again
#   uv run python reproduce.py --compare-only  # only compare a finished work folder with the saved files
# every step runs inside the work folder: the scripts are copied there and the raw files are cloned in,
# so nothing in the project folder is written. a rerun skips the steps that are already done, unless a script
# they use (or their command) has changed since; then that step and every later one run again.
# a full run took 1h23m on an 8-core Mac (1h11m without the report; the round-2 models cv2-predict4 about 1 hour).
# the thread counts of LightGBM / CatBoost are hard-coded as in the original runs: 8 in cv2-cv5 and predict4,
# 2 in r4_audit_lgb.py (r3_models_common.py) and r5_skeptic_oofA.py; numpy / polars use --threads.
# the work folder must be new (or empty) or one made by this script before: it deletes script copies there.

ROOT = Path(__file__).resolve().parent
RAW = ['train.parquet', 'test.parquet', 'example_submission.csv']
CODE = ['*.py', 'scratch/*.py', 'report/*.py', 'report/*.sh']
# report-only inputs that no script can rebuild: the round-1 feature ranking (inline code on the round-1 table),
# the round-1 probability file (r5_skeptic_saveA.py saves it as the test scores of file A) and the hand-written report text
PINNED_REPORT = ['scratch/feat_rank.json', 'old_submissions/submission_raw.csv', 'report/report.html']
PY = 'python'


def move_to(src, dst):
    """predict4 and predict5 also write submission_final.csv; move it away so only predict6's file ends up there"""
    def f(work):
        os.replace(work / src, work / dst)
    return f


def same_ranking(work):
    """the ranking every later model uses must be exactly the saved one (see run_v1cols.py)"""
    a, b = work / 'scratch/feat_rank_s1.json', ROOT / 'scratch/feat_rank_s1.json'
    if not b.exists():
        sys.exit('STOP: the saved scratch/feat_rank_s1.json is missing from the project folder; it is needed to check the ranking')
    if a.read_bytes() != b.read_bytes():
        new, old = json.loads(a.read_text()), json.loads(b.read_text())
        bad = next((i for i, (x, y) in enumerate(zip(new, old)) if x != y), None)
        sys.exit(f'STOP: rebuilt feature ranking differs from the saved scratch/feat_rank_s1.json (first at position {bad}); '
                 'later models would use other features')


# (name, commands, outputs, action after the commands, report only)
STEPS = [
    ('cache', [[PY, 'scratch/make_cache.py']], ['scratch/cache_day_train.parquet', 'scratch/cache_ct_train.parquet'], None, False),
    ('build2', [[PY, 'build2.py']], ['train_feats_s1.parquet'], None, False),
    ('build', [[PY, 'build.py']], ['test_feats.parquet'], None, False),
    ('runs', [[PY, 'r4_audit_chunks.py']], ['scratch/s4/audit_user_chunk.parquet'], None, False),
    ('cv2', [[PY, 'run_v1cols.py', 'cv2.py']], ['scratch/oof2_s1_y7.npy', 'scratch/oof2_s1_y14.npy'], None, False),
    ('cv3', [[PY, 'run_v1cols.py', 'cv3.py']], ['scratch/feat_rank_s1.json', 'scratch/oof3_lr20.npy'], same_ranking, False),
    ('cv4', [[PY, 'cv4.py']], ['scratch/oof4_lgb7.npy'], None, False),
    ('cv5', [[PY, 'cv5.py']], ['scratch/oof5_lgb31.npy', 'scratch/oof5_cat60.npy'], None, False),
    ('cv6', [[PY, 'cv6.py']], ['scratch/oof6_spline_0.01.npy'], None, False),
    ('predict4', [[PY, 'predict4.py', '0.42']], ['scratch/final_scores.csv', 'old_submissions/submission_final_v2_top42_r2blend.csv'],
     move_to('submission_final.csv', 'old_submissions/submission_final_v2_top42_r2blend.csv'), False),
    ('base_r2blend', [[PY, 'save_base_r2blend.py']], ['scratch/s3/base_r2blend_oof.npy', 'scratch/s3/base_r2blend_te.npy'], None, False),
    # the merge rewrites latent_feats_* in place, so the four commands always run together
    ('latent', [[PY, 'r3_latent_build.py'], [PY, 'r3_latent_build2.py'], [PY, 'r3_latent_build2.py', 'l4,l3,l5,l6,l8', 'latent3'],
                [PY, 'r3_latent_merge.py']], ['scratch/s3/latent_feats_train.parquet', 'scratch/s3/latent_feats_test.parquet'], None, False),
    ('latent4', [[PY, 'r3_latent_jm.py']], ['scratch/s3/latent4_feats_train.parquet'], None, False),
    ('latent_lr', [[PY, 'r3_latent_lr.py', 'l4x', '0.01', '30']], ['scratch/s3/latent_lr30_l4x_te.npy'], None, False),
    ('lgb_cache', [[PY, 'r3_models_cache.py']], ['scratch/s3/models_X.npy', 'scratch/s3/models_meta.parquet'], None, False),
    ('run_lr', [[PY, 'r4_audit_lr.py', 'base,l4,ch,l4ch,l4chxp']], ['scratch/s3/audit_lr30_l4chxp_te.npy', 'scratch/s3/audit_lr30_ch_te.npy'], None, False),
    ('run_lgb', [[PY, 'r4_audit_lgb.py', '60']], ['scratch/s3/audit_lgb60_chunk_te.npy'], None, False),
    ('blend', [[PY, 'r4_audit_blend.py', 'audit_blend_lr7_lgb3']], ['scratch/s3/audit_blend_lr7_lgb3_te.npy'], None, False),
    ('fallback', [[PY, 'predict5.py', '0.38', 'latent_lr30_l4x:0.5', 'base_r2blend:0.5']], ['scratch/r5_fallback_no_run_feature_q38.csv'],
     move_to('submission_final.csv', 'scratch/r5_fallback_no_run_feature_q38.csv'), False),
    ('final', [[PY, 'predict6.py']], ['submission_final.csv'], None, False),
    # report (only with --with-report)
    ('labels11', [[PY, 'r5_s3m_labels.py']], ['scratch/s5/s3m_labels.parquet'], None, True),
    ('file_a', [[PY, 'r5_skeptic_oofA.py'], [PY, 'r5_skeptic_saveA.py']], ['scratch/s3/r5_skeptic_fileA_oof.npy'], None, True),
    ('report_data', [[PY, 'report/make_data.py'], [PY, 'report/feature_groups.py'], [PY, 'report/feature_groups.py', 'only'],
                     [PY, 'report/time_check.py'], [PY, 'report/checks.py']],
     ['report/report_data.json', 'report/feature_groups.json', 'report/time_check.json', 'report/checks.json'], None, True),
    ('report_pdf', [[PY, 'report/make_figs.py'], ['bash', 'report/make_pdf.sh']], ['report/流失预测方法说明.pdf'], None, True),
]

# rebuilt file vs the saved one: (kind, path, sort keys for tables whose row order is not fixed)
CHECKS = [
    ('table', 'train_feats_s1.parquet', None),
    ('table', 'test_feats.parquet', ['userId']),
    ('table', 'scratch/s4/audit_user_chunk.parquet', ['userId']),
    ('table', 'scratch/s3/latent_feats_train.parquet', ['userId', 'cut']),
    ('table', 'scratch/s3/latent_feats_test.parquet', ['userId']),
    ('bytes', 'scratch/feat_rank_s1.json', None),
] + [('array', f'scratch/{n}.npy', None) for n in ['oof3_lr20', 'oof4_lgb7', 'oof5_lgb31', 'oof5_cat60', 'oof6_spline_0.01']] + [
    ('table', 'scratch/final_scores.csv', ['id']),
    ('labels', 'old_submissions/submission_final_v2_top42_r2blend.csv', None),
] + [('array', f'scratch/s3/{n}_{p}.npy', None) for n in ['base_r2blend', 'latent_lr30_l4x', 'audit_lr30_l4chxp', 'audit_lgb60_chunk',
                                                           'audit_blend_lr7_lgb3'] for p in ['oof', 'te']] + [
    ('labels', 'scratch/r5_fallback_no_run_feature_q38.csv', None),
    ('labels', 'submission_final.csv', None),
]
CHECKS_REPORT = [('json', f'report/{n}.json', None) for n in ['report_data', 'feature_groups', 'time_check', 'checks']]


def clone(src, dst):
    """copy-on-write clone on APFS (no extra disk until written), plain copy otherwise"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if subprocess.run(['cp', '-c', str(src), str(dst)], capture_output=True).returncode != 0:
        shutil.copy2(src, dst)


def code_files(base):
    return {p.relative_to(base).as_posix() for pat in CODE for p in base.glob(pat) if p.name != 'reproduce.py'}


def step_deps(step):
    """files a step depends on: the scripts in its commands, the local modules they import (recursively)
    and the pinned inputs whose name appears in one of those scripts"""
    todo = [a for c in step[1] for a in c[1:] if a.endswith(('.py', '.sh'))]
    seen = set()
    while todo:
        f = todo.pop()
        if f in seen or not (ROOT / f).exists():
            continue
        seen.add(f)
        for m in re.findall(r'^\s*(?:from|import)\s+(\w+)', (ROOT / f).read_text(errors='ignore'), re.M):
            for cand in [f'{m}.py', str(Path(f).parent / f'{m}.py')]:
                if (ROOT / cand).exists():
                    todo.append(Path(cand).as_posix())
    text = ''.join((ROOT / f).read_text(errors='ignore') for f in seen)
    return seen | {p for p in PINNED_REPORT if Path(p).name in text}


def forget_from(work, i, why):
    names = [s[0] for s in STEPS[i:]]
    gone = [n for n in names if (work / 'logs' / f'{n}.done').exists()]
    for n in names:
        (work / 'logs' / f'{n}.done').unlink(missing_ok=True)
    if gone:
        print(f'{why}: steps {", ".join(gone)} will run again', flush=True)


def setup(work, report):
    p = work
    while not p.exists():
        p = p.parent
    free = shutil.disk_usage(p).free / 2 ** 30
    if free < 4:
        sys.exit(f'only {free:.1f} GB free; the work folder needs about 2 GB (and the steps some room to spare)')
    for d in ['logs', 'scratch/s3', 'scratch/s4', 'scratch/s5', 'old_submissions', 'report']:
        (work / d).mkdir(parents=True, exist_ok=True)
    # which scripts / pinned inputs changed since the last run (the copies in the work folder are what it used)
    new, old = code_files(ROOT), code_files(work)
    changed = {f for f in new if f not in old or (work / f).read_bytes() != (ROOT / f).read_bytes()} | (old - new)
    if report:
        changed |= {f for f in PINNED_REPORT if (work / f).exists() and (work / f).read_bytes() != (ROOT / f).read_bytes()}
    # raw data replaced in the project (e.g. downloaded again): everything runs again
    raw_new = [f for f in RAW if (work / f).exists() and not filecmp.cmp(work / f, ROOT / f, shallow=False)]
    if raw_new:
        forget_from(work, 0, f'raw data changed since the last run: {", ".join(raw_new)}')
    # which step definitions changed (reproduce.py itself is not copied)
    sj = work / 'logs' / 'steps.json'
    defs = [json.dumps([s[0], s[1], s[2]], ensure_ascii=False) for s in STEPS]
    old_defs = json.loads(sj.read_text()) if sj.exists() else None
    for i, s in enumerate(STEPS):
        hit = sorted(step_deps(s) & changed)
        if hit or (old_defs is not None and (i >= len(old_defs) or old_defs[i] != defs[i])):
            forget_from(work, i, f'changed since the last run: {", ".join(hit) if hit else "the command of step " + s[0]}')
            break
    sj.write_text(json.dumps(defs, ensure_ascii=False, indent=0))
    for f in old - new:
        (work / f).unlink()
    for f in RAW:
        if not (work / f).exists() or f in raw_new:
            clone(ROOT / f, work / f)
    for f in new:
        clone(ROOT / f, work / f)
    if report:
        for f in PINNED_REPORT:
            clone(ROOT / f, work / f)


def fmt(sec):
    return f'{int(sec // 3600)}h{int(sec % 3600 // 60):02d}m' if sec >= 3600 else f'{int(sec // 60)}m{int(sec % 60):02d}s'


def run_steps(work, steps, threads):
    env = dict(os.environ, PYTHONPATH=str(work), PYTHONDONTWRITEBYTECODE='1')
    for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'POLARS_MAX_THREADS']:
        env[v] = str(threads)
    t_all, forced = time.time(), False
    for i, (name, cmds, outs, after, _) in enumerate(steps, 1):
        tag = f'[{i:02d}/{len(steps)}] {name}'
        done = work / 'logs' / f'{name}.done'
        if not forced and done.exists() and all((work / o).exists() for o in outs):
            print(f'{tag}: done before, skipped', flush=True)
            continue
        if not forced:   # from here on every step runs: its inputs may have changed
            forget_from(work, STEPS.index(next(s for s in STEPS if s[0] == name)), 'rerunning ' + name)
            forced = True
        for o in outs:   # so that a step which does not write its output cannot pass with an old file
            (work / o).unlink(missing_ok=True)
        log = work / 'logs' / f'{i:02d}_{name}.log'
        print(f'{tag}: {" ; ".join(" ".join(c) for c in cmds)}', flush=True)
        t0 = time.time()
        with open(log, 'w') as fh:
            for c in cmds:
                fh.write(f'$ {" ".join(c)}\n')
                fh.flush()
                full = [sys.executable, '-W', 'ignore', *c[1:]] if c[0] == PY else c
                r = subprocess.run(full, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    break
        if r.returncode != 0:
            print(f'{tag}: FAILED after {fmt(time.time() - t0)} (exit {r.returncode}); end of {log}:', flush=True)
            print(''.join(open(log, errors='replace').readlines()[-20:]))
            sys.exit(1)
        if after:
            after(work)
        missing = [o for o in outs if not (work / o).exists()]
        if missing:
            sys.exit(f'{tag}: finished but outputs are missing: {missing}')
        done.write_text(f'{time.time() - t0:.0f} s\n')
        print(f'{tag}: done in {fmt(time.time() - t0)}', flush=True)
    print(f'all steps done ({fmt(time.time() - t_all)} in this run)', flush=True)


def scaled_diff(x, y):
    """largest difference relative to the size of the values in the array / column"""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not x.size:
        return 0.0
    return float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(y))), 1e-12))


def cmp_table(x, y, keys):
    if x.columns != y.columns or x.height != y.height:
        return 'DIFF', (f'{x.height}x{x.width} vs saved {y.height}x{y.width}; only rebuilt: {sorted(set(x.columns) - set(y.columns))[:5]}, '
                        f'only saved: {sorted(set(y.columns) - set(x.columns))[:5]}')
    if keys:
        x, y = x.sort(keys), y.sort(keys)
    close, bad, worst = [], [], 0.0
    for c in x.columns:
        a, b = x[c], y[c]
        if a.equals(b):
            continue
        if a.dtype.is_float() and b.dtype.is_float() and (a.is_null() == b.is_null()).all() and (a.is_nan() == b.is_nan()).all():
            r = scaled_diff(a.fill_nan(0).fill_null(0).to_numpy(), b.fill_nan(0).fill_null(0).to_numpy())
            if r <= 1e-6:   # same tolerance as for the score arrays
                close.append(c)
                worst = max(worst, r)
                continue
        bad.append(c)
    if bad:
        return 'DIFF', f'{len(bad)} of {x.width} columns differ, e.g. {bad[:6]}'
    if close:
        return 'same', f'{len(close)} float columns differ only by rounding (at most {worst:.0e} of the column scale): {close[:6]}'
    return 'same', 'identical'


def cmp_array(x, y):
    if x.shape != y.shape:
        return 'DIFF', f'shape {x.shape} vs saved {y.shape}'
    if np.array_equal(x, y, equal_nan=True):
        return 'same', 'identical'
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        return 'DIFF', 'missing values in different places'
    x, y = np.nan_to_num(x), np.nan_to_num(y)
    r = scaled_diff(x, y)
    n = int((x != y).sum())
    same_rank = np.array_equal(rankdata(x), rankdata(y))
    msg = f'{n} values differ, by at most {r:.0e} of the scale; order of the scores {"identical" if same_rank else "NOT identical"}'
    return ('same' if r <= 1e-6 else 'DIFF'), msg


def cmp_labels(x, y):
    if x.columns != ['id', 'target'] or x['target'].null_count() or not x['target'].is_in([0, 1]).all():
        return 'DIFF', f'not a 0/1 submission file: columns {x.columns}, {x["target"].null_count() if "target" in x.columns else "no"} missing labels'
    j = x.join(y, on='id', how='inner', suffix='_saved')
    n = j.filter(pl.col('target').ne_missing(pl.col('target_saved'))).height
    if n == 0 and x.height == y.height == j.height:
        return 'same', f'identical labels ({x["target"].sum()} of {x.height} labelled 1)'
    return 'DIFF', f'{n} labels differ, {x.height} vs {y.height} rows ({x["target"].sum()} vs saved {y["target"].sum()} labelled 1)'


def flat(o, p=''):
    if isinstance(o, dict):
        return {k: v for kk, vv in o.items() for k, v in flat(vv, f'{p}/{kk}').items()}
    if isinstance(o, list):
        return {k: v for i, vv in enumerate(o) for k, v in flat(vv, f'{p}[{i}]').items()}
    return {p: o}


def num_diff(u, v):
    """absolute difference; NaN on one side only (or inf against a number) counts as an infinite difference"""
    if u == v or (u != u and v != v):
        return 0.0
    d = abs(u - v)
    return d if d == d else math.inf


def cmp_json(x, y):
    a, b = flat(x), flat(y)
    if a.keys() != b.keys():
        return 'DIFF', f'different structure ({len(a)} vs {len(b)} values)'
    num = [k for k in a if isinstance(a[k], (int, float)) and isinstance(b[k], (int, float)) and not isinstance(a[k], bool)]
    other = [k for k in a if k not in num and a[k] != b[k]]
    worst = max((num_diff(a[k], b[k]) for k in num), default=0.0)
    if other or worst > 1e-6:
        return 'DIFF', f'max abs diff {worst:.1e}; {len(other)} other values differ, e.g. {other[:3]}'
    return 'same', 'identical' if worst == 0 else f'numbers equal up to {worst:.0e}'


def compare(work, steps, checks):
    todo = [s[0] for s in steps if not (work / 'logs' / f'{s[0]}.done').exists()]
    if todo:
        print(f'INCOMPLETE RUN in {work}: steps not finished: {", ".join(todo)}; no comparison')
        return 3
    rows = []
    for kind, p, keys in checks:
        a, b = work / p, ROOT / p
        if not a.exists():
            rows.append(('DIFF', p, 'missing (rebuilt file)'))
            continue
        if not b.exists():   # e.g. a copy of the project without the .parquet / .npy files: nothing to compare with
            rows.append(('skip', p, 'no saved file in the project to compare with'))
            continue
        if kind == 'bytes':
            res = ('same', 'identical') if a.read_bytes() == b.read_bytes() else ('DIFF', 'bytes differ')
        elif kind == 'array':
            res = cmp_array(np.load(a), np.load(b))
        elif kind == 'labels':
            res = cmp_labels(pl.read_csv(a), pl.read_csv(b))
        elif kind == 'json':
            res = cmp_json(json.loads(a.read_text()), json.loads(b.read_text()))
        else:
            rd = pl.read_csv if p.endswith('.csv') else pl.read_parquet
            res = cmp_table(rd(a), rd(b), keys)
        rows.append((res[0], p, res[1]))
    text = '\n'.join(f'{s:4s}  {p}: {m}' for s, p, m in rows)
    (work / 'compare.txt').write_text(text + '\n')
    print(f'\ncomparison with the files saved in the project (also written to {work / "compare.txt"}):\n{text}\n')
    for s, p, _ in rows:
        if any(k == 'labels' and q == p for k, q, _ in checks):
            verdict = {'same': 'IDENTICAL to the saved file', 'skip': 'not compared (no saved file)'}.get(s, 'DIFFERENT from the saved file')
            print(f'RESULT: the rebuilt {p} is {verdict}')
    bad = [p for s, p, _ in rows if s not in ('same', 'skip')]
    skipped = sum(s == 'skip' for s, _, _ in rows)
    note = f' ({skipped} skipped: no saved file to compare with)' if skipped else ''
    print(('all checks passed' if not bad else f'{len(bad)} checks differ: {", ".join(bad)}') + note)
    return 0 if not bad else 2


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='rebuild submission_final.csv from the raw logs')
    ap.add_argument('--workdir', default='repro_run')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--with-report', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--redo', default=None, help='step name: run it and every later step again')
    ap.add_argument('--compare-only', action='store_true')
    a = ap.parse_args()
    steps = [s for s in STEPS if a.with_report or not s[4]]
    checks = CHECKS + (CHECKS_REPORT if a.with_report else [])
    if a.list:
        for i, (name, cmds, *_) in enumerate(steps, 1):
            print(f'{i:02d} {name:13s} ' + ' ; '.join(' '.join(c) for c in cmds))
        sys.exit(0)
    names = [s[0] for s in STEPS]
    if a.redo and a.redo not in names:
        sys.exit(f'unknown step {a.redo}; see --list')
    if a.redo and STEPS[names.index(a.redo)][4] and not a.with_report:
        sys.exit(f'{a.redo} is a report step: add --with-report')
    work = (ROOT / a.workdir).resolve()
    if work == ROOT or work in ROOT.parents:
        sys.exit('the work folder must not be the project folder or one of its parents')
    made_here = (work / '.repro_workdir').exists()
    if a.compare_only and not made_here:
        sys.exit(f'{work} is not a work folder made by reproduce.py')
    if not made_here and work.exists() and any(work.iterdir()):
        sys.exit(f'{work} already exists and was not made by reproduce.py; give --workdir a new folder')
    work.mkdir(parents=True, exist_ok=True)
    (work / '.repro_workdir').touch()
    lock = open(work / '.lock', 'w')   # one reproduce.py per work folder at a time
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f'another reproduce.py is still running in {work}')
    if not a.compare_only:
        setup(work, a.with_report)
        if a.redo:
            forget_from(work, names.index(a.redo), '--redo ' + a.redo)
        run_steps(work, steps, a.threads)
    sys.exit(compare(work, steps, checks))

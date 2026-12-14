# build the two things to send to a teammate, in dist/:
#   churn-26-27-handoff.zip   code + notes + reports + small result files (no data, no .parquet / .npy / .npz)
#   churn_context_full.md     one file for a chat AI: AGENTS.md + NOTES.md + the source of the main pipeline (sent apart)
# run from the project folder: uv run python make_handoff.py
import shutil
import zipfile
from pathlib import Path

from reproduce import STEPS, step_deps

ROOT = Path(__file__).resolve().parent
DIST = ROOT / 'dist'
TOP = 'churn-prediction-26-27'
SKIP_DIRS = {'.venv', 'repro_run', '__pycache__', 'catboost_info', 'dist', '.git'}
SKIP_SUFFIX = {'.parquet', '.npy', '.npz', '.pkl', '.pyc', '.aux', '.out'}
SKIP_NAMES = {'train.parquet', 'test.parquet', 'example_submission.csv', '.DS_Store', 'build.txt'}
MAX_MB = 5
HOME = str(Path.home())
MASK = {str(ROOT): '<项目目录>', HOME: '/Users/<user>'}   # in logs and shell scripts of the zip


def masked(text):
    for a, b in MASK.items():
        text = text.replace(a, b)
    return text


# 1. keep the evidence of the reproduction run (repro_run/ itself is not shipped)
ev = ROOT / 'repro_evidence'
if (ROOT / 'repro_run' / 'compare.txt').exists():
    (ev / 'logs').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / 'repro_run' / 'compare.txt', ev / 'compare.txt')
    for f in sorted((ROOT / 'repro_run' / 'logs').glob('*.log')):
        shutil.copyfile(f, ev / 'logs' / f.name)
    (ev / 'README.md').write_text(
        '`compare.txt`：2026-12-08 从原始数据完整重跑后，重建的文件与项目里保存的文件逐项比对的结果。\n\n'
        '`logs/`：每一步的运行日志。`01_` 到 `24_` 是 `reproduce.py --with-report` 的 24 步；'
        '`en_1` 到 `en_3` 是 2026-12-12 在同一个重跑目录里重算英文报告数字的日志（方法见 `AGENTS.md` 第 7 节）。\n')

# 2. the single file for a chat AI
pipe = []
for s in STEPS:
    for f in sorted(step_deps(s)):
        if f.endswith(('.py', '.sh')) and f not in pipe:
            pipe.append(f)
extra = ['reproduce.py', 'report_en/make_numbers.py', 'report_en/make_curve.py', 'report_en/nested_rank/make_rank.py',
         'scratch/r5_cellfit.py', 'scratch/r5_metric.py', 'scratch/r5_pickq.py', 'scratch/r5_blockq.py']
docs = ['AGENTS.md', 'NOTES.md']
texts = ['repro_evidence/compare.txt', 'report_en/report.tex', 'scratch/s3/results.tsv']
files = docs + pipe + [f for f in extra if f not in pipe] + texts
n_py = len([p for p in ROOT.rglob('*.py') if not any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts)])
n_left = n_py - len([f for f in files if f.endswith('.py')])
lang = {'.py': 'python', '.sh': 'bash', '.tex': 'latex', '.tsv': 'text', '.txt': 'text'}
body = []
for f in files:
    text = masked((ROOT / f).read_text())
    body.append(f'\n\n---\n\n<!-- FILE: {f} -->\n')
    if f.endswith('.md'):
        body.append(f'# 文件：{f}\n\n' + text)
    else:
        body.append(f'## 文件：{f}\n\n```{lang[Path(f).suffix]}\n' + text.rstrip('\n') + '\n```\n')


def tokens(t):
    cjk = sum(1 for c in t if '一' <= c <= '鿿')
    return int(cjk + (len(t) - cjk) / 4)


head = ['# Churn Prediction 26-27：单文件上下文\n\n',
        '这个文件把项目的上下文、笔记和主流程源码合在一起，方便整个上传给聊天类 AI。先读第一个文件 `AGENTS.md`。\n',
        '要找某个文件，搜索 `FILE: 路径`。\n',
        f'各轮的实验和审稿脚本（{n_left} 个）不在这里，在代码包里。\n',
        '如果你能直接读项目文件夹，就不要用这个文件：它只是拷贝，以各个源文件为准。\n',
        '\n包含的文件：\n'] + [f'- `{f}`\n' for f in files]
pack = ''.join(head + body)
DIST.mkdir(exist_ok=True)
(DIST / 'churn_context_full.md').write_text(pack)
print(f'churn_context_full.md: {len(files)} files, {len(pack) / 1024:.0f} KB, about {tokens(pack) / 1000:.0f}k tokens')
a = (ROOT / 'AGENTS.md').read_text()
print(f'AGENTS.md: {len(a) / 1024:.0f} KB, about {tokens(a) / 1000:.1f}k tokens')

# 3. the LaTeX source of the English report as a folder that compiles on its own (e.g. on Overleaf):
#    report.tex reads curve.dat (the figure) from its own folder
tex = DIST / 'report_latex'
tex.mkdir(exist_ok=True)
for f in ['report.tex', 'curve.dat', 'report.pdf']:
    shutil.copyfile(ROOT / 'report_en' / f, tex / f)
print('report_latex/:', sorted(p.name for p in tex.iterdir()))

# 4. the zip (the single file is sent apart, so that a folder-reading AI does not see every file twice)
keep, big = [], []
for p in sorted(ROOT.rglob('*')):
    rel = p.relative_to(ROOT)
    if not p.is_file() or any(part in SKIP_DIRS for part in rel.parts):
        continue
    if p.suffix in SKIP_SUFFIX or p.name in SKIP_NAMES:
        continue
    if p.stat().st_size > MAX_MB * 2 ** 20:
        big.append((rel.as_posix(), p.stat().st_size / 2 ** 20))
        continue
    keep.append(rel)
z = DIST / 'churn-26-27-handoff.zip'
n_masked = 0
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for rel in keep:
        if rel.suffix in ('.log', '.txt', '.sh'):
            text = (ROOT / rel).read_text(errors='replace')
            new = masked(text)
            n_masked += new != text
            zf.writestr(f'{TOP}/{rel.as_posix()}', new)
        else:
            zf.write(ROOT / rel, f'{TOP}/{rel.as_posix()}')
print(f'{z.name}: {len(keep)} files, {z.stat().st_size / 2 ** 20:.1f} MB ({n_masked} files with local paths masked)')
by = {}
for rel in keep:
    k = rel.parts[0] if len(rel.parts) > 1 else '(root)'
    by[k] = by.get(k, 0) + 1
print('files per folder:', by)
if big:
    print(f'left out because larger than {MAX_MB} MB:', [(n, round(s, 1)) for n, s in big])

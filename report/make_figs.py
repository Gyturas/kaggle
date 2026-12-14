# report: figures for the method write-up (reads report/report_data.json, writes report/fig_*.svg)
# run from the project folder: uv run python report/make_figs.py
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle

fm.fontManager.addfont('/System/Library/Fonts/PingFang.ttc')
plt.rcParams.update({
    'font.family': ['PingFang SC', 'Hiragino Sans GB'], 'font.size': 9, 'axes.unicode_minus': False,
    'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8, 'axes.labelcolor': '#191919',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'xtick.labelcolor': '#191919', 'ytick.labelcolor': '#191919',
    'svg.fonttype': 'path', 'figure.dpi': 100,
})
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, GRID = '#191919', '#666666', '#e8e8e8'
d = json.load(open('report/report_data.json'))


def clean(ax, grid_axis='y'):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def hbar(ax, y, w, h, color, r=0.012):
    """horizontal bar with a rounded data end and a square end on the baseline"""
    ax.add_patch(FancyBboxPatch((0, y - h / 2), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=color, ec='none',
                                mutation_aspect=h / r / 4))
    ax.add_patch(Rectangle((0, y - h / 2), max(w - r * 2, 0), h, fc=color, ec='none'))


# figure: churn by simulator run
runs = d['runs']
fig, ax = plt.subplots(figsize=(6.4, 2.35))
ys = np.arange(len(runs))[::-1]
for yy, r in zip(ys, runs):
    hbar(ax, yy, r['train_churn'], 0.52, BLUE)
    ax.text(r['train_churn'] + 0.012, yy, f"{r['train_churn'] * 100:.1f}%", va='center', ha='left', color=INK, fontsize=9,
            bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'), zorder=5)
ax.set_yticks(ys)
ax.set_yticklabels([f"批次 {r['run']}\n训练 {r['train_users']:,} 人 · 测试 {r['test_users']:,} 人" for r in runs], fontsize=8.5)
tot = sum(r['train_churners'] for r in runs) / sum(r['train_users'] for r in runs)
ax.axvline(tot, color=INK2, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
ax.text(tot + 0.006, ys[0] + 0.55, f'全体 {tot * 100:.1f}%', color=INK2, fontsize=8, va='center')
ax.set_xlim(0, 0.75)
ax.set_ylim(-0.6, len(runs) - 0.25)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel('训练窗口（10-01 至 11-20）内退订的用户比例', color=INK2, fontsize=8.5)
clean(ax, 'x')
ax.spines['left'].set_visible(False)
fig.tight_layout()
fig.savefig('report/fig_runs.svg')
plt.close(fig)

# figure: predicted vs observed public scores under two metric hypotheses
mt = d['metric_table']['pi25_s3_w14']
obs = {'A': 0.69, 'B': 0.70, 'C': 0.723}
names = {'A': '第一版\n旧模型 · 前 50%', 'B': '第二版\n五模型融合 · 前 42%', 'C': '最终版\n含批次特征 · 前 38%'}
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for i, f in enumerate(['A', 'B', 'C']):
    ax.plot([i - 0.3, i + 0.3], [obs[f]] * 2, color=INK, linewidth=2, solid_capstyle='round', zorder=3)
    ax.text(i + 0.33, obs[f], '公榜 ' + {'A': '0.69', 'B': '0.70', 'C': '0.723'}[f], va='center', ha='left', fontsize=8, color=INK)
    for dx, key, col, mk in [(-0.12, 'bacc', BLUE, 'o'), (0.12, 'acc', ORANGE, 's')]:
        v = mt[f][key]
        ax.plot(i + dx, v, marker=mk, markersize=7, color=col, markeredgecolor='white', markeredgewidth=1.5, zorder=4,
                linestyle='none')
        ax.text(i + dx, v - 0.0065 if key == 'acc' or v < obs[f] else v + 0.0065, f'{v:.3f}', ha='center',
                va='top' if (key == 'acc' or v < obs[f]) else 'bottom', fontsize=7.5, color=INK2)
ax.plot([], [], color=INK, linewidth=2, label='公榜实际分数')
ax.plot([], [], marker='o', color=BLUE, linestyle='none', markersize=7, label='验证集预测：balanced accuracy')
ax.plot([], [], marker='s', color=ORANGE, linestyle='none', markersize=7, label='验证集预测：accuracy')
ax.legend(loc='upper left', frameon=False, fontsize=8, ncol=3, bbox_to_anchor=(0, 1.13), handlelength=1.6, columnspacing=1.4)
ax.set_xticks(range(3))
ax.set_xticklabels([names[f] for f in 'ABC'], fontsize=8.5)
ax.set_xlim(-0.55, 2.75)
ax.set_ylim(0.615, 0.74)
ax.set_ylabel('分数', color=INK2, fontsize=8.5)
clean(ax)
fig.tight_layout()
fig.savefig('report/fig_metric.svg')
plt.close(fig)

# figure: balanced accuracy against the share labelled 1 (pi = 0.25, 14-day labels)
qc = d['q_curve']
qs = np.array(qc['qs'])
lines = [('audit_blend_lr7_lgb3', '最终模型', BLUE, 0.38), ('base_r2blend', '第二版模型', ORANGE, 0.42),
         ('r5_skeptic_fileA', '第一版模型', AQUA, 0.50)]
fig, ax = plt.subplots(figsize=(6.4, 2.9))
keep = (qs >= 0.15) & (qs <= 0.65)
ends = []
for n, lab, col, q in lines:
    v = np.array(qc['curves'][n]['w14'])
    ax.plot(qs[keep], v[keep], color=col, linewidth=1.8, label=lab)
    j = int(np.argmin(np.abs(qs - q)))
    ax.plot(qs[j], v[j], marker='o', markersize=7.5, color=col, markeredgecolor='white', markeredgewidth=1.5, zorder=4)
    ends.append([v[keep][-1], lab])
# push the end labels apart (at least 0.0055 between neighbours)
ends.sort(key=lambda e: e[0])
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.0055)
for y, lab in ends:
    ax.text(0.656, y, lab, color=INK, fontsize=8, va='center', ha='left')
ax.legend(loc='lower left', frameon=False, fontsize=8, ncol=3, bbox_to_anchor=(0, 1.0), handlelength=1.6)
ax.set_xlim(0.15, 0.72)
ax.set_ylim(0.64, 0.722)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel('标为 1（流失）的用户比例 q', color=INK2, fontsize=8.5)
ax.set_ylabel('balanced accuracy', color=INK2, fontsize=8.5)
clean(ax)
fig.tight_layout()
fig.savefig('report/fig_qcurve.svg')
plt.close(fig)
print('saved report/fig_runs.svg, fig_metric.svg, fig_qcurve.svg')

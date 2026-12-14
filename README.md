# Churn Prediction 26-27

Kaggle 课程比赛 `churn-prediction-26-27` 的全部代码、笔记和报告。不含数据，也不含任何 `.parquet` / `.npy` / `.npz` 中间文件。

## 代码在哪

这个文件夹就是全部源码，是用 `make_handoff.py` 从 Yilin 电脑上的项目文件夹（`~/Desktop/Kaggle test/`）打包出来的。同样的内容也在公开的 GitHub 仓库：https://github.com/Gyturas/kaggle。改了代码，把改过的文件发回给 Yilin。

## 先看什么

1. `AGENTS.md`：整个项目的压缩版，十分钟读完。
2. `report_en/report.pdf`：英文课程报告（要交的那份）。
3. `report/流失预测方法说明.pdf`：中文方法说明，内容最全。
4. `NOTES.md`：长版笔记。最上面一节是最新结论；分隔线以下是第一、二轮的旧记录。

## 让 AI 读这个项目

| 用什么 AI | 给它什么 | 大小 |
|---|---|---|
| 能读文件夹的工具（Claude Code、Cursor、Codex 等） | 直接打开这个文件夹。它们会自动读 `AGENTS.md`（Claude Code 读 `CLAUDE.md`，里面引用了 `AGENTS.md`）。之后可以直接问"最终模型是什么""某个数字怎么来的"，它会自己去翻代码。 | — |
| 上下文较小的本地模型 | 只给 `AGENTS.md`：能回答做了什么、为什么、结果、代码在哪；回答不了具体某行代码。 | 约 13k tokens |
| 上下文较大的聊天 AI（网页或 App） | 上传单独发的 `churn_context_full.md`：它把 `AGENTS.md`、`NOTES.md`、主流程的全部源码和复现比对结果合成了一个文件。 | 约 76k tokens |

## 想自己跑

见 `AGENTS.md` 第 7 节。先从比赛页面下载 `train.parquet`、`test.parquet`、`example_submission.csv`，放到这个文件夹里，再运行：

```bash
uv sync
uv run python reproduce.py
```

完整运行约 1 小时 10 分钟，需要至少 4 GB 空闲磁盘。最后看三行 `RESULT`：都是 IDENTICAL 就说明复现成功。

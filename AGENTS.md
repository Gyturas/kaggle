# Churn Prediction 26-27：项目上下文

这份文件是整个比赛的压缩版，给组员和 AI 助手读。读完它就能回答：做了什么、为什么这么做、结果如何、代码在哪。

要看细节，有三个地方：
- `NOTES.md`：长版笔记。最上面一节是第三轮以后的结论，节内按时间顺序，英文报告在 §7。分隔线以下是第一、二轮的旧记录，其中对测试集和指标的推断已被更正。
- `report/流失预测方法说明.pdf`：中文方法说明，12 页，内容最全。
- `report_en/report.pdf`：英文课程报告，4 页，是要交的那份。

几份文件说法不一致时，以这份文件为准，其次是 `NOTES.md` 最上面一节。那一节写于 12-08，有几处已被中文报告更新：
- 批次 2 加人的期望收益：+0.0005 到 +0.001 → 0 到 +0.0015；
- 公榜波动：±0.012 → 标准差 0.014 到 0.018；
- 批次 2 在测试集里的流失比例：0.39 到 0.43 → 0.34 到 0.44（`predict6.py` 的注释也是旧值）；
- 它的验证分数按流失占 26% 算（0.715 / 0.697 / 0.699），这里按 25% 算（0.714 / 0.696 / 0.698）。

最后更新：2026-12-14。

## 0. 一分钟版本

- **比赛**：Kaggle 课程比赛 `churn-prediction-26-27`。数据是一个音乐 App 的事件日志（2018-10-01 到 11-20）。测试文件里有 2,904 个用户 id，每个要交一个 0/1 标签。评价指标官方没写。
- **核心认识**：测试用户到 11-20 都还在订阅，所以要预测的是"11-20 之后会不会退订"，是预测未来。常见做法（每个用户一行、标签 = 日志期内是否退订）在这里不对：它在自己的标签上 AUC 0.91，拿来预测未来只有 0.64；同样 30 个特征的截止日设计是 0.756（`report_en/numbers.json` 的 `variants.whole_log`，由 `make_numbers.py` 第 5 段算出）。
- **做法**：在训练期里设很多截止日 T，用 T 之前的日志算特征，标签是 T 之后 14 天内是否退订。逻辑回归为主，和树模型按排名融合。把分数最高的 38% 标成 1。
- **榜单**（比赛已结束，私榜已公布）：三次正式提交的公榜 / 私榜依次是 0.69148 / 0.66233、0.70084 / 0.65494、**0.72399** / 0.66173（以前写的 0.69、0.70、0.723 就是这三个公榜分数）。截止后补交的不含批次文件是 0.71446 / 0.65753，不计入排名。Kaggle 提交页每一行对应哪个文件，见第 4 节。
- **有两份"最终"文件，区别是用没用"批次"特征**：
  - `submission_final.csv`：公榜 0.72399、私榜 0.66173，1,133 人标 1。用了批次特征。批次来自原始数据里的行号列 `__index_level_0__`，是数据构造留下的痕迹，不是用户行为，在 Kaggle 的意义上属于利用泄漏。
  - `report_en/submission_top38.csv`：1,103 人标 1，不用批次。比赛截止后补交过（12-12）：公榜 0.71446、私榜 0.65753，不计入排名。
  - 两份有 184 个用户的标签不同。
- **英文课程报告写的是不用批次的模型。** Yilin 的要求是报告里不提行号列 `__index_level_0__`（批次的来源），所以报告只能写不含批次的模型，也就不写 0.723。改报告时的细则见第 5 节。
- **代码在哪**：源码在 Yilin 电脑上的 `~/Desktop/Kaggle test/` 文件夹里，这个文件夹本身不是 git 仓库。分享包是用 `make_handoff.py` 从这个文件夹打出来的压缩包（第 6 节末尾）；同样的内容 12-14 推到了公开的 GitHub 仓库 https://github.com/Gyturas/kaggle。
- **榜单和报告对不上**：三份正式提交都没手动勾选。按 Kaggle 的规则会自动选公榜最高的两份，也就是第三版和第二版（提交页右侧带黑条的两行），计入排名的是第三版的私榜 0.66173。英文报告的表 3 写前两次提交和 final 截止后补交的私榜分数（0.662、0.655、0.658），不写公榜（第 9 节）。

## 1. 数据

比赛页面：`https://www.kaggle.com/competitions/churn-prediction-26-27`（课程内部比赛，要登录并加入比赛才能看）。截止时间、每天的提交次数等规则看比赛页面，这里没有记录。

| 文件 | 内容 | 大小 | sha256 前 12 位 |
|---|---|---|---|
| `train.parquet` | 19,140 个用户，17,499,636 行事件。4,271 人（22%）在期内退订（出现 `Cancellation Confirmation` 页面）。 | 595,076,614 字节 | `ecbdeaa6dcdf` |
| `test.parquet` | 2,904 个用户 id，4,393,179 行。其中 2,903 个是真实用户（3,739,498 行，没有任何退订事件）；另一个 id `1261737` 不是真人，是所有未登录 / 访客的事件（653,681 行，约 16 万个会话；`sessionId` 在每个批次里重新编号，只数不同的 `sessionId` 是 13.4 万），预测值固定给 0。 | 141,567,568 字节 | `9ebed133b2b1` |
| `example_submission.csv` | 提交格式：`id`、`target`，共 2,904 行（包括 `1261737`）。`target` 必须是 0/1，交概率会报错。 | 29,050 字节 | `e0fa691e07f6` |

这三个文件不在分享包里。要从比赛页面下载（或 `kaggle competitions download -c churn-prediction-26-27`），放到项目根目录，可以用 `shasum -a 256` 核对。

每行事件的主要字段：`userId`、`time`、`page`（NextSong、Thumbs Up、Thumbs Down、Roll Advert、Downgrade、Settings……）、`level`（paid / free）、`sessionId`、`auth`，以及行号列 `__index_level_0__`。

清洗（`feats.py` 的 `load`）：只保留 `auth == 'Logged In'` 的行（这样就去掉了伪用户），去掉 `Cancel` 和 `Cancellation Confirmation` 两个页面；退订时间取 `Cancellation Confirmation` 的时间。再按"用户 × 天"和"会话"聚合，会话在零点切开，使零点的截止日对训练和测试切法一样。

## 2. 时间线

日期来自文件修改时间和 `NOTES.md`。"第 N 轮"是工作阶段，"第 N 版"是公榜提交，两者不一一对应。

| 日期 | 阶段 | 做了什么 | 结果 |
|---|---|---|---|
| 11-30 | 第一轮 | 截止日设计；只用"截止日后 7 天内有活动"的用户训练（S2）；两类混合模型的类型特征；LR + LightGBM + CatBoost 融合（`predict2.py`）。 | 模型 A |
| 12-08 上午 | — | 模型 A 的前 50% 交上公榜（第一版）。在它之前有一次上传失败（提交页最下面的 Error，没有分数）。 | 公榜 **0.69148**，私榜 0.66233 |
| 12-08 上午 | 第二轮 | 改用全部未退订用户训练（56 万行）；5 个模型按排名融合；前 42% 标 1（`predict4.py`，第二版）。 | 公榜 **0.70084**，私榜 0.65494 |
| 12-08 中午 | 第三轮 | 四个方向的实验：时间特征、行为特征、潜在类型、模型。只有 4 类潜在类型小幅有效。 | 验证 AUC +0.004 |
| 12-08 中午 | 第四轮 | 审查中发现"批次"（行号）特征，多个审稿脚本复核。 | 验证 AUC 0.760 → 0.785 |
| 12-08 下午 | 第五轮 | 重新推断测试集构成和指标；定下前 38%；批次 2 多标 30 人（`predict6.py`，第三版）。 | 公榜 **0.72399**，私榜 0.66173 |
| 12-08 晚 | — | 中文方法说明 PDF；一键复现脚本 `reproduce.py`，从原始数据完整跑通。 | 三个文件重建后标签完全一致 |
| 12-09 | — | 审查"有没有用截止日之后的数据"。 | 逐条样本没有；验证水平偏高约 0.015 AUC |
| 12-11 到 12-12 | — | 英文课程报告（不含批次）；从原始数据重算报告里的数字（第 7 节）。 | `report_en/report.pdf` |
| 12-12 | — | 比赛结束，私榜公布；截止后补交 `report_en/submission_top38.csv`（不计入排名）。 | 公榜 0.71446，私榜 0.65753 |
| 12-12 晚 | — | Xiaoyu 改写英文报告；按审查意见改了 12 处，再按 Yilin 的要求删掉全部公榜分数，表 3 只留私榜，final 那行填上截止后补交的 0.658。改写前的版本在 `dist/report_before_xiaoyu/`。 | `report_en/report.pdf` |
| 12-14 | — | 把分享包的内容（不含数据）推到公开的 GitHub 仓库 Gyturas/kaggle。 | https://github.com/Gyturas/kaggle |

## 3. 关键结论

### 3.1 训练样本：截止日设计
- 对每个截止日 T：取 T 时仍在订阅的用户，用 T 之前的事件算特征，标签 = T 之后 W 天内是否退订。测试用户用 T = 11-20 做同样的处理。
- `build2.py` 生成 `train_feats_s1.parquet`：37 个截止日（10-08 到 11-13，每天一个），559,668 行。标签列 `y7` / `y14` / `y21` / `y28`；`a7` / `a14` 表示之后 7 / 14 天内是否有活动（只用于评估，不是特征）。
- 14 天标签只在截止日不晚于 11-06 时完整，所以主逻辑回归用 30 个截止日（452,785 行，7.2% 为正）。
- **标签窗口一览**：
  - 主逻辑回归用 14 天标签（`y14`）。
  - 第二轮的 5 个模型用 7 天标签（`y7`），覆盖全部 37 个截止日。
  - 含批次的 LightGBM 用 `ym14`：14 天标签，但窗口在 11-20 处截断，覆盖全部 37 个截止日。
  - 测试标签的真实窗口不知道。从行号缺口推出约 11 天（3.5）。按 11 天标签重新训练没有提升。

### 3.2 特征
- 特征个数有几个说法，要分清：
  - 328：特征排序（`scratch/feat_rank_s1.json`）是在 328 列上做的。
  - 333：后来 `feats.py` 加了 5 个"逾期"列，衡量用户比平时习惯"逾期"多少：`overdue_med`、`overdue_mean`（距上次活动的时间 ÷ 会话间隔的中位数 / 均值）、`missed_sess`（按平时频率这段时间应有的会话数）、`rate_ratio_7`、`rate_ratio_14`（最近 7 / 14 天的会话数 ÷ 平时的会话率）。现在 `train_feats_s1.parquet` 有 333 个数值特征列。
  - 336：再算上 `state`、`plat`、`browser` 三个类别列（模型不用）。
- 按 LightGBM 增益排序后，逻辑回归取前 30，LightGBM 取前 60。前 30 个分五组：

| 组 | 例子 | 说明 |
|---|---|---|
| 活跃度（7 个） | `sess_per_day`、`active_frac`、`s_gap_mean` | 每天会话数、活跃天数占比、会话间隔、会话长度 |
| 付费状态（1 个） | `paid` | 截止日时是付费还是免费。付费用户 14 天内退订 9.2%，免费 5.3% |
| 页面频率（10 个） | `oe_ad`、`z_down`、`oep_up` | 主要是各页面的"观测 / 期望"比和 z 分数，期望按付费 / 免费播放的歌曲数算；另有最近 28 天的踩数 `down_28` 和每首歌的踩率 `r_down_all` |
| 退订触发率（6 个） | `hz_all`、`hz_28`、`risk_28` | 退订前的最后一页总是 Downgrade、Roll Advert、Settings、Thumbs Down 之一。统计这些页面的访问次数，并按"访问后退订的概率"加权（常数写死在 `feats.py` 里，是在全部训练数据上量的） |
| 潜在类型（6 个） | `pp_adh`、`llr_happy`、`pp_angry` | 三个两类泊松混合模型（广告多 adh、爱点赞 happy、爱点踩 angry）的后验概率和对数几率 |

另外还有 4 类潜在类型模型（`l4`）的 9 个特征，加在这 30 个之后：
- 模型：一个按付费 / 免费拆分的 4 类泊松混合，无监督，在全部训练用户上用 EM 拟合（`r3_latent_build2.py`、`r3_latent_jm.py`）。试过 3、4、5、6、8 类（没试 7 类），4 类的验证 AUC 最好。
- 四类：

| 类 | 英文报告里的名字 | 特征 | 占比 | 14 天退订率 |
|---|---|---|---|---|
| 0 | Ordinary（普通） | —（基准类） | 76% | 5.6% |
| 1 | Satisfied（满意） | `pp_l4_1`、`llr_l4_1` | 11% | 2.1% |
| 2 | Dissatisfied（不满） | `pp_l4_2`、`llr_l4_2` | 8% | 11.9% |
| 3 | Advert-heavy（广告多） | `pp_l4_3`、`llr_l4_3` | 5% | 23.4% |

  - 占比和 14 天退订率按 7 个验证截止日（10-31 到 11-06）上全部未退订用户的行算（108,386 行），每行归到后验概率最大的类（`make_numbers.py` 第 6 段，`numbers.json` 的 `types`，与英文报告表 2 同口径）。它不是模型的类权重：`scratch/s3/latent_l4_params.json` 里的 `pi` 是 67% / 12% / 11% / 10%。
  - 另外 3 个特征是 `pp_l4xp_1..3`（类概率 × 付费）。
  - NOTES 里第一轮说的 happy / angry / ad-heavy（12% / 9% / 11%）是上面那三个两类混合，不是这四类。

### 3.3 模型
- **不含批次的最终模型**（英文报告描述的）：`0.5 × latent_lr30_l4x + 0.5 × base_r2blend`，按排名平均，前 38% 标 1。
  - `latent_lr30_l4x`：L2 逻辑回归（C = 0.01），前 30 个特征加 9 个 `l4` 特征，`y14`，30 个截止日。
  - `base_r2blend`：第二轮的 5 个模型按排名加权，都用 `y7`、37 个截止日。LR 前 20（权重 0.2）、样条 LR 前 30（0.3）、LightGBM 全部特征（0.2）、LightGBM 31 叶（0.15）、CatBoost 前 60（0.15）。
- **含批次的最终模型**（公榜 0.723）：`audit_blend_lr7_lgb3` = `0.7 × audit_lr30_l4chxp + 0.3 × audit_lgb60_chunk`，再加 3.7 的那一步。
  - `audit_lr30_l4chxp`：上面的逻辑回归，再加 3 个批次哑变量和 3 个"批次 × 付费"。`y14`，30 个截止日。
  - `audit_lgb60_chunk`：LightGBM 300 轮，前 60 个特征加批次。`ym14`，37 个截止日。
- 逻辑回归的预处理（`s3kit.prep_lr`）：计数和比率做带符号的对数变换，概率 / 对数几率 / z 分数不做对数变换、只截断到 ±30；缺失值用训练集中位数填；标准化；截断到 ±5。
- 逻辑回归不比树模型差，说明信号基本是平滑、可加的。

### 3.4 验证口径
- 按用户分 5 折（`userId % 5`），同一个用户不同截止日的行不会跨折。
- 只在 7 个截止日（10-31 到 11-06）上打分，取平均。
- **人群**：
  - **S3**：14 天内退订的用户，加上没退订但 14 天内仍有活动的用户。主要看 S3。
  - **S1**：截止日时全部未退订的用户。
  - **S2**（只出现在第一轮和文件名里）：截止日后 7 天内有活动的用户。
- **指标**：
  - AUC。
  - balanced accuracy =（流失类召回率 + 非流失类召回率）/ 2。每个截止日先把流失用户的权重调到占 25%，在加权后的人群里把分数最高的 38% 标成 1（权重只决定这条线画在哪），再对 7 个截止日取平均（`make_numbers.py` 的 `one_cut` / `bacc`）。
- 自助法（按用户抽样）：balanced accuracy 的标准差约 0.006，两个模型之差的标准差约 0.001 到 0.003。相差千分之一二的结果不要当成有区别。
- **分数记在哪**：
  - `scratch/s3/results.tsv`：每个模型的 `auc_s3`、`auc_s1`、`acc_s3_35/40/45` 和这三个的平均 `acc_s3`。这几个 accuracy 是第三轮的口径：流失占比 = 标注比例 = 0.35 / 0.40 / 0.45 时的普通 accuracy，不是 balanced accuracy。
    - 约一半的行还有 `blend_auc_s3`、`blend_acc_s3`：这是该模型和 `base_r2blend` 按排名各半融合后的分数，不是模型自己的分数（grep `auc_s3=` 会一起匹配到）。少数行另有 `auc_s3_tw`、`late_s3` 等字段。
    - 每个字段都写成"名字=值"，文件没有表头，同名的行以最后一行为准。
    - 不含批次的最终融合没有单独一行；它的 AUC 0.7609 是 `audit_lr30_l4` 那一行的 `blend_auc_s3`。
  - balanced accuracy（流失占 25%、前 38%）在两处：
    - `report/report_data.json` 的 `steps`（键 `bacc38_w14`；`bacc38_w11` 是 11 天标签的）。9 个模型：含批次的 4 个只在这里有；另外 5 个不含批次，数字与下一处相同。
    - `report_en/numbers.json` 的 `models`（键 `bacc38`）：`v1` = `r5_skeptic_fileA`，`lr30` = `latent_lr30_base`（和 `audit_lr30_base` 排名完全相同），`lr30_latent` = `latent_lr30_l4x`（就是 `audit_lr30_l4`），`ens5` = `base_r2blend`，`final` = 不含批次的最终融合。`variants`、`ens_parts` 里还有别的变体。
  - balanced accuracy 的计算函数不在 `s3kit.py` 里，在 `report_en/make_numbers.py` 和 `report/make_data.py` 里。

### 3.5 测试集怎么抽的、用什么指标（都是推断）
- 测试集不是订阅用户的随机样本：之后不再活跃的用户不在测试集里。
- 指标基本是 **balanced accuracy**。
  - balanced accuracy 下，前两次提交的验证预测几乎不随流失占比变化：流失占 10% 到 40% 时，分别是 0.67–0.69 和 0.69–0.70，都和公榜的 0.69、0.70 对得上。
  - 换成普通 accuracy，第一次提交的预测是：流失占 25% 时 0.64，35% 时 0.67，要到 40% 以上才有 0.69。所以排除 accuracy 靠的是"流失占比不超过约 35%"这个推断，单看公榜分数定不了指标。
  - 这些吻合有一部分是巧合：验证的 balanced accuracy 本身偏高约 0.01，AUC 偏高约 0.015（3.8）。
- 流失用户在测试集里占多少，有两种估法：
  - **用批次分格的拟合**（`scratch/r5_cellfit.py`）：约 26%。11-20 之后约 11 天内退订的用户几乎全在测试集，仍活跃的用户约抽 16%。这里的"11 天"是从行号缺口推出来的：组织方删掉的 11-20 之后的行数，在批次 0、1、2 里约等于 10.6、9.8、10.7 天的量（批次 3 之后删了多少测不出来）。
  - **只用行为数据**（`report_en/make_numbers.py` 第 2 段，结果在 `numbers.json` 的 `makeup`）：定不下来。
    - 做法：把 11-20 仍在订阅的 17,772 人按"付费 × 最近 W 天事件数"分 10 格；用 11-20 前 W 天的数据估每格的退订率和"之后仍活跃"的比例；再把测试集每格的人数拟合成三类人的混合（W 天内会退订的、仍活跃的、不再活跃的），每类一个抽样率。
    - 两种 W 下，不再活跃的人抽样率都约为 0。
    - W = 14：退订者要几乎全部进测试集（抽样率约 1，χ² = 18；按仍活跃者的比例抽则 χ² = 65），流失占比约 34%。
    - W = 7：退订者按和仍活跃者同样的比例抽就拟合得一样好（χ² = 17），流失占比 3% 到 4%（假设退订者全部进测试集则是 17%，但 χ² 变差到 22）。
    - W 从行为数据看不出来，所以范围约 4% 到 35%，工作值取 25%。
- 标注比例对流失占比不太敏感（3.7），所以这个不确定性影响不大。

### 3.6 批次特征：最大的提升，也是最敏感的一点
- `__index_level_0__` 是组织方完整事件表的行号。按行号可以把用户分成 4 段，每段的时间都从 10-01 到 11-20，说明数据是 4 次独立模拟拼起来的，每个用户只属于其中一次。
- 代码里叫 `chunk`，笔记里叫"批次"，英文叫 run 或 block。**编号从 0 开始**：

| 批次（chunk） | 起始行号 | 训练用户 | 训练期流失率 | 测试用户 | 标 1：含批次，加人前 / 最终文件 | 标 1：不含批次的文件 |
|---|---|---|---|---|---|---|
| 0 | 0 | 12,737 | 16.3% | 2,077 | 651 / 651 | 714 |
| 1 | 19,878,692 | 2,074 | 65.0% | 243 | 243 / 243 | 202 |
| 2 | 21,111,305 | 2,143 | 33.5% | 300 | 195 / 225 | 170 |
| 3 | 22,859,862 | 2,186 | 6.1% | 283 | 14 / 14 | 17 |

- 主逻辑回归 `latent_lr30_l4x` 加上 3 个批次哑变量和 3 个"批次 × 付费"，得到 `audit_lr30_l4chxp`：
  - 验证 AUC 0.7605 → 0.7848（+0.0243，按用户自助法 95% 区间 [+0.018, +0.031]）；balanced accuracy 0.695 → 0.712（没算区间）。7 个截止日、5 折全部提升。
  - 只加哑变量（`audit_lr30_l4ch`）是 0.7842。
  - 只用截止日不晚于 10-16 的行训练（标签窗口在验证期之前结束），仍是 0.7581 → 0.7835（`report/time_check.json`）。
  - 区间的日志没存。在有 `scratch/s3/*.npy` 的目录里运行 `PYTHONPATH=. uv run python r4_audit_boot.py audit_lr30_l4chxp:audit_lr30_l4` 可以重算（约 40 秒），12-12 重跑得到 [+0.0175, +0.0312]。
- 3.2 里的潜在类型其实就是在用行为猜批次。所以不含批次时，潜在类型是贡献最大的一组特征（去掉全部 15 个，AUC 0.760 → 0.742）；含批次时，它几乎不再有用。
- 批次文件 `scratch/s4/audit_user_chunk.parquet` 由 `r4_audit_chunks.py` 生成。它不在分享包里。各批次的人数和流失率见 `report/report_data.json` 的 `runs`；标注数见 `report/checks.json` 的 `final_by_run`（含批次的最终文件）和 `fallback_by_run`（不含批次的文件）；加人前的数可以从 `scratch/r5_before_run2_tweak.csv` 数出来。
- **注意**：测试文件里也带着行号这一列，用它不算用了外部数据。但它是数据构造的痕迹，不是用户行为。课程规则是否允许，没有确认。

### 3.7 标注比例
- 把分数最高的 38% 标成 1（1,103 人）。
  - 第二版用 42%，是当时以为指标是 accuracy、流失占 40%。
  - 38% 是 12-08 改用 balanced accuracy 后为含批次的模型定的。流失占 25% 时，它的最优约 0.35（14 天标签）或 0.37（11 天标签，或按批次重新加权），38% 只低约 0.002；对验证用户自助抽样，最优比例的平均值是 0.383（中文报告第 7 节）。
  - 不含批次的文件沿用了 38%。按英文报告的数字，它在流失占 25% 时最优正好是 38%（`numbers.json` 的 `best_share`）。
  - 流失占比从 15% 到 35% 时，38% 离最优最多差 0.003；只有 4% 时差 0.008。
- 含批次的最终文件多做了一步：批次 2（第三段，训练期流失率 33.5%，测试 300 人）从按前 38% 的 195 人改为标前 75%，即 225 人，多出 30 人，合计 1,133 人。
  - 这一步的期望收益约 0 到 +0.0015，在不同假设下起正作用的概率只有 50% 到 70%（中文报告第 7 节；NOTES 里的旧估计是 +0.0005 到 +0.001）。
  - 如果公榜占测试集的 30% 到 50%，单次公榜分数的抽样标准差约 0.014 到 0.018（中文报告第 8 节；NOTES 里的旧估计是 ±0.012）。
  - **不要把它当成可测量的提升来讲。**
- 含批次的文件事先预计公榜约 0.71，实际 0.723 高于预期。不要把 0.70 → 0.723 全部当成模型的提升。

### 3.8 审查过的问题
- **有没有用截止日之后的数据**（12-09）：
  - **逐条样本：没有。** 抽查了 10-15、11-01、11-13 三个截止日：把原始日志截断在截止日重算，特征完全一致。
  - **全局常数：影响约为 0。** 几个在整个训练期上估的常数（触发率、基准率、混合模型）改成只用截止日前的数据，特征排序改成按折去掉验证用户重排，AUC 变化都不超过 0.0004。
  - **标注比例用到了 11-20 之后的汇总信息**，但没有任何单个用户的信息：
    - 公榜分数用来定指标；
    - 测试集构成用来估各批次的流失占比；
    - 行号缺口推出约 11 天的窗口；
    - 外部数字"完整数据共 5,003 次退订"没有找到出处。
    - 批次 2 的 75% 依赖后三项（`scratch/r5_blockq.py` 的"hazard × 732"用了 732 = 5,003 − 4,271）。
  - **复查范围**：这次审查的脚本和日志没有留在项目里，只有结论（`NOTES.md` 最上面一节的第 6 小节）。能重跑的相关检查有三项，前两项是不含批次的版本：
    - `report_en/nested_rank/make_rank.py`（按折重排特征排序，每折约 8 分钟），评估在 `make_numbers.py` 第 4 段：0.7605 → 0.7605（审查里含批次的是 0.7848 → 0.7852）。
    - `make_numbers.py` 第 7 段（把测试用户加回验证集，30 个特征的 LR：0.756 → 0.741）。它用到前几段的变量，只能整个脚本一起跑（约 4 分钟）。
    - `report/time_check.py`（`reproduce.py --with-report` 第 23 步的一部分）：只用截止日不晚于 10-16 的行训练，含批次的 LR 是 0.7835，与 NOTES 第 6 小节"严格只用过去训练"的数相同。
- **验证分数偏高**：组织方按 11-20 之后的结局划分训练 / 测试。11-20 之后很快退订的用户几乎都在测试集里，所以训练集里 11-20 仍在订阅的用户都是之后没退订的人。
  - 测试用户直到 11-20 都在订阅，所以在验证截止日（不晚于 11-06，14 天窗口在 11-20 前结束），他们的标签确定是 0。
  - 把他们中之后仍活跃的人按截止日算出特征，作为负样本加回验证集：30 个特征的逻辑回归 AUC 从 0.756 降到 0.741，balanced accuracy 从 0.693 降到 0.679。含批次的融合：AUC 0.7848 → 0.7701，balanced accuracy 0.7132 → 0.7040（这两个数只在 NOTES 第 6 小节，脚本没留）。
  - 模型之间的比较基本不受影响。
- **复现**（12-08）：从原始数据重跑，下面三个文件的标签与保存的完全相同：
  - `submission_final.csv`（1,133 人）；
  - `scratch/r5_fallback_no_run_feature_q38.csv`（1,103 人，内容同 `report_en/submission_top38.csv`）；
  - `old_submissions/submission_final_v2_top42_r2blend.csv`（1,219 人）。
  - 第一版（公榜 0.69）的文件不重建：它依赖保存下来的 `scratch/feat_rank.json` 和 `old_submissions/submission_raw.csv`，没有脚本能重新生成它们。
  - 比对结果和每一步的日志在 `repro_evidence/`。12-12 又在重跑的目录里重算了英文报告的全部数字，与报告用的完全一致（`repro_evidence/logs/en_*.log`）。

## 4. 文件和分数对照

**Kaggle 提交页逐行对应**（页面从新到旧排；私榜 Private 一列在公榜 Public 前面，别看反了）：

| 提交页从上往下 | 本地文件 | 是哪一份 | 标 1 人数 | 私榜 Private | 公榜 Public | 计入排名 |
|---|---|---|---|---|---|---|
| 1. `submission_top38.csv`，after deadline（12-12） | `report_en/submission_top38.csv` | 不含批次的最终融合（英文报告的 final） | 1,103 | 0.65753 | 0.71446 | 否（截止后补交） |
| 2. `submission.csv`（12-08 下午） | `submission_final.csv`（`predict6.py`） | 第三版，含批次 | 1,133 | 0.66173 | 0.72399 | 是（自动选中，计入的就是这份） |
| 3. `submission.csv`（12-08 上午） | `old_submissions/submission_final_v2_top42_r2blend.csv`（`predict4.py 0.42`） | 第二版，五模型集成 `base_r2blend` | 1,219 | 0.65494 | 0.70084 | 自动选中，但私榜低于第 2 行 |
| 4. `submission.csv`（12-08 上午） | `old_submissions/submission_final_v1_top50_s2model.csv`（上传时叫 `submission_top50.csv`，内容相同） | 第一版，模型 A | 1,452 | 0.66233 | 0.69148 | 否 |
| 5. `submission.csv`，Error | 不知道 | 上传失败，没有分数 | — | — | — | — |

- 对应的依据：每次提交时记下的公榜分数（0.69 / 0.70 / 0.723）和提交先后；本地文件的修改时间是 12-08 09:03（第一版）、11:42（第二版）、15:01（第三版）。
- "计入排名"是推断：三份都没手动勾选，按 Kaggle 的规则会自动选公榜最高的两份，提交页右侧带黑条的正是第 2、3 行；排名取其中私榜较高的 0.66173。
- 私榜上四份只差 0.007（0.655 到 0.662），公榜却差 0.033。私榜第一是第一版，这个差距在噪声范围内，粗算约等于多猜对 5 到 8 个流失用户，不说明第一版更好。

**各模型的验证分数和提交**：验证列是 S3 人群、7 个截止日的平均；balanced accuracy 按流失占 25%、前 38% 标 1 算。

| 模型（`scratch/s3/` 里的名字） | 含批次 | 验证 AUC | 验证 bal. acc. | 提交文件 | 公榜 | 私榜 |
|---|---|---|---|---|---|---|
| 第一版：模型 A `r5_skeptic_fileA`（第一轮的 LR 前 25 × 0.7 + LightGBM 前 30 × 0.1 + CatBoost 前 60 × 0.2，在 S2 上训练，`y7`；第五轮按原方法重建了它的折外分数） | 否 | 0.757 | 0.695 | `old_submissions/submission_final_v1_top50_s2model.csv`（前 50%，1,452 人） | 0.69148 | 0.66233 |
| 第二版：`base_r2blend` | 否 | 0.759 | 0.698 | `old_submissions/submission_final_v2_top42_r2blend.csv`（前 42%，1,219 人） | 0.70084 | 0.65494 |
| LR 前 30 `latent_lr30_base` | 否 | 0.756 | 0.693 | — | — | — |
| LR 前 30 + l4 `latent_lr30_l4x` | 否 | 0.760 | 0.695 | — | — | — |
| 不含批次的最终融合（没有单独存成模型；分数在 `numbers.json` 的 `models.final`） | 否 | 0.761 | 0.698 | `report_en/submission_top38.csv`（1,103 人） | 截止后补交：0.71446 | 0.65753 |
| LR + 批次 `audit_lr30_l4chxp` | 是 | 0.785 | 0.712 | — | — | — |
| LightGBM + 批次 `audit_lgb60_chunk` | 是 | 0.780 | 0.713 | — | — | — |
| 含批次的最终融合 `audit_blend_lr7_lgb3` | 是 | 0.785 | 0.714 | `submission_final.csv`（1,133 人） | **0.72399** | 0.66173 |

- 前两次提交按当时的比例（前 50%、前 42%）算，验证 balanced accuracy 是 0.685 和 0.696；第三版按它自己的标注（前 38% 加批次 2 的 30 人）算是 0.714，补交的那份（前 38%）是 0.698。
- 代码和笔记里的"文件 A / B / C"就是第一、二、三版。

## 5. 两份报告，以及英文报告的规则

| 报告 | 位置 | 写的是哪个模型 | 提不提批次 |
|---|---|---|---|
| 中文方法说明（12 页） | `report/流失预测方法说明.pdf`，正文 `report/report.html` | 含批次的最终模型（公榜 0.723） | 提，并有"数据泄漏声明" |
| 英文课程报告（4 页，要交的；作者 Xiaoyu ZHAO、Yilin ZHOU） | `report_en/report.pdf`，正文 `report_en/report.tex`；可单独编译的一份在 `dist/report_latex/`（由 `make_handoff.py` 生成） | 不含批次的最终模型 | 不提 |

**英文报告现在的结构**：
1. 问题与数据：表 1 是两份文件的描述性统计；清洗段说明 2,904 个 id 里有一个是伪用户、为什么预测的是未来。
2. 方法：截止日、特征、表 2 四类用户、模型、验证、怎样从分数到标签（测试集构成、指标、标注比例、图 1）。
3. 结果：表 3 是各模型的验证分数，以及前两次提交和 final 截止后补交（标 late）的私榜分数（不写公榜分数），表 4 是特征分组消融；还有"什么起了作用""什么没用""各次提交""局限"四段。

**规则**：
- **不提行号列 `__index_level_0__`。** 这是 Yilin 对报告的要求，下面是据此定的细则：
  - 全文不能出现行号、`__index_level_0__`、批次 / run、模拟、泄漏、索引缺口、"11 天窗口"、0.723 / 0.72399、0.66173、1,133 人；也不要用 "clean submissions" 这类暗示另有一次提交的说法。
  - 可以说明测试文件里有一个伪用户（未登录和访客的流量），标 0，但不必写出它的编号。
  - 报告不写公榜分数（Yilin 12-12 嫌乱，要求删掉）；表 3 写前两次提交的私榜分数 0.662、0.655，和 final 截止后补交的 0.658（标 late，表注写明截止后交、不计排名）。第三版用了批次，它的任何分数都不写进报告（Yilin 12-12 想不加说明地放进表 3，没有照做，最后决定不加）。
- **报告里的数字从脚本来，不要手填。** 来源是 `report_en/make_numbers.py`（它不读行号列）。改数字的流程：改脚本，重跑（第 7 节），对照 `report_en/numbers.json` 改 `report.tex`，再编译。例外：
  - 风险页权重 2.1% / 0.4% 来自 `feats.py` 的 `hz` 常数；
  - 表 2 的类别倍数来自 `scratch/s3/latent_l4_params.json`；
  - "4 类比 3、5、6、8 类好"来自 `scratch/s3/results.tsv`；
  - 公榜分数来自比赛页面；
  - 方法参数（约 330 个特征、37 个截止日、融合权重、C、前 20 / 30 / 60、截止日日期）是按代码手写的。
- **篇幅**：课程要求 4 页以内。现在是 4 页（页边距 2.2 cm），最后一页还剩约 6 行。

## 6. 代码地图

### 主流程

表里前 12 行由 `reproduce.py` 按 `--list` 的顺序运行；"中文报告"一行只在加 `--with-report` 时运行；"英文报告"一行不在 `reproduce.py` 里（第 7 节）。

| 步骤 | 脚本 | 主要输出 |
|---|---|---|
| 缓存 | `scratch/make_cache.py` | `scratch/cache_*.parquet`（按用户-天、按会话聚合） |
| 特征 | `build2.py`、`build.py`（都调用 `feats.py`） | `train_feats_s1.parquet`、`test_feats.parquet` |
| 批次 | `r4_audit_chunks.py` | `scratch/s4/audit_user_chunk.parquet` |
| 第二轮模型 | `run_v1cols.py cv2.py`、`run_v1cols.py cv3.py`、`cv4.py`、`cv5.py`、`cv6.py` | `scratch/feat_rank_s1.json`、`scratch/oof*.npy` |
| 第二版提交 | `predict4.py 0.42` | `scratch/final_scores.csv`；它写的 `submission_final.csv` 被 `reproduce.py` 移到 `old_submissions/submission_final_v2_top42_r2blend.csv` |
| 第二轮融合分数 | `save_base_r2blend.py` | `scratch/s3/base_r2blend_*.npy` |
| 潜在类型 | `r3_latent_build.py`，`r3_latent_build2.py`，再 `r3_latent_build2.py l4,l3,l5,l6,l8 latent3`，`r3_latent_merge.py`，`r3_latent_jm.py` | `scratch/s3/latent_feats_*.parquet`、`latent4_feats_*.parquet` |
| 逻辑回归 | `r3_latent_lr.py l4x 0.01 30` | `scratch/s3/latent_lr30_l4x_*.npy` |
| LightGBM 的数据缓存 | `r3_models_cache.py` | `scratch/s3/models_X.npy` 等 |
| 含批次的逻辑回归 | `r4_audit_lr.py base,l4,ch,l4ch,l4chxp` | `scratch/s3/audit_lr30_*_*.npy` |
| 含批次的 LightGBM 和融合 | `r4_audit_lgb.py 60`、`r4_audit_blend.py audit_blend_lr7_lgb3` | `scratch/s3/audit_lgb60_chunk_*.npy`、`audit_blend_lr7_lgb3_*.npy` |
| 两份最终文件 | `predict5.py 0.38 latent_lr30_l4x:0.5 base_r2blend:0.5`，`predict6.py` | `predict5.py` 写的 `submission_final.csv` 被移到 `scratch/r5_fallback_no_run_feature_q38.csv`（`report_en/submission_top38.csv` 是它的手动拷贝）；`predict6.py` 写最终的 `submission_final.csv` |
| 中文报告 | `r5_s3m_labels.py`、`r5_skeptic_oofA.py`、`r5_skeptic_saveA.py`、`report/*.py`、`report/make_pdf.sh` | `report/` 下的 JSON、图和 PDF |
| 英文报告 | `r3_latent_lr.py base 0.01 30`、`report_en/make_numbers.py`、`report_en/make_curve.py`，然后 `pdflatex report.tex` 两遍 | `scratch/s3/latent_lr30_base_*.npy`、`report_en/numbers.json`、`curve.dat`、`report.pdf` |

模型输出的格式：
- 第三轮起的模型都用 `s3kit.save` 保存，输出是一对文件：`scratch/s3/<名字>_oof.npy`（训练行的折外分数，30 个截止日、452,785 行）和 `<名字>_te.npy`（测试用户的分数）。
- 第二轮的 `cv2.py` 到 `cv6.py` 不一样：它们只写 `scratch/oof*.npy`（37 个截止日、559,668 行），要和上面对齐先用 `s3kit.old_oof` 截到前 30 个截止日。这 5 个模型的测试分数是 `predict4.py` 重训后写进 `scratch/final_scores.csv` 的 `lr` / `spline` / `lgb` / `lgb31` / `cat` 列（对应关系见 `save_base_r2blend.py` 的 `PARTS`）。

### 公共模块
- `feats.py`：读日志、清洗、按天聚合、按截止日算特征、两类混合模型。
- `s3kit.py`：第三轮起共用的验证框架（读数据、分折、S3 / S1 人群、AUC、第三轮口径的 accuracy、保存分数）。
- `r3_models_common.py`：LightGBM 实验共用的数据和参数。

### 实验脚本（按前缀）
根目录有两百多个脚本，大部分是各轮的实验和审稿，不在主流程里。注释里说的 "agent"（如 audit agent、mix agent）是第三到五轮并行做实验或审稿的 AI 子代理，名字对应脚本前缀。

| 脚本 | 个数 | 内容 |
|---|---|---|
| `cv.py`、`tune.py`、`lr_tune.py`、`oof.py`、`blend.py`、`exp.py`、`train_lgb.py`、`predict.py`、`predict2.py` | 9 | 第一轮的验证、调参和提交 |
| `predict3.py`、`mix2.py`、`share.py` | 3 | 第二轮的提交尝试、测试集构成估计、比例选择 |
| `r3_ftime_*`、`r3_fbeh_*` | 6、8 | 第三轮：时间特征、行为特征 |
| `r3_latent_*` | 8 | 第三轮：潜在类型（主流程在用） |
| `r3_models_*` | 14 | 第三轮：模型对比（LR 网格、样条、LightGBM、MLP、融合搜索） |
| `r3_design_*`、`r3_review_*` | 5、4 | 第三轮：测试集设计分析、审稿 |
| `r4_audit_*` | 21 | 第四轮：审查，发现批次；含批次的 LR / LightGBM / 融合（主流程在用） |
| `r4_mix_*`、`r4_shift_*`、`r4_ens_*` | 20、14、8 | 第四轮：混合模型、分布偏移、更大的融合 |
| `r4_review_*` | 34 | 第四轮：审稿脚本 |
| `r5_skeptic_*`、`r5_s3m_*` | 21、7 | 第五轮：复核测试集推断（"挑刺"）；按 11 天窗口重新建模 |
| `r5b_stat_*`、`r5b_comp_*` | 9、7 | 第五轮：批次 2 调比例的两路独立检查 |
| `scratch/r5_*.py` | 9 | 第五轮主线：测试集构成（`r5_cellfit.py`）、指标（`r5_metric.py`）、比例（`r5_pickq.py`）、按批次调比例（`r5_block*.py`） |
| `scratch/blend7.py`、`design_check.py`、`mix3.py`、`s3_quick.py` | 4 | 第二、三轮的零散检查 |
| `report_en/nested_rank/make_rank.py` | 1 | 按折重排特征排序（12-09 审查） |
| `make_handoff.py`、`reproduce.py` | 2 | 打分享包；一键重跑 |

另外要注意：
- 有 5 个文件写死了原作者机器上的路径，换机器不能直接跑，它们都不在主流程里：
  - 4 个审稿脚本：`r4_review_audit_chunk.py`、`r4_review_mix_classmix.py`、`r4_review_mix_late.py`、`r4_review_mix_period.py`；
  - `scratch/s4/ens_queue.sh`，第四轮排队跑模型用的，不要运行。
- `scratch/` 下的日志和 `scratch/s3/design_summary.md` 记的是各轮当时的结论。比如第三轮的"S1 设计、accuracy、q = 0.40、没有用行号"，已被第四、五轮推翻。脚本开头的"final version"之类的注释也是当时的说法。以这份文件和 `NOTES.md` 最上面一节为准。

### 代码在哪、分享包里有什么
- 源码在 Yilin 电脑上的 `~/Desktop/Kaggle test/`，这个文件夹本身不是 git 仓库。12-14 把分享包的内容推到了公开仓库 https://github.com/Gyturas/kaggle；它的本地副本在 `dist/github/churn-prediction-26-27/`，那里才是 git 仓库。以后要更新 GitHub：重跑 `make_handoff.py`，把新的分享包内容覆盖到那个副本里，再提交、推送。
- 分享包 `churn-26-27-handoff.zip` 由 `make_handoff.py` 生成：
  - **包括**：全部脚本、笔记、两份报告、`.csv` / `.json` / `.log` / `.txt` 这类小的结果文件、`pyproject.toml`、`uv.lock`、`.python-version`、`repro_evidence/`。
  - **不包括**：原始数据，以及所有 `.parquet` / `.npy` / `.npz` 文件（不论大小，包括第 6 节"主要输出"里的大部分文件），也不包括 `.venv/` 和 `repro_run/`。
  - `.log`、`.txt`、`.sh` 文件里的项目路径换成了 `<项目目录>`（家目录换成 `/Users/<user>`），所以包里的 `ens_queue.sh` 是 `cd "<项目目录>"`；`.py` 文件不做替换。
- 给聊天类 AI 的单文件版 `churn_context_full.md` 单独发送，不在压缩包里。它是这份文件、`NOTES.md` 和主流程脚本的合订本。
- 组员改了代码，直接把改过的文件发回给 Yilin 即可。

## 7. 环境和重跑

- **准备**：
  - 环境用 uv 管理：`uv sync`。项目里的 `.python-version` 固定 Python 3.12（只在 3.12.14 上验证过）。主要依赖：polars 2.2.0、numpy 2.5.5、scipy 1.18.1、scikit-learn 1.9.1、LightGBM 4.7.0、CatBoost 1.2.10、matplotlib 3.11.2。
  - 先把三个数据文件放进项目根目录，否则会以 FileNotFoundError 退出。
  - 需要至少 4 GB 空闲磁盘；`repro_run/` 最后约 2.3 GB。
- **一键重跑**：`uv run python reproduce.py`，共 20 步。
  - 所有步骤在 `repro_run/` 里运行，不改项目目录。中断后再运行会接着跑。改过某个脚本，会从受影响的那一步起重跑。
  - `--list` 看步骤；`--redo <步骤名>` 从某一步重跑；`--threads` 设 numpy / polars 线程数（默认 2）。
  - 步骤编号：01 cache、02 build2、03 build、04 runs、05 cv2、06 cv3、07 cv4、08 cv5、09 cv6、10 predict4、11 base_r2blend、12 latent、13 latent4、14 latent_lr、15 lgb_cache、16 run_lr、17 run_lgb、18 blend、19 fallback、20 final；加 `--with-report` 再有 21 labels11、22 file_a、23 report_data、24 report_pdf。
  - 最后把重建的文件和项目里保存的文件比对，逐项结果（`same` / `DIFF` / `skip`）写在 `repro_run/compare.txt`。
    - 分享包里没有保存的中间文件，这些行会显示 `skip`，不算失败。
    - 终端最后打印三行 `RESULT`（三个文件见 3.8）和一行总结（`all checks passed` 或 `N checks differ`）。三行都是 IDENTICAL 就说明复现成功。`RESULT` 只打印在终端，`compare.txt` 里没有。
- **中文报告**：加 `--with-report` 连中文报告一起重建（24 步）。
  - 这只在 macOS 上能跑完：最后一步用到 `/Applications/Google Chrome.app` 和 `/System/Library/Fonts/PingFang.ttc`，只在 macOS 14.5 上验证过。
  - 别的系统上，只复现提交文件时不要加这个参数；要算英文报告的数字仍要加（下面第 1 步），这时第 24 步失败可以不管。要看比对结果，再运行一次不带参数的 `uv run python reproduce.py`：已完成的步骤会跳过，直接给出比对结果。
- **跑单个脚本**：
  - 单个脚本需要数据和中间文件。分享包的根目录里没有中间文件：先跑完 `reproduce.py`，再 `cd repro_run`，在那里用 `PYTHONPATH=. uv run python <脚本> [参数]`。
  - 这只保证主流程的脚本能跑：`repro_run/` 里只有脚本、原始数据和各步的输出。很多实验脚本还要先跑上游的实验脚本，或要项目里保存的小文件（`.csv` / `.json`），`reproduce.py` 不拷。缺什么就从项目根目录拷到 `repro_run/` 里的同一路径；缺的是 `.parquet` / `.npy` 就要先跑生成它的脚本。
  - 要改脚本，改项目根目录里的那份：每次运行 `reproduce.py` 都会把 `repro_run/` 里的脚本换回项目里的版本。
- **英文报告的数字**（12-12 在 `repro_run/` 里实测过，结果与报告完全一致）：
  1. `uv run python reproduce.py --with-report`。需要它的第 22 步 `file_a`；不在 macOS 上的话，第 24 步失败不影响。
  2. `mkdir -p repro_run/report_en && cp -R report_en/make_numbers.py report_en/make_curve.py report_en/submission_top38.csv report_en/nested_rank repro_run/report_en/`，然后 `cd repro_run`。
  3. `PYTHONPATH=. uv run python r3_latent_lr.py base 0.01 30`（生成 `latent_lr30_base`，`reproduce.py` 不生成它；约 15 秒）。
  4. `PYTHONPATH=. uv run python report_en/make_numbers.py`（实测 3 分 42 秒）；再 `uv run python report_en/make_curve.py`（几秒）。
  5. 把 `repro_run/report_en/numbers.json`、`curve.dat` 和项目 `report_en/` 里的同名文件比对，相同就不用再做什么。不同的话：拷回项目的 `report_en/`，按第 5 节对照 `numbers.json` 手动改 `report.tex`（`pdflatex` 只读 `curve.dat`，即图 1；正文和表格里的数字都是手写在 `report.tex` 里的），再在那里运行两遍 `pdflatex report.tex`（需要 TeX Live）。只重新编译 PDF 不需要数据。
- **已验证的范围**：只在一台 Mac 上验证过（Apple 芯片，8 核，macOS 14.5）。完整运行 1 小时 23 分钟（含中文报告；不含约 1 小时 11 分钟）。其中第二轮 cv2 到 predict4 约占 1 小时，这些脚本写死 8 线程，不受 `--threads` 影响。从原始数据到英文报告的 `numbers.json` 一共约 1.5 小时。
- **换一台机器要注意**：
  - `reproduce.py` 用到 `cp` 和 `fcntl`，只支持 macOS / Linux。
  - 不同的 CPU 上 LightGBM 的结果可能有微小差别。如果重建的特征排序和保存的不一样，`reproduce.py` 会在 cv3 这一步停下（它要求逐字节相同）。这种情况没有测试过。
    - 停下时，**不要**用重建的排序覆盖 `scratch/feat_rank_s1.json`：那样后面所有模型都会换特征。
    - 看报错里的 position：后面的模型最多只用前 60 名，60 以后的差别不影响结果。要继续只能改 `reproduce.py` 里的 `same_ranking`（比如只比较前 60 名）。

## 8. 试过但没用的（别再花时间）

- 时间类特征、更多行为特征、"逾期"特征（3.2 那 5 列）、调参、更大的融合：提升都在噪声范围内。
- MLP（32、16 两层）：验证 AUC 0.740，不如逻辑回归的 0.756。
- LightGBM 加到 600 轮：变差。逻辑回归用 balanced 类别权重：没变化。
- 只用 S3 人群训练、改用 11 天标签、把降级也算流失：没有提升。
- 针对"测试用户历史更长"的 song 表示（6 个 `llr_*` 换成不含先验的对数似然比，再除以 1 + 播放歌曲数 / 100，使它不随历史变长而变大；其余特征不变）：AUC 稍稳，准确率没提升。
- 把含批次和不含批次的模型平均：变差约 0.01。
- 按批次分别调标注比例：样本外没有用。只有"批次 2 多标 30 人"期望略为正，而且很小（3.7）。
- 用 30 个截止日比只用 1 个：AUC 只多 0.004。集成比单个逻辑回归：balanced accuracy 只多 0.003。

## 9. 没解决的问题

1. **榜单和报告对不上。**
   - 现状：比赛已结束，最终选择改不了。计入排名的是第三版（含批次）的私榜 0.66173（第 4 节）；英文报告写的是不含批次的模型，表 3 有前两次提交和补交的私榜分数 0.662、0.655、0.658。
   - 不含批次的文件 12-12 截止后补交过：公榜 0.71446、私榜 0.65753，不计入排名；报告表 3 最后一行写了私榜 0.658（标 late）。
   - 私榜上几份差不多：第一版 0.66233 反而最高，第三版 0.66173，差距在噪声范围内。
2. **课程规则是否允许用行号**，没有确认。
   - NOTES 原来的建议是"规则不允许就改交不含批次的文件并选为最终提交"，比赛结束后已经做不到；做 PPT 时如实说明 0.723 用了行号。
   - 英文报告不提批次是 Yilin 对报告的要求；PPT 怎么讲、最终选哪份由 Yilin 定。
3. **指标和测试集构成都是推断的**，没有官方确认。
4. **出处不明的数字**：中文报告引用的"完整数据共 5,003 次退订"没有找到出处，只能当旁证。
5. **复现范围**：复现只在一台机器上验证过；12-09 那次审查的脚本没有保留。

## 10. 术语

| 词 | 意思 |
|---|---|
| 截止日 / cut / T | 特征和标签的分界时刻，取每天零点 |
| `y7`、`y14` | 截止日后 7 / 14 天内是否退订 |
| `ym14` | 14 天标签，但窗口在 11-20 处截断 |
| `a7`、`a14` | 截止日后 7 / 14 天内是否有任何活动 |
| S1 / S2 / S3 | 三种人群，见 3.4 |
| OOF | 折外预测：每个训练行的分数来自没见过该用户的模型 |
| π / pi | 假设的测试集流失占比 |
| q / share | 标成 1 的用户占比 |
| 批次 / chunk / run / block | 行号分出的 4 段，编号 0 到 3，见 3.6 |
| 第一版 / 第二版 / 第三版，文件 A / B / C | 三次正式提交；公榜 0.69148 / 0.70084 / 0.72399，私榜 0.66233 / 0.65494 / 0.66173 |
| 补交 | 12-12 截止后交的 `report_en/submission_top38.csv`（不含批次的最终融合）；公榜 0.71446，私榜 0.65753，不计入排名 |
| 模型 A、`r5_skeptic_fileA` | 第一版的模型（第一轮训练，第五轮重建了它的折外分数） |
| `l4`、`l4x` | 4 类潜在类型的特征。在 `r3_latent_lr.py` 的名字里，`l4` 是 6 个（`pp_l4_1..3`、`llr_l4_1..3`），`l4x` 再加 3 个"类型 × 付费"（`pp_l4xp_1..3`），共 9 个。在 `audit_*` 的名字里（`r4_audit_lr.py`），`l4` 已经是这 9 个：`audit_lr30_l4` 和 `latent_lr30_l4x` 是同一个模型 |
| `l4chxp` | `l4x` + 批次哑变量（ch）+ 批次 × 付费（xp） |
| `hz_*` | 退订触发率特征 |
| `oe_*`、`z_*`、`oep_*`、`oef_*` | 页面的观测 / 期望比和 z 分数（p = 付费部分，f = 免费部分） |
| `pp_*`、`llr_*` | 潜在类型的后验概率和对数几率 |
| adh / happy / angry | 三个两类混合模型：广告多 / 爱点赞 / 爱点踩（不同于 `l4` 的四类） |
| "逾期"特征 | 衡量用户比平时习惯"逾期"多少的 5 列，见 3.2 |
| agent | 第三到五轮并行做实验或审稿的 AI 子代理，见第 6 节 |
| skeptic、s3m、r5b | 第五轮三组复核脚本的前缀：挑刺复核、按 S3 和 11 天窗口重新建模、批次 2 调比例的检查 |
| NOTES 里的"用户" | 一般指 App 的用户；NOTES §7 里"用户要求""用户 12-12 决定"指 Yilin |

## 11. 给 AI 助手的工作规则

1. Python 一律用 `uv run python`，装包用 `uv add`。运行脚本时加 `PYTHONPATH=.`。
2. **不要在有数据的目录里直接运行 `predict3.py`、`predict4.py` 或 `predict5.py`**：三个都会把结果写成 `submission_final.csv`，`predict3.py` 和 `predict4.py` 还会覆盖 `scratch/final_scores.csv`，`predict5.py` 会覆盖 `scratch/final_scores_r3.csv`。只有 `predict6.py` 应该写 `submission_final.csv`。要重建就用 `reproduce.py`，它在 `repro_run/` 里运行。
3. **不要直接重跑 `cv3.py`，也不要在项目根目录里运行它**：
   - 特征排序是在 328 列上做的，现在的表有 333 列，直接跑会得到不同的排序。
   - `cv3.py` 把 `scratch/feat_rank_s1.json` 和 `scratch/oof3_lr*.npy` 写在当前目录下，在有数据的根目录里跑（经过 `run_v1cols.py` 也一样）会覆盖保存的文件。
   - 要重跑就在 `repro_run/` 里用 `run_v1cols.py cv3.py`：`uv run python reproduce.py --redo cv3`（连同后面各步一起重跑，约 1 小时），或者跑完 `reproduce.py` 后 `cd repro_run` 再运行。
   - **不要改项目里的 `scratch/feat_rank_s1.json`**：后面的模型都读它，`reproduce.py` 也拿它比对。
4. 改英文报告前先读第 5 节的规则。
5. 报告里的数字从脚本生成，不要凭记忆写。查分数的地方见 3.4 最后一条。
6. 相差 0.001 到 0.003 的验证分数在噪声范围内，不要说成提升。
7. 下面这些脚本训练 LightGBM / CatBoost 时写死了 8 线程（直接写 `n_jobs=8` / `thread_count=8`，或继承 `cv.base` / `cv2.base`）：
   - 主流程里：`cv2.py` 到 `cv5.py` 和 `predict4.py`，单步最长约 20 分钟。
   - 主流程外：第一轮的 `cv.py`、`tune.py`、`oof.py`、`exp.py`、`train_lgb.py`、`predict.py`、`predict2.py`，以及 `predict3.py` 和 `scratch/s3_quick.py`。
8. 需要原始数据或中间文件而本地没有时，先说明，不要编造结果。
9. 如果文件夹里也有 `churn_context_full.md`，不要读它，搜索时也排除它：它是给聊天类 AI 的合订本，以各个源文件为准。

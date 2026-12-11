# Day 5：用严格历史做 MLP 与 DIN 排序对照

实际日期 **2026-12-11**，对应仓库阶段 5，承接原总计划的 Day 6–7 推荐任务。**本文是当前实现合同与操作教程；正式实测结果待归档，不预填通过数量或模型收益。** 完整范围和剩余任务见 [Day 5 范围](day5_scope.md)。

## 1. 今天检验的问题

Day 3/4 已有可复查的召回训练与负结果。今天检验的是：在相同评分数据、内容特征和训练预算下，让历史聚合依赖候选物品，是否比统一 mean pooling 更有用？这是可被实验否定的假设，不以 DIN 必须胜出作为完成条件。

论文 DIN 的局部激活让用户历史表示随候选改变；论文 §4.3 明确不要求历史权重经 softmax 后和为 1。Dice 和 mini-batch aware regularization 是另外的机制，本轮没有实现。其 MovieLens 实验规模也不同于这里的 1M 数据，所以本项目不是论文完整复现。[DIN 原文 v3](https://arxiv.org/html/1706.06978v3)

## 2. 先定义标签，而不是先画模型

对已经观测到的评分事件，定义：

\[
y_{ui}=\mathbf{1}[r_{ui}\geq4].
\]

4–5 分为正，1–3 分为负；没有评分的用户—物品对不加入这个分类训练。训练数据同时包含高分与低分，与前两天只训练正例的召回目标不同。

模型输出有限实数 logit \(z\)，使用事件平均 BCE：

\[
\ell(z,y)=\max(z,0)-yz+\log(1+e^{-|z|}).
\]

实现把原始 logit 送入 `binary_cross_entropy_with_logits`，无需先做一次 sigmoid。这个合并形式兼顾数值稳定；预测展示时才把 logit 转成概率。[PyTorch 2.15 BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html)

概率所对应的是当前观测评分样本中的高分偏好，不是线上展示后的点击率。主动评分人群和未评分人群的选择机制不同；没有曝光日志，就不能把未评分等同于不喜欢，也不能据此推断真实 CTR。

## 3. 历史为什么必须严格早于当前事件

[ranking_data.py](../src/rolerec/ranking_data.py)构建 `PositiveHistoryIndex`。训练样本 \((u,i,t)\) 的历史为：

\[
H_u(t)=\operatorname{last}_{20}\{j:\text{事件属于 train},\ u_j=u,\ r_j\geq4,\ t_j<t\}.
\]

以下是原创手推示例，不是真实用户记录：

| 时间 | 物品 | 评分 | 在时间 30 的训练样本中作为历史？ |
| --- | --- | --- | --- |
| 10 | A | 5 | 是 |
| 20 | B | 2 | 否，低分仍是分类训练事件 |
| 30 | C | 4 | 否，时间相同 |
| 30 | D | 5 | 否，时间相同 |
| 40 | E | 5 | 否，是未来事件 |

因此时间 30 的样本只看到 A；时间 40 的样本可看到 A、C、D。先按时间、用户、物品、事件 ID 建立稳定顺序，再取末尾 20 条；同时间的并列排序不改变严格 `< t` 的边界。更早时间对同一物品的重复事件可以保留，不偷换成去重物品集合。

验证和测试使用训练期最后 20 条高分事件，**不随验证/测试交互在线更新**。这样评价的是冻结训练历史，不是不断刷新用户状态的线上系统。训练样本打散不改变每个样本的历史前缀；用户向量和其他模型参数仍是全训练集离线拟合结果，不宣称逐事件在线训练。

低分事件有三种容易混淆的用途：参与 BCE；决定训练 ID 词表；在全目录排名时计入 seen 过滤。它们不进入高分兴趣历史。

## 4. 两模型具体相差什么

冻结的 BGE 输入仍是目录标题与 genres，固定 revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`，CLS 后 L2 归一化为 384 维。沿用 [Day 4 的编码与许可合同](day4_walkthrough.md)，不新增 LLM 扩写或图像。BGE 不接收用户评分，也不参与本轮反向传播。

MovieLens 配置中 \(d=32\)。候选与历史物品共用同一个可训练投影：

\[
v_i=\operatorname{ReLU}\left(W_c[\,e_i;c_i\,]+b_c\right),\qquad
e_i\in\mathbb R^{32},\quad c_i\in\mathbb R^{384},\quad v_i\in\mathbb R^{32}.
\]

用户 ID 向量为 \(e_u\)。两个模型都把 \([e_u;v_i;h]\) 送入 `Linear(96,64) → ReLU → Linear(64,1)` 产生 logit。不要把投影后的 \(v_i\) 误认为仍有单位范数；归一化的是冻结 BGE 输入。

**MLP 基线**采用有效历史的均值：

\[
h_{\text{mean}}=|H|^{-1}\sum_{j\in H}v_j.
\]

**本轮 DIN**对每个有效历史向量和候选计算：

\[
a_j=\operatorname{MLP}_{128\rightarrow32\rightarrow1}
([v_j;v_i;v_j-v_i;v_j\odot v_i]),\qquad
h_{\text{DIN}}=\sum_{j\in H}a_jv_j.
\]

激活 MLP 中间使用 ReLU，最后线性输出；没有 softmax。权重可以为负、总和不必为 1，不能当作概率或因果解释。padding 权重置零，空历史聚合为零；不能把 padding 的投影偏置算成用户兴趣。

这一对照改变了历史聚合机制，也增加了 DIN 参数。它不是严格等参数量实验；正式报告须同时给出参数量与结果。用相同 seed 也不等于两个不同结构的所有初始化张量逐项相同。

训练 ID 词表来自全部训练评分，未知用户/物品 ID 的 embedding 为固定零。未知物品仍能使用自己的真实内容；未知用户没有训练历史，使用零用户 ID 与空历史计算候选分数。**今天不使用 Day 3/4 的未知用户 Popularity 回退**，Popularity 是单独排名对照。训练中只出现低分的用户有 ID embedding，但没有高分历史；不能把“空历史”“无 embedding”“new_user”三个切片混成一个。

作者仓库需要另作版本辨别：本次读到的 `master/din/model.py` 中 `attention` 实际调用了 softmax。本轮选择的是论文 §4.3 的未归一化机制，没有声称逐行复刻该脚本，也未运行其 TensorFlow 实验。[作者代码 attention](https://github.com/zhougr1993/DeepInterestNetwork/blob/master/din/model.py#L183-L212)

## 5. AUC 与 GAUC 的分母

[ranking_metrics.py](../src/rolerec/ranking_metrics.py)对所有保留的验证/测试评分预测 logit，逐用户预测只存本地。观测评分评价保留训练 seen 对，不使用排名阶段的候选过滤。

二分类 AUC 是随机抽取一条正例与一条负例时，正例排在前面的概率，平分算半次：

\[
\mathrm{AUC}=\frac{\sum_{p:y_p=1}\sum_{n:y_n=0}
(\mathbf1[z_p>z_n]+\tfrac12\mathbf1[z_p=z_n])}{N_+N_-}.
\]

原创手算：正例分数 `[0.9,0.5]`，负例 `[0.5,0.1]`，四对得分是 `1,1,0.5,1`，AUC 为 `0.875`。实现按同分段累计，避免真的展开全部正负对。AUC 使用连续分数，阈值化成 0/1 会丢失排序信息。[官方 ROC AUC 输入说明](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)

令 \(U^*\) 是当前切片中同时有正负标签的用户，\(n_u\) 是该用户在这个切片内的观测事件数：

\[
\mathrm{GAUC}=\frac{\sum_{u\in U^*}n_u\mathrm{AUC}_u}
{\sum_{u\in U^*}n_u}.
\]

本项目的权重是**事件数**，不是正负对数，也不是每用户等权。论文 §6.3 给出按用户展示数加权的 AUC；这里使用评分事件数，不能把它们叫真实广告展示。[DIN 指标定义](https://arxiv.org/html/1706.06978v3#S6.SS3)

继续原创手算：U1 有 4 条事件、AUC=0.875；U2 有 2 条、AUC=0；U3 有 3 条全为正。U3 被排除，GAUC=`(4×0.875+2×0)/6=7/12`，事件覆盖率 `6/9`，用户覆盖率 `2/3`。错误地用全部 9 条事件作分母会降低数值，却没有合理的用户 AUC 含义。

阿里 EasyRec 的 `_separated_auc_impl` 提供按样本数加权的选项，并排除单类用户；这是口径参考，不是本项目依赖。该源码无有效组时返回 0，本项目选择 **null 并记录原因**，避免把未定义与失败排序混同。[EasyRec 官方指标实现](https://github.com/alibaba/EasyRec/blob/master/easy_rec/python/core/metrics.py)

各切片独立重新判断双类用户，不能沿用总体的合格用户名单。空切片三指标均为 null；有事件但仅一类时 AUC 为 null、GAUC 为 null，logloss 仍有定义。总体 AUC 的跨用户正负对与 GAUC 的用户内对比较不同，所以两者变化不必同向。

## 6. 五轮预算、选模与最终排名

配置见 [movielens_day5.json](../configs/movielens_day5.json) 和 [synthetic_day5.json](../configs/synthetic_day5.json)。真实配置固定 `d=32, hidden=64, attention_hidden=32, batch=512, epochs=5, lr=0.001, weight_decay=0.0001, seed=20261211`，历史上限 20，评分分块 512。合成模式对应 `8/16/8`、batch 4、seed 7，其余预算项相同。

训练使用 CPU float32、单线程与 AdamW，每轮打散全部观测训练事件。普通 weight decay 不等于论文 mini-batch aware regularization；本轮也没有 Dice。依赖沿用当前锁定的 PyTorch 2.15.0+cpu 和 Transformers 4.57.6，环境不能只靠“我电脑能跑”描述。

每轮只做验证观测评分评价，按验证 GAUC 选择最大值；完全相同取最早轮次，不含 epoch 0。验证 GAUC 未定义则明确失败，不改用 AUC、测试指标或最后一轮偷偷补救。两个模型分别选检查点；选择冻结后，正式流程对选中模型进行最终测试评价。

除了观测评分指标，还复用 Day 2 的全目录协议：每个高分事件一条查询、唯一正目标、训练所有评分均计入 seen、恢复当前目标、排除相反阶段的人工冷集、同分按数值物品 ID。`ks=(10,20,50)` 是本次运行内的配置副本，历史切分文件不修改。单目标的 NDCG@10 在目标名次 \(r\leq10\) 时等于 \(1/\log_2(r+1)\)，否则为零。

这两类评价的样本不是同一个集合：AUC/GAUC 用高低分事件，Recall/NDCG 只用高分查询。全部未观测候选也不是已标注负例；全目录排名是既定离线协议，不是已经完成召回 Top-N 接排序的在线链路，更不是延迟压测。模型使用冻结历史，可以按用户分块评分再复用结果；不能为加速改成只评正目标附近的小候选集。

新旧实验可以核对相同候选下的排名结果，但不能把差异唯一归因于 attention：今天同时改变了训练目标、词表、未知用户策略和选模指标。MLP 与 DIN 的本轮对照更适合研究目标相关历史聚合；单 seed 仍不足以推断普遍收益。

## 7. 实际命令与产物

在 PowerShell 中先进入仓库，以下命令使用已经安装并锁定的本地环境，不需要 API：

```powershell
cd D:\learning\interview_prep\projects\RoleRec-LLM
.venv\Scripts\python.exe scripts\train_ranker.py --mode synthetic --validation-only --output data/processed/day5-synthetic-validation
.venv\Scripts\python.exe scripts\train_ranker.py --mode movielens --validation-only --output data/processed/day5-movielens-validation
```

`--validation-only` 不评价 test。以上目录必须尚不存在；再次运行换新目录，不覆盖原件。默认模型目录为 `artifacts/models/bge-small-en-v1.5`，可用 `--model-dir` 指向另一个经过同样资产核验的本地副本。两个模式的默认真实执行产物均放在 `data/processed`。

合成模式默认读取新的 `data/samples/synthetic-ranking-day5`。首次开发检查发现旧 fixture 没有可计算验证 GAUC 的双类用户，于是正确拒绝选择检查点；原始 [run.json](../reports/runs/20261211T104929491428+0800-day5/run.json) 和 [stderr](../reports/runs/20261211T104929491428+0800-day5/tests.stderr.txt)记录 173 项检查、3 个错误、退出码 1。新 fixture 增加 4 条原创 heldout 低评分，保持训练事件和目录不变，验证/测试各有两个双类用户；[来源声明](../data/samples/synthetic-ranking-day5/provenance.json)明确它不是 MovieLens 子集。该修正使手工构造的流程测试满足选模前提，没有改真实 MovieLens 标签，也没有把 null 静默替换成数值。Day 4 的原样例保留，跨天历史数字对照仅针对协议一致的真实 MovieLens。

正式单次训练入口去掉 `--validation-only`，例如：

```powershell
.venv\Scripts\python.exe scripts\train_ranker.py --mode movielens --output data/processed/day5-movielens-formal
```

这条命令本身不是“代码已提交且新环境复验通过”的证明。正式由归档脚本 `scripts/record_day5.py` 绑定源码、命令、退出码与原始输出；新克隆入口为 `scripts/verify_day5_clone.py`。这两个归档入口的最终参数及正式目录**待接口冻结和真实运行后补齐**，不要把计划命令当执行记录。

训练入口已定义的主要本地产物包括 `split/`、`features/`、每种模型的 `epoch-*.json`、最佳更新时保存的 `checkpoint-epoch-*.json`、`observed/`、`ranking/`、`popularity/` 和 `summary.json`。checkpoint 绑定训练事件与内容特征，仅支持推理恢复，不声称能恢复 optimizer 继续训练。特征和源输入在运行前后校验不变；部分失败保留原始过程，不冒写完整 `summary.json`。

真实 MovieLens 用户级预测、ID 映射、历史、文本/向量和 checkpoint 不公开。公开报告只摘取聚合统计、配置、哈希和证据路径。源码/数据许可说明见[数据说明](../data/README.md)及[第三方说明](../THIRD_PARTY_NOTICES.md)。

## 8. 正式结果待归档

| 项目 | 当前状态 |
| --- | --- |
| 正式源码 A、运行起止与退出码 | 待真实归档 |
| 全套测试数量与结果 | 待真实归档 |
| 两模型逐轮 loss、验证 GAUC、所选 epoch | 待真实归档 |
| 测试 AUC/GAUC/logloss 与有效用户覆盖 | 待真实归档 |
| 总体/冷物品等切片 Recall/NDCG | 待真实归档 |
| 新克隆训练复验、独立证据审计 | 待真实归档 |

看到结果后先核对分母、选模、未知状态和产物一致性，再讨论模型差异。训练 loss 下降不能直接证明全目录排名或线上收益变好；如果 DIN 不优于 MLP，保留负结果，并用后续预先声明的对照检验可能原因，不从一条曲线断言已找到唯一归因。

## 9. 本轮来源与实际阅读范围

核验日期 **2026-12-11**。本表记录本轮实际查看的部分，不宣称完整通读所有参考文献或复现其代码。

| 来源 | 本轮实际阅读范围 | 用途与限制 |
| --- | --- | --- |
| [DIN arXiv:1706.06978 v3](https://arxiv.org/html/1706.06978v3)，2018-05-07 版本 | 摘要；§4.2–4.3；§5.1–5.2；§6.1 的数据说明/Table 2；§6.3；§6.4–6.6 中相关实验说明与表格 | 核验目标激活、未归一化、Dice/正则边界和加权指标；不借论文成绩作本项目成绩 |
| [作者仓库 model.py](https://github.com/zhougr1993/DeepInterestNetwork/blob/master/din/model.py) | `attention` / `attention_multi_items`，以及网络、BCE 与 Dice 相关代码 | 阅读时 master 为浮动分支，不是本项目固定依赖；存在 softmax，与本次选用论文机制不同 |
| [EasyRec metrics.py](https://github.com/alibaba/EasyRec/blob/master/easy_rec/python/core/metrics.py) | `_separated_auc_impl` 的权重、单类排除和零有效组分支 | master 为浮动参考；本项目自行实现，并以 null 区分未定义 |
| [PyTorch 2.15 BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html) | 定义、稳定性说明与损失公式 | 核验损失接口；未把文档示例当本项目实测 |
| [scikit-learn ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) | 二分类标签/连续预测分数输入说明 | 指标概念参考；本项目指标实现不依赖 sklearn |

PLE 的补充阅读范围和题库纠偏单独列在[面试材料](day5_interview.md)。

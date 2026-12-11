# Day 5：用严格历史做 MLP 与 DIN 排序对照

实际日期 **2026-12-11**，对应仓库阶段 5，承接原总计划的 Day 6–7 推荐任务。**正式训练和评价已完成，174 项测试通过，独立证据审计 29/29 项通过；新克隆复验两种模式各 51/57 个产物逐字节一致。DIN 的整体观测评分 AUC/GAUC 略高于 MLP，但 NDCG@10 更低；两者全目录排名都低于 Popularity。** 第 8 节保留实际指标与分母，完整范围和剩余任务见 [Day 5 范围](day5_scope.md)。

## 1. 今天检验的问题

Day 3/4 已有可复查的召回训练与负结果。今天检验的是：在相同评分数据、内容特征和训练预算下，让历史聚合依赖候选物品，是否比统一 mean pooling 更有用？这是可被实验否定的假设，不以 DIN 必须胜出作为完成条件。

论文 DIN 的局部激活让用户历史表示随候选改变；论文 §4.3 明确不要求历史权重经 softmax 后和为 1。Dice 和 mini-batch aware regularization 是另外的机制，本轮没有实现。其 MovieLens 实验规模也不同于这里的 1M 数据，所以本项目不是论文完整复现。[DIN 原文 v3](https://arxiv.org/html/1706.06978v3)

下面把训练来源与两种评价分开。heldout 评分只进入评价；全目录评价不表示已经部署“召回 Top-N → 排序”服务。

```mermaid
flowchart TD
    T["仅 train 的全部评分"] --> V["训练 ID 词表 / seen 集合"]
    T --> Y["观测标签：评分 ≥4 为 1，其余为 0"]
    T --> H["仅 train 高分历史"]
    B["静态目录 → 冻结 BGE"] --> M["可训练共用物品投影 + MLP / DIN"]
    V -->|ID 词表| M
    Y -->|BCE 训练| M
    H -->|严格早于当前事件，末 20 条| M
    M --> S["验证 GAUC 选择最早最佳 epoch"]
    A["验证评分，仅评价"] --> S
    H -->|冻结 train 末 20 条| S
    S --> E["选中模型最终评价"]
    H -->|冻结 train 末 20 条| E
    Q["验证 / 测试评分，仅评价"] --> E
    E --> O["全部观测评分：AUC / GAUC / logloss"]
    E --> R["高分查询、全目录：Recall / NDCG"]
    V -->|seen 仅用于排名候选过滤| R
```

## 2. 先定义标签，而不是先画模型

对已经观测到的评分事件，定义：

$$
y_{ui}=\mathbf{1}[r_{ui}\geq4].
$$

4–5 分为正，1–3 分为负；没有评分的用户—物品对不加入这个分类训练。训练数据同时包含高分与低分，与前两天只训练正例的召回目标不同。

模型输出有限实数 logit $z$，使用事件平均 BCE：

$$
\ell(z,y)=\max(z,0)-yz+\log(1+e^{-|z|}).
$$

实现把原始 logit 送入 `binary_cross_entropy_with_logits`，无需先做一次 sigmoid。这个合并形式兼顾数值稳定；预测展示时才把 logit 转成概率。[PyTorch 2.15 BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BCEWithLogitsLoss.html)

概率所对应的是当前观测评分样本中的高分偏好，不是线上展示后的点击率。主动评分人群和未评分人群的选择机制不同；没有曝光日志，就不能把未评分等同于不喜欢，也不能据此推断真实 CTR。

## 3. 历史为什么必须严格早于当前事件

[ranking_data.py](../src/rolerec/ranking_data.py)构建 `PositiveHistoryIndex`。训练样本 $(u,i,t)$ 的历史为：

$$
H_u(t)=\operatorname{last}_{20}\{j:\text{事件属于 train},\ u_j=u,\ r_j\geq4,\ t_j<t\}.
$$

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

MovieLens 配置中 $d=32$。候选与历史物品共用同一个可训练投影：

$$
v_i=\operatorname{ReLU}\left(W_c[\,e_i;c_i\,]+b_c\right),\qquad
e_i\in\mathbb R^{32},\quad c_i\in\mathbb R^{384},\quad v_i\in\mathbb R^{32}.
$$

用户 ID 向量为 $e_u$。两个模型都把 $[e_u;v_i;h]$ 送入 `Linear(96,64) → ReLU → Linear(64,1)` 产生 logit。不要把投影后的 $v_i$ 误认为仍有单位范数；归一化的是冻结 BGE 输入。

**MLP 基线**采用有效历史的均值：

$$
h_{\text{mean}}=|H|^{-1}\sum_{j\in H}v_j.
$$

**本轮 DIN**对每个有效历史向量和候选计算：

$$
a_j=\operatorname{MLP}_{128\rightarrow32\rightarrow1}
([v_j;v_i;v_j-v_i;v_j\odot v_i]),\qquad
h_{\text{DIN}}=\sum_{j\in H}a_jv_j.
$$

激活 MLP 中间使用 ReLU，最后线性输出；没有 softmax。权重可以为负、总和不必为 1，不能当作概率或因果解释。padding 权重置零，空历史聚合为零；不能把 padding 的投影偏置算成用户兴趣。

对已经选定的历史集合，两种聚合在数学上都**置换不变**：只交换保留事件的顺序，均值或候选条件下的加权和不变。时间决定哪些事件能进入前缀、哪些属于最近 20 条，没有作为位置/时间间隔特征送入网络。这里没有位置编码、RNN 或 DIEN，不能把“用了有时间的历史”说成直接学习了先后依赖。

这一对照改变了历史聚合机制，也增加了 DIN 参数。代码在相同 seed 下按相同顺序初始化公共组件；DIN 再增加自己的激活网络，仍不是等参数量实验。实际 MLP 有 **324,449** 个可训练参数，DIN 有 **328,610** 个，多 **4,161** 个；冻结 BGE 参数不计入这两个数量。

训练 ID 词表来自全部训练评分，实际包含 **6,034 个用户、3,490 个物品**；未知用户/物品 ID 的 embedding 为固定零，不是每个冷 ID 分配一个随机向量。未知物品仍能使用自己的真实内容；未知用户没有训练历史，使用零用户 ID 与空历史计算候选分数。**今天不使用 Day 3/4 的未知用户 Popularity 回退**，Popularity 是单独排名对照。训练中只出现低分的用户有 ID embedding，但没有高分历史；不能把“空历史”“无 embedding”“new_user”三个切片混成一个。

作者仓库需要另作版本辨别：本次读到的 `master/din/model.py` 中 `attention` 实际调用了 softmax。本轮选择的是论文 §4.3 的未归一化机制，没有声称逐行复刻该脚本，也未运行其 TensorFlow 实验。[作者代码 attention](https://github.com/zhougr1993/DeepInterestNetwork/blob/master/din/model.py#L183-L212)

## 5. AUC 与 GAUC 的分母

[ranking_metrics.py](../src/rolerec/ranking_metrics.py)对所有保留的验证/测试评分预测 logit，逐用户预测只存本地。观测评分评价保留训练 seen 对，不使用排名阶段的候选过滤。

二分类 AUC 是随机抽取一条正例与一条负例时，正例排在前面的概率，平分算半次：

$$
\mathrm{AUC}=\frac{\sum_{p:y_p=1}\sum_{n:y_n=0}
(\mathbf1[z_p>z_n]+\tfrac12\mathbf1[z_p=z_n])}{N_+N_-}.
$$

原创手算：正例分数 `[0.9,0.5]`，负例 `[0.5,0.1]`，四对得分是 `1,1,0.5,1`，AUC 为 `0.875`。实现按同分段累计，避免真的展开全部正负对。AUC 使用连续分数，阈值化成 0/1 会丢失排序信息。[官方 ROC AUC 输入说明](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)

令 $U^*$ 是当前切片中同时有正负标签的用户，$n_u$ 是该用户在这个切片内的观测事件数：

$$
\mathrm{GAUC}=\frac{\sum_{u\in U^*}n_u\mathrm{AUC}_u}
{\sum_{u\in U^*}n_u}.
$$

本项目的权重是**事件数**，不是正负对数，也不是每用户等权。论文 §6.3 给出按用户展示数加权的 AUC；这里使用评分事件数，不能把它们叫真实广告展示。[DIN 指标定义](https://arxiv.org/html/1706.06978v3#S6.SS3)

继续原创手算：U1 有 4 条事件、AUC=0.875；U2 有 2 条、AUC=0；U3 有 3 条全为正。U3 被排除，GAUC=`(4×0.875+2×0)/6=7/12`，事件覆盖率 `6/9`，用户覆盖率 `2/3`。错误地用全部 9 条事件作分母会降低数值，却没有合理的用户 AUC 含义。

阿里 EasyRec 的 `_separated_auc_impl` 提供按样本数加权的选项，并排除单类用户；这是口径参考，不是本项目依赖。该源码无有效组时返回 0，本项目选择 **null 并记录原因**，避免把未定义与失败排序混同。[EasyRec 官方指标实现](https://github.com/alibaba/EasyRec/blob/master/easy_rec/python/core/metrics.py)

各切片独立重新判断双类用户，不能沿用总体的合格用户名单。空切片三指标均为 null；有事件但仅一类时 AUC 为 null、GAUC 为 null，logloss 仍有定义。总体 AUC 的跨用户正负对与 GAUC 的用户内对比较不同，所以两者变化不必同向。

## 6. 五轮预算、选模与最终排名

配置见 [movielens_day5.json](../configs/movielens_day5.json) 和 [synthetic_day5.json](../configs/synthetic_day5.json)。真实配置固定 `d=32, hidden=64, attention_hidden=32, batch=512, epochs=5, lr=0.001, weight_decay=0.0001, seed=20261211`，历史上限 20，评分分块 512。合成模式对应 `8/16/8`、batch 4、seed 7，其余预算项相同。

训练使用 CPU float32、单线程与 AdamW，每轮打散全部观测训练事件。普通 weight decay 不等于论文 mini-batch aware regularization；本轮也没有 Dice。依赖沿用当前锁定的 PyTorch 2.15.0+cpu 和 Transformers 4.57.6，环境不能只靠“我电脑能跑”描述。

每轮只做验证观测评分评价，按验证 GAUC 选择最大值；完全相同取最早轮次，不含 epoch 0。验证 GAUC 未定义则明确失败，不改用 AUC、测试指标或最后一轮偷偷补救。两个模型分别选检查点；选择冻结后，正式流程对选中模型进行最终测试评价。

除了观测评分指标，还复用 Day 2 的全目录协议：每个高分事件一条查询、唯一正目标、训练所有评分均计入 seen、恢复当前目标、排除相反阶段的人工冷集、同分按数值物品 ID。`ks=(10,20,50)` 是本次运行内的配置副本，历史切分文件不修改。单目标的 NDCG@10 在目标名次 $r\leq10$ 时等于 $1/\log_2(r+1)$，否则为零。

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

这条命令本身不是“代码已提交且新环境复验通过”的证明。正式归档的实际入口为：

```powershell
.venv\Scripts\python.exe scripts\record_day5.py --mode both
```

归档器要求源码已提交且工作区干净，保存六个步骤的原始输出、退出码、源码和产物哈希；默认每步骤超时 3,600 秒，可用 `--timeout` 调整至不超过 7,200 秒。开发入口附加 `--allow-dirty --validation-only`，会保存 dirty 快照且不评分 test。真实 MovieLens 另与固定 Day 4 证据核对输入、切分、BGE 特征和候选协议；新合成 fixture 不用于跨天收益对照。

新克隆从正式 `run.json` 取源码 A，在新的 checkout 和环境中重新下载官方 MovieLens/BGE、运行测试并重新编码训练。下面使用新的复验输出目录；该目录必须尚不存在，不能覆写已运行记录：

```powershell
.venv\Scripts\python.exe scripts\verify_day5_clone.py --reference-run reports/runs/20261211T105355471311+0800-day5/run.json --output reports/runs/day5-clean-clone-recheck --ca-bundle "C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt"
```

CA 路径是本机已安装的可信 bundle，仍验证 TLS 证书与主机名；其他机器应填写实际可信路径。验证器拒绝 dirty、未完成或 `validation-only` 参考。本轮[克隆记录](../reports/runs/day5-clean-clone/run.json)已完成、退出 0，两个模式的产物均逐字节一致；第 8 节说明实际范围与耗时。

训练入口已定义的主要本地产物包括 `split/`、`features/`、每种模型的 `epoch-*.json`、最佳更新时保存的 `checkpoint-epoch-*.json`、`observed/`、`ranking/`、`popularity/` 和 `summary.json`。checkpoint 绑定训练事件与内容特征，仅支持推理恢复，不声称能恢复 optimizer 继续训练。特征和源输入在运行前后校验不变；部分失败保留原始过程，不冒写完整 `summary.json`。

真实 MovieLens 用户级预测、ID 映射、历史、文本/向量和 checkpoint 不公开。公开报告只摘取聚合统计、配置、哈希和证据路径。源码/数据许可说明见[数据说明](../data/README.md)及[第三方说明](../THIRD_PARTY_NOTICES.md)。

## 8. 正式结果：观测评分与全目录排名结论不同

运行 `20261211T105355471311+0800-day5` 绑定源码 A `e6c0ac6d592a6a21e31dcee3e9a36b41875270ee`，开始时工作区干净，运行期间源码和输入未变。**174 项测试、六个执行阶段全部退出 0**；两种模式独立重建切分一致，保存 synthetic 51 个、MovieLens 57 个产物的哈希。正式运行、独立审计与新克隆复验分别保留记录，不混用它们的测试数量、耗时和验证范围。[run.json](../reports/runs/20261211T105355471311+0800-day5/run.json) · [原始测试日志](../reports/runs/20261211T105355471311+0800-day5/tests.stderr.txt) · [实验说明](experiments/20261211T105355471311+0800-day5.md)

正式归档从 **10:53:55.510017 到 11:21:13.356941 +08:00**，共 **1,637.846924 秒（27 分 17.846924 秒）**。MovieLens 命令共 **1,592.800046 秒**，包含 BGE 编码、两模型五轮训练、验证、最终观测/全目录评价及 Popularity，对应整条命令而非纯训练时间或单次推荐延迟。[训练原始 stderr](../reports/runs/20261211T105355471311+0800-day5/movielens_train.stderr.txt)

MovieLens 训练集有 **855,611** 条观测事件，其中正例 **495,343**、低分负例 **360,268**。每模型每轮 **1,672** 次 optimizer 更新，五轮各 **8,360** 次。每轮有 **18,364** 条训练事件的严格正例历史为空，它们正常参与训练，不被静默删掉。

| epoch | MLP 训练 BCE | MLP 验证 GAUC | DIN 训练 BCE | DIN 验证 GAUC |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.588763 | 0.717194 | 0.587484 | 0.716518 |
| 2 | 0.542435 | 0.724069 | 0.542872 | 0.722805 |
| 3 | 0.533410 | 0.724449 | 0.533611 | 0.723269 |
| 4 | 0.529216 | 0.725015 | 0.528849 | 0.724080 |
| 5 | 0.526536 | **0.726377** | 0.525328 | **0.726506** |

MovieLens 两模型都按预设验证规则选 **epoch 5**，不是因为它恰好是最后一轮。验证评分事件共 **66,130** 条，含 **36,291** 个高分事件与 **29,839** 个低分事件。以下测试结论来自所选 checkpoint；完整精度与每轮切片见[正式汇总](../reports/runs/20261211T105355471311+0800-day5/movielens.summary.json)。

合成模式同样各训练五轮，但每模型仅 **10 次更新**，实际选中 **MLP epoch 3、DIN epoch 2**。这些结果只验证接口、选模和产物合同，不代表真实推荐质量，也不能把 MovieLens 的 epoch 5 套到合成模式。[合成正式汇总](../reports/runs/20261211T105355471311+0800-day5/synthetic.summary.json)

### 观测评分：整体略优，冷切片不一致

测试所有 **26,737** 条评分均参与观测评价，包含 **14,159** 个正例和 **12,578** 个负例。

| 观测切片 | 模型 | AUC | GAUC | logloss（越低越好） |
| --- | --- | ---: | ---: | ---: |
| 全体 | MLP | 0.744099 | 0.729211 | 0.607949 |
| 全体 | DIN | 0.746024 | 0.730180 | 0.606016 |
| 人工冷物品 | MLP | 0.639439 | 0.656648 | 0.778792 |
| 人工冷物品 | DIN | 0.640248 | 0.651986 | 0.790072 |

两模型标签和 GAUC 覆盖分母相同，但整体和冷切片分别重新判定合格用户：

| 切片 | 观测事件（正/负） | GAUC 有效事件 / 全事件 | GAUC 有效用户 / 全用户 | 排除单类用户 / 对应事件 |
| --- | ---: | ---: | ---: | ---: |
| 全体 | 26,737（14,159 / 12,578） | 26,380 / 26,737，98.66% | 514 / 587，87.56% | 73 / 357 |
| 人工冷物品 | 802（409 / 393） | 550 / 802，68.58% | 118 / 284，41.55% | 166 / 252 |

DIN 整体 AUC/GAUC 数值略高；冷物品 AUC 也略高，但冷 GAUC 更低、logloss 更高。尤其冷 GAUC 只覆盖 118/284 个用户，不能把它解释为全部冷用户都得到同样改善。这里没有置信区间或多 seed 显著性检验，不使用“统计显著提升”描述。

### 全目录：两模型均低于 Popularity

排名只对 **14,159** 条高分事件发起查询，涉及 **563** 个用户；另外 **12,578** 条低分事件不作排名查询。候选来自 3,883 个目录物品，先排除对侧 100 个冷物品，再按训练 seen 过滤并恢复当前目标；实际每条查询候选数为 **1,861–3,783**。

| 方法 | NDCG@10 | Recall@20 | NDCG@20 | Recall@50 | NDCG@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.019716 | 0.072463 | 0.027456 | 0.147609 | 0.042258 |
| Day 4 内容双塔（固定历史） | 未测 | 0.047955 | 0.019510 | 0.080938 | 0.025988 |
| Day 5 MLP | 0.007656 | 0.028886 | 0.010491 | 0.069143 | 0.018361 |
| Day 5 DIN | 0.006781 | 0.030087 | 0.010714 | 0.067660 | 0.018092 |

DIN 的 @20 数值略高于 MLP，@10 的 NDCG 和 @50 的指标却更低；不能简化成“DIN 排序更好”。两模型整体全目录指标都低于 Popularity，也低于固定 Day 4 内容双塔的同 K 指标。Day 4 没有 NDCG@10 和观测标签 AUC/GAUC 记录，因此不补造这些值。[历史基线与协议核对](../reports/runs/20261211T105355471311+0800-day5/movielens.baseline_comparison.json)

两模型的 **409 条人工冷物品正例查询在 Top-10/20/50 均为 0 命中**，这些查询涉及 **67 个不同物品**，不是 409 个物品；802 条冷观测评分则来自 **81 个物品**。物品数是对保存结果的事后描述，不用于筛选或改动评价集。冷物品已经通过真实内容计算得分，但“能够评分”没有转化成进入 Top-50。该切片的 802 条观测评分 AUC/GAUC 与 409 条高分全目录查询使用不同样本和比较集合，两者不矛盾。

这些结果支持一个有限结论：本轮 DIN 在观测标签整体区分上略好，却没有带来一致的全目录排名改善。目标函数、标签选择偏差、历史截断、模型容量和冷分支分布等都可作为后续假设；本次未做足以识别单一原因的独立消融，不直接归因于过拟合或某一种采样偏差。只使用一个 seed，过去测试已被查看；保留负结果，不依测试改参数追涨幅。

**独立证据审计已完成：** [audit_result.json](../reports/runs/day5-evidence-audit/audit_result.json)记录 29/29 项通过、退出 0，本次没有失败检查或重跑。检查包含 96 个源码文件与代码 A 的字节一致性、八个 BGE 资产、全部 855,611 个训练事件的严格历史前缀、独立秩和 AUC/事件加权 GAUC/排名公式重算，以及 checkpoint 绑定。每个模型另从保存权重手工复算 3 个真实冷目标 logit；MLP 最大误差 `2.980232238769531e-7`，DIN `2.682209014892578e-7`，均小于容差 `2e-5`。审计不重训、不重新编码 BGE，也不独立重排全部神经分数；不能把从保存排名重算指标描述为重新执行了所有神经打分。

**新克隆复验已完成：** [克隆 run.json](../reports/runs/day5-clean-clone/run.json)记录 `completed`、退出 0，十个执行步骤全部退出 0；新环境、MovieLens 新下载和 BGE 新下载标记均为 true。克隆重新通过 **174 项测试**，按相同生产实现重新编码并训练两模型，synthetic **51/51**、MovieLens **57/57** 个产物均 `all_bytes_identical=true`、`mismatches=[]`，训练前后克隆工作区干净。

克隆整体从 **11:21:34.958943 到 11:53:40.073211 +08:00**，共 **1,925.114268 秒**；其中 MovieLens 命令从 **11:25:42.781542 到 11:53:39.566740**，共 **1,676.785198 秒（约 27 分 57 秒）**，同样包含编码、两模型训练和评测，不是纯反向传播时间。该证据限定于**同机、相同固定软件版本与 CPU 配置**的新克隆重训；不承诺换 CPU、GPU、操作系统或依赖版本仍逐字节一致，也不把复现一致当作模型有效性的额外提升。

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

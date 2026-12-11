# RoleRec-LLM

**原总Day6–7的可执行推荐工程已完成真实训练、推理和日志归档。** 本项目使用MovieLens评分与日志内后续评分代理研究召回/排序，不能冒称角色平台CTR、对话深度或线上业务改善。完整实现、分母和失败见[最终实验](docs/experiments/2026-12-12-completion.md)、[逐项验收](reports/completion_requirement_evidence.json)。

实际链路：固定时间/构造未见物品切分 → 本地Qwen语义扩写与BGE/CLIP → ID/内容/LogQ/SASRec/InfoNCE → FAISS多路召回 → DIN+MMoE/PLE双任务精排 → 本地Top15严格重排。最新223项测试通过，五个正式阶段全部exit0、起点干净且源码未变；代码和日志分别提交，详细SHA与原始输出保留。

| 真实结果 | 数值与边界 |
| --- | --- |
| LogQ / Popularity Recall@20 | 0.074299 / 0.072463；单seed、既有test，不称显著提升 |
| LLM内容 / 多模态 / Adapter Recall@20 | 0.045130 / 0.045978 / 0.022600，均较弱；Adapter冷@20为17/409 |
| 实际模型与图像 | Qwen扩写388/400格式通过；真实CLIP海报16/3883，语义与图像匹配未人审 |
| 实际Top15重排 | 2/60严格成功、58回退；NDCG/ILD未改善，P99 8.194秒，非线上SLA |

[标签与协议](docs/completion_scope.md) · [六组召回教程](docs/completion_retrieval.md) · [候选/FAISS/重排教程](docs/completion_chain.md) · [推荐理论和三项业务假设](docs/completion_theory.md) · [原计划十题](docs/completion_algorithms.md)。共同Day1–2基础练习采用[已推送的固定版本](https://github.com/FishBall30/AgentPostTrain/tree/5a25ed038f90e016ee1dd616e87c7687c1108768/practice/common_practice)，包含真实训练日志；AI材料齐全不等于用户已闭卷掌握。个人产品体验、手推与三场真人模拟保持待本人完成。

以下Day2–5原文和“当时待办”保留为历史，PLE/FAISS/LLM链路的当前状态以上方最终实验为准。

> **当前阶段：Day 5 MLP / 简化 DIN 已完成正式训练与独立证据审计，实际日期 2026-12-11。** 174 项测试、六个正式阶段、29 类审计检查通过。DIN 的观测评分 GAUC 略高于 MLP，但两者全目录排名都弱于 Popularity，人工冷查询 Top50 均无命中。全新克隆重训通过：synthetic 51个、MovieLens 57个产物逐字节一致，克隆前后源码干净。

## Day 5：从召回评分进入偏好排序

沿用冻结 BGE 384 维特征与 MovieLens 固定切分，使用全部观测训练评分做二分类：评分 >=4 为正例，1–3 为低评分负例。两组均训练 5 轮，仅用验证 GAUC 选择最早最佳检查点。MLP 使用历史平均池化；简化 DIN 用候选相关、未做 softmax 归一化的激活权重。训练历史只含当前事件之前的正评分，验证/测试历史固定为训练期正评分，最多 20 条。

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v
.venv/Scripts/python.exe scripts/train_ranker.py --mode synthetic --output data/processed/day5-synthetic-manual
.venv/Scripts/python.exe scripts/train_ranker.py --mode movielens --output data/processed/day5-movielens-manual
```

环境沿用 [Day 4 锁文件](requirements/day4.lock.txt)，CPU float32 单线程，不新增依赖。每次输出必须是新目录。正式归档使用 `scripts/record_day5.py --mode both`，要求源码先提交且工作区干净；开发可用 `--allow-dirty --validation-only` 保存源码快照且不评分测试集。专用合成样例 `synthetic-ranking-day5` 只验证逻辑，不代表真实推荐效果。

本阶段实现的是评分偏好模型与离线全目录评分，不等于线上 CTR，也没有组成 FAISS 召回 TopN 后的端到端服务。PLE 需要独立且有业务依据的第二类标签，仍按 [数据契约](data/README.md) 保留为待办。逐步讲解见 [Day 5 教程](docs/day5_walkthrough.md)、[面试追问](docs/day5_interview.md) 和 [本轮任务与剩余范围](docs/day5_scope.md)。

### Day 5 实测结果与证据

正式源码 A `e6c0ac6d592a6a21e31dcee3e9a36b41875270ee` 已提交推送。[正式运行](reports/runs/20261211T105355471311+0800-day5/run.json)起点干净、期间源码未变；两模型各用855,611条训练评分、5轮、8,360次更新，均按验证GAUC选epoch5。MLP/DIN分别324,449/328,610个可训练参数，BGE冻结。

| 方法 | 测试 AUC | 测试 GAUC | NDCG@10 | Recall@20 |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 未测该任务 | 未测该任务 | 0.019716 | 0.072463 |
| Day4 内容双塔（历史） | 未测该任务 | 未测该任务 | 未测此 K | 0.047955 |
| Day5 MLP | 0.744099 | 0.729211 | 0.007656 | 0.028886 |
| Day5 简化 DIN | 0.746024 | 0.730180 | 0.006781 | 0.030087 |

观测指标使用26,737条评分；GAUC有效用户514/587、有效事件26,380/26,737。全目录排名使用14,159条高分单目标查询。人工冷切片802条观测、409条高分查询，两个模型@10/20/50均零命中；冷GAUC的事件覆盖率只有550/802，不能隐去分母。DIN并非每个指标都好，单seed也不能声明统计显著或线上提升。

原始[训练日志](reports/runs/20261211T105355471311+0800-day5/movielens_train.stderr.txt)、[测试日志](reports/runs/20261211T105355471311+0800-day5/tests.stderr.txt)、[全部切片](reports/runs/20261211T105355471311+0800-day5/movielens.summary.json)和[实验报告](docs/experiments/20261211T105355471311+0800-day5.md)均已保存。[独立审计](reports/runs/day5-evidence-audit/audit_result.json)29/29通过，逐条核对训练历史并从原始预测重算指标；它不重新训练或独立重排所有神经分数。完整归档1637.846924秒，MovieLens命令1592.800046秒含编码/两模型训练/评测，不能当在线延迟。[全新克隆重训](reports/runs/day5-clean-clone/run.json)已完成：新环境、新官方数据/BGE下载，174tests通过，synthetic 51 / MovieLens 57产物逐字节一致，10个执行阶段均exit0，克隆工作区保持干净。该证据限定于本机固定版本和配置，不保证跨硬件逐位一致。

以下为已完成的 Day 4 历史记录：122 项测试、六个执行阶段通过；新克隆两种模式各 29 个产物逐字节一致，独立审计 10/10 项通过。

## Day 4：内容如何进入冷物品召回

MovieLens 的原始 `title + genres` 由冻结的 `BAAI/bge-small-en-v1.5` 编码，固定 revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`，CLS pooling 后 L2 归一化得到 384 维向量。八个官方资产约 134.5 MB，来源、许可与哈希见 [模型清单](data/manifests/bge-small-en-v1.5.json)。本轮使用真实预训练编码器推理，训练的是下游推荐双塔，BGE 参数保持冻结。

用户塔继续使用训练正例 ID；物品塔将训练 ID 向量与 384 维内容拼接后投影。没有训练 ID 的物品使用固定零 ID 向量加真实内容，避免随机冷 ID 冒充学习。没有正例用户 embedding 时仍回退训练 Popularity。沿用 Day 2 切分、候选与指标，以及 Day 3 的八项训练超参数；每轮只用验证 Recall@20 选最早最佳 checkpoint，选择冻结后最终测试一次。

```powershell
Set-Location D:\learning\interview_prep\projects\RoleRec-LLM
python scripts/setup_day4.py
.venv/Scripts/python.exe scripts/fetch_bge.py
.venv/Scripts/python.exe scripts/train_content_retriever.py --mode synthetic --output data/processed/day4-synthetic-manual
.venv/Scripts/python.exe scripts/train_content_retriever.py --mode movielens --output data/processed/day4-movielens-manual
```

MovieLens 输入需已按下方 Day 2 入口取得；两种模式的输出都必须在本地 `data/processed` 的新目录，禁止覆盖。环境固定 torch `2.15.0+cpu` / Transformers `4.57.6`，CPU float32 单线程，依赖见 [day4.lock.txt](requirements/day4.lock.txt)。逐步原理、证据路径和面试追问见 **[Day 4 内容冷启动教程](docs/day4_walkthrough.md)**。

本轮是文本内容特征实验，**没有 LLM 语义扩写、图像或多模态对齐、DIN/PLE、ANN、线上 CTR/对话深度结果**。一组 seed/config 不能证明稳定收益；Day 3 测试已被查看，不称全新未触及测试。BGE 预训练晚于 MovieLens 历史窗口，外部预训练语料未由本项目独立审计，不能把结果描述为当年的无外部知识历史重放。

### Day 4 正式结果：少量冷查询命中，总体退化

[正式运行](reports/runs/20261207T124831604769+0800-day4/run.json)绑定干净源码 A `c04287c56819ce81c388fa87e8cad8938ef8e693`，运行期间源码未变；synthetic/MovieLens 各保存29个产物，两种模式独立切分重建及冻结历史基线协议核对通过。实际编码3,883个目录物品，384维，token长度13–39，无截断；下游推荐模型有331,872个可训练参数，BGE的33,360,000个参数冻结。完整[实验说明](docs/experiments/20261207T124831604769+0800-day4.md)保留范围与限制。

按验证总体Recall@20选中epoch1。以下三者均使用同一14,159条测试正例事件和全目录候选协议；Day3为固定历史结果，不在本轮重调参。

| 方法 | Recall@20 | NDCG@20 | Recall@50 | NDCG@50 |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0724627445 | 0.0274555987 | 0.1476092944 | 0.0422577488 |
| Day3 ID双塔 | 0.0596087294 | 0.0235869537 | 0.1054452998 | 0.0326875189 |
| Day4 ID+冻结BGE | 0.0479553641 | 0.0195102010 | 0.0809379193 | 0.0259875726 |

人工冷切片409条查询中，Day4在Top20命中 **3/409**、Top50命中 **11/409**；这是查询事件命中数，不是不同冷物品数量。该切片401条走内容打分、8条回退Popularity，不等于405条existing_user/4条new_user的用户切片。整个测试集有370条无用户embedding查询。训练loss下降但后四轮验证Recall@20低于第一轮，不能据此声称总体改善，也不能唯一归因过拟合。

MovieLens命令含编码、训练、验证/测试和基线对照共 **159.295203秒**，完整正式归档 **194.077269秒**，不是纯反向传播时间。原始统计与完整切片见[汇总](reports/runs/20261207T124831604769+0800-day4/movielens.summary.json)、[历史基线核对](reports/runs/20261207T124831604769+0800-day4/movielens.baseline_comparison.json)、[训练日志](reports/runs/20261207T124831604769+0800-day4/movielens_train.stderr.txt)及[测试日志](reports/runs/20261207T124831604769+0800-day4/tests.stderr.txt)。[新克隆复验](reports/runs/day4-clean-clone/run.json)重新建立环境、下载官方数据与 BGE 并重复编码训练，122 项测试通过，synthetic / MovieLens 各 29 个产物逐字节一致，克隆工作区保持干净。[独立审计](reports/runs/day4-evidence-audit/audit_result.json)10/10 项通过：核对 75 个源码文件、3883×384 特征绑定、全部验证/测试查询指标及旧基线候选，并从 checkpoint 单独重算 3 个真实冷目标分数；审计本身不重训或重复 BGE forward。

## Day 3 已完成状态（历史保留）

**Day 3 CPU 小型 ID 双塔已完成正式训练、评价与独立克隆复验，首轮未超过 Popularity。实际日期：2026-12-06。** 80 项测试通过；同一协议下测试 Recall@20 为双塔 **0.059609**、Popularity **0.072463**。负结果、训练过程和源码版本均保留；新环境重训的两种模式各 26 个产物字节一致。LogQ、LLM 增强、DIN/PLE、ANN 和 GPU 训练不属于该阶段成果。

## Day 3 的学习与运行入口

先读 **[Day 3 双塔训练逐步讲解](docs/day3_walkthrough.md)**。本阶段使用两个独立的 MLP 塔（embedding 32、hidden 64、output 32），只从训练正例建立 ID 词表；批内负例屏蔽已知正例和重复物品，使用温度交叉熵训练。候选与查询沿用 Day 2，执行精确点积全目录排名。

已知用户的未知物品统一分数 `-2`；已知物品的归一化点积在 `[-1,1]` 范围内。无训练正例 embedding 的用户回退到训练正例 Popularity。`new_user` 仍按“无任何训练评分”定义，所以它不等于“无 embedding”。同分一律按数值 item_id 升序。

MovieLens 配置固定 CPU 单线程、seed=20261206、5 epochs、batch=256、lr=0.001、weight_decay=0.0001、temperature=0.1。两塔使用 ReLU，每 epoch 打乱全量正例；整批无有效负例时跳过 optimizer。只按 epoch 1–5 的验证总体 Recall@20 选择 checkpoint，相同分数取最早 epoch；冻结选择后最终测试一次，不以测试结果调参。

本机使用 `.venv` 中的 PyTorch `2.15.0+cpu`，依赖固定在 [day3.lock.txt](requirements/day3.lock.txt)。先进入仓库，再从合成样例开始；两个输出目录必须尚不存在：

```powershell
Set-Location D:\learning\interview_prep\projects\RoleRec-LLM
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
.\.venv\Scripts\python.exe scripts/train_retriever.py --mode synthetic --output data/processed/day3-synthetic-manual
.\.venv\Scripts\python.exe scripts/train_retriever.py --mode movielens --output data/processed/day3-movielens-manual
```

本机路径在其他机器替换为实际克隆目录，每条命令后检查 `$LASTEXITCODE`。MovieLens 训练使用 [movielens_day3.json](configs/movielens_day3.json)，合成样例使用独立的 [synthetic_day3.json](configs/synthetic_day3.json)；二者均沿用对应 Day 2 切分配置。完整参数见[训练入口](scripts/train_retriever.py)和[Day 3 教程](docs/day3_walkthrough.md)。

**本次正式训练已完成，所选 checkpoint 为 epoch 1，测试结果低于 Popularity。** 具体计数和原始证据见下方结果；再次运行应保留新目录和实际配置，不覆盖首轮记录。代码提交后，在干净工作区归档两种模式：

```powershell
.\.venv\Scripts\python.exe scripts/record_day3.py --mode both
```

[归档器](scripts/record_day3.py)默认检查源码工作区干净，开发运行须显式 `--allow-dirty` 并保存快照；保留子进程原始退出码、stdout/stderr 和独立 split 重建证据。[独立克隆复验器](scripts/verify_day3_clone.py)基于成功的干净源码记录，从 GitHub 全新克隆指定提交、建立新 venv、重新下载数据、重复训练并逐产物比较哈希；本次已实际通过，见[克隆复验记录](reports/runs/day3-clean-clone/run.json)。环境与结果见[环境说明](requirements/README.md)及[实验索引](docs/experiments/README.md)。

## Day 2 数据与基线入口（保留）

下面是已完成的 Day 2 标准库数据/基线入口，历史环境为 Windows / Python 3.14.6 与 Git。Day 3 训练另需经过确认的 PyTorch 环境；不能在未配置模型依赖的解释器里据此推定新增模型测试也能执行。源码以 Python 3.11+ 语法为基线，未逐一验证其他版本。

```powershell
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/run_baseline.py --mode synthetic --output data/processed/my-first-synthetic
```

第二条命令使用原创合成样例，输出切分 ID、排除记录、冷物品清单、逐查询预测和分组指标。再次运行时选择新的输出目录；脚本拒绝覆盖旧证据。合成样例指标只验证程序行为，不能当成 MovieLens 效果。

真实 MovieLens 运行：

```powershell
python scripts/fetch_movielens.py
python scripts/run_baseline.py --mode movielens --output data/processed/my-first-movielens
```

若本机默认 TLS 信任链失败，可以显式指定已安装的可信 CA 包。本机当前可用路径如下（旧运行日志保留当时的 mingw64 路径）：

```powershell
python scripts/fetch_movielens.py --ca-bundle 'C:\Program Files\Git\ucrt64\etc\ssl\certs\ca-bundle.crt'
```

该选项保留证书链与主机名校验。原始数据和真实用户级产物保留在 Git 忽略目录。源码提交后执行 `python scripts/record_run.py --mode both`，归档测试、两类基线、独立切分重建、检查日志与源码版本；未提交代码的开发运行需显式 `--allow-dirty` 并保存源文件快照。

先阅读 **[Day 2 逐步讲解与面试追问](docs/day2_walkthrough.md)**，再查 [真实实验索引](docs/experiments/README.md)。

## 目标与业务边界

本项目以公开推荐数据为起点，研究“交互稀少的新物品如何利用文本语义获得推荐”的问题。AI 角色社区是场景设计背景，候选公开数据中的电影或商品不会因为改名而变成真实 AI 角色交互。

- 数据来自 [MovieLens 1M 官方入口](https://grouplens.org/datasets/movielens/1m/)，已核验官方说明并下载到本地忽略目录，归档 MD5/SHA-256、字段与使用边界；见 [数据清单](data/manifests/movielens-1m.json)。不公开原始数据或真实用户级衍生记录。
- MovieLens 的评分或采样交互构成**评分偏好/隐式反馈代理任务**，不能据此声称测得真实点击率、对话深度、留存或在线收益。
- 第一阶段优先使用有来源的物品文本；封面图像和多模态对齐保留为后续目标，只有取得合适数据、确认使用许可并实际实现后，才标记为“多模态已完成”。
- 任何性能提升均待实验验证。无提升、退化或失败结果也需要记录；不预填简历数字。

## 实现路线与完成条件

下表区分当前实现与后续路线；运行结论以实际实验记录为准。

| 阶段 | 计划实现 | 可核验的完成条件 |
| --- | --- | --- |
| 数据基线（已实现） | 下载与校验、严格解析、固定评分阈值、时间切分、人工 item-holdout | 输出固定 ID 清单、排除计数、哈希；检查冷集隔离与独立重建 |
| Popularity（已实现） | 只统计训练正例；固定全目录候选协议 | 输出 Recall@20/50、NDCG@20/50、逐查询结果及冷/新用户切片 |
| ID 双塔（Day 3 已训练评价） | 训练正例词表、独立 MLP 两塔、masked in-batch CE、CPU 精确点积检索 | 已记录同协议指标、回退覆盖、checkpoint 加载和独立 split 重建；首轮未超过 Popularity |
| 冻结文本内容双塔（Day 4） | 固定 BGE CLS+L2，ID/384维内容拼接投影，未知物品零 ID | 正式122项测试通过；冷查询少量命中但总体退化；新克隆两模式各29产物一致、独立审计10/10通过 |
| 召回扩展 | 适用的 LogQ 纠偏、近似向量索引及其他召回模型 | 说明真实采样分布、重复/mask 规则；分开测模型排名与索引近似损失，当前未实现 |
| 进一步语义增强 | LLM 结构化语义扩写、独立语义/协同对齐损失 | Day 4 先编码原始文本；扩写与额外对齐仍未实现，后续分开比较 |
| 排序（Day5 MLP/简化DIN已训练评价） | 均值MLP与目标相关历史激活，严格历史与观测AUC/GAUC | 174tests与正式训练、29类证据审计通过；部分分类指标略有差异，全目录仍低于基线；DeepFM/MMoE仍待独立前提与对照 |
| 多目标 | 在第二目标有独立、合理标签依据时实现 PLE | 记录两个目标的来源、缺失标签处理与损失权重；没有对话标签时，不命名为“对话深度预测” |
| 扩展 | 序列/多兴趣召回、授权图像特征与多模态对齐、LLM Listwise 重排 | 每项独立说明实现和验证状态；重排增加准确性、多样性、成本与延迟比较 |

冷启动实验采用**时间划分 + 人工 item-holdout**：从训练交互中完全移除选定冷物品，并固定其 ID 清单。该协议用于受控比较，不自动代表自然新上架物品；如后续取得可信上架时间，可另建自然冷启动评价。完整规则见 [数据契约](data/README.md)。

## 仓库导航

| 位置 | 用途 |
| --- | --- |
| [data/README.md](data/README.md) | 数据来源、代理标签、切分、许可和评测契约 |
| [data/manifests/dataset.template.json](data/manifests/dataset.template.json) | 数据版本与获取信息模板；须用实际信息填写 |
| [data/samples/README.md](data/samples/README.md) | 可公开样例的边界说明 |
| [src/rolerec/](src/rolerec/) | 数据解析、切分、排名指标及召回模型实现 |
| [docs/day3_walkthrough.md](docs/day3_walkthrough.md) | 双塔、批内负例、未知 ID、选择协议与面试追问 |
| [docs/day4_walkthrough.md](docs/day4_walkthrough.md) | 冻结 BGE、内容投影、冷物品分支、固定历史基线与局限 |
| [docs/day5_walkthrough.md](docs/day5_walkthrough.md) | 时间历史、MLP/DIN、AUC/GAUC、正式结果与复现 |
| [docs/day5_interview.md](docs/day5_interview.md) | STAR、五个追问、手算练习与业务假设 |
| [docs/day5_scope.md](docs/day5_scope.md) | 原计划映射、已完成边界和真实待办 |
| [configs/README.md](configs/README.md) | 数据、训练、评测配置约定 |
| [requirements/README.md](requirements/README.md) | 环境与依赖记录约定 |
| [scripts/README.md](scripts/README.md) | 获取、切分、基线和运行归档入口 |
| [tests/README.md](tests/README.md) | 手算与契约测试覆盖范围 |
| [docs/templates/experiment.md](docs/templates/experiment.md) | 实验问题、结果与局限模板 |
| [docs/templates/run.json](docs/templates/run.json) | 单次运行元数据模板 |
| [docs/templates/daily.md](docs/templates/daily.md) | 每日实际工作与下一步记录模板 |
| [docs/experiments/README.md](docs/experiments/README.md) | 实验记录索引约定 |
| [reports/runs/README.md](reports/runs/README.md) | 原始结果、指标和产物的保存约定 |

## 如何开始与如何复现

Day5 已完成的训练与审计见上方；当前入口是 `scripts/train_ranker.py`、`scripts/record_day5.py`、`scripts/verify_day5_clone.py`，沿用Day4环境锁。详见[Day5正式实验](docs/experiments/20261211T105355471311+0800-day5.md)，再次执行需使用新输出目录。以下Day2/3/4入口与事实继续作为历史记录保留。

Day 2/3 入口和历史结果保留，Day 4 实际接口见上方与教程。Day 4 正式归档使用 `.venv/Scripts/python.exe scripts/record_day4.py --mode both`，默认要求干净源码；开发需 `--allow-dirty` 留快照。归档器核验 [Day 3 固定证据](data/manifests/day4_baseline.json)和协议一致性，并独立重建切分。本次正式运行、[新克隆复验](reports/runs/day4-clean-clone/run.json)与[独立证据审计](reports/runs/day4-evidence-audit/audit_result.json)均已实际完成，退出码为 0。后续扩展不能把未经运行的结果写成完成项。

1. 先确认候选数据的使用条件和可用字段，填写数据清单，固定文件校验值及数据版本。
2. 实现最小解析器和时间/冷启动切分，检查样本交叉、未来历史、冷物品交互泄漏和候选池规则。
3. 实现 Popularity 基线及评测器，用能手工核对的小案例检查排名指标与过滤逻辑。
4. 加入 ID 双塔和语义模型，在同一协议下保存预测及真实指标，再扩展排序、多目标和重排。
5. 每个正式实验先固定代码版本、配置、模型/数据版本与环境，保存完整命令、运行日志、退出状态和原始指标。
6. 在独立目录从远端克隆，按实际命令重跑小规模实验；通过后才在本页补充“已验证复现步骤”。

Day 3 选择 CPU 小模型，依赖与实际运行时间以日志为准；CPU 单线程和固定 seed 不承诺跨平台或 CPU/GPU 逐位一致。不能仅凭安装成功宣称训练、评测或 GPU 复现成功。MovieLens 源数据、用户级预测、ID 映射和 checkpoint 仅保留在本地忽略目录，公开聚合结果、配置、哈希与日志；原创合成样例的轨迹与检查产物可公开。

## 实验与提交要求

- 每项结果绑定 `run_id`、运行所用源代码 commit、数据划分、模型 revision、配置、种子、环境和实际命令；注明工作区是否有未提交变更。
- 测试集固定后不用于选择阈值、超参数、语义提示词或模型。调参使用验证集，最终测试结果保留失败与退化项。
- 先提交实现与配置，再运行实验；后续结果提交引用运行时的源代码 commit。不要为了让实验记录包含自己的 commit 而循环改写文件。
- 当天有真实工作就及时提交并推送，提交消息说明实际变化；不做空提交、不倒填日期、不提前写“达到指标”。
- README 中的结论应能追到实验记录、逐查询输出和计算指标的代码。大文件保存方式、对外可见性和校验值另行记录，不以一张截图替代原始结果。
- 不提交 API 密钥、私有凭据或未获许可的数据；公开样例使用原创、合成或明确允许再分发的材料，并标明来源与性质。

## Day 2 已有正式结果

| 项目 | 状态 |
| --- | --- |
| 目录与文档骨架、日志模板 | Day 1 脚手架范围 |
| 数据下载、字段与许可核验 | 已完成官方文件校验；原始数据本地保留 |
| 数据处理、切分与防泄漏检查 | 46 项测试通过；完整处理 1,000,209 条评分；独立切分重建哈希一致 |
| 模型训练、检索与排序 | Day 2 未完成；Day 3 状态单列，不改写历史 |
| Popularity Recall / NDCG | 固定协议下测试 Recall@20=0.072463，NDCG@20=0.027456；409 个人工冷查询 @20/@50 均未命中 |
| AUC / GAUC、性能消融 | 尚未实现或运行 |
| 多模态、PLE、LLM 重排 | 计划项，尚未实现 |
| 清洁克隆端到端复现 | 源码 A 已从 GitHub 全新克隆、重新获取数据并复验；两种模式各 11 个切分/评测产物哈希一致 |

正式结果基于源码 `aaf723554a008f52dac091e3f8dd63c8a4afbdea`，测试总体分母为 14,159 个正例事件，非用户宏平均。完整精度、分母、配置、失败记录和复现证据见 **[Day 2 正式实验](docs/experiments/20261206T113810899036+0800-day2.md)**。以上是离线评分偏好代理结果，不是线上业务收益。

## Day 3 正式结果：保留首轮负结果

正式运行 `20261206T125316773624+0800-day3` 使用干净源码 `63e976afcacbd160cf927e96381018d5d6bdd265`，80 项测试通过，所有阶段退出码为 0，运行期间源码与输入未变，两种模式的独立 split 重建一致。[实验记录](docs/experiments/20261206T125316773624+0800-day3.md) · [run.json](reports/runs/20261206T125316773624+0800-day3/run.json) · [MovieLens 完整汇总](reports/runs/20261206T125316773624+0800-day3/movielens.summary.json)

MovieLens 保留训练评分 855,611 条，其中正例 **495,343 条**；训练正例词表有 6,030 个用户、3,311 个物品。每轮 1,935 次更新，5 轮共 9,675 次；本次无有效负例行和跳过 batch 的数量均为 0。

| Epoch | 训练 loss | 验证 Recall@20 | 选择 |
| --- | --- | --- | --- |
| 1 | 5.3018727006 | 0.0639001405 | 最高，选中 |
| 2 | 5.2317818241 | 0.0544212064 | 未选 |
| 3 | 5.0563113548 | 0.0454382629 | 未选 |
| 4 | 4.9295944956 | 0.0417458874 | 未选 |
| 5 | 4.8341064439 | 0.0432889697 | 未选 |

选中 epoch 1 的 checkpoint 加载后才进入最终测试。下表为同一 **14,159 个正例事件查询**的结果，按事件平均；两种方法的逐查询候选数范围均为 1,861–3,783：

| 方法 | Recall@20 | NDCG@20 | Recall@50 | NDCG@50 |
| --- | --- | --- | --- | --- |
| Popularity | 0.0724627445 | 0.0274555987 | 0.1476092944 | 0.0422577488 |
| ID 双塔（epoch 1） | 0.0596087294 | 0.0235869537 | 0.1054452998 | 0.0326875189 |

409 条人工冷物品查询中，两种方法的 Recall/NDCG @20/@50 均为 0。283 条 `new_user` 查询的结果与 Popularity 相同，因为使用该回退；无用户 embedding 的查询实际为 **370 条**，另有 87 条来自仅有训练低分的 existing_user，不能误写成 370 个新用户。测试目标无 embedding 的查询为 462 条，也不等于人工冷查询数。

MovieLens 训练命令含逐轮验证、最终测试及 Popularity 对照耗时 **174.121676 秒**；整个正式归档约 **205.99 秒**，不是纯反向传播耗时。原始[训练输出](reports/runs/20261206T125316773624+0800-day3/movielens_train.stderr.txt)和[测试输出](reports/runs/20261206T125316773624+0800-day3/tests.stderr.txt)保留，包含未安装可选 NumPy 的原始提示。

**结论：本次固定配置的 ID 双塔没有超过 Popularity。** 记录中的训练 loss 下降没有转化为全目录排名改善，也不能推出时间外推能力提升。现有单 seed、单配置结果无法唯一归因于过拟合、采样偏差或其他因素；不据测试结果改参数重跑追求提升。后续对照应在验证集设计、记录改动与假设，并保留本次负结果。

Day 3 [独立克隆复验已完成](reports/runs/day3-clean-clone/run.json)：从 GitHub 全新克隆源码 A，新建 venv、安装固定依赖、重新从官方来源下载数据，80 项测试和两种模式训练均通过。synthetic / MovieLens 各 **26 个产物**哈希全部一致，`all_bytes_identical=true`，退出码为 0，克隆源码工作区保持干净。这比本地 split 重建覆盖更多环节，但结论仍限于本次固定平台与环境。

另有[独立标准库证据审计](reports/runs/day3-evidence-audit/result.json)：正式记录中 56 个源文件与源码 A 的 Git blob 字节一致，输入/产物哈希及全部切片指标重新核对通过。该审计从已保存预测与目标排名重算指标，不重新执行神经前向或优化；它与上述真实重训复验提供不同的证据。

## 面试展示的证据目标

最终展示应能够回答：为什么这样构造标签与冷集；测试时候选池有多大；未见物品的 ID 如何处理；语义特征是否使用未来信息；一次失败实验是什么；某项收益来自哪一处改变。届时通过“代码 → 固定配置 → 运行记录 → 逐样本结果 → README 结论”逐项说明，目前不把这些目标写成已完成经历。

## Day 1 骨架检查

2026-12-06 已实际通过骨架检查：文件与模板、文档链接、Git 忽略规则。此结果不包含算法测试、训练或模型效果。

在本仓库根目录运行：

```powershell
python scripts/check_scaffold.py
```

此命令只验证文件、模板、文档链接与 Git 忽略规则，不代表模型或算法验证。实际记录见 [运行产物](reports/runs/README.md)。

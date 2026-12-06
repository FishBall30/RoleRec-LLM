# RoleRec-LLM

面向 AI 角色推荐场景的离线推荐实验项目：计划从可解释的召回基线出发，逐步实现语义增强冷启动召回、排序和有标签依据的多目标学习，并用可复查的实验记录说明效果与限制。

> **当前状态：Day 2 数据与 Popularity 基线。实际日期：2026-12-06。** 已实现严格解析、固定时间/人工冷启动切分、防泄漏检查、Popularity 与 Recall/NDCG 评测、可复现 CLI 和测试。实际执行结果见实验索引；双塔、LLM 增强、DIN/PLE、GPU 训练尚未实现。

## 运行今天的闭环

仅依赖 Python 标准库和 Git。当前实际运行环境为 Windows / Python 3.14.6；源码以 Python 3.11+ 语法为基线，未逐一验证其他版本。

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

若本机默认 TLS 信任链失败，可以显式指定已安装的可信 CA 包。本机实际使用：

```powershell
python scripts/fetch_movielens.py --ca-bundle 'C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt'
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
| 召回基线 | Popularity、ID 双塔、向量检索；逐步加入 In-Batch Negatives 与适用的 LogQ 纠偏 | 在同一候选池与评价样本上输出 Recall@20/50、NDCG 及逐查询结果；说明负采样分布和未见 ID 处理 |
| 语义增强 | 文本编码、缓存 LLM 结构化语义扩写、语义/协同投影与对齐 | 对比原始文本、扩写文本和 ID 基线；分别报告常规集与人工冷集，固定其他实验条件 |
| 排序 | 简单排序基线与 DIN；按实际需要加入 DeepFM、MMoE 对照 | 明确历史截断、候选集、标签、AUC/GAUC 口径，并完成独立测试集评估 |
| 多目标 | 在第二目标有独立、合理标签依据时实现 PLE | 记录两个目标的来源、缺失标签处理与损失权重；没有对话标签时，不命名为“对话深度预测” |
| 扩展 | 序列/多兴趣召回、授权图像特征与多模态对齐、LLM Listwise 重排 | 每项独立说明实现和验证状态；重排增加准确性、多样性、成本与延迟比较 |

冷启动实验采用**时间划分 + 人工 item-holdout**：从训练交互中完全移除选定冷物品，并固定其 ID 清单。该协议用于受控比较，不自动代表自然新上架物品；如后续取得可信上架时间，可另建自然冷启动评价。完整规则见 [数据契约](data/README.md)。

## 仓库导航

| 位置 | 用途 |
| --- | --- |
| [data/README.md](data/README.md) | 数据来源、代理标签、切分、许可和评测契约 |
| [data/manifests/dataset.template.json](data/manifests/dataset.template.json) | 数据版本与获取信息模板；须用实际信息填写 |
| [data/samples/README.md](data/samples/README.md) | 可公开样例的边界说明 |
| [src/rolerec/](src/rolerec/) | 数据解析、切分、排名指标和 Popularity 评测 |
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

今天的数据与 Popularity 入口已列在上方。后续神经模型依次遵循以下扩展步骤，不能把尚不存在的模型训练命令当作已完成入口。

1. 先确认候选数据的使用条件和可用字段，填写数据清单，固定文件校验值及数据版本。
2. 实现最小解析器和时间/冷启动切分，检查样本交叉、未来历史、冷物品交互泄漏和候选池规则。
3. 实现 Popularity 基线及评测器，用能手工核对的小案例检查排名指标与过滤逻辑。
4. 加入 ID 双塔和语义模型，在同一协议下保存预测及真实指标，再扩展排序、多目标和重排。
5. 每个正式实验先固定代码版本、配置、模型/数据版本与环境，保存完整命令、运行日志、退出状态和原始指标。
6. 在独立目录从远端克隆，按实际命令重跑小规模实验；通过后才在本页补充“已验证复现步骤”。

依赖版本、模型选择、显存需求和运行时间均待实际环境验证。不能仅凭骨架或安装成功宣称训练、评测或 GPU 复现成功。

## 实验与提交要求

- 每项结果绑定 `run_id`、运行所用源代码 commit、数据划分、模型 revision、配置、种子、环境和实际命令；注明工作区是否有未提交变更。
- 测试集固定后不用于选择阈值、超参数、语义提示词或模型。调参使用验证集，最终测试结果保留失败与退化项。
- 先提交实现与配置，再运行实验；后续结果提交引用运行时的源代码 commit。不要为了让实验记录包含自己的 commit 而循环改写文件。
- 当天有真实工作就及时提交并推送，提交消息说明实际变化；不做空提交、不倒填日期、不提前写“达到指标”。
- README 中的结论应能追到实验记录、逐查询输出和计算指标的代码。大文件保存方式、对外可见性和校验值另行记录，不以一张截图替代原始结果。
- 不提交 API 密钥、私有凭据或未获许可的数据；公开样例使用原创、合成或明确允许再分发的材料，并标明来源与性质。

## 当前结果

| 项目 | 状态 |
| --- | --- |
| 目录与文档骨架、日志模板 | Day 1 脚手架范围 |
| 数据下载、字段与许可核验 | 已完成官方文件校验；原始数据本地保留 |
| 数据处理、切分与防泄漏检查 | 46 项测试通过；完整处理 1,000,209 条评分；独立切分重建哈希一致 |
| 模型训练、检索与排序 | 未完成 |
| Popularity Recall / NDCG | 固定协议下测试 Recall@20=0.072463，NDCG@20=0.027456；409 个人工冷查询 @20/@50 均未命中 |
| AUC / GAUC、性能消融 | 尚未实现或运行 |
| 多模态、PLE、LLM 重排 | 计划项，尚未实现 |
| 清洁克隆端到端复现 | 源码 A 已从 GitHub 全新克隆、重新获取数据并复验；两种模式各 11 个切分/评测产物哈希一致 |

正式结果基于源码 `aaf723554a008f52dac091e3f8dd63c8a4afbdea`，测试总体分母为 14,159 个正例事件，非用户宏平均。完整精度、分母、配置、失败记录和复现证据见 **[Day 2 正式实验](docs/experiments/20261206T113810899036+0800-day2.md)**。以上是离线评分偏好代理结果，不是线上业务收益。

## 面试展示的证据目标

最终展示应能够回答：为什么这样构造标签与冷集；测试时候选池有多大；未见物品的 ID 如何处理；语义特征是否使用未来信息；一次失败实验是什么；某项收益来自哪一处改变。届时通过“代码 → 固定配置 → 运行记录 → 逐样本结果 → README 结论”逐项说明，目前不把这些目标写成已完成经历。

## Day 1 骨架检查

2026-12-06 已实际通过骨架检查：文件与模板、文档链接、Git 忽略规则。此结果不包含算法测试、训练或模型效果。

在本仓库根目录运行：

```powershell
python scripts/check_scaffold.py
```

此命令只验证文件、模板、文档链接与 Git 忽略规则，不代表模型或算法验证。实际记录见 [运行产物](reports/runs/README.md)。

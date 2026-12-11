# Day 4：用冻结文本表征为冷物品提供可学习的输入

实际日期为 **2026-12-07**，Day 4 是仓库推进阶段。原总计划把 RoleRec 放在第 6–7 天；本轮承接已有数据与 ID 双塔，不把阶段编号当作日历日期。本轮允许真实 CPU 编码和小型推荐训练，不沿用 Agent 项目的模型延期作为限制。

**当前状态：正式编码、训练和评价已完成，122项测试通过；人工冷查询有少量命中，但总体指标低于ID双塔与Popularity。** 正式源码为 `c04287c56819ce81c388fa87e8cad8938ef8e693`，第9节给出实际曲线与证据。新克隆复验已完成，两种模式各29个产物逐字节一致；独立证据审计10/10项通过。Day3的80项测试保留为历史，不替代今天的记录。

## 1. 今天要检验什么

[Day 3 正式实验](experiments/20261206T125316773624+0800-day3.md)中，ID 双塔测试 Recall@20 为 0.059609，低于 Popularity 的 0.072463；409 条人工冷物品查询在 @20/@50 均未命中。ID 模型没有这些物品的训练表征，对已知用户统一给 -2 分，不能表达电影内容的差异。

今天的问题是：“在保持数据、候选和训练预算的条件下，加入已有标题与 genres 的冻结文本表征，能否改善人工冷物品排名，同时怎样影响总体结果？”验收要求是输入与训练边界成立、指标可复查、结果可重建，**不是必须跑出提升**。不覆盖首轮负结果，也不同时加入 LogQ、FAISS、DIN、PLE 或生成式扩写，把多个变化混为同一种收益。

## 2. 从原始元信息到 384 维特征

[content_features.py](../src/rolerec/content_features.py)只接收 `Movie(item_id,title,genres)` 目录，不接评分事件、用户历史或目标标签。模板固定为：

```text
Title: <原始标题去除首尾空白>. Genres: <按字符串排序后用逗号连接的原始genres>.
```

例如原创教学文本可以是 `Title: Example Film (2000). Genres: Adventure, Comedy.`；它不是实际数据行或 LLM 生成结果。标题保留数据原有内容，没有联网补剧情、受众画像、人设或图片，也不把电影换名为真实 AI 角色交互。

固定编码器为 `BAAI/bge-small-en-v1.5`，revision：

```text
5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
```

[资产清单](../data/manifests/bge-small-en-v1.5.json)允许八个官方文件，约 134.5 MB，包含实际 `model.safetensors` 权重、配置、tokenizer、pooling 配置和模型卡。小文件核验官方 Git blob SHA1 与固定 SHA256，权重使用官方 LFS 内容 SHA256。模型卡声明 MIT，当前固定 revision 没有独立 LICENSE 文件；保留原始模型卡与 notices，不把项目 MIT 自动套用到 MovieLens。

加载器只读取本地核验文件，`trust_remote_code=False`、`local_files_only=True`、`use_safetensors=True`；要求完整加载，无 missing/unexpected/mismatched keys。执行使用 CPU float32、单线程、eager attention 和 `eval()`，所有 BGE 参数 `requires_grad=False`，推理置于 `torch.inference_mode()`。

对一段文本 `x_i`，取最后一层第一个位置的向量，再归一化：

```text
h_i = BGE(x_i).last_hidden_state[0]       # CLS，384维
c_i = h_i / ||h_i||_2
```

这里不是 mean pooling，不使用 `pooler_output`，也没有另接 sentence-transformers。编码 batch=32，token 上限128，包含 special tokens；先检查全目录长度，超长直接拒绝，不截断后冒充完整标题。非有限或零 CLS 向量被拒绝，CLI 再检查维度和单位范数。

每次运行在 `features/` 保存 `catalog_texts.json`、`features.json` 和 `metadata.json`。这些是本轮计算后的本地缓存；新输出目录会重新编码，不宣称跨运行自动 cache hit。元数据包括模板版本、输入文本哈希、模型文件/revision、pooling、编码配置、token 长度与特征哈希。训练前后核对冻结特征；更换模型、模板或任何字节就必须留下新身份。

## 3. ID 与内容怎样一起进入双塔

阅读 [content_two_tower.py](../src/rolerec/content_two_tower.py)。真实数据配置下：

```text
用户：train-positive user ID → Embedding32 → Linear64 → ReLU → Linear32 → L2 normalize
物品：[train-positive item Embedding32 ; frozen BGE384]
      → Linear(416,64) → ReLU → Linear(64,32) → L2 normalize
评分：用户向量与物品向量的点积
```

两塔独立；物品编码不读取当前目标用户，可以先编码目录再精确点积排名。合成样例使用8维 ID/输出、16维隐藏层，但 BGE 输入仍为384维。

| 情况 | Day 4 行为 |
| --- | --- |
| 用户、物品都有训练正例 ID | 学习的 ID 分量与冻结内容共同进入物品投影 |
| 用户已知，物品没有训练正例 ID | 用固定零 ID 向量与该物品内容，经过同一投影；不使用随机冷 ID |
| 用户没有训练正例 embedding | 仍对整个候选列表使用训练正例 Popularity |
| 候选缺少内容向量或向量不合法 | 明确拒绝，不静默补零或退成正常分数 |

冷物品的零 ID 不是零内容。投影参数可从训练物品学习，但零 ID 分支与训练分布也可能不同，能打分不等于能排对。无 ID 物品不限于人工冷集；非 holdout 但无训练正例的物品也走该分支。

训练只更新用户/物品 ID 与下游 MLP；BGE 和缓存内容不更新。目标沿用 masked in-batch 温度交叉熵，**没有额外的语义—ID 对齐损失**，不把“拼接投影”写成已完成独立 Adapter/InfoNCE 对齐实验。

## 4. 哪些规则必须保持不变

[Day 2 数据契约](../data/README.md)继续有效：评分>=4是正例，训练截至2001-01-01 UTC，验证截至2002-01-01 UTC；人工验证/测试冷集各100个，训练删除二者全部交互，两个评价阶段排除对方的冷事件和冷候选。训练所有评分形成 seen，只有正例训练表征和 Popularity；历史冻结，过滤 seen 时保留当前目标。

每个正例事件一个查询，在静态全目录假设下精确排序；同分按数值 item_id，Recall/NDCG @20/@50 按事件平均。总体、冷/非冷、新/老用户与四组合均报告，零查询切片为 null。`new_user` 仍指无任何训练评分，不等于无正例 embedding。旧记录中370条无用户 embedding 查询包含283条 new_user和87条仅低分用户查询，不能把口径混用。

训练对象只接 train。批内负例仍屏蔽该用户的已知训练正例和重复目标，不能读取 held-out 正例完善 mask；整批没有有效负例时跳过 optimizer。LogQ 尚未实现，不宣称无偏全目录 softmax。

[Day 4 配置](../configs/movielens_day4.json)与 Day 3 八项超参数相同：dim32、hidden64、batch256、5epochs、lr0.001、weight_decay0.0001、temperature0.1、seed20261206。合成配置保持 dim8/hidden16/batch4/seed7。每轮只计算验证，按总体 Recall@20 最大且同分最早选 epoch1–5；选定后加载 checkpoint，再做一次最终 test。checkpoint 含冻结特征和元数据，只用于推理恢复，不含优化器续训状态。

[冻结历史基线清单](../data/manifests/day4_baseline.json)固定 Day 3 源码、证据提交及汇总哈希。归档器核对数据/切分配置、训练超参数、完整 split、评价协议、Popularity 和切片分母；发现差异就拒绝形成成功比较。Day 3 ID 模型不在今天重新调参训练。

即使超参数相同，内容模型的输入与参数量也变化，因此只能说这是预先声明的“ID vs ID+冻结内容”比较，不能唯一归因于 LLM 能力或给出严格的同容量消融结论。

## 5. 时间与外部知识的边界

目录文本对两组冷物品都可见，交互未知。这是“静态元信息已知、训练交互不可见”的实验设置，不等于电影首次上映或当时自然上架；首次评分也不能当上架时间。

BGE 预训练晚于 MovieLens 历史窗口，可能包含较新的电影知识。本项目固定了模型字节与调用方式，但没有独立审计全部外部预训练语料，不能证明它未见过相关电影信息或任何关联数据。训练交互隔离成立与外部预训练数据完全无重合，是两件不同的事。

Day 3 测试结果已经看过。Day 4 仍用验证选择自己的 checkpoint，但沿用的测试不是全新、从未触及的留出集。今天只做一组 seed/config，记录这一开发过程，不声称统计显著、稳定收益或完成线上验证；日后需要新时间窗/新数据和多次预先设计的对照。

## 6. 执行入口与产物

使用 Windows x64 Python3.14，安装器会创建或检查仓库 `.venv`。已安装 Day 3 环境时保留其固定依赖，再补 Day 4 所需包：

```powershell
Set-Location D:\learning\interview_prep\projects\RoleRec-LLM
python scripts/setup_day4.py
.venv/Scripts/python.exe scripts/fetch_bge.py
.venv/Scripts/python.exe scripts/train_content_retriever.py --mode synthetic --output data/processed/day4-synthetic-manual
```

真实数据需先按 Day 2 官方下载入口取得，再运行：

```powershell
.venv/Scripts/python.exe scripts/train_content_retriever.py --mode movielens --output data/processed/day4-movielens-manual
```

两种模式输出都须位于仓库 `data/processed` 的新目录。CLI 还支持 `--data-dir`、`--config`、`--train-config`、`--model-dir`，默认模型目录为 `artifacts/models/bge-small-en-v1.5`；模型加载核验固定 profile，不是传任意模型即可互换。正常返回0，参数/输入/处理异常返回2；每次查看 `$LASTEXITCODE`。失败保留已产生的证据，不生成最终成功 summary。

安装与下载默认使用 Git 自带可信 CA，可通过 `--ca-bundle` 指定现有可信文件，保持 TLS 验证。普通复现不传 `--resolve-lock`，不重写固定锁文件。完整依赖见 [day4.lock.txt](../requirements/day4.lock.txt)，实际运行需记录环境，不能从安装成功推断训练完成。

| 本地输出 | 用途 |
| --- | --- |
| `split/` | 与旧协议对应的清单、归账与哈希 |
| `features/` | 文本/向量缓存及模型、模板、特征身份 |
| `epoch-<n>.json`、`validation-epoch-<n>/` | 实际训练与验证曲线 |
| `checkpoint-epoch-<n>.json` | 验证严格改善时保存的完整推理检查点 |
| `evaluation/`、`popularity/` | 所选模型与当前协议 Popularity 的逐查询记录及汇总 |
| `summary.json` | 所选epoch、特征覆盖、输入前后哈希、回退计数、限制 |

实际 MovieLens 文本、特征、用户级预测、ID 映射和 checkpoint 保留本地，不推送；公开聚合计数/指标、哈希、命令和日志。原创合成样例允许公开，仍应控制向量和检查点体积。文本缓存哈希不是再分发许可。

## 7. 验收与可查证据

单元测试使用原创小数据和明确的假编码器，覆盖文本构造、CLS/L2、长度/非有限值、冻结特征、冷 ID、回退、checkpoint、CLI 输出保护和选轮。假编码器通过只能证明相应接口/逻辑；本次正式synthetic与MovieLens管线另外真实加载BGE、执行forward和下游训练，证据见第9节。

开发归档与正式归档分别使用：

```powershell
.venv/Scripts/python.exe scripts/record_day4.py --mode both --allow-dirty
.venv/Scripts/python.exe scripts/record_day4.py --mode both
```

第一条标 dirty 并保存快照；第二条须在源码提交后保持干净。归档包括测试、两种模式的真实编码/训练、独立 split 重建、冻结历史基线核对及骨架检查，保存源码与输入哈希、实际时间、stdout/stderr和退出码。两条是不同阶段入口，不要在未提交开发改动时把正式运行误当可执行下一步。

[verify_day4_clone.py](../scripts/verify_day4_clone.py)接受 `--reference-run <成功干净run.json>`、`--output <新日志目录>`、`--ca-bundle <有效CA>`，从 GitHub 新克隆固定源码、新建环境、重新下载官方 MovieLens 与 BGE、再次编码训练并逐产物比对。固定 seed 不承诺任意平台逐位一致，是否一致必须看实际输出。

流程为代码 A → 干净正式运行 → 新克隆复验 → 记录提交 B 引用 A。本次干净正式运行、[新克隆复验](../reports/runs/day4-clean-clone/run.json)和[独立证据审计](../reports/runs/day4-evidence-audit/audit_result.json)均已实际完成，退出码为0。各自覆盖范围与结果见第9节证据和[实验索引](experiments/README.md)。

## 8. 面试追问与诚实表述

| 追问 | 应讲清楚的依据 |
| --- | --- |
| 为什么这能处理没有交互的物品？ | 冷物品有目录文本，可经过共享内容投影；ID输入为零，能打分不保证排序正确 |
| BGE 冻结了，究竟训练了什么？ | 用户/物品 ID embedding 与推荐 MLP；BGE只生成固定384维内容，不参与优化 |
| CLS、L2和点积分别做什么？ | CLS提供句向量输入，归一化控制向量长度；最终两塔归一化点积用于排名 |
| 是 LLM 语义扩写或多模态对齐吗？ | 不是；只编码原始 title/genres，无文本生成、图像或额外语义—ID对齐损失 |
| 冷物品的文本可见算不算泄漏？ | 属于预先声明的静态元信息已知设置；不能使用冷交互监督，且需承认外部预训练与历史时间局限 |
| 为什么新用户还是 Popularity？ | 本次用户塔仍是训练正例 ID，没增加用户文本或历史内容聚合；不能把物品冷启动泛化成用户冷启动 |
| 相同超参数是否证明收益只来自语义？ | 不能；输入和参数量也变化，只能先报告该固定比较，需要额外对照才能细分归因 |
| 如果冷集提高、总体降低怎么办？ | 同时报告两者、完整分母及失败，不能只挑有利切片；是否接受取决于后续真实任务目标 |
| 如何证明不是调到测试集上？ | 保留配置冻结、每轮val、选后test的调用证据，同时承认旧test已查看，不能说全新未触及 |
| 指标能叫 CTR 或线上收益吗？ | 不能；MovieLens高评分正例是偏好代理，沒有曝光点击、对话深度或线上实验 |

可使用的当前表述是：“我在固定协议下真实编码了3,883部电影的标题和genres，冻结BGE后训练ID/内容双塔。验证选择第一轮；409条人工冷查询在Top20命中3条、Top50命中11条，但总体Recall@20是0.04796，低于ID双塔0.05961和Popularity0.07246。我保留了完整负结果，不能把少量冷查询命中说成总体提升或已解决冷启动。”

## 9. 正式结果：把冷切片与总体结果同时报告

运行 `20261207T124831604769+0800-day4` 绑定源码 A `c04287c56819ce81c388fa87e8cad8938ef8e693`，开始时工作区干净，运行期间源码未变。122项测试通过，测试、两种模式训练、两次split重建和骨架检查共六阶段退出码均为0。synthetic与MovieLens各有29个实际产物，后续新克隆重跑已分别确认全部逐字节一致。[run.json](../reports/runs/20261207T124831604769+0800-day4/run.json) · [原始测试日志](../reports/runs/20261207T124831604769+0800-day4/tests.stderr.txt) · [实验说明](experiments/20261207T124831604769+0800-day4.md)

MovieLens真实编码目录3,883项，均为384维，token长度13–39，截断0项；两组100个冷物品都有内容特征。下游可训练参数331,872个；BGE的33,360,000个参数冻结，冻结状态与加载检查可查[实际模型检查](../reports/runs/day4-environment/bge-smoke-v1/stdout.txt)。训练仍使用495,343条正例，每轮1,935次更新，五轮合计9,675次，没有无负例行或跳过批次。输入与冻结特征前后哈希一致。

实际曲线来自[训练日志](../reports/runs/20261207T124831604769+0800-day4/movielens_train.stderr.txt)和[完整汇总](../reports/runs/20261207T124831604769+0800-day4/movielens.summary.json)：

| Epoch | 训练事件平均loss | 验证总体Recall@20 | 选择 |
| --- | ---: | ---: | --- |
| 1 | 5.2288964554 | 0.0448596071 | 选中 |
| 2 | 4.9608199197 | 0.0366206497 | 未选 |
| 3 | 4.8099421917 | 0.0369788653 | 未选 |
| 4 | 4.7145667690 | 0.0370064203 | 未选 |
| 5 | 4.6353447119 | 0.0379157367 | 未选 |

后四轮验证指标都低于第一轮，虽然并非逐轮严格下降。按预先规则选epoch1，不能因epoch5训练loss最低就换选它，也不根据最终test挑另一个轮次。

三者在同一14,159条测试正例事件上比较，逐查询候选数均为1,861–3,783。原始数据与切分配置、训练超参数、完整split、评价协议、Popularity汇总及切片分母核对均通过，见[固定历史基线比较](../reports/runs/20261207T124831604769+0800-day4/movielens.baseline_comparison.json)。

| 方法 | Recall@20 | NDCG@20 | Recall@50 | NDCG@50 |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0724627445 | 0.0274555987 | 0.1476092944 | 0.0422577488 |
| Day3 ID双塔 | 0.0596087294 | 0.0235869537 | 0.1054452998 | 0.0326875189 |
| Day4 ID+冻结BGE | 0.0479553641 | 0.0195102010 | 0.0809379193 | 0.0259875726 |

Day4总体Recall@20比Day3低约1.1653个百分点，四项总体指标均更低。人工冷切片409条查询的Recall@20为 `3/409=0.0073349633`、Recall@50为 `11/409=0.0268948655`，NDCG@20/50为0.0018291278/0.0055934651；旧ID/Popularity在该切片均为0。3和11是**命中的查询事件数**，不是命中了3或11个不同电影。不能只展示这个小切片来回避总体退化。

| 测试覆盖统计 | 查询数 | 解释 |
| --- | ---: | --- |
| 无用户embedding | 370 | 全部使用训练Popularity；其中283条new_user、87条仅低分existing_user |
| 无目标ID embedding | 462 | 不只409条人工冷查询；内容完整，因此不再统一用-2打分 |
| 人工冷目标走内容分支 | 401 | 用户有训练正例embedding，目标用零ID+内容 |
| 人工冷目标回退Popularity | 8 | 用户无正例embedding；内容存在也不自动形成用户偏好 |
| 冷目标/existing_user切片 | 405 | 其中部分仅有低评分，不等于401条内容分支 |
| 冷目标/new_user切片 | 4 | 是按“无任何训练评分”定义的事件数，不是全部8条回退 |

MovieLens命令从12:48:59.152575运行到12:51:38.447778（UTC+08:00），共159.295203秒，包含读取、BGE编码、训练、逐轮验证、checkpoint保存/加载、最终评价与Popularity对照。完整归档194.077269秒，还包含测试、合成路径与切分重建；不把这两个时间写成纯反向传播耗时或线上延迟，也不据它们单独声称相对Day3加速。

当前证据支持：内容可进入冷物品打分，并出现少量冷查询命中；这组固定方案整体效果更差。训练loss下降不等于全目录排名改善。模型容量变化、内容/ID融合方式、训练目标、零ID分布差异等是待验证解释，尚无独立消融可唯一归因。不改测试口径或追调参数掩盖此结果，后续应在验证集预先设计对照。

**新克隆复验已完成。** 2026-12-07 12:52:09.662702—12:56:46.582691（+08:00），从 GitHub 全新克隆源码 A，新建 venv，重新下载官方 MovieLens 与固定 BGE，再次执行测试、编码与训练。122项测试通过，synthetic / MovieLens 各29个产物全部逐字节一致，`all_bytes_identical=true`，克隆工作区保持干净，退出码为0。该结果验证本次固定平台与环境的复现性，不承诺任意平台逐位一致。[新克隆原始记录](../reports/runs/day4-clean-clone/run.json)

**独立证据审计已完成，10/10项通过，退出码为0。** 审计耗时28.35秒，stderr为空；75个源码文件与 Git A / clone 一致，3883×384固定特征绑定通过。它独立重建切分、从保存的排名重算验证36291条与测试14159条查询的各切片指标，并逐条核对固定旧基线的查询与候选协议。另从 checkpoint 张量独立执行 float32 线性层、ReLU、归一化和点积，重算3个真实冷目标分数，最大绝对误差 `4.470348358154297e-8 < 2e-6`。审计不调用生产评分器，不重新训练或重复 BGE forward；BGE编码与训练的完整重复由上面的新克隆运行提供。此处审计通过也不等于已审计外部 BGE 的全部预训练语料。[独立审计原始结果](../reports/runs/day4-evidence-audit/audit_result.json)

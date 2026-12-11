# 剩余召回与多模态任务的可执行协议

六组召回与PLE+LLM真实训练已完成，[正式结果](experiments/2026-12-12-completion.md)与[18/18独立审计](../reports/runs/completion-evidence-audit-formal-v1/result/audit_result.json)已归档。LogQ Recall@20为0.074299、Popularity为0.072463；LLM内容/多模态/Adapter整体更弱，Adapter冷@20为17/409。已有Day3–5历史结果不覆盖；本次沿用已看过的test，因此不是新的盲测。MovieLens评分不是曝光、点击或对话深度。

## 输入与六组对照

完整目录仍是 3,883 个 MovieLens 项目，时间切分和两组各 100 个构造未见物品与 Day2 一致。训练只使用 train；验证 Recall@20 选择五轮中最早最佳，选择后才计算该模型的最终 test。评分并列按数值 item ID，保留当前正目标的旧协议不改。

| 组别 | 实际训练内容 | 固定输入或边界 |
|---|---|---|
| content_original | ID + 原始 BGE 两塔 | 重新运行 Day4 配置作为当前同预算基线 |
| content_logq | 同一两塔，批内 CE 减去 log q | q 是随机无放回批次的边际出现概率 |
| content_llm | ID + 扩写后 BGE 两塔 | 400 条实际 Qwen 输出中 388 条格式通过、12 条回退原文 |
| content_multimodal | ID + 897 维融合输入两塔 | BGE384 + CLIP512 + 图像存在位，再 L2；仅 16 张真实海报 |
| adapter_infonce | 语义到协同空间的小型 MLP | 冻结 Day3 验证选出的 ID 教师，只配对训练物品 |
| sasrec | 两层因果自注意力序列检索器 | 严格时间 prefix，正评分 last20；独立序列损失/更新预算 |

前四组复用 Day3 的 32/64 维、batch256、五轮、lr0.001、wd0.0001、temperature0.1、seed20261206。后三种输入和网络大小不同，不把总差异归因于单一模块。序列和 Adapter 的训练样本单位也不同，不能声称六组是等更新次数。

## LogQ 为什么不能机械保证提升

若训练有 $N$ 个正评分事件，物品出现 $c_i$ 次，无放回抽取 $B$ 个事件，则该物品至少出现一次的边际概率为

$$q_i=1-\frac{\binom{N-c_i}{B}}{\binom{N}{B}}.$$

本实现计算 $\ell_{ij}=s(u_i,v_j)/\tau-\log q_j$，再屏蔽用户其他已知训练正例和重复物品的非对角位置，对角正例保留。没有有效负例的整个 batch 跳过优化器，避免仅 weight decay 被写成学习。

这是预先定义的边际出现率 LogQ 消融：批次仍按评分事件保留重复 item 列，而修正用的是 item 至少出现一次的 inclusion q，二者并非同一计数口径。一个行又已经条件化于自身正例，用户相关 mask 继续改变可用负例分布，所以边际 q 不等于每行条件采样概率。组合数穷举只证明 q 公式，不能证明这个含重复列和 mask 的 loss 是全目录 softmax 的无偏估计。评测仍用原始模型相似度，不把训练修正加入推荐分数；没有在看到 test 结果后替换目标或重新挑选参数。

原文核验：[Sampling-Bias-Corrected Neural Modeling](https://storage.googleapis.com/gweb-research2023-media/pubtools/5716.pdf)，实际阅读第 3 节的采样 softmax、$s-\log p$ 与批次出现概率，并阅读第 4 节开头的频率估计说明；不声称复现其工业数据和在线结果。

## 序列模型增加了什么

与 Day5 对 history 集合置换不变的 DIN 聚合不同，当前序列模型有可学习位置向量和因果注意力，顺序交换可以改变输出。每个训练目标只看到时间严格小于目标的高分历史，相同时间戳全部排除；val/test 只看冻结 train 历史。

实现采用连续右侧零 padding、两层 pre-LN Transformer、两个 attention heads、32 维、dropout0.1。每个有效 prefix 对其下一个高分目标计算一个正例和一个采样负例 BCE；负例从训练 ID 目录均匀选择并排除该用户全部训练正例。这是离线采样规则，过滤可能使用该 prefix 之后但仍在 train 内的正例，保证的是输入特征严格时间前缀，不声称完全按当时已知标签在线采样。负例只是未观察到的正反馈，不是真实厌恶标签。空历史退回训练正评分 Popularity；训练词表外物品固定 -1e9，不伪造随机冷 embedding。

这是 SASRec-style 变体，右 padding、每 prefix 一次损失等均与原论文具体实现有差异。[SASRec 原文](https://arxiv.org/html/1808.09781v1)实际阅读 III-A 至 III-E：位置、自注意力、因果屏蔽、FFN、残差/归一化、预测和采样 BCE；未声称完整复现论文表格。

## 模型生成语义与真实图像

Qwen2.5-1.5B-Instruct 固定 revision 的真实本地 CUDA 生成替代原计划云端 API。输入只有 title/genres；生成内容是推测的语气、受众偏好和推荐钩子，明确不当电影事实或真值。400 项由两组构造未见物品和训练最低频的 200 项组成，不是全目录生成。失败原文、token 数、提示、模型哈希均在本地保留。

CLIP 使用 OpenAI ViT-B/32 固定 revision，CPU float32、单线程、冻结参数、真实图像前向。官方旧权重只有 PyTorch bin，必须先验官方 LFS SHA，再以 `weights_only=True` 受限读取；没有打开任意 pickle 或 remote code。海报来源逐项列在 [Commons 清单](../data/manifests/commons-posters.json)：16/3,883，均为来源声明 public domain 的历史影片海报，仅一项属于构造 cold 集。缺图时 512 维严格为零且存在位为 0，不能生成占位图来补覆盖率。title/year 匹配由 AI 辅助，人工复核仍 pending；Metropolis 的源年份差异单独保留。

融合是 $\operatorname{L2}([b_i;c_i;m_i])$。它不是 CLIP 文图联合微调，也不保证海报更能代表用户兴趣。BGE、CLIP、Qwen 均晚于历史 MovieLens 时期，冻结模型预训练数据无法独立审计，不将结果解释成当年的可部署回放。

## Adapter 与 InfoNCE

冻结 Day3 ID 两塔后，训练物品 $i$ 有协同向量 $z_i$。Adapter 将冻结融合向量 $x_i$ 映射为 $a_i=\operatorname{L2}(W_2\operatorname{ReLU}(W_1x_i))$。对批内唯一物品配对计算双向 InfoNCE：

$$L=\tfrac12\operatorname{CE}(AZ^T/\tau,I)+\tfrac12\operatorname{CE}(ZA^T/\tau,I).$$

只对教师训练词表里的物品配对，cold 内容仅在推理进入 Adapter。教师用户塔/物品塔和 BGE/CLIP 均冻结并核对参数 hash；只有 Adapter 更新。它能给内容可用的未见物品分数，但“对齐损失下降”不等于“冷启动排名提升”。

## 执行和证据

```powershell
cd D:\learning\interview_prep\projects\RoleRec-LLM
.venv/Scripts/python.exe scripts/fetch_completion_assets.py --asset clip
.venv/Scripts/python.exe scripts/fetch_multimodal_assets.py --asset clip-metadata
.venv/Scripts/python.exe scripts/fetch_multimodal_assets.py --asset posters
.venv/Scripts/python.exe -m pip install --require-hashes --no-deps -r requirements/completion-extra.lock.txt
.venv/Scripts/python.exe scripts/record_completion.py --stage retrieval --generations data/processed/20261211T224737722269+0800-completion-enrichment/enrichment/generations.jsonl --teacher data/processed/20261206T125316773624+0800-day3/movielens/checkpoint-epoch-1.json --timeout 10800
```

正式归档器要求源码干净；开发使用 `--allow-dirty` 保存源码快照。新增目录拒绝覆盖。模型、海报、生成文本、用户级预测和 checkpoint 留在 ignored 路径；公开仅汇总、来源元数据与逐产物 hash。本次还以相同 Day6 配置执行 `din_ple` + 扩写 BGE 的单独五轮对照，训练目标仍是评分/完整窗口后续评分代理。

## 面试追问

1. **为何 Pop 可能更强？** 高频基线与此类历史日志和全目录协议相匹配；只能列待验证假设，不能由一次结果唯一归因为过拟合。
2. **为什么不能拿单一 q 消除所有偏差？** 批次采样、对角条件、重复项目和用户正例 mask 改变分布，公式适用范围必须说清。
3. **冷物品和冷用户怎么区分？** 前者有内容可投影但无训练 ID；后者无法从 ID 用户塔获得训练表示。自然无训练用户与仅低分、无正例 embedding 用户分母不同。
4. **SASRec 真的使用了顺序吗？** 位置和因果注意力能利用选定 prefix 的顺序；时间戳同时用于防泄漏，不能把相同时间事件强行当有先后因果。
5. **16 张海报能证明多模态普遍有效吗？** 不能。它证明实际图像链路工作，覆盖率太低且偏历史影片，需要扩展独立来源并保持相同验收。
6. **为何不是 CLIP 对齐到用户向量直接推荐？** CLIP 是外部文图空间，用户协同空间需经过训练桥接；Adapter 是一种可检验选择，不是天然对齐。
7. **验证选轮和 test 有何区别？** 只验证决定 checkpoint，test 是选后报告；历史 test 已多次看过，所以需要新的独立测试时期才能增强外推证据。

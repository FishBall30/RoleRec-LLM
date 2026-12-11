# 多路候选到实际本地 Top15 重排

本页描述已完成真实正式运行与18/18独立审计的后半条链路。[最终实验](experiments/2026-12-12-completion.md)保留原始日志：test未见候选并集命中4137/14159；60次Qwen重排仅2次严格成功、58次回退，NDCG和ILD没有改善，P99为8.194秒。参数没有随test结果变化。理论、三项业务提案、A/B与个人练习见[推荐理论](completion_theory.md)；六组召回的输入与训练见[召回教程](completion_retrieval.md)。

```mermaid
flowchart LR
  H[冻结 train 历史] --> C[内容 HNSW / SASRec / Popularity]
  C --> U[各100未见项 → RRF最多300]
  U --> P[固定 DIN+PLE 双任务精排]
  P --> T[Top15 未见候选]
  I[三种固定模拟意图] --> L[本地 Qwen 一次重排]
  T --> L
  L --> V[严格排列校验 / 失败回退原序]
```

每个阶段独立建立候选目录：val 排除 test cold，test 排除 val cold。IVF 粗中心只用训练物品；FAISS 的 FlatIP、IVFFlat、HNSW 是实际运行的索引，保存二进制、ID 映射、向量摘要。HNSW 固定 M16/efConstruction80/efSearch64，IVF 最大32桶、nprobe最多8。不根据 test 检索曲线调参数。

ANN 对照使用所有有正例用户 embedding 的该阶段用户，逐用户保存真实 query 向量和返回 ID/score/耗时（本地）。每种索引先做最多10次实际 warmup，之后报告 query 数和 Top20/50/200 集合 recall 对 Flat 的差异。Flat 为保留数值 ID 并列规则，读取全目录候选再排序；kernel 耗时不含 Python 合并与序列/精排。另报实际推荐调用耗时，不能将 FAISS kernel P99 当端到端 P99。

多路候选先去 train seen，再各取100，RRF offset60合并最多300。实际 Top15 始终来自 `ranked_unseen`。旧全目录评价为了兼容 target-retention 约定，会额外对该用户全部 seen 项打分，让评价器只恢复当前目标；评分器本身从不接收目标。公开同时报告 unseen 候选命中覆盖和旧协议 Recall/NDCG，额外 seen 打分数量保留在本地记录。

## 60 个固定请求的评价合同

按 `sha256("20261211:" + event_id)` 排序，从 test 高评分事件取前60个，不按是否命中 Top15 筛选。意图依次轮换“轻松”“悬疑”“情感故事”三个预设英文文本，明确是模拟输入。LLM 只接收模拟意图、最多10条冻结 train 历史 title/genres 和15个候选 item_id/title/genres；真实 target、事件时间和 user_id 留在评测器。

Qwen2.5-1.5B-Instruct 固定官方 revision，本机 CUDA BF16、greedy、一次调用、最多160个新 token。每条输出必须恰有 `ranking` 且为15候选的完整整型排列：缺项、重复、bool、未知ID、额外字段、Markdown 包裹、重复 JSON key 均失败；不删掉坏输出重报成功。失败采用原精排顺序，主指标分母始终60。额外报告格式有效子集的分母/结果，不能用子集遮掉失败。

NDCG@10 的正目标仍来自历史评分，目标未在原 Top15 就计0，不认为 LLM 能召回没提供的物品。类别 ILD@10 是前10项所有两两 genre 集合 Jaccard 距离的平均值，不是内容质量或真实意图匹配准确率。逐请求保留前后指标和 effective 排序，汇总配对 NDCG 差值及正/零/负数量。模拟意图没有独立相关性标签，因此不报告“意图理解正确率”。

P99 使用全部60次真实调用的最近秩分位数，含失败和第一次推理；计时含分词/传输/生成/解码/严格解析，排除一次性模型加载与上游候选构建，二者单列。60个样本时该P99是最大观测值，不是线上时延保证；本次没有并发压测、云端 API 或在线业务实验。

## 执行入口

```powershell
cd D:\learning\interview_prep\projects\RoleRec-LLM
# 目录替换为真实正式产物；每次归档自动创建新的 run_id。
.venv/Scripts/python.exe scripts/record_completion.py --stage chain --retrieval-dir <召回运行>/retrieval --multitask-dir <多任务运行>/movielens --features-dir <召回运行>/features --timeout 10800
.venv/Scripts/python.exe scripts/record_completion.py --stage listwise --chain-dir <候选运行>/chain --inference-python <已锁CUDA环境>/python.exe --model-dir <固定Qwen资产目录> --device cuda --timeout 3600
```

GPU 时间须与另外两个项目协调；不能把多模型并发造成的排队噪声隐藏。当前接口允许 CPU 后端，但正式选择何种设备必须以实际加载元数据为准。

## 独立证据审计

[audit_completion.py](../scripts/audit_completion.py)只用标准库：读取固定 Git 提交的源码 blob、原始日志和本地 prediction；独立重建时间切分成员、七日完整窗口标签、秩和 AUC、按用户事件数加权 GAUC、Recall/NDCG，重新汇总 Qwen 原文解析失败和 token 字段。对 FAISS 保存向量做独立 dot 与边界容差核对，并检查 RRF、seen 排除、Top15 请求仅含 visible、失败回退和 ILD/P99。它不重新训练、不重做 BGE/CLIP forward、不独立重算全部神经 logits；也不替代真人审阅生成语义。

```powershell
.venv/Scripts/python.exe scripts/audit_completion.py --enrichment-run <扩写公开run目录> --multitask-run <多任务公开run目录> --retrieval-run <召回公开run目录> --chain-run <候选公开run目录> --listwise-run <重排公开run目录> --output reports/runs/<新的审计目录>
```

审计输出含实际脚本 SHA、每项结果与边界；失败保留，不覆盖重写。Git blob 与工作树 CRLF 等价仅在明确记录的文本换行转换下认可，单独计数，不能称原始字节相同。

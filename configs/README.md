# 配置目录

## 原计划剩余工程：当前已完成状态

原Day6–7补齐使用 `movielens_day6.json` / `synthetic_day6.json` 双任务配置；六召回复用固定Day3配置与源码中明确的SASRec/Adapter预算。五轮、验证选最早最佳、静态目录和原Day2切分不变。LogQ为边际出现率近似消融，Top15为固定60查询/160新token一次调用。完整实测与同预算边界见[最终实验](../docs/experiments/2026-12-12-completion.md)。历史配置均未改写追test分数。

以下保留历史阶段说明。

Day 5 排序配置为 [movielens_day5.json](movielens_day5.json) 与 [synthetic_day5.json](synthetic_day5.json)。真实数据固定 embedding32、hidden64、attention32、history20、batch512、5 epochs、lr0.001、weight_decay0.0001、seed20261211、score_batch512；合成数据为8/16/8、batch4、seed7，其余相同。两模型共享数据、配置与公共组件初始化，但参数量不同。仅按验证 GAUC 选最早最佳；无双类用户导致 GAUC 未定义时拒绝选轮。切分仍用 Day2 配置，最终全目录额外报告 K=10/20/50，不修改旧配置或旧结果。

Day 2 固定配置为 [movielens_day2.json](movielens_day2.json) 和 [synthetic_day2.json](synthetic_day2.json)。它们控制 Unix 秒时间界限、正例评分阈值、冷集哈希种子、验证/测试冷物品数量和 K。JSON 字段严格校验，未知字段拒绝。

真实数据时间界限固定于 2001-01-01/2002-01-01 UTC；阈值 4，冷集各 100，seed=20261206，K=20/50。合成样例界限为 100/200，冷集各 2，seed=7，K=1/3/20/50。算法规则（训练历史冻结、候选过滤、数值 ID 同分规则）在代码和数据契约中固定，不接受静默覆盖。

至少包含：数据与切分标识、模型 revision、随机种子、训练超参数、解码/候选集设置、评价指标口径、资源与超时限制。不要写 API 密钥或机器专属绝对路径。

候选配置不是已执行实验；正式运行见 [实验模板](../docs/templates/experiment.md)。

Day 3 的 [movielens_day3.json](movielens_day3.json) 与 [synthetic_day3.json](synthetic_day3.json) 只控制双塔训练，不替换 Day 2 切分。真实实验配置在首次训练前冻结：维度32、hidden64、batch256、5轮、AdamW学习率0.001、weight_decay0.0001、温度0.1、seed20261206。训练设备固定CPU单线程。仅在这些轮次中按验证Recall@20选最高、同分最早；不能根据测试结果另选轮次或修改切分。

Day 4 的 [movielens_day4.json](movielens_day4.json) 和 [synthetic_day4.json](synthetic_day4.json) 保持对应 Day 3 的八个超参数完全相同。变化是物品输入增加冻结 BGE384 维，物品投影输入变为 ID 维度+384；因此参数量不同，不称同容量消融。仍使用 Day 2 切分和验证总体 Recall@20 最早最佳选轮。

BGE profile 固定于[模型清单](../data/manifests/bge-small-en-v1.5.json)：revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`，CPU float32/eager/单线程，CLS+L2，batch32，max_length128，超长拒绝而不截断。文本模板 `title-genres-v1` 使用原始标题和排序genres，没有可调的 LLM 扩写提示词；实际编码配置和输入/输出哈希写入特征元数据。Day4 正式结果已归档；固定配置本身不等同于实验成功。

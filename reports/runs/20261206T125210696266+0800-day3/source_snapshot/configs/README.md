# 配置目录

Day 2 固定配置为 [movielens_day2.json](movielens_day2.json) 和 [synthetic_day2.json](synthetic_day2.json)。它们控制 Unix 秒时间界限、正例评分阈值、冷集哈希种子、验证/测试冷物品数量和 K。JSON 字段严格校验，未知字段拒绝。

真实数据时间界限固定于 2001-01-01/2002-01-01 UTC；阈值 4，冷集各 100，seed=20261206，K=20/50。合成样例界限为 100/200，冷集各 2，seed=7，K=1/3/20/50。算法规则（训练历史冻结、候选过滤、数值 ID 同分规则）在代码和数据契约中固定，不接受静默覆盖。

至少包含：数据与切分标识、模型 revision、随机种子、训练超参数、解码/候选集设置、评价指标口径、资源与超时限制。不要写 API 密钥或机器专属绝对路径。

候选配置不是已执行实验；正式运行见 [实验模板](../docs/templates/experiment.md)。

Day 3 的 [movielens_day3.json](movielens_day3.json) 与 [synthetic_day3.json](synthetic_day3.json) 只控制双塔训练，不替换 Day 2 切分。真实实验配置在首次训练前冻结：维度32、hidden64、batch256、5轮、AdamW学习率0.001、weight_decay0.0001、温度0.1、seed20261206。训练设备固定CPU单线程。仅在这些轮次中按验证Recall@20选最高、同分最早；不能根据测试结果另选轮次或修改切分。

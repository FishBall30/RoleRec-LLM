# 原 Day 6–7 剩余任务实施合同

本轮从 2026-12-11 开始，继续实现原十天计划中的推荐项目任务，不把仓库阶段编号当作原日历进度。用户指定只用本机资源，原计划的外部模型 API 改成固定本地模型实际推理；两者的成本、能力和延迟不能互相冒称。

## 已冻结的第一批实现

- 多任务两个标签：评分至少 4 分为 `liked`；严格更晚、7 天内出现同阶段保留评分为 `return_7d`。后者是日志内后续评分代理，不是实际流失、CTR 或对话深度。同期批量评分不算回访。若 `timestamp + 7 天 >= 阶段排他截止`，第二标签为 null；不借下一阶段补标签。测试截止是源日志最大时间加 1，不按效果选日期。
- Task 1 使用全部保留评分，Task 2 只在完整窗口上计算 BCE。每批各任务有效事件取均值，再等权相加；全删失批的第二损失为零，不能把缺标签变负类。训练词表/seen 来自全部训练评分，兴趣历史仅用严格更早的正评分，验证与测试仅用冻结训练历史。
- 比较 shared-bottom、DeepFM、DIN+MMoE、两层 DIN+PLE。DeepFM 使用用户、候选、均值兴趣三个共用嵌入字段，线性项、FM 二阶交互和 deep 分支相加，非原论文特征配置原样复刻。MMoE 四个共享专家、各任务独立门控；PLE 每层两个私有专家/任务加两个共享专家，中间共享门控看所有专家，末层任务只看自身与共享专家。不能声称保证消除负迁移。
- CPU float32 单线程，五轮，固定同一配置。两个 validation GAUC 等权平均最大者入选；同分选最早，任一未定义就失败。选择后一次最终 test；输出两任务 AUC/GAUC/logloss 与覆盖率，第一任务及固定 `0.5 sigmoid(z1) + 0.5 sigmoid(z2)` 融合的完整目录 @10/@20/@50。
- 固定本地 `Qwen/Qwen2.5-1.5B-Instruct`、revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，九文件逐个 SHA256 检查。输入仅电影标题与类别，不传用户或评分标签。输出短 `tone / audience_preference / recommendation_hook` JSON，一项一次、最长 128 新 token；保留失败原文且不自动修成成功。输出只是模型推测，未人工验证，不虚构角色设定/剧情真值。
- 扩写范围事先固定为 200 个构造未见物品加 200 个训练正评分频次最低的物品，频次相同时按数值 ID。训练目录五项探针只用于确认真实设备与速度，不参与效果选择。400 项只占 3,883 目录的一部分；后续向量消费必须保留缺失/解析失败标记和原文本回退。

合成模式使用旧原创 `synthetic-ranking-day5`、20 **秒**窗口，只检验接口与数学；不能把它的第二任务叫真实七天行为。真实模式窗口固定 604,800 秒。

## 可执行入口与已有开发证据

```powershell
cd D:/learning/interview_prep/projects/RoleRec-LLM
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v
.venv/Scripts/python.exe scripts/train_multitask.py --mode synthetic --output data/processed/<新目录>/synthetic
.venv/Scripts/python.exe scripts/train_multitask.py --mode movielens --validation-only --output data/processed/<新目录>/validation
# 正式执行去掉 --validation-only；不要为提升测试结果重复调参。
# 下条解释器必须是真实安装 CUDA PyTorch 的已锁定本机环境；GPU 由三项目协调。
<CUDA环境>/python.exe scripts/generate_enrichment.py --scope cold_tail_400 --device cuda --model-dir <固定Qwen九文件目录> --output data/processed/<新目录>/enrichment
```

[187 项开发测试与合成训练](../reports/runs/completion-preflight-v1/run.json)通过；其中每种架构有实际参数更新、确定性重建、检查点恢复测试。[五项训练目录 GPU 探针](../reports/runs/completion-qwen-train-probe-v1/run.json)生成 226 token，5/5 严格 JSON 解析成功，合计推理 6.987 秒。探针包含源快照，属于 dirty 开发记录，不是正式 400 项或推荐效果验证。GPU 环境只读复用同机已锁定环境；不修改其他仓库。

第一批正式代码 A 为 `c49d10b52520fd075779615ee6a7f2e5f2c6f7a0`。[400 项正式扩写](../reports/runs/20261211T224737722269+0800-completion-enrichment/run.json)已完成，388 格式通过、12 失败，生成 18,638 token；仅严格 JSON 通过不代表语义正确。[四模型正式运行](../reports/runs/20261211T225035545936+0800-completion-multitask/run.json)已完成，187 项测试、全部步骤 exit0，来源为 GitHub 新 clone，复用已验证本机环境与数据/模型缓存，不冒称新环境/重新下载。[复制核验](../reports/runs/completion-multitask-copy/run.json)将 186 文件逐字节核对后归档回主仓。四模型 test 第一目标 GAUC 约 0.730–0.732，第二目标 GAUC 约 0.494–0.513；全部第一目标全目录 Recall@20 低于 Popularity。不同参数量和 attention 配置也变化，不能单独归因于 PLE 的门控。

MovieLens 原文、用户级标签/预测、扩写与权重仅在 ignored 本地目录。公开聚合、代码、来源与哈希。后续环节也已实际完成，状态与局限统一见[最终实验](experiments/2026-12-12-completion.md)；用户本人练习不计入工程完成。

## 已完成的工程验收与本人待办

LogQ、序列模型、InfoNCE、真实图像编码、六组召回、PLE+LLM、FAISS候选链和60次本地重排已完成真实运行，最新223项测试与18/18独立审计通过。完整结果见[最终实验](experiments/2026-12-12-completion.md)。十道算法的参考实现和独立穷举测试已提供，但个人闭卷练习仍须本人完成。

| 工作 | 必须保留的验收证据 |
| --- | --- |
| LogQ 对照 | 明确批内采样及正例/重复屏蔽后偏差，真实训练；不将启发式频次校正称无偏证明 |
| 序列/多路召回与 FAISS | 真实训练、索引和候选合并；近似对精确检索损失及真实延迟，接入排序 |
| LLM 特征消费与对齐 | 实际生成、BGE 编码、训练集监督的 Adapter/InfoNCE，与未增强特征对照 |
| 图像与 CLIP | 真实匹配电影、明确许可/版本/文件哈希、实际编码、覆盖/缺失标记；少量图像不冒称全目录 |
| Top15 本地 listwise 重排 | 固定查询和候选、真实模型输出、严格排列验证/失败回退、NDCG10/ILD/样本数明确的 P99 |
| 原 Day 6–7 算法与理论 | 十题代码、边界与独立小规模 oracle；推荐全链路/生成式推荐理论、三项业务假设 |
| 用户练习与产品体验 | 用户真实执行、日期与复盘；AI 编写代码和口述稿不能替代闭卷手写、实际产品使用或真人模拟 |

保持 Day 3–5 的全部负结果和原配置。旧 test 已多次展示，当前仍是探索性离线扩展，不称新盲测。只有一个固定 seed，不声称统计显著或线上收益。外部预训练模型晚于 MovieLens 历史，全部预训练语料未独立审计。

## 原理核验入口

本批已核对 [MMoE 作者机构摘要](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/)中的共享专家与任务门控机制、[DeepFM 摘要](https://arxiv.org/abs/1703.04247)中的共用表示与高低阶交互，以及 [PLE DOI](https://doi.org/10.1145/3383313.3412236)对应模型图的层间私有/共享连接。ACM 正文入口本机浏览失败；机制图参考公开原文副本，未把摘要阅读宣称完整精读。公式与实现差异见[推荐理论](completion_theory.md)和[召回教程](completion_retrieval.md)。Qwen 的身份、Apache-2.0 和加载方式见[固定官方模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/README.md)。

## 从标签到两层PLE：面试手推顺序

先区分标签与输入：预测未来结果允许用完整训练窗口内的未来事件构造监督标签，但训练时特征历史仍只能取严格早于当前事件的高分项。若阶段在第10天排他结束，第2天事件的7天窗口结束于第9天，可观察；第4天事件的窗口越过阶段边界，第二目标为null。验证/测试未来标签只用于评价，不反哺训练，也不更新冻结历史。

对每个任务 $k$，损失是 $L_k=\sum_{i:m_{ik}=1}\mathrm{BCE}(z_{ik},y_{ik})/\sum_i m_{ik}$，总体 $L=(L_1+L_2)/2$；第二任务没有有效标签时其损失为零。缺标签不是负类。高比例正类使准确率很容易误导，因此同时报AUC、按双类用户事件数加权GAUC、logloss及覆盖率。

MMoE让两个任务分别用softmax门控混合四个共享专家。PLE第1层各有两个私有专家和两个共享专家：任务门控只看本任务私有+共享，另一个共享门控可以看所有任务私有+共享结果；这些三个表示分别进入第2层。第2层任务门控再混合本任务私有+共享专家，经过各自head输出两个logit，不额外生成最终共享head。共享专家仍接收多任务梯度，所以不是完全隔离任务。

逐步追问：1）画出共享门控能接收到哪些专家；2）解释为什么task2全删失batch仍能更新task1；3）指出一个共享参数的梯度来自哪些loss；4）解释同预算并不意味着相同参数量；5）解释为何第二目标GAUC接近0.5时不能宣称学到了用户留存；6）解释等权sigmoid融合没有做线上价值或概率校准。

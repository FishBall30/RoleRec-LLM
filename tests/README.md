# 数据、评测与双塔测试

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v
```

- `test_data.py`：Latin-1、严格字段、重复/冲突、时间边界、哈希冷集、归账、输入重排和非法配置。
- `test_evaluation.py`：手算多正例 Recall/NDCG、训练统计隔离、候选保留目标、冷/新用户切片、同分规则和空查询。
- `test_cli.py`：真实子进程、任意工作目录、独立重建、输出拒覆盖、错误退出与真实数据输出边界。
- `test_two_tower.py`：训练正例词表、假负例屏蔽、真实梯度学习、确定性重训、未知 ID 回退和 JSON 检查点恢复。
- `test_retrieval.py`：Popularity 新旧评测逐查询一致、目标不可见评分接口、验证/测试隔离、非法分数与候选拒绝。
- `test_day3_cli.py`：真实合成训练子进程，整套产物逐字节重建、验证选轮与同分规则、数据输出边界和禁止覆盖。
- Day 4 `test_content_features.py`：原始元信息模板、CLS/L2、超长/控制标记/非有限输出和冻结编码行为。
- Day 4 内容双塔测试：训练交互边界、固定内容、冷物品零ID、未知用户回退、候选缺特征拒绝和JSON检查点恢复。
- `test_day4_cli.py`：明确的原创假编码向量配合真实小型训练，检查选轮、产物重建、输入突变、输出保护与失败不生成成功summary；不在单元测试中重复加载完整BGE。

测试使用原创合成输入，无需下载MovieLens或BGE权重；Day4需固定的Python依赖。假编码器只证明相应逻辑，真实冻结BGE的synthetic/MovieLens编码训练由Day4归档器另行执行。[Day 4 正式运行](../docs/experiments/20261207T124831604769+0800-day4.md)已完成122项测试：原80项、内容双塔22项、文本编码9项和CLI11项；真实BGE编码与两种模式训练也实际完成。`check_scaffold.py`仍只证明文件与模板检查；它不是算法评测。

后续针对数据契约、边界输入、评价指标与真实缺陷建立有判别力的测试。模型/训练实验单独记录，不用静态检查成功代替。失败、跳过和环境不可用应明确报告。

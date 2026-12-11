# 原推荐计划剩余工程补齐

实际工作跨2026-12-11至2026-12-12，UTC+08:00；不回填历史提交日期。AI辅助实现与实验，个人掌握另行验收。

## 已完成并有证据的工作

完成两任务窗口标签、MLP/DeepFM/MMoE/PLE/PLE+LLM实际训练，400次固定本地Qwen扩写，冻结BGE/CLIP编码、16张许可海报、InfoNCE、LogQ、SASRec，真实FAISS三索引和候选链，60次本地Top15重排。新增原Day6–7十题参考代码、独立穷举测试、公式与业务假设教程。最新223项测试通过；旧数据、旧失败和历史负结果未删改。

## 实测结论

LogQ Recall@20=0.074299，Popularity=0.072463，只是单seed既有test的小幅数值差异；SASRec0.070838，LLM内容0.045130、多模态0.045978、Adapter0.022600。Adapter冷查询@20命中17/409，但整体更弱。五个双目标模型的liked全目录排名都弱于Popularity，第二目标GAUC接近0.5。

Qwen扩写388/400格式通过；重排2/60严格成功、58回退，NDCG/ILD均无改善，实测P99=8.194秒。没有把格式通过当语义真值，也没有对失败模型改prompt追test分数。完整分母、矩阵与原始日志见[正式实验](../experiments/2026-12-12-completion.md)。

## 证据与交付状态

代码与中间结果已按A→真实运行→B推送，提交在各run.json中。A1四模型/A2六召回和PLE+LLM使用GitHub新clone、复用本机已验证环境与缓存；186/161文件复制归档哈希一致，不能称全新环境/全量重训复验。当前五个正式阶段全部exit0、起点干净、非reports源码未变；GPU调用完成并实际释放至1MiB使用。最终文档与审计记录作为结果提交，自己的SHA由Git历史追踪。

- [独立审计](../../reports/runs/completion-evidence-audit-formal-v1/result/audit_result.json)、[固定26资产复核](../../reports/runs/completion-assets-audit/result.json)、[环境只读清单](../../reports/runs/completion-environment-final/run.json)。
- [REC-01..08验收](../../reports/completion_requirement_evidence.json)、[PDF数据面板](../../reports/completion_pdf_panel.json)。
- 保留[初次下载失败观察](../../reports/runs/completion-asset-download-failure-v1/result.json)、有界分片下载日志和原始生成失败，未覆写为成功记录。

## 学习与下一步

按[召回](../completion_retrieval.md)→[候选与重排](../completion_chain.md)→[理论/业务](../completion_theory.md)→[十题](../completion_algorithms.md)练习，逐个解释图像缺失、日志代理、mask与LogQ边界。后续需要新的业务标签/独立盲测、多seed和更充分的许可图像与人工语义核验，才可评估真实效益；不把这些新研究当本轮已有结果。用户闭卷手写、三场真人模拟、实际产品体验仍须本人完成。

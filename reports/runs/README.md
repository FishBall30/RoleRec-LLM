# 实际运行产物

## 原推荐计划剩余工程

[完整工程实验](../../docs/experiments/2026-12-12-completion.md)：223项测试，五阶段真实CPU/GPU运行，18/18独立审计；LogQ小幅数值差异及多数模型负结果、58/60重排回退全部保留。不是线上CTR/对话深度，也不是用户本人练习完成。

本目录只保存真实运行的输出。建议每次运行单独建目录：

```text
<run_id>/
  run.json
  stdout.txt
  stderr.txt
  environment.txt
  predictions.jsonl   # 有逐样本输出时
  metrics.json        # 实际计算后才生成
```

不要复制模板中的待填字段后将状态改成 completed。运行时记录代码提交 A，结果提交 B 引用 A。不要覆盖旧失败记录。

模型、数据与视频大文件放外部或忽略目录；在记录中给出可获取位置与校验值。公开前检查输出是否含密钥、个人信息或受限数据。Git 状态干净不能证明被忽略的数据和权重未变化。

## 已归档记录

- [Day5 正式训练](20261211T105355471311+0800-day5/run.json)：174tests、六步骤、两种模型各五轮；详见[实验报告](../../docs/experiments/20261211T105355471311+0800-day5.md)。
- [Day5 首次开发失败](20261211T104929491428+0800-day5/run.json)与[修复后验证](20261211T105216245014+0800-day5/run.json)：真实快照与原始失败保留，不覆盖旧合成样例或真实数据。
- [Day5 独立审计](day5-evidence-audit/audit_result.json)：29类检查通过，独立指标复算与全量训练前缀核对，不冒充重训。
- [Day5 新克隆重训](day5-clean-clone/run.json)：completed/exit0，新环境/新数据/新模型下载与174tests通过，synthetic 51/MovieLens 57个产物逐字节一致。

- [20261206T105659992890+0800-scaffold](20261206T105659992890+0800-scaffold/run.json)：Day 1 骨架检查。
- [初次下载失败](20261206T112949524457+0800-download-failure/run.json)：实际 TLS 证书链错误，保留开发脚本快照和 stderr。
- [官方数据获取成功](day2-download-verified/run.json)：使用已有可信 CA 包，正常 TLS 校验及官方 MD5/实际 SHA-256。
- [Day 2 开发运行](20261206T113528341049+0800-day2/run.json)：dirty，保存输入快照；46 项测试、两种基线及重建通过。
- [Day 2 正式运行](20261206T113810899036+0800-day2/run.json)：干净源码 A，46 项测试、两种基线及独立重建通过；[实验解释](../../docs/experiments/20261206T113810899036+0800-day2.md)。
- [GitHub 全新克隆复验](day2-clean-clone/verification.json)：重新下载并比较切分、指标和逐查询产物哈希。

MovieLens 原始评分、用户级划分和预测保存在本地 data/raw、data/processed，不纳入公开仓库；这里只发布汇总与哈希。合成样例来源明确，可发布全部逐查询记录。各运行目录保存当时版本；后续文档更新不改变旧日志内容。

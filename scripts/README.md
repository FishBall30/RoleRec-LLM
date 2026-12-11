# 运行入口

## 原计划剩余工程：当前已完成状态

补齐入口：`generate_enrichment.py`（真实本地400项）、`encode_completion_features.py`（BGE/CLIP）、`train_multitask.py`、`train_retrieval_completion.py`、`evaluate_retrieval_chain.py`、`run_listwise.py`。统一用 `record_completion.py --stage enrichment|multitask|retrieval|chain|listwise` 逐阶段归档，具体必填参数与实际命令见[候选教程](../docs/completion_chain.md)和[最终实验](../docs/experiments/2026-12-12-completion.md)各run.json。`audit_completion.py`为独立标准库审计，18/18通过；不重训或重复神经推理。所有私有产物新建在data/processed且拒覆写。

以下保留历史阶段说明。

## Day 5 评分排序

`train_ranker.py --mode synthetic|movielens --output data/processed/<新目录>` 复用 Day4 环境与真实 BGE，依次训练 MLP / 简化 DIN。`--train-config` 默认对应 `configs/*_day5.json`，`--config` 仍为 Day2 切分。合成数据默认 `data/samples/synthetic-ranking-day5`。所有中间特征、checkpoint、原始评分预测均保存在 ignored 输出；stdout 仅汇总。`--validation-only` 用于开发阶段，不评分 test。

`record_day5.py --mode both` 要求源码干净，记录全部测试、两种模式真实训练、独立 split 重建和骨架检查；默认每步3600秒，可用 `--timeout`（最大7200）。`--allow-dirty` 保存开发快照，`--validation-only` 透传给训练入口。仅真实 MovieLens 与已冻结 Day4 基线核对候选、数据及特征；新合成 fixture 不作跨样例效果对比。

`verify_day5_clone.py --reference-run <正式run.json> --output <新公开日志目录> --ca-bundle <有效CA>` 拒绝 validation-only 参考，重新从 GitHub 克隆该提交、新建环境、下载官方数据与 BGE，再训练并逐文件比对。使用实际存在的 CA，例如本机当前 `C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt`。见 [逐步教程](../docs/day5_walkthrough.md)。

## Day 4 内容编码与召回训练

在仓库根目录、Windows x64 Python3.14下运行；安装器创建或核验 `.venv`：

```powershell
python scripts/setup_day4.py
.venv/Scripts/python.exe scripts/fetch_bge.py
.venv/Scripts/python.exe scripts/train_content_retriever.py --mode synthetic --output data/processed/my-day4-synthetic
.venv/Scripts/python.exe scripts/train_content_retriever.py --mode movielens --output data/processed/my-day4-movielens
```

MovieLens模式需先取得下文官方输入。训练入口支持 `--data-dir`、`--config`（Day2切分）、`--train-config`（默认Day4配置）和 `--model-dir`（默认 `artifacts/models/bge-small-en-v1.5`）。两种模式的 `--output` 都必须是本仓库 `data/processed` 下的新目录，不能覆盖。每轮仅验证选最早最佳Recall@20，重载后最终测试一次；正常退出0，输入/配置/处理异常退出2。编码使用真实冻结BGE，测试用假编码器不等于完成此集成。

setup/fetch支持 `--ca-bundle`、`--output`（新日志目录）、`--timeout`；获取固定八文件并核验官方哈希，保持TLS，拒绝pickle权重与远程代码。普通复现不传setup的 `--resolve-lock`，不改版本锁。

```powershell
.venv/Scripts/python.exe scripts/record_day4.py --mode both
```

默认要求源码干净；开发时 `--allow-dirty` 保存真实快照。`--mode` 可为synthetic/movielens/both，默认both，`--timeout` 默认每阶段1800秒。归档测试、真实编码训练、独立split重建、固定Day3历史证据/协议核对、骨架检查，原始失败输出不丢弃。MovieLens只发布汇总与哈希，原创synthetic可归档详细产物。

`verify_day4_clone.py --reference-run <成功干净run.json> --output <新日志目录> --ca-bundle <有效CA>` 从GitHub新克隆指定源码、新建环境、新下载MovieLens和BGE，再编码训练并比较产物字节。Day4 正式结果与克隆复验已完成，见实验索引。教学见 [Day4教程](../docs/day4_walkthrough.md)。

## Day 2/3 历史入口

在仓库根目录运行以下入口；脚本的默认输入相对脚本所在仓库解析，显式相对路径相对当前工作目录解析：

```powershell
python scripts/check_scaffold.py
python scripts/run_baseline.py --mode synthetic --output data/processed/my-first-synthetic
python scripts/prepare_data.py --mode synthetic --output data/processed/my-first-split
python scripts/fetch_movielens.py
python scripts/run_baseline.py --mode movielens --output data/processed/my-first-movielens
```

`check_scaffold.py` 只做文件/模板检查。`prepare_data.py` 生成并校验划分；`run_baseline.py` 另运行 Popularity 评测。两者支持 `--data-dir` 和 `--config`，输出目录必须不存在。真实数据的输出强制位于本仓库 `data/processed` 内；stdout 只输出汇总和哈希。正常退出 0，参数/输入错误非零，异常不伪造成成功。

如默认 TLS 失败，获取脚本支持 `--ca-bundle <已安装可信PEM文件>`，仍验证证书和主机名；不会自动忽略 SSL 错误。下载原始 ZIP、ratings/movies/README 放 data/raw，不解压用户画像文件。

正式归档：先提交源码，再执行 `python scripts/record_run.py --mode both`。无需网络的演示复验可用 `--mode synthetic`。默认拒绝脏工作区；开发时显式 `--allow-dirty` 会保存源码快照。每阶段默认 180 秒进程超时，超时/失败保留原始输出并返回非零。

Day 2 归档器执行测试、基线、独立切分重建及骨架检查，并核验真实数据固定 SHA-256。MovieLens 逐查询记录留本地；公开运行目录只收汇总，合成样例可完整归档。报告内的本地路径用于定位，不代表受限原始数据已公开。

Day 3 神经模型入口（先按 requirements/README.md 安装独立环境）：

```powershell
.venv/Scripts/python.exe scripts/train_retriever.py --mode synthetic --output data/processed/my-day3-synthetic
.venv/Scripts/python.exe scripts/train_retriever.py --mode movielens --output data/processed/my-day3-movielens
.venv/Scripts/python.exe scripts/record_day3.py --mode both
```

训练入口另支持 `--train-config`，默认读取 `configs/<mode>_day3.json`；切分仍使用 Day 2 配置。固定训练轮数，验证 Recall@20 选择检查点，最后从 JSON 检查点加载推理，再测最终测试集。每轮进展写 stderr，完整聚合结果写 stdout。原始输入 pin、真实数据输出边界、重复目录拒绝均在训练入口强制检查。

`record_day3.py` 需要干净工作树，开发使用 `--allow-dirty` 留快照。每步最长 1800 秒，可用 `--timeout` 调整；保存实际起止时间、退出码、完整 stderr/stdout、参数与产物哈希、独立切分重建结果。`verify_day3_clone.py --reference-run <正式run.json> --output <新公开日志目录> [--ca-bundle <CA>]` 从 GitHub 拉取指定源码提交，在 ignored `artifacts/` 建新环境、重新下载数据并重复训练，比较每个产物的字节 SHA-256。此验证需要网络，失败日志保留。

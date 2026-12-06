# 运行入口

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

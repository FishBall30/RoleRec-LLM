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

归档器执行测试、基线、独立切分重建及骨架检查，并核验真实数据固定 SHA-256。MovieLens 逐查询记录留本地；公开运行目录只收汇总，合成样例可完整归档。报告内的本地路径用于定位，不代表受限原始数据已公开。没有神经模型训练入口。

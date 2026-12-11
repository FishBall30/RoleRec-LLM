# 环境与依赖

## 原计划剩余工程：当前已完成状态

当前CPU与只读GPU环境实际freeze/check见[环境记录](../reports/runs/completion-environment-final/run.json)，两者pip check均通过。CPU torch2.15.0+cpu、Transformers4.57.6、NumPy2.5.5、FAISS1.16.1、Pillow13.0.0；GPU推理使用另一个已锁定本机环境torch2.11.0+cu128，不修改它。CPU增量依赖见completion-extra.lock.txt；不将两个环境混成同一锁。

以下保留历史阶段说明。

补齐召回阶段在现有 CPU 环境只增加 FAISS CPU 1.16.1 和 Pillow 13.0.0，见 [completion-extra.lock.txt](completion-extra.lock.txt)。官方 Windows CP314 wheel 经 SHA 校验，以 `--no-deps` 安装，既有 Day4 锁不改。真实安装记录为 [FAISS](../reports/runs/completion-faiss-environment-v2/run.json)和 [Pillow](../reports/runs/completion-pillow-environment/run.json)。默认只改本仓 `.venv`；CLIP CPU 前向不需要 CUDA 环境。当前总依赖应以实际 `pip freeze`/run 记录为准，不把 GPU/CPU 两套锁混成一个环境。

后续本地 Qwen 推理可只读复用本机已验证的 CUDA 12.8 环境，固定 Windows CPython3.14、PyTorch `2.11.0+cu128` 和 Transformers `4.57.6`，依赖/官方 wheel 哈希见 [local_llm_gpu.lock.txt](local_llm_gpu.lock.txt)。这与下方 BGE/排序的 CPU `2.15.0+cpu` 环境是不同解释器，不在同一环境互相覆盖安装。正式记录会保存实际解释器与模型加载信息；GPU授权不代替真实执行证据。

Day 5 排序沿用已固定 Day4 环境与 [day4.lock.txt](day4.lock.txt)，没有新增依赖或另建不一致版本锁。固定 CPU float32 单线程；GPU授权不等于本阶段声称实际使用GPU。正式日志记录真实运行设备与版本。

## Day 4 当前环境

固定 Windows x64 CPython3.14，torch运行版本 `2.15.0+cpu`、Transformers `4.57.6`、Tokenizers `0.22.2`。共25项固定依赖及官方wheel SHA256见 [day4.lock.txt](day4.lock.txt)，保留Day3已有pin并新增文本编码依赖。本轮使用NumPy；下方Day3未安装NumPy的说明是历史状态。CPU float32单线程/eager，不安装CUDA、sentence-transformers或图像模型依赖。

```powershell
python scripts/setup_day4.py
.venv/Scripts/python.exe scripts/fetch_bge.py
```

安装器创建或核验仓库 `.venv`，执行哈希锁定安装、pip check和实际导入/CPU检查，并保存原始日志。默认CA为Git安装中的可信证书包，路径不同时用 `--ca-bundle` 指定；不关闭TLS。`--output`可选新日志目录；普通复现不使用 `--resolve-lock`。安装成功不等于推荐训练和验证完成；本次真实编码、训练及122项测试的独立证据见[正式实验](../docs/experiments/20261207T124831604769+0800-day4.md)。

BGE八文件约134.5MB，包含真实safetensors权重，固定revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`。下载到ignored `artifacts/models/bge-small-en-v1.5`，加载前后核验，禁用远程代码，模型冻结。详见 [资产清单](../data/manifests/bge-small-en-v1.5.json)与[教程](../docs/day4_walkthrough.md)。固定种子和单线程不承诺跨平台逐位相同，新环境复验必须实际执行。

## Day 2/3 历史环境

Day 2 数据流水线、Popularity 与测试仅用 Python 标准库，归档另需 Git。当前实际解释器为 Python 3.14.6 / Windows 11；源码以 3.11+ 语法为基线，其他版本未逐一验证。无需 GPU/API Key。

官方下载使用 HTTPS。当前机器的默认 CA 链未能通过验证，实际通过 `--ca-bundle` 指定已安装 Git 的 `mingw64/etc/ssl/certs/ca-bundle.crt` 获取，未禁用 TLS 校验，也未添加第三方 Python 包。新环境可先使用系统默认信任配置。

Day 3 使用独立 `.venv`，已实际安装 PyTorch 2.15.0+cpu。固定 Python 3.14 / Windows x86_64 的官方 PyPI wheel 及所有传递依赖见 [day3.lock.txt](day3.lock.txt)。首次解析、哈希锁定安装、`pip check` 和矩阵运算的原始输出见 [环境记录](../reports/runs/day3-environment/run.json)。其他平台需要另外解析并记录对应 wheel，不能使用此 Windows 专用锁声称跨平台验证。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install --require-hashes --only-binary=:all: -r requirements/day3.lock.txt
.venv/Scripts/python.exe -m pip check
```

如默认 HTTPS 证书校验失败，在 pip 命令追加 `--cert 'C:/Program Files/Git/mingw64/etc/ssl/certs/ca-bundle.crt'`；不要关闭 TLS。`scripts/setup_day3.py --output <新日志目录> --ca-bundle <CA路径>` 可记录同样的安装与检查（用 `.venv` 中的 Python 启动）。普通复现不要传 `--resolve`，其仅用于锁文件尚不存在时的首次维护。

训练固定 CPU、单线程、随机种子和确定性算法。环境不包含 NumPy，PyTorch 导入时关于可选 NumPy 适配器的 warning 原样保存在 stderr；当前训练和检查点路径均不依赖 NumPy。单纯固定 seed 不保证其他 PyTorch 版本、硬件或操作系统逐位复现。

若依赖包含 Git URL，应固定具体 commit；提交环境记录前检查是否包含凭据或私有地址。API 响应、随机 GPU 计算与跨平台结果不承诺逐位一致。

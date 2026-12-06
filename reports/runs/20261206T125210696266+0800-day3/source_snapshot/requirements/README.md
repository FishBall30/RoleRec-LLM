# 环境与依赖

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

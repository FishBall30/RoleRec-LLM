# 环境与依赖

Day 2 数据流水线、Popularity 与测试仅用 Python 标准库，归档另需 Git。当前实际解释器为 Python 3.14.6 / Windows 11；源码以 3.11+ 语法为基线，其他版本未逐一验证。无需 GPU/API Key。

官方下载使用 HTTPS。当前机器的默认 CA 链未能通过验证，实际通过 `--ca-bundle` 指定已安装 Git 的 `mingw64/etc/ssl/certs/ca-bundle.crt` 获取，未禁用 TLS 校验，也未添加第三方 Python 包。新环境可先使用系统默认信任配置。

后续为本项目建立独立环境，记录 Python、操作系统、GPU、驱动、PyTorch/CUDA、上游框架版本，验证最小运行后保存依赖锁定文件和安装命令。模型环境不能仅凭本机 Python 版本推定兼容。

若依赖包含 Git URL，应固定具体 commit；提交环境记录前检查是否包含凭据或私有地址。API 响应、随机 GPU 计算与跨平台结果不承诺逐位一致。

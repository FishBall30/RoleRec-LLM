# 第三方来源与许可

本仓库的 MIT 许可适用于本仓库有权许可的原创代码与文档，不改变第三方代码、数据、模型或输出的许可。

Day 2 已从官方获取 MovieLens 1M，原始 ZIP 和评分/物品/说明文件仅保留于本地忽略目录。本仓库没有复制第三方算法实现或下载神经模型权重。源码、文档和原创合成样例由 AI 辅助实现与审查，不把辅助产物描述为独立手写经历。

引入资源时记录以下实际信息，再公开允许分发的部分：

| 资源 | 官方来源 | 固定版本/revision | 许可证/使用条款 | 本项目用途 | 是否允许再分发 |
| --- | --- | --- | --- | --- | --- |
| MovieLens 1M | [GroupLens](https://grouplens.org/datasets/movielens/1m/) / [官方条款](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) | [SHA-256 清单](data/manifests/movielens-1m.json) | 自定义研究使用条款；禁止暗示背书；成果应致谢；再分发与商业用途需另获许可 | 本地学习与离线评分偏好代理评测 | 未取得单独再分发许可，不提交原始或真实用户级衍生记录 |

数据引用：F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872)。

数据和权重优先通过官方获取脚本与版本清单复现，不直接提交到 Git。

Day 3 使用官方 PyPI 的 PyTorch 2.15.0 CPU wheel，依赖只安装在本地 `.venv`，不复制到仓库。具体 wheel URL、SHA-256 与传递依赖见 [安装来源记录](reports/runs/day3-environment/packages.json)及[哈希锁文件](requirements/day3.lock.txt)。PyTorch 许可证及其打包的第三方 notices 随安装包提供，亦见 [PyTorch 官方仓库](https://github.com/pytorch/pytorch)。本项目自行实现小型双塔和训练循环，没有下载预训练权重，也没有将模型参数冒称来自 LLM。

# 第三方来源与许可

本仓库的 MIT 许可适用于本仓库有权许可的原创代码与文档，不改变第三方代码、数据、模型或输出的许可。

Day 2 已从官方获取 MovieLens 1M，原始 ZIP 和评分/物品/说明文件仅保留于本地忽略目录。Day 3没有下载预训练权重；Day 4引入官方BGE预训练safetensors权重，只保留在本地忽略目录，不重新发布到Git。源码、文档和原创合成样例由 AI 辅助实现与审查，不把辅助产物描述为独立手写经历。

引入资源时记录以下实际信息，再公开允许分发的部分：

| 资源 | 官方来源 | 固定版本/revision | 许可证/使用条款 | 本项目用途 | 是否允许再分发 |
| --- | --- | --- | --- | --- | --- |
| MovieLens 1M | [GroupLens](https://grouplens.org/datasets/movielens/1m/) / [官方条款](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) | [SHA-256 清单](data/manifests/movielens-1m.json) | 自定义研究使用条款；禁止暗示背书；成果应致谢；再分发与商业用途需另获许可 | 本地学习与离线评分偏好代理评测 | 未取得单独再分发许可，不提交原始或真实用户级衍生记录 |
| BAAI/bge-small-en-v1.5 | [固定官方模型卡](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/README.md) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`，[文件清单](data/manifests/bge-small-en-v1.5.json) | 固定模型卡声明MIT；该revision无独立LICENSE文件，保留原卡及notices | 冻结CLS+L2文本编码，供下游ID/内容双塔 | 本仓库发布获取方法与哈希，不上传模型权重 |

数据引用：F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. [DOI](https://doi.org/10.1145/2827872)。

数据和权重优先通过官方获取脚本与版本清单复现，不直接提交到 Git。

补齐阶段引入 [OpenAI CLIP 官方项目](https://github.com/openai/CLIP)及其 [MIT LICENSE](https://github.com/openai/CLIP/blob/main/LICENSE)。固定 HF revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` 的九文件清单见 [CLIP manifest](data/manifests/clip-vit-base-patch32.json)。旧官方 bin 只在核对 LFS SHA 后以 PyTorch `weights_only=True` 读取；不发布权重。

16 张实际电影海报的 Commons 页面修订、来源 URL、作者/许可说明与原始 SHA 逐项保留在 [图片清单](data/manifests/commons-posters.json)。所选来源均声明 Public domain；该声明与适用地域仍须使用者自行核对，不推断所有网上海报均可用。源图本项目只留本地，不公开复制；匹配和许可元数据是 AI 辅助核对，人工复核未发生。

新增官方 PyPI 包 FAISS CPU 1.16.1、Pillow 13.0.0 的固定 wheel/hash 在 [增量锁文件](requirements/completion-extra.lock.txt)，安装包自带许可证与第三方 notices 保留。`src/rolerec/downloads.py` 的 Range 获取核心来自同作者 MIT 姊妹项目 AgentPostTrain 的 `scripts/download_day5_ranges.py`，采用时源码 SHA256 为 `ab8fade73ff9441f24d48f24e1269a7e1fe6ce57a9a928d19994c5732d265c1e`；本仓修改了官方域白名单、chunk 大小和标识，头部保留归因。

后续本地扩写引入 `Qwen/Qwen2.5-1.5B-Instruct`，固定 revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。[官方模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/README.md)声明 Apache-2.0；九文件、LICENSE 与实际 SHA256 见[固定清单](data/manifests/qwen2.5-1.5b-instruct.json)。本机只读复用已经官方下载验证的同 revision 缓存，不把权重提交 Git。输出是未人工验证的模型推测；源电影文本及用户级衍生物继续受 MovieLens 使用边界约束。

Day 3 使用官方 PyPI 的 PyTorch 2.15.0 CPU wheel，依赖只安装在本地 `.venv`，不复制到仓库。具体 wheel URL、SHA-256 与传递依赖见 [安装来源记录](reports/runs/day3-environment/packages.json)及[哈希锁文件](requirements/day3.lock.txt)。PyTorch 许可证及其打包的第三方 notices 随安装包提供，亦见 [PyTorch 官方仓库](https://github.com/pytorch/pytorch)。Day 3阶段自行实现小型双塔和训练循环，没有下载预训练权重，也没有将该阶段的模型参数冒称来自 LLM。

Day 4通过官方PyPI使用Transformers4.57.6、Tokenizers0.22.2、Safetensors等依赖，完整版本和wheel哈希见 [Day4锁文件](requirements/day4.lock.txt)；保留安装包自带的许可证与第三方notices，不把依赖复制为本项目原创代码。BGE八资产约134.5MB，模型卡/配置/tokenizer核验Git blob SHA1及SHA256，权重核验官方Git LFS内容SHA256，使用正常TLS从官方固定revision取得。

MovieLens标题/genres编码后的向量、训练ID映射与checkpoint仍按本项目的受限衍生产物边界留本地；第三方模型许可不改变源数据许可。BGE预训练语料未由本项目独立审计，模型晚于MovieLens历史时间窗；固定模型身份不等于证明所有外部知识无重合，也不意味着GroupLens或BAAI背书本实验。

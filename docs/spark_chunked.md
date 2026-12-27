# 旧版节点升级说明

当前源码已移除单独的分块执行选项和配套动态库。使用新版节点时，无需额外编译或载入该库。
请先停止 ComfyUI，将旧节点目录备份到 `custom_nodes` 以外，再安装与系统和 GPU 匹配的新版独立后端。
旧工作流中的 `target-video` 会迁移为 `joint-video`，请在保存前核对设置。

- [当前源码的安装、离线升级与恢复指南](../comfyui/INSTALL.zh-CN.md)
- [已发布的 v0.2.1 归档说明](https://github.com/zechengtang/Spark-H3/blob/f82207533cd62c1117a8085d99bb2d2c92bfc637/docs/spark_chunked.md)

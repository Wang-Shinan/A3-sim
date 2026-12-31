# 数据、权重与许可证

`manifests/artifacts.json`是下载真值：公开REKI-LIBERO基座、固定Qwen配置/分词器、公开A3的100轨迹。每个文件保存精确字节数和SHA256；通过HF的固定revision下载，不能用浮动main替代。已存在且SHA正确的文件会复用，损坏文件需重新下载。可通过标准`HF_ENDPOINT`设置镜像，但最终仍必须匹配同一哈希。

Git只保存源代码、机器人XML/网格、配置、清单和小型证据。模型、parquet、视频、缓存、optimizer放`ROBOLOOP_STORAGE`，默认`storage/`，并被.gitignore排除。

## 三种模型资源

- `models/reki-libero/`：公开LIBERO发布权重，作为A3微调初始化。它还不是可直接运行本项目8维A3任务的策略。
- `checkpoints/reki_a3_step2000/`：已有A3部署权重，附推理规范、统计和来源。私有Release以1GiB分块提供；restore时逐块与整包SHA都检查。
- `runs/.../checkpoint-N/`：完整训练恢复点，最新恢复点含optimizer/scheduler/RNG。部署快照不能冒充它。

私有Release下载示例见README。`roboloop package-checkpoint --checkpoint PATH --processor PROCESSOR --output NEW_DIR`可为其他检查点生成同样的分块包。包内保留原权重字节；运行时重定位processor元数据，原始检查点不改。

原始服务器资料可通过`roboloop import-existing --source OLD_WORKSPACE`验证后链接；完整恢复点应`import-resume`到新run，避免在旧实验目录继续保存。链接不是独立备份，原始目录仍需保留；迁移/删服务器前应导出并校验独立制品。

## 上游许可

REKI代码保留`vendor/reki/LICENSE`、`LICENSE-APACHE`和`NOTICE`。A3代码保留`vendor/a3/LICENSE`及模型资源中的来源说明。团队新增代码的MIT许可不覆盖或替换这些上游条款。

公开REKI模型卡声明权重为`CC BY-NC-SA 4.0`，见[固定发布模型卡](https://huggingface.co/kyutai/reki-2b-libero/tree/589bd83a1237d45764fec65830a134ed8a5e3b69)。权重许可与代码MIT/Apache许可不同。A3公开数据来源见[数据集页面](https://huggingface.co/datasets/Eter0109/a3-front-close-left-100/tree/8fdd8a7caf8275eba8be8a83b53a99176a084062)；保留数据作者与来源信息。

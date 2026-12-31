# RoboLoop 源码快照 · DINO REKI 66K

要使用已训练策略，直接解开[ModelScope 私有模型包](https://www.modelscope.cn/models/WangShinan/DINO-REKI-66K)（需要访问权限），按包内 README 操作。这里是独立的源码快照，包含当前工作树中的项目代码和从正式实验提取的 66K 实现。源码包不含权重、分词器、训练数据、环境、运行队列、Git 历史和优化器状态。

| 路径 | 用途 |
|---|---|
| [DINO66.md](DINO66.md) | 模型包安装、校验和输入输出约定 |
| [dino66](dino66/) | 推理入口、原部署脚本、课程摘要 |
| [deps](deps/) | 与 66K 评测配套的 REKI 实现和 A3 左臂适配代码 |
| [reference/train](reference/train/) | 66K 分支的数据、训练和预检实现，供阅读。实际训练还依赖原数据清单、调度环境与父轮状态 |
| [src/roboloop](src/roboloop/) | 项目核心模块 |
| [vendor](vendor/) | 原项目的仿真资产和通用 REKI 代码。66K 使用 deps 中的对应版本 |
| [scripts](scripts/) · [configs](configs/) · [tests](tests/) | 项目工具、配置和测试 |
| [rl](rl/) · [experiments](experiments/) | 独立研究代码，与 66K 推理分开 |

## 开发

使用 Python 3.12。按 [DINO66.md](DINO66.md) 配置模型依赖，随后在源码根目录执行以下命令。

```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests/test_dino_reki*.py
```

在源码树中调试 66K 时，从解开的模型目录将 `dino66/models`、`dino66/hub` 、`dino66/complete.json` 和 `dino66/*_ema.safetensors` 复制到本目录的 `dino66/` 下。验证时运行 `python -B -m dino66`。源码包的 SHA256SUMS 仅涵盖随包文件。

[原项目说明](README-upstream.md) 和 docs 保留历史上下文，旧任务指令、分数与资源路径不作为本次部署配置。研究脚本和部分配置使用示例路径和资源标识，迁移时需按环境调整。已排除 scripts 下绑定具体作业的 run_*.sh，保留测试所需的 Basic 基线脚本并改用环境变量指定 GPU 和锁目录。许可证和第三方声明见 LICENSE、THIRD_PARTY_NOTICES.md 和各依赖目录。

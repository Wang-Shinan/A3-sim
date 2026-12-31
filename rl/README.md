# 强化学习

RL 开发和实验统一在本目录维护，复用主项目的模型、环境与公共工具。

| 目录 | 内容 |
|---|---|
| `src/roboloop_rl/` | 奖励与损失契约、轨迹采集、学习器和训练调度 |
| `configs/` | 实验配置 |
| `scripts/` | 基线运行和并行采样探测入口 |
| `tests/` | 契约、学习器恢复与采集集成测试 |
| `docs/` | 实验说明、探索记录和执行任务书 |

以下命令从仓库根目录执行。安装主项目后即可使用 `roboloop_rl` 包；已有 editable 安装在目录迁移后需重新执行 `.venv/bin/python -m pip install -e . --no-deps`。脚本和 pytest 已配置源码路径，可直接运行。

```bash
# 查看入口参数
.venv/bin/python rl/scripts/run_rl_baselines.py --help
.venv/bin/python rl/scripts/probe_parallel_rollouts.py --help

# 运行 RL 测试
.venv/bin/python -m pytest rl/tests -q

# 在满足 GPU、权重及运行环境要求后执行基线
.venv/bin/python rl/scripts/run_rl_baselines.py --config rl/configs/baselines_v1.yaml
```

实验参数见 [baselines_v1.yaml](configs/baselines_v1.yaml)，运行要求和评测口径见[实验说明](docs/rl_baselines_experiment.md)，背景见[探索记录](docs/rl_exploration.md)。

权重、轨迹和运行记录继续保存在仓库的 `storage/` 下，默认 RL 输出为 `storage/rl/`。目录迁移会改变源码路径与哈希；旧实验的源码快照校验会拒绝直接续跑，不应修改旧快照来绕过检查。

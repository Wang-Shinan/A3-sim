# RoboLoop：REKI × A3 饼干装盒

团队共同维护的训练与评测工程。以 **Kyutai REKI 2B** 为模型，以 **A3 MuJoCo** 为环境，支持公开基座微调、完整检查点续训、闭环评测、诊断录像与检查点导出。

源码、仿真模型/网格、固定配置、依赖约束、数据/权重清单及测试均在仓库中。约4.8GB的模型和约9GB的数据不写入Git历史；通过固定版本下载、现有服务器导入或私有Release获取，均检查SHA256。

## 1. 安装（Linux / WSL2，Python 3.12）

```bash
git clone https://github.com/yugwl/roboloop.git
cd roboloop
# uv安装：https://docs.astral.sh/uv/getting-started/installation/
sudo apt-get update
sudo apt-get install -y build-essential ffmpeg libegl1 libgl1 libgles2 libosmesa6
bash scripts/bootstrap.sh
source .venv/bin/activate
export ROBOLOOP_STORAGE=/your/persistent/disk/roboloop-storage
roboloop doctor
```

已有验证过的Python环境时，可先激活它，再用`bash scripts/run.sh doctor`及同样的子命令运行；脚本优先使用本仓库源码，无须更改旧环境的editable安装。也可用`ROBOLOOP_PYTHON=/path/to/python bash scripts/run.sh doctor`明确选择解释器。

REKI使用原生CUDA注意力/FLA内核，CPU不能运行其真实策略或训练。CPU可完成数据处理、契约测试和MuJoCo离屏预检。核心GPU环境固定为Torch 2.10/cu128、Transformers 5.3、LeRobot 0.5.1；详见[依赖约束](requirements/constraints-cu128.txt)。`.env.example`只是参考，不会自动读取。

## 2. 准备数据与公开基座

```bash
roboloop fetch all       # 固定revision，校验每个文件长度与SHA256，可复用已有完整文件
roboloop prepare-data    # 100轨迹固定划分80训练/20验证，只用训练帧计算动作/状态归一化
```

已有历史服务器目录时可跳过下载，用只读来源建立链接（不会改原始数据/权重）：

```bash
roboloop import-existing --source /path/to/old/ai305-multimodel-20261023
roboloop prepare-data
```

`manifests/artifacts.json`记录公开REKI基座、Qwen配置/分词器、A3数据集的固定版本和文件哈希。Qwen只下载配置与分词器，不重复下载其模型权重。

### 并行采集 2×5 专家演示

在已安装 A3、LeRobot 0.5.1 并配置好 MuJoCo EGL 的环境中，从仓库根目录运行。当前开发机可先执行 `source storage/runtime_deps/nvidia-535.216.01/env.sh`。多个采集进程可以共用一个 EGL 设备，设备选择沿用环境变量 `MUJOCO_EGL_DEVICE_ID`。

```bash
.venv/bin/python scripts/collect_a3_parallel.py \
  --output storage/collections/advanced-col1-100 --profile advanced --source-column 1 \
  --episodes 100 --workers 4 --episodes-per-shard 5 --attempts-per-shard 25 --seed-start 62000
```

这条命令分 20 个分片采满 100 条成功演示，同时最多运行 4 个进程。每个分片预留 25 个种子，本次占用 62000–62499；下一批请另选种子段和输出目录。可选难度为 `basic`、`medium`、`advanced`。脚本会检查与 `configs/eval/*.yaml` 所列评测种子的重叠。

用同一条命令续跑会复用已完成的分片，重新采集中断的分片；可以调整 `--workers`。每次尝试的结果在分片的 `attempts.jsonl`，过程日志在输出目录的 `.shard_*-*/collect.log`。分片耗尽尝试次数仍未采满时，先按日志核对失败原因；扩大种子预算时使用新目录和种子段。

成功后查看 `report.json`。双臂原始数据在 `merged/`，左臂 8 维状态和动作在 `left8/`，两者保留 20 Hz 的三路 256×256 RGB。默认将 PNG 内嵌到 Parquet，与 Public100 的图像字段一致。加 `--videos` 可输出 AV1，此时 `left8/videos` 链接到 `merged/videos`。DINO 40k 历史训练入口固定了 Public100 的清单和校验值，使用新批次续训需要独立的数据清单和划分。

## 3. 训练与续训

```bash
# 新GPU/新环境先跑真实单步门禁，使用独立的试运行目录
roboloop train --output "$ROBOLOOP_STORAGE/runs/gate" --gate-updates 1

# 公开LIBERO基座 → A3微调2000个优化器更新
roboloop train --output "$ROBOLOOP_STORAGE/runs/reki_exp01"

# 中断后恢复该run；恢复optimizer/scheduler/RNG，保留原数据与配置
roboloop train --output "$ROBOLOOP_STORAGE/runs/reki_exp01" --resume --steps 4000

# 只用已训练权重初始化新实验（不是恢复优化器，不沿用旧步数）
roboloop train --output "$ROBOLOOP_STORAGE/runs/reki_exp02" \
  --init-checkpoint "$ROBOLOOP_STORAGE/checkpoints/reki_a3_step2000"
```

默认microbatch2、梯度累积4，有效batch8；冻结VLM/视觉，训练原生动作专家、register memory及A3状态投影。每500步保存恢复点，每2000步额外保留永久可部署权重。旧optimizer状态由上游按latest策略保留；**永久权重和历史模型权重不会轮转删除**。

完整续训点与仅推理权重严格区分。把旧完整检查点导入新run：

```bash
roboloop import-resume --checkpoint /path/to/native/checkpoint-6000 \
  --output "$ROBOLOOP_STORAGE/runs/reki_continue"
roboloop train --output "$ROBOLOOP_STORAGE/runs/reki_continue" --resume --steps 8000
```

训练说明、输出和恢复限制见[训练指南](docs/training.md)。

## 4. 评测与录像

```bash
# GPU闭环评测：相同冻结权重，20个场景，严格完成10块且释放稳定20步
MUJOCO_GL=egl roboloop evaluate \
  --checkpoint "$ROBOLOOP_STORAGE/checkpoints/reki_a3_step2000" \
  --output "$ROBOLOOP_STORAGE/evaluations/reki_2000_basic20"

# 单局完整录像：720p/H264/20fps，概览+三路相机，保留完整回合
MUJOCO_GL=egl roboloop record \
  --checkpoint "$ROBOLOOP_STORAGE/checkpoints/reki_a3_step2000" \
  --seeds 38000 --output "$ROBOLOOP_STORAGE/recordings/reki_2000_seed38000"

# CPU仅验证环境、渲染与编码；HoldPolicy不是REKI成绩
MUJOCO_GL=osmesa roboloop sim-check --output "$ROBOLOOP_STORAGE/checks/render20"
```

汇总`summary.json`、逐局`episodes/<seed>/result.json`、协议`protocol.json`会绑定权重SHA。基础设施中断不写“完成局”；正常超时/策略失败计入分母。断点复跑只补未完成场景，不覆盖已完成结果。

历史REKI2000：整局成功 **0/20**，最终入盒 **53/200（26.5%）**。后者不是抓取尝试成功率；0/20也不证明真实成功概率为0。历史场景已被查看，不适合再当全新盲测集。详见[评测口径](docs/evaluation.md)与[历史基线](docs/baseline.md)。

## 5. 获取/迁移A3检查点

现有服务器用`import-existing`即可复用2000/4000/6000步权重。其他机器可下载仓库私有Release中的`reki-a3-step2000`分块，再恢复：

```bash
gh release download reki-a3-step2000 --repo yugwl/roboloop --dir downloads/reki2000
roboloop restore-checkpoint --manifest downloads/reki2000/checkpoint_manifest.json \
  --output "$ROBOLOOP_STORAGE/checkpoints/reki_a3_step2000"
```

Release保留2000步模型及配套processor，**不包含optimizer**。需先对GitHub进行正常登录且具有私有仓库读取权限。大文件导出、来源和许可证见[制品管理](docs/artifacts.md)。

## 6. 项目地图

| 位置 | 职责/建议修改内容 |
|---|---|
| `src/roboloop/data.py` | 数据审计、固定轨迹划分、训练集统计、A3注册 |
| `src/roboloop/training.py` | 对接REKI原生训练循环、优化器门禁、推理导出、永久检查点 |
| `src/roboloop/policy.py` | 三相机/左臂8维接口、20步动作段、追加右臂复位保持目标 |
| `src/roboloop/evaluation.py` / `recording.py` | 冻结协议、闭环成功率、逐局日志、MP4与完整解码 |
| `src/roboloop/artifacts.py` / `checkpoint_io.py` | 固定制品校验、路径迁移、完整续训与分块导出/恢复 |
| `vendor/reki/reki/` | REKI模型、Qwen3.5骨干、Flow动作专家、register memory等可编辑源码 |
| `vendor/a3/` | A3仿真、任务与成功判定、机器人XML及网格资源 |
| `configs/` / `manifests/` / `tests/` | 团队实验参数、版本与哈希、关键行为测试 |
| `rl/` | 强化学习代码、配置、运行脚本、文档与测试；见[RL 说明](rl/README.md) |

数据准备之后进入原生训练循环；检查点经策略适配接入仿真，再输出指标与录像。团队通常先改`configs/`和`src/roboloop/`；需要改模型结构时再进入`vendor/reki/reki/`。详见[架构](docs/architecture.md)及[协作流程](docs/team_workflow.md)。

```bash
python -m pytest -q
ruff check src tests
```

本轮整理的验证范围见[验证记录](docs/validation/README.md)。CPU CI不会宣称GPU训练已通过。

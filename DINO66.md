# DINO REKI 66K · A3 课程策略

这是 2026-12-18 完成的 DINOv3 深度辅助监督分支，第 3 轮第 66,000 步。推理使用动作头与适配器的 EMA，原生解码。训练用深度监督，部署只需 RGB、状态和指令。

正式课程历史结果为 **50/140**。相同种子上，原 BC 60K 和本版都成功 33 局，仅本版成功 17 局，仅基座成功 7 局，都失败 83 局。见 `dino66/course.json` 和 `dino66/complete.json`。未重新评测。

## 使用模型包

解开完整模型 tar，进入 `DINO-REKI-66K`。目录可移动。仅源码包不含权重与分词器。模型包已带推理源码、BC 60K、DINOv3、双 EMA、归一化统计与 Qwen3.5-2B 处理器文件。Python 依赖和 A3 环境另装。无优化器、原始训练数据或续训状态。

在 Linux 和 Python 3.12 下，先校验，再配置 CUDA 12.8 环境。离线机器请提前准备对应 wheel。

```bash
sha256sum -c SHA256SUMS
python3 -B -m dino66
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/dino66.txt
```

用新进程，指定单张支持 BF16 的 CUDA 卡。在导入 transformers 之前调用加载入口。该入口设置 Hugging Face 离线缓存并优先导入随包提供的依赖。保留 Python 断言。首次加载会读取全部模型进行 SHA256 校验。

```python
from types import SimpleNamespace
from dino66 import load_policy

driver = load_policy()
def begin_episode(env, seed):
    driver.reset(SimpleNamespace(seed=seed))
    driver.bind_env(env)  # env.current_joint_action 为初始 16 维关节动作

def control_step(observation):
    return driver.act(observation, "Fill the target box.")
```

每局开始时调用一次 `begin_episode`。每个控制步调用一次 `control_step`。结束后调用 `driver.close()`。输入字典含 `observation.images.front`、`observation.images.left_wrist`、`observation.images.right_wrist` 三路 HWC uint8 RGB 和 `observation.state`，前 8 维为左臂 7 关节加夹爪。每块预测 20 步，内部排队逐步输出 16 维绝对关节目标，右臂保持绑定姿态。A3 课程协议可使用工厂 `dino66:make_policy`，需预先以单卡 UUID 设置 CUDA_VISIBLE_DEVICES，并配置 MuJoCo EGL。

与原评测一致，保留 `dino66/runs/depth/train/deploy.py` 原始字节和相对布局。目录中的 runs 仅存部署代码与基座摘要。对外分发前核对各上游模型、代码和资产的使用条件。

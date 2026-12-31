# 架构与代码入口

项目分为可编辑的上游实现和团队实验层。上游REKI与A3完整源码及仿真资源位于`vendor/`，来源commit见`manifests/sources.json`；团队自己的适配、训练和测评逻辑位于`src/roboloop/`。没有复制旧多模型监督、自动关机或定时任务。

1. **制品层**：`artifacts.py`把公开模型、数据、processor下载到可配置`ROBOLOOP_STORAGE`，检查长度和SHA；或者验证后链接服务器上现有的文件。`checkpoint_io.py`管理完整续训导入和大模型分块迁移。
2. **数据层**：`data.py`固定80/20轨迹划分，读42681帧中的训练34124帧，重新计算状态和动作的min/max/mean/std/quantile。独立meta视图写在`training_data/a3/`，原始parquet不变。
3. **训练层**：`training.py`通过薄适配调用`vendor/reki/scripts/train.py`。优化器、Flow Matching损失、梯度累积、调度器仍来自REKI原生实现。适配层只约束数据与A3接口，加入有限数值/真实参数变化检查，以及每2000步永久推理导出。
4. **策略层**：`policy.py`把front、left_wrist、right_wrist映射成REKI的三个相机名称；使用左臂7关节+夹爪的8维绝对关节值。模型输出20×8的动作段，逐步执行；右臂8维取自环境复位时真实目标。绝不把其他机器人动作任意截取后接入A3。
5. **环境与评测层**：`vendor/a3`负责动力学、碰撞、布局随机化与任务完成判定。`evaluation.py`固定配置/种子/权重SHA，保存逐局结果与Wilson区间；`recording.py`是旁路观察器，读取诊断计数只用于字幕/日志，不反馈给模型。

REKI内部重点入口：`vendor/reki/reki/policy/modeling.py`是模型封装；`vlm/qwen3_5/action_expert.py`是动作专家；`vlm/qwen3_5/modeling.py`组合骨干与专家；`inference/policy.py`负责有状态历史推理。默认使用3个历史时间点、1秒间距、32个register token和10次推理Flow步，执行频率须匹配每次20步动作/20Hz。

默认训练不是重训整个2B视觉语言模型：冻结视觉/VLM，更新动作专家和A3状态相关模块。每次运行会写真实可训练参数量，修改冻结策略或模型结构后必须重新做单批次前后向与参数变化门禁。

推理检查点保留模型、配置、A3推理说明和归一化统计。运行时创建小型元数据视图重定位processor路径，权重字节不变，原始检查点不修改。完整恢复点另含optimizer/scheduler/RNG；仅有永久推理权重不足以等价续训。

# 训练、恢复与输出

## 默认配方

初始化为`kyutai/reki-2b-libero`固定revision，A3数据为`Eter0109/a3-front-close-left-100`固定revision；具体SHA在manifests中。三路256×256 RGB和8维状态输入，目标为A3左臂绝对关节动作。chunk_duration=1秒，对应20Hz下20步；history_k=3、stride=1秒。使用Qwen3.5配置/分词器，不另下其骨干权重。

原生StochasticRoundingAdamW，microbatch2×累积4，有效batch8；lr=3e-5、100步warmup、cosine到3e-6，Flow draws=2，gradient checkpointing。默认2000表示真实优化器更新数，不是微批次数。视觉/VLM冻结，动作专家及状态投影训练；EMA关闭，推理明确use_ema=False。

`configs/train/reki_a3_2000.yaml`可复制为新实验文件。`--steps`是目标总更新数；`--init-checkpoint`只加载权重并从0开始一条新优化轨迹；`--resume`恢复同一run最新完整检查点，不静默退化成warm-start。初始checkpoint仍用于构造模型，随后原生恢复载入完整状态。

```bash
roboloop train --config configs/train/reki_a3_2000.yaml --output storage/runs/my_exp
roboloop train --output storage/runs/my_exp --resume --steps 4000
```

续训时数据划分、统计或关键训练参数变动会拒绝复用有`run.json`的run。要修改学习率/结构，请新开目录，通过`--init-checkpoint`明确warm-start。延长steps会使用新目标步数构造调度器，不能声称与预先训练到更长步数逐位一致。上游恢复optimizer/scheduler/RNG并按step重置采样随机状态，不保证中断点数据顺序逐位重放。

## 多数据集混训

`configs/data/datasets.json`登记命名数据集：`a3`为manifests锁定的public100（视频帧内嵌parquet）；`a3_medium`、`a3_advanced`为COS下载的2×5 medium/advanced各100条（LeRobot v3，`videos/`单独存放，view自动链接）。每条目给出raw目录、划分文件、view名和固定帧数校验。

`--dataset`接受逗号分隔的注册名，默认`a3`：

```bash
roboloop prepare-data --dataset a3,a3_medium,a3_advanced
roboloop train --config configs/train/reki_a3_mix_5000.yaml \
  --dataset a3,a3_medium,a3_advanced \
  --init-checkpoint "$ROBOLOOP_STORAGE/runs/reki_a3_20000_20261025/permanent_weights/step20000" \
  --output "$ROBOLOOP_STORAGE/runs/reki_a3_mix_5000_YYYYMMDD"
```

混训时各view仍只用各自train episodes；`prepare-data --dataset`把**所有选中数据集train帧的联合统计**写入每个view的`meta/stats.json`，训练与导出检查点因此共享同一份归一化（`stats_keys=["shared"]`），推理不需要`stats_key`。各数据集的train/validation划分相互独立记录进`run.json`的`identity.datasets`。

## 先做GPU门禁

```bash
roboloop train --output storage/runs/one_step_gate --gate-updates 1
```

门禁与正式训练共享原生前向、反向、优化器路径；仅在真实优化器调用、有限梯度和非零参数变化之后写`optimizer_gate.json`。gate完成写`gate_completed.json`，不冒充完成2000步。试运行目录与正式目录分开，避免混淆scheduler预算。

## 保存布局

```text
RUN/
  run.json                     # 配方、数据与来源身份
  parameter_counts.json
  optimizer_metrics.jsonl      # 每次真实更新和参数变化样本
  optimizer_gate.json
  checkpoint-500/              # 原生恢复格式
  checkpoint-1000/
  checkpoint-2000/
    model.safetensors
    optimizer.bin             # 最新恢复点保留
    scheduler.bin
    random_states_0.pkl
    training_state.json
    train_config.yaml
    reki_inference.json
    reki_stats.safetensors
  permanent_weights/step2000/ # 永久部署快照，不含optimizer
  training_done.json
```

每500步保存，且save_steps必须整除2000，以保证永久导出边界不会丢失。上游只清理过期optimizer文件，项目不删除永久模型权重。修改保存间隔需预估磁盘峰值；每份部署权重约4.82GB，优化器/临时保存额外占空间。

Linux单卡为本次主要部署目标。当前CPU模式服务器可验证数据和模拟器，不能验证REKI CUDA训练；实际VRAM需用单步门禁测量。历史配方使用较高显存服务器；24–32GB是否足够需要按设备和实际batch验证，不以文件大小直接推算显存。

本次连接时AutoDL为CPU模式，实际cgroup仅0.5核/2GiB内存，不能用于完整REKI数据加载和训练。`doctor`读取容器实际memory.max/cpu.max，不采用宿主机显示的大内存估算。切换GPU后重新查看这些限额；历史训练环境更大，不能将CPU模式限额沿用为训练规格。

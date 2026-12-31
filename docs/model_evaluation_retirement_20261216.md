# RoboLoop 模型评测与弃用名单

2026-12-16。弃用表示退出相应任务的默认选型和续训候选。这份名单供人工选型使用。已按清理请求删除全局弃用项对应的 10 个模型权重和续训目录，删除前核算为 54,854,381,568 字节的可回收文件块。历史评测记录和作业配置仍可查阅。53,626 EMA 的弃用范围仅限完整课程，其共享权重和训练状态保留。

| 弃用项 | 范围 | 证据 |
|---|---|---|
| Vega OpenVLA-OFT A3 5k、10k、15k、20k | 原 A3 闭环候选 | [四个 checkpoint 对照](../storage-qwen3.5/runs/vega_openvla_oft_a3_20k_20261126/evaluation/comparison.json)，各 0/20 |
| Vega A3 replay 9k | 原 A3 闭环候选 | [9k 结果](../storage-qwen3.5/runs/vega_a3_replay_09000_20261128/evaluation/step09000/summary.json)，0/20 |
| DINO-REKI 旧 100h 两轮 190k | 原 A3 Basic 选型 | [同场景对照](../storage-qwen3.5/runs/dino_reki_a3_100h_2epochs_20261128/evaluation/step190000/summary.json)，190k 2/20，Public100 50k 17/20 |
| PPO + LoRA 200k 最终策略 | 对应 A3 闭环候选 | [产物核验入口](../storage-qwen3.5/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108/evaluation_recovery_20261109/evaluation_complete.json)，策略 0/20，冻结对照 5/20，同协议 |
| REKI 53,626 EMA | 完整课程默认选型 | [完整课程](../storage-qwen3.5/runs/reki_course_ema_20261216/analysis/RESULT.md) 1/140，31,798 EMA 4/140。[BC60k 对照](../storage-qwen3.5/runs/reki_course_bc60k_20261216/analysis/RESULT.md)中 88 局匹配，BC60k 独赢 31 局，53,626 独赢 0 局，共同成功 1 局 |
| REKI 动作专家替换的 original、current 1k | 对应专家替换实验的后续续训 | [80 局对照](../storage-qwen3.5/runs/reki_native_expert_swap_31798_20261213/comparison/summary.json)，环境成功 1/80、0/80，基线 6/80，同轮 native 2/80 |

## 其他已核实结果

| 协议与模型 | 结果 | 来源 |
|---|---|---|
| 完整课程 BC60k | 已核验 33/116，计划 140 局 | [比较报告](../storage-qwen3.5/runs/reki_course_bc60k_20261216/analysis/RESULT.md) |
| DINO Public100 30k、40k、50k | 原 Basic 严格完成 16/20、18/20、17/20 | [评测目录](../storage-qwen3.5/runs/dino_reki_public100_50k_20261123/evaluation) |
| DINO snapshot 55k | 严格完成 8/20 | [评测](../storage-qwen3.5/runs/dino_reki_a3_snapshot_55k_20261126/evaluation/step55000/summary.json) |
| DINO mix 70k、90k | 首测 Basic 6/20、Advanced 1/20。70k 复测两档均 0/20。90k Basic 8/20、Advanced 1/20 | [70k 首测](../storage-qwen3.5/runs/dino_reki_a3_mix_2to8_renorm_20k_20261130/evaluation/step70000/summary.json) · [复测和 90k](../storage-qwen3.5/runs/dino_reki_a3_mix_2to8_renorm_70k_to_90k_20261130/evaluation) |
| DINO paired、generic 90k | 指令留出严格成功 3/80、0/80，改写均 0/16 | [评测](../storage-qwen3.5/runs/dino_reki_paired_a3_20261130/eval/summary.json) |
| DINO touch paired 55k、60k | 真实触觉 Basic 7/20、6/20，Advanced 都是 0/20 | [评测](../storage-qwen3.5/runs/dino_reki_touch_paired_public50k_20261201/evaluation) |
| DINO tactile balanced 100–500、overnight 750–3341 | Basic 严格完成分别 13–15/20、12–15/20，各已记录闭环 checkpoint 的盲测条件为 0/8 | [balanced](../storage-qwen3.5/runs/dino_reki_tactile_balanced500_20261201/evaluation) · [overnight](../storage-qwen3.5/runs/dino_reki_tactile_balanced_overnight_20261202/evaluation) |
| DINO A3591 第 1、2 轮 | 真实触觉，两批均入槽 0/80、3/80 | [对照](../storage-qwen3.5/runs/dino_reki_a3591_continuous_epoch2_20261212/evaluation) |
| REKI 20k、mix 5k | 20k 两批 Basic 为 7/20、6/20。mix 5k Basic 5/20、Medium 2/20、Advanced 1/20 | [历史评测](../storage-qwen3.5/evaluations) |
| REKI joint EMA 16,349、21,798 | 普通评测两批均入槽 0/80、1/80 | [评测](../storage-qwen3.5/runs/reki_native_joint_epoch2_20261207/evaluation) |
| REKI 定向恢复 26,798 | 严格双批成功，母模型 4/80、原数据续训 2/80、空抓补数据 5/80。空抓组比原数据组多 3 局，低于预设的净增 6 局门槛 | [数据](../storage-qwen3.5/runs/reki_native_targeted_recovery_20261208/analysis/空抓数据对照.json) · [实验门槛](../storage-qwen3.5/runs/reki_native_targeted_recovery_20261208/analysis/对照与后续决策.md) |
| REKI native Vega-DINOv3 touch 31,798 | 真触觉严格成功 6/80，遮蔽触觉 3/80，母模型 2/80 | [结果](../storage-qwen3.5/runs/reki_native_vega_dinov3_touch_20261213/eval/summary.json) |
| REKI 语言微调 EMA 52,376、53,626 | 80 局协议的按序完成均为 0/16，恰好送五块分别 1/16、2/16 | [评测](../storage-qwen3.5/runs/reki_language_focus_20261215/paired_eval) |

评测覆盖以已找到的可归属结果为准。仓库的技能榜登记表处于未测状态。短程诊断、速度测试、训练产物和缺少可归属成绩的 checkpoint 不作淘汰判定。不同协议分别使用各自的成功定义和分母。

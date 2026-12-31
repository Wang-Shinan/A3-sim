# 本轮工程验证记录

本次整理在2026-10-24执行。与历史模型成绩分开记录，本轮未启动新的长时间训练或正式REKI策略评测。

| 检查 | 实测结果 |
|---|---|
| Windows本地契约测试 | 9项通过：动作映射、训练/验证隔离、计分、保留检查点、SHA损坏检测、完整恢复门禁、分块迁移、重复进程锁 |
| Linux服务器契约测试 | 同一源码9项通过；两个shell入口语法检查通过 |
| 代码静态检查 | ruff及compileall通过 |
| GitHub CPU CI | 首次提交已成功；后续提交由同一workflow自动验证 |
| 服务器公开模型/数据/processor | 全文件长度及SHA验证通过；已有2000/4000/6000检查点验证通过 |
| 真实A3数据准备 | 100轨迹42681帧；80训练34124帧、20验证8557帧；状态/动作仅训练集统计 |
| Windows本机A3基础设施 | 相同vendor/A3资源运行20控制步；HoldPolicy，未执行REKI推理 |
| 本机录像链路 | 1280×720、H264、20fps、20帧/1秒；ffprobe、完整解码及画面检查通过 |
| 真实4.84GB检查点分块恢复 | 服务器恢复成功，分块/整包/权重SHA均校验，恢复后仍为step2000 |
| 私有Release | 5个权重分块和1个清单，GitHub返回的digest与本地分块SHA全部一致 |
| 新封装的CUDA训练/REKI推理 | **本轮未验证**；切换GPU后先执行README中的真实单步门禁 |

服务器目前是AutoDL CPU模式，cgroup为0.5核/2GiB；CUDA不可用。安装OSMesa后发现旧Conda的C++库与Mesa符号不兼容，已诊断并记录按命令预加载系统库的方法。两次渲染进程最终无Python栈退出，捕获到SIGKILL/137；内核oom_kill仍为0，不能声称已证明是OOM。线程限制后仍未完成，不继续盲目重启。完整原生数据加载门禁也没有完成，不计为通过。转用本机相同源码完成了环境与录像验证。

证据：`local_checks.json`、`server_integration.json`、`server_limit_diagnosis.json`、`windows_video_verified.json`、`windows_infrastructure_result.json`、`real_checkpoint_restore.json`、`checkpoint_manifest.json`、`release_upload.json`。`infrastructure_frame.png`仅为HoldPolicy画面示例，不是REKI性能证据。

历史2000步策略的20个正式回合独立保存在`benchmarks/reki_step2000_historical`。本次基础设施短检不加入那20局，也不以录像、模型加载或训练loss代替闭环成功率。

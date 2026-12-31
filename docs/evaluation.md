# 闭环评测与录像口径

默认协议`configs/eval/basic20.yaml`：2×5装盒，源托盘共有80块、目标为10块；来源列1，basic布局微扰，三路相机；20Hz，每局最多1600步。整局成功要求10块完成并松开，且连续20步保持稳定。底层严格完成条件由固定版本A3环境实现。

策略只接收三相机、关节状态和任务指令。专家几何位置、接触真值、测试未来帧不作为模型输入。右臂保持目标在reset后由关节目标捕获；模型只预测左臂8维动作。

结果按`输出目录/episodes/seed/result.json`保存。只有正常完成的回合计入统计；正常超时、安全失败必须算策略失败。异常中断只写error.json，修复基础设施后补跑该种子。已完成回合不重算，协议/权重不一致不能混入同一目录。

主要指标为严格整局成功率与Wilson95%区间；辅助指标是最终入盒数/10。最终入盒比例不是“每次抓取准确率”，不能反推抓取尝试或抬升成功率。训练loss不作为闭环准确率。

历史38000–38019已用于结果分析，新开发可用`development.yaml`，未来正式验收应预先登记未被用于调参的种子。代码接受显式`--seeds`，团队需在实验开始前冻结协议，并记录任何变化。不得根据测试表现修改策略后把它继续当未见测试。

`record`默认单局seed38000，完整保存每个动作步的720p/H264/20fps视频及trace。主视角为动作后的概览，侧边三张为动作前模型RGB；字幕计数来自诊断。编码后ffprobe检查帧数、时长和尺寸，并完整解码。提前成功的回合以实际结束时长为准，不拼接补帧。

多进程评测可用不相交种子和不同输出目录，但需自行根据真实GPU/容器内存准入；不要仅按瞬时GPU利用率启动任务。并行录像耗时不适合作独占推理效率排名。本项目暂不实现自动GPU租赁、关机或无限重试。

## AutoDL的CPU模式与Conda渲染问题

CPU离屏预检使用`MUJOCO_GL=osmesa`。若报`OpenGL ... NoneType ... glGetError`，先检查系统是否安装`libosmesa6`；再用`ctypes.CDLL("libOSMesa.so.8")`查看被PyOpenGL隐藏的原始错误。本次克隆系统的旧Conda `libstdc++.so.6`缺少`GLIBCXX_3.4.30`，而系统Mesa依赖它。已采用仅作用于本次命令的系统C++运行库预加载，不替换Conda文件：

```bash
LP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
bash scripts/run.sh sim-check --output storage/checks/render20
```

这是已诊断到该符号冲突时的处理方式，常规uv环境无需设置。CPU预检使用HoldPolicy，只验证仿真、动作管线、画面与编码，不能当REKI策略成绩。

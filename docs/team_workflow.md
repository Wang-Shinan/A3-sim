# 团队协作

每人clone本仓库，在各自分支提交，通过PR合并。不要共享SSH/GitHub密码到配置、issue、日志或Git历史。仓库为私有，成员应通过GitHub正常协作者邀请取得权限；本次没有替用户擅自邀请账号。

建议按稳定接口协作：一位负责数据/配置与训练；一位负责模型/历史记忆改动；一位负责评测/失败分析。所有人共享A3左8维、20Hz、三相机、右臂保持约定，修改接口须同步训练、策略和评测。

```bash
git switch -c exp/your-change
python -m pytest -q
ruff check src tests
# GPU可用后：先独立目录单步门禁，再小预算训练，最后冻结检查点闭环评测
git add src configs docs tests
git commit -m 'Describe the actual change'
git push -u origin exp/your-change
```

算法实验新建run目录，例如`storage/runs/history_k4_seed42`；不要覆盖历史step2000权重。提交配置、代码commit、数据revision、checkpoint SHA、完整种子/协议和结果摘要；大数据、权重、视频不直接git add，使用私有Release/共享持久盘及哈希清单。

`vendor/reki`是可编辑源码快照，不是submodule。改模型结构可以直接提交其中Python文件，同时更新`manifests/sources.json`的修改说明；不要用`pip install --upgrade reki-vla`覆盖当前源码。更新上游需要单独PR，说明变化并重做GPU门禁。

`.github/workflows/ci.yml`只跑CPU契约测试。CI绿灯不代表真实REKI训练/闭环策略成功。每次实验应记录“数据门禁/真实优化器更新/闭环评测”各自的状态，避免把模型加载或loss下降当性能提升。

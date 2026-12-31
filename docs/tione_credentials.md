# TIONE 个人云凭据配置

提交训练任务等写操作脚本已改为使用个人腾讯云 SecretId/SecretKey，
不再读取容器临时凭据（STS 元数据接口）。凭据来源按以下顺序解析：

1. 环境变量（优先级最高）：`TENCENTCLOUD_SECRET_ID`、`TENCENTCLOUD_SECRET_KEY`，
   可选 `TENCENTCLOUD_TOKEN`（临时凭据才需要）。只要这三个变量中任意一个
   已设置，SecretId/SecretKey 就必须成对出现且非空，否则直接报错，
   **不会回退到文件或其他凭据来源**。
2. 配置文件：`~/.config/roboloop/tencentcloud.json`，字段为
   `SecretId`、`SecretKey`、可选 `Token`。

## 配置

```bash
python scripts/configure_tencentcloud.py
```

交互式输入 SecretId、SecretKey（Token 可留空）。文件以 0600 权限写入，
已存在时需显式加 `--overwrite` 才会覆盖。

## 验证

```bash
python scripts/configure_tencentcloud.py --check
```

通过 STS `GetCallerIdentity` 验证凭据，仅输出身份字段
（Type/AccountId/UserId/PrincipalId/Arn/RequestId）。`--check` 会发起一次
真实的只读网络请求；不带 `--check` 的配置命令不访问网络。

## 注意事项

- **环境变量优先**：若环境中残留 `TENCENTCLOUD_*` 变量，会覆盖配置文件，
  且配置不完整时直接失败。
- 凭据以明文 JSON 存储（0600 权限），等同于 `~/.tccli` 的安全级别；
  请勿分享给他人、勿提交到仓库、勿写入脚本。
- 上述四个已迁移的提交传输脚本绝不读取
  `QCLOUD_CONTAINER_INSTANCE_CREDENTIALS_URL`，不会静默回退到容器角色身份；
  `storage/rl/` 下的历史只读排查脚本仍保留原有实现，未做改动。
- 换成个人身份只是改变调用者，并不保证该账号拥有相应资源池配额；
  配额不足时任务可能创建成功但停留在 Pending 并携带配额告警，
  不一定表现为创建接口报错。
- `storage/rl/` 下的提交脚本已被修改（该目录被 git 忽略），修改前的版本
  保存在同名 `.before_personal_auth` 文件中。

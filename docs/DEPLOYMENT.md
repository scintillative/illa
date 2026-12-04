# 灼见（illa）部署与运维指南

本指南介绍 `illa`（命令行流水线 + 烽火极薄 Web 展示壳）在生产环境中的部署方式、定时调度、日常运维、备份灾备与常见故障排查。

---

## 1. 进程边界与权限模型

| 组件 | 职责 | 进程形态 | 数据库权限 |
| --- | --- | --- | --- |
| **CLI 流水线 (`illa run ...`)** | 采集清洗、翻译速览、事实树抽取、向量生成、跨源核验、事件聚簇、预测账本 | 宿主机 `crontab` / 定时任务按周期拉起，跑完即退 | 写 `content.db` / `facts.db`（写 `facts.db` 阶段只以 `mode=ro` 读 `content.db`） |
| **烽火 Web (`illa web`)** | 阅读列表、中英对照、`/img` 防盗链代理、热点事件/说法核验/预测账本看板与人工定音 | 常驻单进程（systemd 或容器），零重型依赖 | 登录后支持单库毫秒级短事务轻写（`content.db` 已读/收藏/重抓标记；`facts.db` 关系边锁删、事件裁定、预测核销），严禁跨双库同事务混写；`ILLA_WEB_PUBLIC=1` 时强制全只读 |
| **外部只读消费者** | 其他脚本、看板或 AI 助理读取未读数、`summary_ai`、事实树与事件 | 按需调用 CLI 或 SQLite 只读连接 | `file:...?mode=ro` 只读 |

> 核心安全与算法不变量见 [`docs/CONTRACTS.md`](CONTRACTS.md)。修改代码后请运行 `.venv/bin/pytest -v` 验证。

---

## 2. 运行目录结构

```text
<illa_root>/
├── .env                  # 密钥、API 端点、Web 口令与代理白名单（建议 chmod 600，严禁入库）
├── sources.yaml          # 全部订阅源、发布模式、官方实体种子与宽泛停用词的唯一真源
├── data/
│   ├── content.db        # 采集资产与阅读态库（SQLite WAL）
│   ├── facts.db          # 独立留存的事实图景与事件库（SQLite WAL）
│   ├── .web_secret       # Web Cookie HMAC 签名密钥（0600，首次启动自动生成）
│   ├── locks/            # 子命令级非阻塞文件锁（fetch/translate/extract/correlate/cleanup/prune）
│   └── cron.log          # 定时任务日志
└── .venv/                # Python >= 3.11 隔离环境（含 .[web,dev]）
```

---

## 3. 生产部署参考

### 3.1 Systemd 服务（推荐）

建议与 `crontab` 使用同一系统用户运行，避免多用户或容器挂载下 SQLite WAL `-shm` 文件权限冲突：

```ini
[Unit]
Description=illa / 烽火 Web 看板
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/path/to/illa
ExecStart=/path/to/illa/.venv/bin/illa web --host 127.0.0.1 --port 8080
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

若反向代理（如 Caddy / Nginx）部署在本机或独立容器网段（例如 `172.18.0.0/16`），在 `.env` 中声明 `ILLA_TRUSTED_PROXIES` 并透传客户端真实 IP：

```caddyfile
news.example.com {
    reverse_proxy 127.0.0.1:8080 {
        header_up X-Real-IP {remote_host}
    }
}
```

> 若反代运行在容器内而 `illa web` 监听宿主机网桥 IP（如 `172.18.0.1:8080`），请同步在防火墙放行该网段，并在 `.env` 中设置 `ILLA_TRUSTED_PROXIES=172.18.0.0/16`。

### 3.2 定时调度（Crontab）

源码不内置常驻调度器，推荐通过宿主机 `crontab` 按需触发（若服务器为 UTC 时区，请自行换算本地时间）：

```cron
# 每小时第 20 分钟执行增量全流程：采集 -> 翻译速览 -> 抽取/向量/增量消歧 -> 跨源核验 -> 事件聚簇
20 * * * * cd /path/to/illa && timeout -k 30 3000 /path/to/illa/.venv/bin/illa run all --limit 15 >> data/cron.log 2>&1

# 每小时第 45 分钟执行预测账本增量抽取
45 * * * * cd /path/to/illa && timeout -k 30 1800 /path/to/illa/.venv/bin/illa run plugins --limit 20 --workers 3 >> data/cron.log 2>&1

# 每周日清理 90 天前非收藏文章的 HTML、译文与改稿快照（保留纯文本、FTS5 索引与 facts.db）
0 20 * * 6 cd /path/to/illa && timeout -k 30 3000 /path/to/illa/.venv/bin/illa prune --days 90 >> data/cron.log 2>&1
```

---

## 4. 日常运维操作

### 4.1 增删改订阅源

直接编辑 `sources.yaml`，无需手动改库：

- **新增源**：追加配置（注意正确设置 `publisher_mode`、`official_domains` 与 `official_entity`），下次执行 `illa run ...` 或 `illa init` 会按文件修改时间自动同步。
- **停订并保留历史**：从 `sources.yaml` 移除该条目即可，系统会将其软归档为 `status = 'archived'`，不会删除历史文章与事实。
- **彻底删除误加垃圾源**：执行 `illa prune --purge-source <source_id> --hard`，再从 `sources.yaml` 删除对应条目。

### 4.2 人工纠偏

- **合并重复实体**：`illa entity merge <from_id> <to_id>`（默认锁定别名并标记受影响文章待重新核验）。
- **屏蔽宽泛大路词**：将高频通用词加入 `sources.yaml` 的 `broad_stop_entities`。
- **锁定或增删关系边**：`illa edge lock --edge-id <id>` / `illa edge add ...` / `illa edge del --edge-id <id>`（人工锁定的边在重抽时保留）。
- **为事件写入人工裁定**：`illa event verdict <event_id> --verdict "以官方公告为准"`（后续 `illa event build` 重聚时保留既有裁定）。

### 4.3 更换模型或轮换密钥

1. 修改 `.env` 中的 `ILLA_LLM_*` 或 `ILLA_EMBED_*`。
2. 仅更换 LLM Key 时，下一轮定时任务自动生效；若修改 `ILLA_WEB_PASSWORD`，需重启 `illa web`（所有旧登录 Cookie 同时失效）。
3. 若更换 Embedding 模型，执行一次 `.venv/bin/illa run extract --reembed` 自动重算全库叶子向量并更新 `facts.db` 的模型维度锁。

### 4.4 备份与灾备重建

完整迁移到新机器只需备份以下 5 项（代码直接重新 `git clone` 并安装即可）：

1. `.env`（密钥与运行配置）
2. `sources.yaml`（订阅源与停用词真源）
3. `data/content.db`（热备：`sqlite3 data/content.db ".backup content.bak.db"`）
4. `data/facts.db`（热备：`sqlite3 data/facts.db ".backup facts.bak.db"`）
5. `data/.web_secret`（可选，Web Cookie 签名密钥；丢失会自动再生，仅需重新登录一次）

若 `facts.db` 意外丢失而 `content.db` 与 `sources.yaml` 完好，依次运行 `illa init`、`illa run extract`、`illa run correlate`、`illa event build` 即可从本地清洗后的正文完整重建事实图景。

---

## 5. 常见故障排查

- **Web 无法登录或提示“服务端未配置密码”**：检查 `.env` 中 `ILLA_WEB_PASSWORD` 是否非空，重启 `illa web` 生效。
- **反代后输错一次密码导致所有访客被限流**：检查 `.env` 是否正确配置了 `ILLA_TRUSTED_PROXIES`，并确认反代透传了 `X-Real-IP` 或 `X-Forwarded-For`。
- **CLI 报错 `环节 'xxx' 正在运行中`**：说明当前有另一进程持有 `data/locks/xxx.lock`；确认无存活 `illa` 进程后重试即可（进程退出后操作系统会自动释放文件锁）。
- **部分外文翻译失败**：程序对单批失败会自动二分拆半退避，超长文章自动按自然段落分段汇总且最多重试 3 次；可适当调大 `ILLA_LLM_TOTAL_TIMEOUT` 后运行 `illa run translate` 补齐。
- **抓取被 403 拦截或图片裂图**：抓取端在遇到 HTTP 403 时会自动切换 UA 重试；若目标站点仍需代理出站，在 `.env` 配置 `HTTPS_PROXY` 并启用 `ILLA_USE_ENV_PROXY=1`。

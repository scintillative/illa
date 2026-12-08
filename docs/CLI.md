# CLI 命令手册

所有子命令均支持全局前置参数：

```bash
illa [--data-dir <dir>] [--sources <yaml>] <command> ...
```

---

## 1. 初始化：`illa init`

初始化 `content.db` 与 `facts.db` 表结构、复制示例 `sources.yaml`（若缺失）并执行首轮信源同步：

```bash
illa init
```

---

## 2. 运行流水线：`illa run [stage]`

`stage` 可选 `all`（默认）、`fetch`、`translate`、`extract`、`correlate`、`plugins`：

```bash
# 完整增量流水线：采集 -> 翻译速览 -> 事实抽取/向量/增量消歧 -> 跨源核验 -> 事件聚簇
illa run all --limit 15

# 预测账本平行插件：抽取尚未兑现的预测、发布承诺与匿名爆料（已标记无预测的篇目零成本跳过）
illa run plugins --limit 20 --workers 3

# 定向回拉历史（backfill 模式，遇实时采集请求会自动让出锁权）
illa run fetch --days 30 --source go_blog
illa run fetch --from 2026-05-01 --to 2026-05-31 --source go_blog

# 按单环节或指定文章 ID（支持逗号分隔多 ID）补跑/强制重跑
illa run translate --limit 20
illa run extract --retry-failed --workers 3
illa run extract --days 0                    # 突破默认 30 天近期窗口，向更早历史补抽未处理篇目
illa run extract --article-id 42 --force     # 强制重抽指定文章并触发增量消歧
illa run extract --dedup-only                # 全库跑一轮实体消歧合并
illa run extract --reembed                   # 按当前 ILLA_EMBED_MODEL 补全或重算全部叶子向量
illa run correlate --article-id 42 --force   # 定向重跑指定文章的跨源与篇内说法校验
illa run correlate --days 0 --limit 30       # 突破默认 30 天窗口限制对更早未对齐篇目做跨源核验
illa run correlate --limit 30 --force
```

> 并发与配额说明：`fetch`、`translate`、`extract`、`correlate`、`cleanup`、`plugins`、`prune` 均持有独立非阻塞文件锁（支持 Linux / macOS / Windows）；遇到上游 HTTP 429 周期配额耗尽时，各环节自动保存已完成进度并安全熔断。

---

## 3. 检索与阅读：`illa search` / `illa article`

```bash
illa search                   # 列出最近 20 条动态
illa search "关键词" --limit 10 # 跨双库只读检索（兼容短词与已瘦身文章）
illa search --source go_blog

illa article 1                # 查看单篇速览、改稿记录、事实归因树与关系边
```

---

## 4. 实体管理：`illa entity`

查看实体跨篇时间线，或进行人工权威合并与别名锁定（人工锁定后自动消歧绝不反向覆盖）：

```bash
illa entity show "OpenAI"     # 按名称或 ID 查看实体时间线
illa entity merge 42 15       # 将实体 #42 软合并进 #15（默认锁定别名并标记相关文章待重核）
illa entity alias "OAI" 15    # 将别名 "OAI" 人工锁定绑定到实体 #15
```

---

## 5. 说法核验与人工纠偏：`illa edge`

```bash
# 查看关系边（--type 支持 contradicts / supersedes / corroborates / chain_closure / same_origin / all）
illa edge list --type contradicts --limit 20

# 人工新增权威关系边
illa edge add --from-id 12 --to-id 45 --type contradicts \
  --focus "发布时间" --rationale "人工核验两者发布月份冲突"

# 锁定某条边（重抽时保留）或删除误判边（自动重算关联事件冲突数与热度）
illa edge lock --edge-id 8
illa edge del --edge-id 9
```

---

## 6. 热点事件与简报：`illa event`

```bash
illa event build --days 7                    # 基于跨源关系边与硬锚点聚类并生成客观简报
illa event list                              # 按热度列出热点事件
illa event show 1                            # 查看单事件关联报道、核心事实与冲突边
illa event briefing --days 3                 # 输出最近 3 天客观热点简报
illa event verdict 1 --verdict "以官宣为准"   # 写入人工裁定（后续重聚保留）
```

---

## 7. 预测账本管理：`illa speculation`

```bash
# 查询并按同预测自动归并卡片（支持按责任类型、类别、状态、信源筛选）
illa speculation list --status open --accountability all --kind all

# 人工核销预测结果（verified / refuted / cancelled / open，支持逗号分隔多 ID）
illa speculation verdict 12,15 --status verified --note "已按期发布正式版"

# 删除误抽记录
illa speculation del 18
```

---

## 8. 提示词模板查看：`illa prompt`

```bash
illa prompt list                  # 列出全部提示词模板及是否被 ILLA_PROMPTS_DIR 覆盖
illa prompt show extract_claims   # 打印当前生效的模板全文
```

---

## 9. 启动 Web 看板：`illa web`

```bash
# 本地只读免登预览（写路由强制返回 403）
ILLA_WEB_PUBLIC=1 illa web --host 127.0.0.1 --port 8080

# 生产模式（需在 .env 中设置 ILLA_WEB_PASSWORD）
illa web --host 127.0.0.1 --port 8080
```

---

## 10. 空间清理与硬删：`illa prune`

默认安全瘦身绝不删除纯文本、FTS5 索引与 `facts.db`：

```bash
# 常规瘦身：清理 90 天前非收藏文章的 HTML、译文与改稿快照
illa prune --days 90

# 深度瘦身：连同已抽进 facts.db 的文章纯文本一并清空并标记 pruned
illa prune --days 180 --drop-text

# 物理硬删单篇垃圾（写入墓碑防重复抓取）或彻底清除误加信源
illa prune --purge-article 123 --hard
illa prune --purge-source bad_src --hard
```

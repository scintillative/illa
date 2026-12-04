# 工程契约与核心不变量（CONTRACTS）

本文件记录 `illa` 在安全、数据一致性、算法边界与运行隔离上的核心工程护栏。任何功能迭代都不应破坏以下不变量，改动后须通过 `pytest -v` 回归验证。

---

## 1. 网络与出网安全（`http_safe.py`）

- **SSRF 防护**：基于 `ip.is_global` 拒绝私网、回环、保留地址、Tailscale/CGNAT (`100.64.0.0/10`)、IPv4-mapped IPv6 与无点单标签内网主机名；正确放行合法公网 IPv6 字面量 URL。
- **防 DNS Rebinding**：逐跳跟踪重定向并在建连后校验对端 `peername` IP（fail-closed，无法获取对端地址时直接拒绝）。
- **重定向与载荷边界**：跨协议或跨域名重定向自动剥离敏感请求头；`json_list` 禁止跨源重定向；响应体按流式读取并强制大小上限。
- **图片代理**：自动注入同源 `Referer`，仅放行光栅图片 MIME 类型（拒绝 `image/svg+xml` 防脚本注入），失败时返回泛化纯文本错误不回显内部地址或原文。

## 2. 双库隔离与并发控制（`db.py`）

- **物理分离**：`content.db` 存采集资产与阅读态，`facts.db` 存事实图谱与事件；均启用 `WAL` 模式，跨库查询通过只读 `ATTACH DATABASE ... ?mode=ro` 完成。
- **跨平台文件锁**：各后台环节持有独立非阻塞文件锁（POSIX 使用 `fcntl.flock`，Windows 使用 `msvcrt.locking`）；`backfill` 历史回拉支持检测 `live` 抢占旗标并礼貌让出锁权。

## 3. 采集清洗与翻译检索（`ingest/*`, `reader/*`）

- **正文采集与清洗**：基于 `nh3`（Rust `ammonia` 内核）严格白名单清洗并整块剥离 `svg`/`math`/`iframe` 等非正文标签树；RSS/`web_list`/正文抓包仅在 HTTP 403 时自动切换 `Slackbot-LinkExpanding` UA 重试；`<meta>` 限定范围内嗅探编码并以 `gb18030` 兜底；中英文导语截断触发全文补抓并防丢图退化；短页自动补抽视频与 PDF 直链；`<a href>` 内联保留进纯文本供事实抽取使用；自动剥离首尾对称重复段落；`SequenceMatcher` 在事务外按 `ILLA_REVISION_MIN_DIFF_CHARS`（默认 `1`）留存细微改稿快照。
- **结构保留翻译与分段速览**：翻译前 `unwrap` 常规行内样式标签（跳过 `code`/`pre`/`script`/`style` 内部），保留 `sup`/`sub` 与注释过滤；先转义原文中的 `⟦`/`⟧` 再做占位符替换并校验标签嵌套；整批失败或可重试 `LLMError` 采用**二分拆半退避**，存在未译或残缺块严禁标记 `succeeded`；外文双速览优先复用已译中文正文，超长文本自动按段落重叠分块摘要再归并汇总，绝不静默截断。
- **检索与列级瘦身**：`illa prune` 默认（`drop_text=False`）仅清空大字段 HTML/译文/改稿快照，保留 `content_text` 与 `articles_fts` 索引；仅在显式 `--drop-text`（限已入 `facts.db` 文章）时清空正文并标记 `content_state='pruned'`。短词（`<3` 字符）与已瘦身文章由零重依赖的 `reader/search.py` 按多词 `LIKE` 自动补全。

## 4. 流式 LLM 与 400 降级（`llm.py`）

- 全量采用 SSE 流式读取与 `<think>` 剥离（兼容未闭合标签），分离 `chunk_timeout` 与 `total_timeout` 防止长输出假性超时。
- 携带 `reasoning_effort` 或 `response_format` 遭上游 HTTP 400 拒绝时自动剥离重试，且仅在剥离后 2xx 成功时才按 `(base_url, model)` 线程安全缓存，防止无关参数错误污染缓存；`embed_texts` 同样缓存 `dimensions` 400 降级。
- 遇到 HTTP 429 账号/周期配额耗尽（`QuotaExhaustedError`）时不空转重试，立即取消未执行并发任务、提交已完成成果并安全熔断。

## 5. 事实抽取、认识论与跨源核验（`intel/extract.py`, `intel/correlate.py`, `intel/refs.py`, `intel/entities.py`）

- **分页与认识论**：采用游标分页防止存量队列饿死；`is_firsthand = 1` 严格受 `publisher_mode` 约束（`self_published` 须匹配 `official_domains` 且发言主体非第三方机构，间接转述节点亦压回 `0`；`media_or_aggregator` 全量压回 `0`）。
- **原位复用与拓扑完整**：重抽按包含 `is_firsthand` 与 `event_time` 的 `path_key`（FIFO）原位复用 `claim.id` 并同步 `parent_id`；编号重排维护 `effective_parent_code` 保证父子拓扑不失配。
- **乐观 CAS 与事实互斥**：写边前以 `(content_hash, extractor_id, processed_at)` 校验两端未被重抽覆盖，异常或触发 `CAS-SKIP` 时绝不标记 `correlated_hash`；跨篇模式拒绝 `root` 节点与同篇连边；二手报道严禁 `supersedes` 一手官方节点；`contradicts` 仅接受客观事实层面的直接互斥，且所有初判 `contradicts` 边均须通过反方辩护（Devil's Advocate）二审复核方可落库，拦截不同阶段/口径/脑补常识类假冲突。
- **双时间轴与实体软合并**：区分 `live` 与 `backfill` 计算 `effective_at`；实体合并在单事务内保留 `merged_into_id` 与 `merged_effective_at` 软壳、迁移 `event_entities` 并清理旧隶属指针；关系边沿完整合并链继承最晚合并时间。

## 6. 事件聚簇与极薄 Web 展示壳（`intel/events.py`, `web/*`）

- **事件聚簇**：早报/周刊合集按一级主题分支独立隔离，普通报道连同 `root` 原文 URL 一起聚簇；历史事件采用排他认领与跨窗口增量合并（同步重算 `contradiction_count`）；热度基于 `updated_at` 在查询时执行单次实时 48h 指数衰减，写人工裁定前先结算旧衰减。
- **极薄 Web 壳**：`illa web` 零重型抓取/数值依赖导入（事件详情页亦不强依赖 `content.db`）；对 `facts.db` 的写操作严格限定为单库毫秒级人工纠偏短事务（事件裁定、关系边锁/解锁/删除、预测账本定态/删除），严禁与 `content.db` 跨库同写；全 HTML 响应注入不含 `unsafe-inline` 脚本的严格 CSP；`ILLA_WEB_PUBLIC=1` 强制拦截所有写路由（返回 403）；仅回环地址与显式 `ILLA_TRUSTED_PROXIES` 白名单代理才采信 `X-Real-IP` / `X-Forwarded-For` / `X-Forwarded-Proto`。

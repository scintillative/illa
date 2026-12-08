# 配置指南（`.env` 与 `sources.yaml`）

`illa` 的运行配置由两部分组成：
- `.env`：模型接口、数据目录、Web 鉴权与网络参数。
- `sources.yaml`：全部订阅源、认识论发布模式、官方实体种子与宽泛停用词的**唯一真源**。

---

## 1. 环境变量（`.env`）

程序启动时自动加载当前工作目录下的 `.env`（若存在），不覆盖外部显式传入的环境变量。完整模板见 [`.env.example`](../.env.example)。

### 路径与时区

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ILLA_DATA_DIR` | 双库与锁文件目录（生成 `content.db`、`facts.db`、`locks/`） | `./data` |
| `ILLA_SOURCES_FILE` | 信源真源文件路径 | `./sources.yaml` |
| `ILLA_TIMEZONE` | 本地时区（影响日期统计与提示词时间基准） | `Asia/Shanghai` |

### 大模型接口（OpenAI 兼容 `/chat/completions` 流式）

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ILLA_LLM_BASE_URL` | 主模型 API 地址 | 必填 |
| `ILLA_LLM_API_KEY` | 主模型 API Key | 必填 |
| `ILLA_LLM_MODEL` | 默认主模型名称 | 必填 |
| `ILLA_TRANSLATE_MODEL` | 翻译与速览覆盖模型（留空继承主模型） | 空 |
| `ILLA_EXTRACT_MODEL` | 事实抽取覆盖模型（留空继承主模型） | 空 |
| `ILLA_CORRELATE_MODEL` | 跨源核验覆盖模型（留空继承主模型） | 空 |
| `ILLA_CLEANUP_MODEL` | 实体消歧覆盖模型（留空继承主模型） | 空 |
| `ILLA_TRANSLATE_REASONING` / `ILLA_EXTRACT_REASONING` | 思考力度参数（如填 `none` 关闭思考；上游不支持时自动降级并缓存） | `none` / 空 |
| `ILLA_LLM_EXTRA_HEADERS_JSON` | 附加请求头 JSON；值写 `"$UUID"` 时每次请求自动生成随机 UUID | `{}` |
| `ILLA_LLM_CHUNK_TIMEOUT` | SSE 单块读取空闲超时（秒） | `45` |
| `ILLA_LLM_TOTAL_TIMEOUT` | 单次流式调用总超时（秒） | `300` |

### Embedding 向量接口（`/embeddings`）

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ILLA_EMBED_BASE_URL` | 向量服务地址 | `https://api.siliconflow.cn/v1` |
| `ILLA_EMBED_API_KEY` | 向量服务密钥（留空时自动跳过向量，退化为硬锚点 + 低频实体召回） | 空 |
| `ILLA_EMBED_MODEL` | 向量模型名称 | `BAAI/bge-m3` |
| `ILLA_EMBED_DIM` | 可选维度声明；留空时首次写入自动探测并锁定到 `facts.db` | 空 |

### Web 看板与网络安全

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ILLA_WEB_PASSWORD` | Web 登录口令（生产环境必填，留空拒绝登录） | 空 |
| `ILLA_WEB_PUBLIC` | 设为 `1` 开启本地免登只读预览（写路由强制返回 403；公网严禁开启） | `0` |
| `ILLA_TRUSTED_PROXIES` | 逗号分隔的可信反代 IP/CIDR 白名单，用于安全读取真实客户端 IP | 空 |
| `ILLA_USE_ENV_PROXY` | 设为 `1` 允许使用宿主机 `HTTP_PROXY` / `HTTPS_PROXY` 抓取网页 | `0` |
| `ILLA_ALLOW_PRIVATE_FETCH` | 设为 `1` 允许抓取内网/回环地址（仅限本地测试，生产环境严禁开启） | `0` |

### 提示词热覆盖与策略阈值（可选）

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ILLA_PROMPTS_DIR` | 外置提示词目录；存在同名 `.md`（如 `extract_claims.md`）时自动热覆盖内置模板 | 空 |
| `ILLA_REVISION_MIN_DIFF_CHARS` | 触发 `article_revisions` 改稿快照留存的最小非空白变更字符数 | `1` |
| `ILLA_CLEANUP_EMBED_THRESHOLD` | 实体消歧语义向量近邻聚簇余弦阈值 | `0.72` |
| `ILLA_EVENT_BRIEF_COOLDOWN_HOURS` | 热点事件简报 LLM 润色冷却小时数（冷却期内除非新增冲突边或独立信源跳增 `>= 2`，否则直接复用） | `6.0` |
| `ILLA_SUMMARY_MAX_CHARS` / `ILLA_SUMMARY_CHUNK_CHARS` | 超长文切换分段摘要再汇总的阈值与单段上限 | `30000` / `24000` |
| `ILLA_EXTRACT_CHUNK_CHARS` / `ILLA_SPECULATION_CHUNK_CHARS` | 事实树抽取与预测抽取的长文分段单段字符上限 | `28000` / `12000` |
| `ILLA_EXTRACT_WINDOW_DAYS` / `ILLA_CORRELATE_RECENT_DAYS` | 增量抽取与增量核验只处理的近期天数窗口（`0` 表示不限历史回溯） | `30` / `30` |

---

## 2. 信源配置（`sources.yaml`）

每次修改 `sources.yaml` 后，下一次运行 `illa run ...` 或 `illa init` 会按文件修改时间自动幂等同步到 `content.db`；从文件里移除的源会被软归档为 `archived`，**不会删除历史文章与事实**。完整示例见 [`sources.example.yaml`](../sources.example.yaml)。

### 核心字段

- `id`：全局唯一英文短 ID（建议小写字母 + 下划线，如 `go_blog`）。
- `name`：展示名称。
- `kind`：适配器类型，支持 `rss`、`web_list`、`json_list`、`external`。
- `url`：订阅或列表页地址（`external` 可留空）。
- `publisher_mode`（决定一手 / 二手认识论校验）：
  - `self_published`：官方自营博客/官网，要求文章域名命中 `official_domains` 且发言主体不指向第三方机构，才允许标为 `is_firsthand = 1`。
  - `hosted_multi_author`：多作者技术平台/专栏，按文章实际署名判断。
  - `media_or_aggregator`：媒体新闻或早报聚合源，强制所有节点 `is_firsthand = 0`。
- `cadence_type`：`realtime` / `daily` / `weekly` / `irregular`（参与双时间轴基准计算）。
- `intel_enabled`（布尔，默认跟随顶层 `default_intel_enabled`，顶层默认为 `true`）：是否对该来源开启事实抽取与跨源核验。设为 `false` 时，该来源仍正常执行 RSS/列表采集、翻译、双速览与烽火阅读，仅跳过 `extract` 与 `correlate` 阶段（也可在顶层写 `default_intel_enabled: false` 再仅为少数重点源开启 `intel_enabled: true`）。
- `published_after`（可选 ISO 时间，如 `"2026-01-01T00:00:00Z"`）：早于该时间的历史条目直接写入墓碑，防止无日期分页源重复抓取。
- `official_domains` 与 `official_entity`：为 `self_published` 源锁定官方域名与主体别名，重建 `facts.db` 时自动自举。
- `broad_stop_entities`：全局宽泛高频词停用表（如国家名、通用大厂名），防止在低频实体通道触发无效两两碰撞。

### 四类适配器配置示例

```yaml
sources:
  # 1. 标准 RSS / Atom
  - id: go_blog
    name: The Go Blog
    kind: rss
    url: https://go.dev/blog/feed.atom
    publisher_mode: self_published
    cadence_type: weekly
    official_domains: [go.dev]
    official_entity:
      name: Go Team
      type: org
      aliases: [The Go Blog]
    config:
      summaryIsBody: false         # true 时直接将 feed 摘要当全文
      allowCategories: []          # 可选白名单分类
      denyCategories: []           # 可选黑名单分类

  # 2. 网页列表抓取（适合无 RSS 的官网新闻页）
  - id: example_news
    name: Example Newsroom
    kind: web_list
    url: https://example.com/news
    publisher_mode: self_published
    published_after: "2026-01-01T00:00:00Z"
    config:
      itemSelector: "article.post-card"
      linkSelector: "a.read-more"
      titleSelector: "h2"
      publishedAtSelector: "time"
      publishedAtUtcOffset: "+08:00"
      detail:                      # 列表页无日期时进入详情页补抽
        publishedAtSelector: "meta[property='article:published_time']"

  # 3. 结构化 JSON 列表接口
  - id: example_releases
    name: Example API Releases
    kind: json_list
    url: https://api.example.com/v1/releases
    publisher_mode: self_published
    config:
      itemsPath: "data.items"
      externalIdPath: "id"
      titlePaths: ["title", "name"]
      summaryPaths: ["body_html", "summary"]
      urlTemplate: "https://example.com/releases/{id}"
      publishedAtPath: "created_at"
      summaryIsBody: true
```

> 第 4 类 `external` 源供外部脚本调用 `illa.ingest.collector.ingest_external_items(...)` 直接推送标准化条目入库。

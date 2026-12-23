"""illa 统一命令行入口（init / run / prune / search / article / entity / edge / event / speculation / prompt / web）。"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from illa.config import load_settings
from illa.db import open_content, open_facts


def _cmd_init(args: argparse.Namespace) -> None:
    from illa.ingest.sources import sync_sources_if_changed

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    c = open_content(settings)
    f = open_facts(settings)
    try:
        if not settings.sources_file.exists():
            example = Path.cwd() / "sources.example.yaml"
            if example.is_file() and settings.sources_file.name == "sources.yaml":
                shutil.copyfile(example, settings.sources_file)
                print(f"[init] 已复制示例信源配置到 {settings.sources_file}")
        n = sync_sources_if_changed(settings, c, force=True)
        print(f"[init] 初始化完成: data_dir={settings.data_dir}, 已同步信源 {n} 个")
    finally:
        c.close()
        f.close()


def _cmd_run(args: argparse.Namespace) -> None:
    from illa.llm import QuotaExhaustedError

    try:
        _cmd_run_inner(args)
    except QuotaExhaustedError as exc:
        print(f"[run][ABORT] 上游配额已耗尽，本轮流水线已安全熔断: {exc}")


def _cmd_run_inner(args: argparse.Namespace) -> None:
    if args.workers < 1:
        raise SystemExit("--workers 必须 >= 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size 必须 >= 1")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit 必须 >= 1")
    if args.days is not None and args.days < 0:
        raise SystemExit("--days 必须 >= 0")
    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    stage = args.stage
    if stage == "fetch" and args.days is not None and args.days < 1:
        raise SystemExit("fetch 阶段 --days 必须 >= 1")
    aid_list = _parse_cli_ids(getattr(args, "article_ids", None)) or None

    if stage == "plugins":
        from illa.intel.speculations import run_speculations, verify_speculations

        stats = run_speculations(
            settings,
            limit=args.limit if args.limit is not None else 20,
            workers=args.workers,
            force=args.force,
            retry_failed=args.retry_failed,
        )
        print(
            f"[plugins:speculations] 处理 {stats['processed']} 篇, "
            f"抽取 {stats['extracted']} 条, 失败 {stats['failed']} 篇"
        )
        if settings.has_llm and settings.embed_api_key:
            vstats = verify_speculations(
                settings,
                limit=args.limit if args.limit is not None else settings.speculation_verify_max_specs,
                workers=args.workers,
                force=False,
            )
            print(
                f"[plugins:verify] 补向量 {vstats['embedded']} 条, 命中候选 {vstats['candidates']} 组, "
                f"复核 {vstats['checked']} 组, 自动定态 {vstats['updated']} 条 "
                f"(应验 {vstats['verified']} / 落空 {vstats['refuted']} / 取消 {vstats['cancelled']}), "
                f"失败 {vstats['failed']} 组"
            )
        return

    if stage in ("all", "fetch") and not aid_list:
        from illa.ingest.collector import run_fetch

        run_fetch(
            settings,
            source_id=args.source,
            from_date=args.from_date,
            to_date=args.to_date,
            days=args.days if (args.days is not None and args.days > 0) else None,
            limit=args.limit,
            workers=args.workers,
        )
    elif stage in ("extract", "correlate", "all") and settings.content_db.is_file():
        from illa.ingest.sources import sync_sources_if_changed

        # 即使单独运行 extract/correlate 或指定 article_ids，若 sources.yaml 有变更也同步一次官方域名与种子
        c_sync = open_content(settings)
        try:
            sync_sources_if_changed(settings, c_sync)
        finally:
            c_sync.close()

    if stage in ("all", "translate") and not args.skip_translation:
        from illa.reader.translate import run_translate

        run_translate(
            settings,
            limit=args.limit if args.limit is not None else 20,
            workers=args.workers,
            article_ids=aid_list,
        )

    if stage in ("all", "extract"):
        from illa.intel.cleanup import run_entity_cleanup
        from illa.intel.embed import run_reembed
        from illa.intel.extract import run_extract

        if args.reembed:
            n_emb = run_reembed(settings, limit=args.limit)
            print(f"[reembed] 补全向量 {n_emb} 条")
        elif args.dedup_only:
            run_entity_cleanup(settings, batch_size=args.batch_size, workers=args.workers, force=args.force)
        else:
            done_ids = run_extract(
                settings,
                limit=args.limit if args.limit is not None else 15,
                retry_failed=args.retry_failed,
                workers=args.workers,
                force=args.force,
                article_ids=aid_list,
                window_days=args.days,
            )
            if done_ids:
                run_entity_cleanup(
                    settings,
                    batch_size=args.batch_size,
                    workers=args.workers,
                    focus_article_ids=done_ids,
                )

    if stage in ("all", "correlate"):
        from illa.intel.correlate import run_correlate

        edges = run_correlate(
            settings,
            limit=args.limit if args.limit is not None else 20,
            workers=args.workers,
            force=args.force,
            article_ids=aid_list,
            recent_days=args.days,
        )
        print(f"[correlate] 本轮新增关系边: {edges}")

    if stage == "all":
        from illa.intel.events import build_events

        n_ev = build_events(settings, days=7, workers=args.workers)
        if n_ev:
            print(f"[event] 已刷新事件聚簇 {n_ev} 个")


def _cmd_prune(args: argparse.Namespace) -> None:
    from illa.intel.query import prune_content, purge_article_hard, purge_source_hard

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    if args.purge_article:
        ok = purge_article_hard(settings, args.purge_article)
        print(f"[prune] 硬删文章 #{args.purge_article}: {'成功（已写墓碑）' if ok else '未找到'}")
        return
    if args.purge_source:
        n = purge_source_hard(settings, args.purge_source)
        print(f"[prune] 硬删信源 '{args.purge_source}' 及关联 {n} 篇")
        return
    n = prune_content(settings, before_days=args.days, drop_text=args.drop_text)
    mode = "清空大字段+纯文本(已标 pruned)" if args.drop_text else "清空HTML/译文/改稿快照(保留纯文本与全文索引)"
    print(f"[prune] 已瘦身 {n} 篇文章 ({mode})")


def _cmd_search(args: argparse.Namespace) -> None:
    from illa.reader.search import search_articles

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    rows = search_articles(settings, args.query, source_id=args.source, limit=args.limit)
    if not rows:
        print("无匹配结果")
        return
    for r in rows:
        cnt = r.get("claims_count")
        cstr = f" | claims={cnt}" if cnt is not None else ""
        print(f"[#{r['id']}] ({r['source_name']}) {r['effective_at'][:10]} | {r['title']}{cstr}")
        if r.get("summary_human"):
            print(f"  {r['summary_human']}")


def _cmd_article(args: argparse.Namespace) -> None:
    from illa.intel.query import format_article_detail

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    print(format_article_detail(settings, args.id))


def _cmd_entity(args: argparse.Namespace) -> None:
    from illa.intel.query import format_entity_timeline, lock_alias, manual_merge_entity

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    if args.action == "show":
        print(format_entity_timeline(settings, args.target))
    elif args.action == "merge":
        if args.into is None or not str(args.into).isdigit() or not str(args.target).isdigit():
            raise SystemExit("用法: illa entity merge <old_id> <target_id>")
        info = manual_merge_entity(settings, int(args.target), int(args.into), lock=not args.no_lock)
        print(f"[entity] 已软合并 #{args.target} -> #{args.into}, affected={info['affected_articles']}")
    elif args.action == "alias":
        if args.into is None or not str(args.into).isdigit():
            raise SystemExit("用法: illa entity alias <alias> <entity_id>")
        lock_alias(settings, args.target, int(args.into))
        print(f"[entity] 已锁定别名 '{args.target}' -> #{args.into}")


def _cmd_edge(args: argparse.Namespace) -> None:
    from illa.intel.query import add_manual_edge, format_edges, lock_or_delete_edge

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    if args.action == "list":
        print(format_edges(settings, rel_type=args.type, limit=args.limit))
    elif args.action == "add":
        valid_types = {"chain_closure", "same_origin", "corroborates", "contradicts", "supersedes"}
        if args.from_id <= 0 or args.to_id <= 0 or args.type not in valid_types or not args.rationale.strip():
            raise SystemExit(
                "用法: illa edge add --from-id <id> --to-id <id> "
                "--type <chain_closure|same_origin|corroborates|contradicts|supersedes> --rationale <text>"
            )
        eid = add_manual_edge(settings, args.from_id, args.to_id, args.type, args.rationale, focus=args.focus)
        print(f"[edge] 已创建/更新人工锁定边 #{eid}")
    elif args.action == "del":
        if args.edge_id <= 0:
            raise SystemExit("用法: illa edge del --edge-id <id>")
        ok = lock_or_delete_edge(settings, args.edge_id, delete=True)
        print(f"[edge] {'已删除边' if ok else '未找到边'} #{args.edge_id}")
    elif args.action == "lock":
        if args.edge_id <= 0:
            raise SystemExit("用法: illa edge lock --edge-id <id>")
        ok = lock_or_delete_edge(settings, args.edge_id, delete=False)
        print(f"[edge] {'已锁定边' if ok else '未找到边'} #{args.edge_id}")


def _cmd_event(args: argparse.Namespace) -> None:
    from illa.intel.events import (
        build_events,
        format_event_detail,
        list_events,
        render_briefing,
        set_event_verdict,
    )

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    if args.action == "build":
        if args.days < 1 or args.min_sources < 1 or args.workers < 1:
            raise SystemExit("错误: --days / --min-sources / --workers 必须 >= 1")
        n = build_events(
            settings,
            days=args.days,
            min_sources=args.min_sources,
            use_llm=not args.no_llm,
            workers=args.workers,
        )
        print(f"[event] 构建完成: {n} 个事件")
    elif args.action == "list":
        rows = list_events(settings, status=args.status, limit=args.limit)
        if not rows:
            print("暂无事件（可先运行 illa event build）")
            return
        for r in rows:
            c_str = f" | 冲突={r['contradiction_count']}" if int(r["contradiction_count"]) > 0 else ""
            print(
                f"[#{r['id']} | heat={r['heat_score']:.2f} | {r['unique_sources']}源{c_str} | {r['status']}] "
                f"{r['last_effective_at'][:10]} | {r['title']}"
            )
    elif args.action == "show":
        if not args.target or not str(args.target).isdigit():
            raise SystemExit("用法: illa event show <event_id>")
        print(format_event_detail(settings, int(args.target)))
    elif args.action == "briefing":
        print(render_briefing(settings, days=args.days, limit=args.limit))
    elif args.action == "verdict":
        if not args.target or not str(args.target).isdigit() or not args.verdict.strip():
            raise SystemExit("用法: illa event verdict <event_id> --verdict <内容> [--status resolved|open|archived]")
        ok = set_event_verdict(settings, int(args.target), args.verdict, status=args.status or "resolved")
        print(f"[event] {'已更新人工裁定' if ok else '未找到事件'} #{args.target}")


def _parse_cli_ids(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in str(raw).split(","):
        s = part.strip()
        if s.isdigit() and int(s) > 0:
            out.append(int(s))
    return sorted(set(out))


def _cmd_speculation(args: argparse.Namespace) -> None:
    from illa.intel.speculations import (
        delete_speculation,
        group_speculation_cards,
        list_speculations,
        set_speculation_verdict,
        verify_speculations,
    )

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    if args.action == "list":
        rows = list_speculations(
            settings,
            accountability_type=args.accountability,
            kind=args.kind,
            status=args.status or "open",
            source_id=args.source or "",
            limit=args.limit if args.limit is not None else 40,
        )
        cards = group_speculation_cards(rows)
        if not cards:
            print("暂无符合条件的预测记录（可先运行 illa run plugins）")
            return
        for c in cards:
            tag = "实名兜底" if c["accountability_type"] == "named" else f"媒体担保({c['anonymous_source_desc'] or '匿名源'})"
            rel = " -> ".join(c["relayers"]) if c["relayers"] else "一手直发"
            id_str = ",".join(str(x) for x in c["spec_ids"])
            vtag = ""
            if c["status"] != "open":
                vtag = " | 人工锁定" if c.get("locked") else (" | 自动核验" if c.get("verdict_source") == "auto" else "")
            print(
                f"[#{id_str} | {tag} | {c['kind']} | {c['status']}{vtag}] "
                f"{c['backer']} | 转述: {rel} | 窗口: {c['target_timeframe']}"
            )
            print(f"  {c['prediction']}")
            if c.get("verdict_note"):
                print(f"  核验说明: {c['verdict_note']}")
            if c.get("evidence_article_id"):
                print(f"  核验依据: art#{c['evidence_article_id']} {c.get('evidence_title') or ''}")
    elif args.action == "verdict":
        ids = _parse_cli_ids(args.target)
        if not ids or args.status not in ("open", "verified", "refuted", "cancelled"):
            raise SystemExit("用法: illa speculation verdict <id[,id2...]> --status <open|verified|refuted|cancelled> [--note <备注>]")
        n = set_speculation_verdict(settings, ids, status=args.status, note=args.note)
        print(f"[speculation] 已更新 {n} 条记录 ({','.join(map(str, ids))})")
    elif args.action == "del":
        ids = _parse_cli_ids(args.target)
        if not ids:
            raise SystemExit("用法: illa speculation del <id[,id2...]>")
        n = delete_speculation(settings, ids)
        print(f"[speculation] 已删除 {n} 条记录")
    elif args.action == "verify":
        from illa.llm import QuotaExhaustedError

        if args.limit is not None and args.limit < 1:
            raise SystemExit("--limit 必须 >= 1")
        if args.workers < 1:
            raise SystemExit("--workers 必须 >= 1")
        if args.threshold is not None and not (0.0 < args.threshold <= 1.0):
            raise SystemExit("--threshold 必须在 (0, 1] 之间")
        try:
            vstats = verify_speculations(
                settings,
                limit=args.limit,
                workers=args.workers,
                sim_threshold=args.threshold,
                force=args.force,
                dry_run=args.dry_run,
            )
        except QuotaExhaustedError as exc:
            print(f"[speculation:verify][ABORT] 上游配额已耗尽，已安全熔断: {exc}")
            return
        if args.dry_run:
            print(
                f"[speculation:verify:dry-run] 补向量 {vstats['embedded']} 条, "
                f"命中候选 {vstats['candidates']} 组 (展示前 {len(vstats['previews'])} 组)"
            )
            for p in vstats["previews"]:
                print(
                    f"  [#{','.join(map(str, p['spec_ids']))} | sim={p['top_sim']:.3f} | {p['effective_at'][:10]} | 窗口:{p['target_timeframe']}] "
                    f"{p['backer']}: {p['prediction']}"
                )
                for c in p["candidates"][:3]:
                    print(
                        f"    -> (sim={c['similarity']:.3f}, {c['effective_at'][:10]}, art#{c['article_id']}, {c['source_name']}) "
                        f"《{c['article_title']}》 | {c['content'][:90]}"
                    )
        else:
            print(
                f"[speculation:verify] 补向量 {vstats['embedded']} 条, 命中候选 {vstats['candidates']} 组, "
                f"复核 {vstats['checked']} 组, 自动定态 {vstats['updated']} 条 "
                f"(应验 {vstats['verified']} / 落空 {vstats['refuted']} / 取消 {vstats['cancelled']}), "
                f"失败 {vstats['failed']} 组"
            )
            for p in vstats["previews"]:
                print(
                    f"  [#{','.join(map(str, p['spec_ids']))} -> {p['verdict']}] {p['backer']}: {p['prediction']} "
                    f"(依据 art#{p['evidence_article_id']}: {p['note']})"
                )


def _cmd_prompt(args: argparse.Namespace) -> None:
    from illa.prompts import list_prompts, load_prompt

    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    if args.action == "list":
        for name, path, is_override in list_prompts(settings.prompts_dir):
            tag = " [override]" if is_override else ""
            print(f"{name:<24} {path}{tag}")
    elif args.action == "show":
        if not args.name:
            raise SystemExit("用法: illa prompt show <name>")
        print(load_prompt(args.name, settings.prompts_dir))


def _cmd_web(args: argparse.Namespace) -> None:
    settings = load_settings(data_dir=args.data_dir, sources_file=args.sources)
    try:
        from illa.web.app import run_web_server
    except ImportError as exc:
        raise SystemExit('Web 依赖未安装，请执行: pip install -e ".[web]"') from exc
    run_web_server(settings, host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="illa", description="灼见 (illa) — 多源事实抽取与跨源校验套件")
    ap.add_argument("--data-dir", default=None, help="数据目录（默认读取 ILLA_DATA_DIR 或 ./data）")
    ap.add_argument("--sources", default=None, help="信源配置文件（默认读取 ILLA_SOURCES_FILE 或 ./sources.yaml）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="初始化双库与示例信源配置")
    p_init.set_defaults(func=_cmd_init)

    p_run = sub.add_parser("run", help="运行流水线环节（all/fetch/translate/extract/correlate/plugins）")
    p_run.add_argument("stage", nargs="?", default="all", choices=["all", "fetch", "translate", "extract", "correlate", "plugins"])
    p_run.add_argument("--source", default=None, help="限定信源 id")
    p_run.add_argument("--limit", type=int, default=None, help="最多处理篇数")
    p_run.add_argument("--from", dest="from_date", default=None, help="回拉起始日期 YYYY-MM-DD")
    p_run.add_argument("--to", dest="to_date", default=None, help="回拉结束日期 YYYY-MM-DD")
    p_run.add_argument("--days", type=int, default=None, help="最近 N 天（fetch 回拉 >=1；extract/correlate 传 0 表示不限历史）")
    p_run.add_argument("--skip-translation", action="store_true", help="跳过翻译与双速览")
    p_run.add_argument("--retry-failed", action="store_true", help="重试此前失败篇目")
    p_run.add_argument("--workers", type=int, default=3, help="并发数")
    p_run.add_argument("--batch-size", type=int, default=50, help="实体消歧每批条数")
    p_run.add_argument("--force", action="store_true", help="忽略缓存强制重跑")
    p_run.add_argument("--dedup-only", action="store_true", help="extract 阶段仅跑实体消歧")
    p_run.add_argument("--reembed", action="store_true", help="extract 阶段补全/重建向量")
    p_run.add_argument("--article-id", dest="article_ids", default=None, help="限定指定文章 ID（支持逗号分隔多 ID）")
    p_run.set_defaults(func=_cmd_run)

    p_prune = sub.add_parser("prune", help="列级瘦身释放空间或硬删垃圾")
    p_prune.add_argument("--days", type=int, default=90, help="清理 N 天前非收藏文章大字段")
    p_prune.add_argument("--drop-text", action="store_true", help="连同已入事实库的纯文本一并清空并置 pruned")
    p_prune.add_argument("--purge-article", type=int, default=None, help="硬删指定 article_id 并写入墓碑")
    p_prune.add_argument("--purge-source", default=None, help="硬删指定 source_id")
    p_prune.add_argument("--hard", action="store_true", help="确认执行物理硬删")
    p_prune.set_defaults(func=_cmd_prune)

    p_search = sub.add_parser("search", help="全文检索或浏览近期文章")
    p_search.add_argument("query", nargs="?", default=None, help="搜索关键词，留空则列近期动态")
    p_search.add_argument("--source", default=None)
    p_search.add_argument("--limit", type=int, default=20)
    p_search.set_defaults(func=_cmd_search)

    p_art = sub.add_parser("article", help="查看单篇详情、改稿快照与事实树")
    p_art.add_argument("id", type=int)
    p_art.set_defaults(func=_cmd_article)

    p_ent = sub.add_parser("entity", help="查询主体时间线、手动合并与锁定别名")
    p_ent.add_argument("action", choices=["show", "merge", "alias"])
    p_ent.add_argument("target", help="实体名/ID，或 alias 文本")
    p_ent.add_argument("into", nargs="?", default=None, help="merge/alias 目标实体 ID")
    p_ent.add_argument("--no-lock", action="store_true")
    p_ent.set_defaults(func=_cmd_entity)

    p_edge = sub.add_parser("edge", help="查看冲突/演进边及人工增删锁边")
    p_edge.add_argument("action", nargs="?", default="list", choices=["list", "add", "del", "lock"])
    p_edge.add_argument("--type", default="contradicts", help="关系类型或 all")
    p_edge.add_argument("--limit", type=int, default=30)
    p_edge.add_argument("--from-id", type=int, default=0)
    p_edge.add_argument("--to-id", type=int, default=0)
    p_edge.add_argument("--edge-id", type=int, default=0)
    p_edge.add_argument("--rationale", default="")
    p_edge.add_argument("--focus", default=None)
    p_edge.set_defaults(func=_cmd_edge)

    p_ev = sub.add_parser("event", help="事件聚簇、客观简报与裁定标注")
    p_ev.add_argument("action", nargs="?", default="list", choices=["build", "list", "show", "briefing", "verdict"])
    p_ev.add_argument("target", nargs="?", default=None, help="show / verdict 的 event_id")
    p_ev.add_argument("--days", type=int, default=7, help="聚簇/简报时间窗口天数")
    p_ev.add_argument("--min-sources", type=int, default=2, help="事件至少包含的独立信源数")
    p_ev.add_argument("--limit", type=int, default=20)
    p_ev.add_argument("--status", default=None, help="过滤或设置状态: open/resolved/archived")
    p_ev.add_argument("--verdict", default="", help="人工裁定文本")
    p_ev.add_argument("--no-llm", action="store_true", help="跳过大模型润色，直接确定性汇总")
    p_ev.add_argument("--workers", type=int, default=3)
    p_ev.set_defaults(func=_cmd_event)

    p_spec = sub.add_parser("speculation", help="预测/承诺/爆料账本查询与核验")
    p_spec.add_argument("action", nargs="?", default="list", choices=["list", "verdict", "del", "verify"])
    p_spec.add_argument("target", nargs="?", default=None, help="verdict / del 的记录 ID（支持逗号分隔多 ID）")
    p_spec.add_argument("--accountability", default="all", choices=["all", "named", "anonymous_backed"])
    p_spec.add_argument("--kind", default="all", choices=["all", "forecast", "commitment", "rumor"])
    p_spec.add_argument("--status", default=None, choices=["all", "open", "verified", "refuted", "cancelled"])
    p_spec.add_argument("--source", default=None)
    p_spec.add_argument("--note", default=None, help="人工核验备注（传空串可清空旧备注）")
    p_spec.add_argument("--limit", type=int, default=None, help="list 默认 40；verify 默认读取 ILLA_SPECULATION_VERIFY_MAX_SPECS")
    p_spec.add_argument("--workers", type=int, default=3)
    p_spec.add_argument("--threshold", type=float, default=None, help="verify 阶段相似度阈值覆盖")
    p_spec.add_argument("--dry-run", action="store_true", help="verify 阶段仅做向量粗筛预览，不调 LLM")
    p_spec.add_argument("--force", action="store_true", help="verify 阶段忽略已评缓存重检")
    p_spec.set_defaults(func=_cmd_speculation)

    p_web = sub.add_parser("web", help="启动极薄烽火 Web 展示壳")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8080)
    p_web.set_defaults(func=_cmd_web)

    p_prompt = sub.add_parser("prompt", help="查看或调试外置大模型提示词模板")
    p_prompt.add_argument("action", nargs="?", default="list", choices=["list", "show"])
    p_prompt.add_argument("name", nargs="?", default=None, help="show 的模板名（不含 .md）")
    p_prompt.set_defaults(func=_cmd_prompt)

    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "prune" and (args.purge_article or args.purge_source) and not args.hard:
        ap.error("执行 --purge-article / --purge-source 必须同时传入 --hard 确认")
    args.func(args)


if __name__ == "__main__":
    main()

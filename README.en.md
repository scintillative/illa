# illa · 灼见

[简体中文](README.md) · **English** · [![CI](https://github.com/scintillative/illa/actions/workflows/ci.yml/badge.svg)](https://github.com/scintillative/illa/actions/workflows/ci.yml) · [![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

**A lightweight, self-hosted system for multi-source reading, developing-story tracking, and factual provenance.**

Publishing online now costs almost nothing. Official announcements, wire reports, aggregated digests, and low-effort commentary sit side by side, often with very little verification behind them. Unless you witnessed an event firsthand, you rarely get to verify the ground truth from a single article—and reading only one or two outlets makes it easy to be steered by selective framing. Worse, much of what fills a feed is editorializing and speculation, where every commentator sounds plausible on their own terms.

Useful reading starts with something humbler: strip away the commentary to see what concrete facts are actually being claimed, trace where a claim originated, check how more accountable publishers report it, and place competing accounts side by side so you can see the whole picture.

**illa** is built around that workflow. It does not pretend to be an arbiter of truth. Instead, it handles the tedious legwork that software and language models are genuinely good at: gathering scattered feeds into a clean reader, separating factual claims from opinion and speculation, tracking developing stories across independent outlets, mapping who quoted whom, surfacing where claims actually conflict, and logging unverified forecasts and leaks in a separate ledger to be checked when time runs out.

> Named after the overlap between `scintilla` (a spark) and `illative` (inferential); its Chinese name is **灼见**, and its lightweight web console is called **烽火** (Beacon).

---

## How It Works

### Clean In-Place Reading
Ingests RSS/Atom feeds, HTML newsrooms, and JSON endpoints, automatically fetches full text when feeds only serve truncated teasers, and snapshots silent post-publication edits. Foreign-language articles are translated in place via block-level placeholders while preserving layout, code blocks, `sup`/`sub` formulas, images, and original hyperlinks—paired with both a plain-language summary and a dense, rhetoric-free fact index.

### Factual Attribution Trees
Each article is decomposed into a hierarchical attribution tree that strictly separates **who is making the claim** (the speaker or reporting outlet) from **who performed the action** (event participants). Firsthand status (`is_firsthand = 1`) is never left to model guesswork: it is gated by publisher mode and allowlisted official domains, keeping wire relays and secondary media summaries clearly marked as secondhand.

### Cross-Source Verification
Using three-way recall—hard anchors (document numbers, case IDs, CVEs, release tags, canonical URLs), contextualized leaf embeddings, and local rare entities—`illa` compares claims across your corpus to surface four relationship types:
- **Contradictions**: Mutually incompatible claims about the same concrete fact. Every candidate conflict must survive an independent second-pass *Devil's Advocate* review and a main-assertion parity check, filtering out false positives caused by different timeline stages, metric definitions, or incidental titles;
- **Updates (`supersedes`)**: Later disclosures or official revisions that update earlier figures;
- **Same-Origin Relays**: Programmatic guards detect when multiple outlets are merely paraphrasing the same upstream wire report, official notice, or anonymous source—refusing to count syndicated copy as independent corroboration;
- **Multi-Source Consistency**: Independent outlets reporting consistent facts.

### Developing Story Tracking
As a story unfolds across outlets, `illa` isolates unrelated items inside daily roundups and clusters follow-up coverage into evolving event briefings. Heat scores weigh independent source count, firsthand statements, active contradictions, and exponential time decay, putting the timeline and key points of contention on a single page.

### Speculation Ledger
Forecasts, product roadmaps, commitments, and anonymous leaks are routed out of the factual stream into a dedicated ledger with explicit accountability:
- **Named Accountability**: Public forecasts or promises made by a named person or organization, recorded directly under their name;
- **Outlet-Backed Anonymous Claims**: Unattributed leaks ("people familiar with the matter") backed by the first outlet that chose to publish them.

Syndicated reposts of the same prediction are merged into a single card with the full relay chain preserved, building an auditable track record over time.

---

## Architectural Choices

- **Dual-SQLite Isolation**: Raw HTML, translations, and revision snapshots live in `content.db`; extracted claims, relation edges, events, and the speculation ledger live in `facts.db`. Routine pruning (`illa prune`) reclaims disk space from old web payloads without touching your long-term factual graph—and `facts.db` can always be rebuilt from `content.db`.
- **Zero-Daemon Footprint**: Runs on two local SQLite (WAL) files and externalized Markdown prompt templates (`ILLA_PROMPTS_DIR` hot-overridable; built-in prompts output Simplified Chinese by default and can be customized to any target language). No external vector database, graph server, or background broker required—just trigger `illa run` via `cron`, with automatic progress preservation and circuit-breaking on upstream HTTP 429 quota limits.
- **Human-in-the-Loop Finality**: Models handle high-throughput extraction and triage; humans can lock or delete edges, merge entities, write event verdicts, and settle predictions from the web console or CLI. Every human curation decision is protected across future re-extractions.

---

## Quick Start

Requires Python `>= 3.11` (Linux / macOS / Windows) and any OpenAI-compatible LLM API key:

```bash
git clone https://github.com/scintillative/illa.git
cd illa

# 1. Install package (including the web console)
uv venv && uv pip install -e ".[web]"

# 2. Configure .env (set ILLA_LLM_*; optional ILLA_EMBED_API_KEY enables semantic recall)
cp .env.example .env

# 3. Initialize databases with sample feeds and run a small pass
.venv/bin/illa init
.venv/bin/illa run all --limit 5
.venv/bin/illa run plugins --limit 5

# 4. Launch local read-only preview at http://127.0.0.1:8080
ILLA_WEB_PUBLIC=1 .venv/bin/illa web --host 127.0.0.1 --port 8080
```

> For production deployments, keep `ILLA_WEB_PUBLIC=0` and set `ILLA_WEB_PASSWORD` in `.env`. See [`docker-compose.example.yml`](docker-compose.example.yml) for containerized worker setup.

---

## Documentation

| Document | Contents |
| --- | --- |
| [Configuration](docs/CONFIGURATION.md) | `.env` variables, prompt overrides, and the four source adapters |
| [CLI Reference](docs/CLI.md) | Commands for ingestion, verification, event briefings, and the speculation ledger |
| [Deployment](docs/DEPLOYMENT.md) | `systemd`, reverse proxies, `cron` scheduling, and backup/recovery |
| [Contracts](docs/CONTRACTS.md) | Security guardrails, dual-DB invariants, and epistemological rules |

---

## Development

```bash
uv pip install -e ".[web,dev]"
.venv/bin/pytest -v
```

---

## License

Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE).

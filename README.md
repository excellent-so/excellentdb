# ExcellentDB

A small database for coding-agent logs. It keeps every turn exactly as it was written, in about a fifth of the space
of the JSON, and searches it by keyword or meaning in milliseconds. It runs on your computer, needs no server, account
or model, and works as a command line tool, a Rust library, or an MCP server your agents write to.

## Give your agents a log

```bash
npx -y excellentdb setup
```

It connects Claude Code and Codex, then offers to import the sessions they already have. It asks before every change.
You need Node 18 or later, on a Mac, Linux (x64 or ARM) or Windows (x64).

To connect an agent yourself:

```bash
claude mcp add --scope user excellentdb -- npx -y excellentdb mcp
codex mcp add excellentdb -- npx -y excellentdb mcp
```

For any other MCP client, the command is `npx -y excellentdb mcp`, over stdio. Logs go in `~/.excellentdb`; use
`--store DIR` or `EXCELLENTDB_STORE` for another folder. Several agents can share one store at the same time.

| Tool | What it does |
| --- | --- |
| `log_append` | Saves turns to a session, with optional `repo`, `author`, `agent`, and `tags`. Synced to disk before it returns. |
| `log_search` | Finds live turns by keyword, meaning or both, with metadata and time filters and optional `explain`. |
| `log_read` | Opens an entry or a whole session, verbatim after any redactions. |
| `log_sessions` | Lists live sessions newest first, with metadata and time filters. |
| `log_sql` | Runs a read-only SQL `SELECT` over `entries`, `sessions`, or `turns`. |
| `log_schema` | Returns tables, columns, filters, SQL grammar, and live projects, repos, agents, and tags. |
| `log_stats` | Shows live counts, tombstones, redactions, compression ratio, and disk usage. |
| `log_health` | Checks the lifecycle hash chain, shards, manifest, and tombstones. |
| `log_forget` | Hides an entry, session, prefix, or search match from reads and queries right away. |
| `log_redact` | Replaces a turn or exact secret text with `[REDACTED]` right away. |
| `log_supersede` | Marks an older entry or session as replaced by a newer one while keeping provenance. |
| `log_compact` | Rewrites files on disk to purge forgotten, expired, and redacted bytes. |

`--read-only` removes all write and lifecycle tools. `--project NAME` keeps an agent inside one project.

### As a plugin

The plugin connects the server and adds a skill that tells the agent what is worth saving. Use it in place of `setup`.
In Claude Code:

```
/plugin install excellentdb --marketplace excellent-so/excellentdb
```

In Codex:

```bash
codex plugin marketplace add excellent-so/excellentdb
codex plugin add excellentdb@excellentdb
```

## Install the command

```bash
npm install -g excellentdb
```

Or build it with Rust 1.89 or later: `cargo install --git https://github.com/excellent-so/excellentdb`

## Bring in the logs you already have

```bash
excellentdb import claude codex
```

It also reads `cursor`, `grok` and `antigravity`. Your agents' own files are only read. Run it again whenever you like:
it adds the turns that are new.

**Before you import:** agent logs can hold passwords, keys and private code, and ExcellentDB keeps text as it finds it.
The store's folder is readable only by you, but it isn't encrypted. Nothing is sent anywhere.

## Filter, query and inspect

`search`, `sessions`, `explain`, and `export` accept metadata and time filters: `--project`, `--repo` (exact or
prefix), `--author`, `--agent`, `--tag` (repeatable), `--since`, and `--until` (ISO-8601 dates, relative windows like
`7d` or `24h`, or Unix milliseconds).

```bash
excellentdb search --q "retry limit" --repo org/ --agent claude --since 7d
excellentdb explain --q "retry limit" --mode hybrid
excellentdb sql "SELECT agent, COUNT(*) FROM sessions WHERE ts >= '2026-12-01' GROUP BY agent ORDER BY count DESC"
excellentdb schema --json
excellentdb stats
excellentdb health
excellentdb export --project checkout --format jsonl --out checkout.jsonl
```

`sql` runs read-only `SELECT` queries over `entries`, `sessions`, and `turns`. `explain` shows the BM25 and vector
scores, matched terms, filter checks, and supersede links for each hit. `schema`, `stats`, `health`, and `export` all
honor forgotten, expired, and redacted entries.

## Forget, redact, supersede and compact

```bash
excellentdb forget --session old-session --reason "removed"
excellentdb redact --pattern "sk-live-secret" --reason "leaked key"
excellentdb supersede --old build-41#1 --new build-42#1 --reason "updated fix"
excellentdb compact --ttl-days 90
```

`forget` and `redact` hide matching data from `search`, `get`, `sql`, `export`, and MCP right away, and record the
change in a hash-chained lifecycle log (`lifecycle.jsonl`). `supersede` hides the older entry from default search while
leaving provenance visible to `explain` and `get`. Run `compact` to rewrite shards and log files on disk so forgotten,
expired, and redacted bytes are physically removed.

## Large archives

To index a finished set of logs in one go, build a store from JSONL:

```bash
excellentdb ingest --input traces.jsonl --store ./store
excellentdb search --store ./store --q "retry limit" --mode hybrid
excellentdb get --store ./store --id trace-1
```

One trace per line:

```json
{"id":"trace-1","repo":"org/repo","steps":[{"r":"user","t":"..."},{"r":"assistant","t":"..."}]}
```

Stores can also be encrypted on your computer (`excellentdb seal-store`) and searched from object storage.

## Numbers

Measured with the `excellentdb` command (bulk load) on one Mac with 5,000 public coding-agent traces (159 million
tokens, 630 MB of JSON), on the queries we tuned with. A separate set of queries is still unscored.

| | |
| --- | ---: |
| Size | 0.61 bytes a token, 6.5 times smaller than the JSON |
| Keyword search, median | 0.05 ms |
| Meaning search, median | 0.72 ms |
| Right trace in the first 10, both together | 92% |
| Write speed | 164 MB a second |

It slows down at a million traces. On 1.14 million traces in object storage, the first keyword search takes about 0.7
seconds and finds fewer of the right traces (55% in the first 10). That's what we're working on now.

`python3 bench.py repro` repeats the 5,000-trace run. `tools/fetch.sh` downloads the data first.

## In Rust

```rust
use excellentdb::log::LogStore;
use excellentdb::{Mode, Step};

let mut log = LogStore::open("./log")?;
log.append("session-1", "my-project", &[Step { role: "user".into(), text: "Raise the retry limit".into() }])?;
let hits = log.search("retry limit", Mode::Hybrid, 5, None)?;
```

`cargo doc --open` has the rest.

## Limits

- `forget` and `redact` hide data immediately, while raw bytes stay in existing shards until you run `compact`.
- Every search and write takes turns on one lock, which suits a few agents on one computer.
- The file format can still change before 1.0.

## License

Apache-2.0. Copyright 2026 Excellent Software, LLC.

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
| `log_append` | Saves turns to a session. Synced to disk before it returns. |
| `log_search` | Finds past turns by keyword, meaning or both, newest included. |
| `log_read` | Opens an entry or a whole session, exactly as logged. |
| `log_sessions` | Lists sessions, newest first. |

`--read-only` removes the write tool. `--project NAME` keeps an agent inside one project.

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

- Entries can't be edited or deleted one at a time. To remove logs, delete the store's folder.
- Every search and write takes turns on one lock, which suits a few agents on one computer.
- The file format can still change before 1.0.

## License

Apache-2.0. Copyright 2026 Excellent Software, LLC.

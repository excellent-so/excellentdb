// SPDX-License-Identifier: Apache-2.0

//! Human & agent DB UX commands: `sessions`, `sql`, `explain`, `schema`, `health`, `export`,
//! live-log `stats`, and self-describing `--help --json`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use excellentdb::log::{
    check_log_dir_health, format_iso_ms, now_unix_ms, parse_time_ms, parse_until_ms, ExplainHit,
    ExplainResult, ExportOptions, HealthCheck, HealthReport, LogStats, LogStore, SearchOptions,
    SessionFilter,
};
use excellentdb::{
    active_codec_name, decode_meta, decode_repos, decode_tombstones, Error, Manifest, Mode,
    MultiStore, Query, Result, SqlOptions, SqlResult, META_FILE, REPOS_FILE, TOMBSTONES_FILE,
};
use serde_json::{json, Value};

const SESSIONS_HELP: &str = "\
excellentdb sessions: list live sessions with rich metadata filters

USAGE:
  excellentdb sessions [--store DIR] [--project NAME] [--repo REPO] [--author NAME]
                       [--agent NAME] [--tag TAG]... [--since TIME] [--until TIME]
                       [--limit N] [--json]

OPTIONS:
  --store DIR      Log folder (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --project NAME   Filter to one project
  --repo REPO      Filter by exact or prefix repo (e.g. org/repo, org/, org*)
  --author NAME    Filter by author (case-insensitive)
  --agent NAME     Filter by agent (e.g. claude, codex, gemini)
  --tag TAG        Require tag (repeatable)
  --since TIME     Sessions active at or after TIME (ISO-8601, relative 7d/24h, or unix ms)
  --until TIME     Sessions started at or before TIME
  --limit N        Max sessions to show (default: 50)
  --json           Print machine-readable JSON";

const SQL_HELP: &str = "\
excellentdb sql: run a strictly read-only SQL SELECT query over raw verbatim logs

USAGE:
  excellentdb sql [--store DIR] [--project NAME] [--ttl-days N] [--exclude-superseded]
                  [--limit N] [--json] \"SELECT ...\"
  excellentdb sql [--store DIR] --sql \"SELECT ...\" [--json]

TABLES:
  entries          One row per live append (id, session, project, repo, author, agent, tags, seq, ts, logged_at, turns, superseded, superseded_by, redacted)
  sessions         Per-session aggregates (session, project, repo, author, agent, tags, entries, turns, first_ms, last_ms, ts, started_at, last_at, superseded, superseded_by)
  turns            Every live redacted turn (id, session, project, repo, author, agent, tags, seq, turn, role, text, chars, ts, logged_at, superseded, superseded_by)

EXAMPLES:
  excellentdb sql \"SELECT agent, COUNT(*) FROM sessions WHERE project = 'excellent' AND ts >= '2026-12-01' GROUP BY agent ORDER BY count DESC LIMIT 10\"
  excellentdb sql \"SELECT id, session, text FROM turns WHERE text LIKE '%migration%' LIMIT 20\" --json";

const EXPLAIN_HELP: &str = "\
excellentdb explain: inspect exact score breakdown, matched terms, filters, and supersede provenance

USAGE:
  excellentdb explain [--store DIR] [--q] \"QUERY\" [--mode kw|vec|hybrid] [--k N]
                      [--project NAME] [--repo REPO] [--author NAME] [--agent NAME]
                      [--tag TAG]... [--since TIME] [--until TIME]
                      [--include-superseded] [--ttl-days N] [--json]";

const SCHEMA_HELP: &str = "\
excellentdb schema: print tables, fields, filters, SQL grammar, and CLI/MCP capabilities

USAGE:
  excellentdb schema [--store DIR] [--json]";

const HEALTH_HELP: &str = "\
excellentdb health: verify lifecycle SHA-256 chain, shards, manifest, tombstones, and compaction ratio

USAGE:
  excellentdb health [--store DIR] [--json]

Exits 0 when healthy (even with advisory warnings) and non-zero on integrity/corruption failure.";

const EXPORT_HELP: &str = "\
excellentdb export: export live entries/docs honoring tombstones, TTL expiry, and redactions

USAGE:
  excellentdb export [--store DIR] [--format jsonl|json] [--project NAME] [--repo REPO]
                     [--author NAME] [--agent NAME] [--tag TAG]... [--since TIME] [--until TIME]
                     [--exclude-superseded] [--out FILE]

Forgotten entries, expired entries, and redacted secrets are never written to exported output.";

fn is_archive_store(dir: &Path) -> bool {
    !dir.join("state.json").exists()
        && (dir.join("manifest.json").exists() || dir.join(META_FILE).exists())
}

pub fn parse_mode_str(s: &str) -> Result<Mode> {
    match s {
        "kw" | "keyword" => Ok(Mode::Keyword),
        "vec" | "vector" => Ok(Mode::Vector),
        "hybrid" => Ok(Mode::Hybrid),
        other => Err(Error::InvalidInput(format!(
            "invalid --mode: {other} (expected kw, vec, or hybrid)"
        ))),
    }
}

pub fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Keyword => "kw",
        Mode::Vector => "vec",
        Mode::Hybrid => "hybrid",
    }
}

// ---------------------------------------------------------------------------
// sessions
// ---------------------------------------------------------------------------

pub fn run_sessions(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut project, mut repo, mut author, mut agent) = (None, None, None, None, None);
    let mut tags: Vec<String> = Vec::new();
    let (mut since_raw, mut until_raw) = (None, None);
    let mut limit: usize = 50;
    let mut as_json = false;

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{SESSIONS_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--project" => project = Some(value()?),
            "--repo" => repo = Some(value()?),
            "--author" => author = Some(value()?),
            "--agent" => agent = Some(value()?),
            "--tag" => tags.push(value()?),
            "--since" => since_raw = Some(value()?),
            "--until" => until_raw = Some(value()?),
            "--limit" => {
                let s = value()?;
                limit = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --limit: {s}")))?;
            }
            "--json" => as_json = true,
            _ => return Err(super::unknown(a, "sessions")),
        }
    }

    let now = now_unix_ms();
    let since_ms = since_raw
        .as_deref()
        .map(|s| parse_time_ms(s, now))
        .transpose()?;
    let until_ms = until_raw
        .as_deref()
        .map(|s| parse_until_ms(s, now))
        .transpose()?;

    let dir = super::log_dir(store)?;
    let mut log = LogStore::open(&dir)?;
    let filter = SessionFilter {
        project,
        repo,
        author,
        agent,
        tags,
        since_ms,
        until_ms,
        as_of_ms: Some(now),
    };
    let all = log.sessions_with_options(&filter)?;
    let total = all.len();
    let shown: Vec<_> = all.into_iter().take(limit).collect();

    if as_json {
        let items: Vec<Value> = shown
            .iter()
            .map(|s| {
                let mut obj = json!({
                    "session": s.session,
                    "project": s.project,
                    "entries": s.entries,
                    "turns": s.turns,
                    "first_ms": s.first_ms,
                    "last_ms": s.last_ms,
                    "started_at": format_iso_ms(s.first_ms),
                    "last_at": format_iso_ms(s.last_ms),
                });
                if let Some(ref r) = s.repo {
                    obj["repo"] = json!(r);
                }
                if let Some(ref a) = s.author {
                    obj["author"] = json!(a);
                }
                if let Some(ref ag) = s.agent {
                    obj["agent"] = json!(ag);
                }
                if !s.tags.is_empty() {
                    obj["tags"] = json!(s.tags);
                }
                if let Some(ref sb) = s.superseded_by {
                    obj["superseded_by"] = json!(sb);
                }
                obj
            })
            .collect();
        let out = json!({
            "total_sessions": total,
            "returned": items.len(),
            "sessions": items,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else if shown.is_empty() {
        println!("(no matching sessions)");
    } else {
        let cols = vec![
            "session".into(),
            "project".into(),
            "agent".into(),
            "repo".into(),
            "turns".into(),
            "last_at".into(),
            "tags".into(),
        ];
        let rows: Vec<Vec<Value>> = shown
            .iter()
            .map(|s| {
                vec![
                    json!(s.session),
                    json!(s.project),
                    s.agent.as_deref().map(|v| json!(v)).unwrap_or(Value::Null),
                    s.repo.as_deref().map(|v| json!(v)).unwrap_or(Value::Null),
                    json!(s.turns),
                    json!(format_iso_ms(s.last_ms)),
                    if s.tags.is_empty() {
                        Value::Null
                    } else {
                        json!(s.tags.join(","))
                    },
                ]
            })
            .collect();
        print_ascii_table(&cols, &rows, 48);
        eprintln!("({} of {} sessions)", shown.len(), total);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// sql
// ---------------------------------------------------------------------------

pub fn run_sql(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut project, mut sql_query) = (None, None, None);
    let mut ttl_days: Option<u64> = None;
    let mut include_superseded = true;
    let mut max_rows: Option<usize> = None;
    let mut as_json = false;

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{SQL_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--project" => project = Some(value()?),
            "--sql" | "--q" => sql_query = Some(value()?),
            "--ttl-days" => {
                let s = value()?;
                ttl_days = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --ttl-days: {s}")))?,
                );
            }
            "--exclude-superseded" => include_superseded = false,
            "--limit" => {
                let s = value()?;
                max_rows = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --limit: {s}")))?,
                );
            }
            "--json" => as_json = true,
            other if other.starts_with('-') => return Err(super::unknown(other, "sql")),
            positional => {
                if sql_query.is_none() {
                    sql_query = Some(positional.to_owned());
                } else {
                    return Err(Error::InvalidInput(format!(
                        "unexpected extra SQL argument {positional:?}; quote the full SQL statement"
                    )));
                }
            }
        }
    }

    let sql_query = sql_query
        .ok_or_else(|| Error::InvalidInput("SQL query string required (e.g. `excellentdb sql \"SELECT COUNT(*) FROM entries\"`)".into()))?;
    let dir = super::log_dir(store)?;
    let mut log = LogStore::open(&dir)?;
    let res = log.sql(
        &sql_query,
        &SqlOptions {
            project,
            as_of_ms: None,
            ttl_days,
            include_superseded,
            max_rows,
        },
    )?;

    if as_json {
        println!("{}", serde_json::to_string_pretty(&sql_result_to_json(&res))?);
    } else {
        if res.rows.is_empty() {
            println!("(0 rows)");
        } else {
            print_ascii_table(&res.columns, &res.rows, 80);
        }
        eprintln!(
            "({} row{}, {} scanned, {:.2}ms{})",
            res.rows.len(),
            if res.rows.len() == 1 { "" } else { "s" },
            res.rows_scanned,
            res.elapsed_ms,
            if res.truncated { ", truncated" } else { "" }
        );
    }
    Ok(())
}

pub fn sql_result_to_json(res: &SqlResult) -> Value {
    json!({
        "columns": res.columns,
        "rows": res.rows,
        "row_count": res.rows.len(),
        "rows_scanned": res.rows_scanned,
        "truncated": res.truncated,
        "elapsed_ms": res.elapsed_ms,
    })
}

// ---------------------------------------------------------------------------
// explain
// ---------------------------------------------------------------------------

pub fn run_explain(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut query_text) = (None, None);
    let mut mode_str = String::from("hybrid");
    let mut k: usize = 10;
    let (mut project, mut repo, mut author, mut agent) = (None, None, None, None);
    let mut tags: Vec<String> = Vec::new();
    let (mut since_raw, mut until_raw) = (None, None);
    let mut include_superseded = false;
    let mut ttl_days: Option<u64> = None;
    let mut as_json = false;

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{EXPLAIN_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--q" | "--query" => query_text = Some(value()?),
            "--mode" => mode_str = value()?,
            "--k" | "--limit" => {
                let s = value()?;
                k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid {a}: {s}")))?;
            }
            "--project" => project = Some(value()?),
            "--repo" => repo = Some(value()?),
            "--author" => author = Some(value()?),
            "--agent" => agent = Some(value()?),
            "--tag" => tags.push(value()?),
            "--since" => since_raw = Some(value()?),
            "--until" => until_raw = Some(value()?),
            "--include-superseded" => include_superseded = true,
            "--ttl-days" => {
                let s = value()?;
                ttl_days = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --ttl-days: {s}")))?,
                );
            }
            "--json" => as_json = true,
            other if other.starts_with('-') => return Err(super::unknown(other, "explain")),
            positional => {
                if query_text.is_none() {
                    query_text = Some(positional.to_owned());
                } else {
                    query_text.as_mut().unwrap().push(' ');
                    query_text.as_mut().unwrap().push_str(positional);
                }
            }
        }
    }

    let query_text = query_text
        .ok_or_else(|| Error::InvalidInput("query text required for explain (positional or --q)".into()))?;
    let mode = parse_mode_str(&mode_str)?;
    let dir = super::log_dir(store)?;

    if is_archive_store(&dir) {
        return run_archive_explain(&dir, &query_text, mode, k, repo.as_deref(), as_json);
    }

    let now = now_unix_ms();
    let opts = SearchOptions {
        project,
        repo,
        author,
        agent,
        tags,
        since_ms: since_raw
            .as_deref()
            .map(|s| parse_time_ms(s, now))
            .transpose()?,
        until_ms: until_raw
            .as_deref()
            .map(|s| parse_until_ms(s, now))
            .transpose()?,
        include_superseded,
        ttl_days,
        include_expired: false,
        as_of_ms: Some(now),
    };
    let mut log = LogStore::open(&dir)?;
    let explained = log.explain_search(&query_text, mode, k, &opts)?;
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&explain_result_to_json(&explained))?
        );
    } else {
        print_explain_human(&explained);
    }
    Ok(())
}

pub fn explain_hit_to_json(eh: &ExplainHit) -> Value {
    let mut obj = json!({
        "id": eh.hit.entry.id,
        "session": eh.hit.entry.session,
        "seq": eh.hit.entry.seq,
        "project": eh.hit.entry.project,
        "logged_at": format_iso_ms(eh.hit.entry.at_ms),
        "at_ms": eh.hit.entry.at_ms,
        "score": eh.final_score,
        "role": eh.hit.role,
        "matched_turn": eh.matched_turn,
        "snippet": eh.hit.snippet,
        "score_breakdown": {
            "final": eh.final_score,
            "bm25": eh.bm25_score,
            "bm25_rank": eh.bm25_rank,
            "vector": eh.vector_score,
            "vector_rank": eh.vector_rank,
        },
        "matched_terms": eh.matched_terms.iter().map(|tm| json!({
            "term": tm.term,
            "tf": tm.tf,
            "user_tf": tm.user_tf,
            "matched_turns": tm.matched_turns,
        })).collect::<Vec<_>>(),
        "filters": {
            "project": eh.filter_checks.project_match,
            "repo": eh.filter_checks.repo_match,
            "author": eh.filter_checks.author_match,
            "agent": eh.filter_checks.agent_match,
            "tags": eh.filter_checks.tags_match,
            "time_range": eh.filter_checks.time_range_match,
            "age_secs": eh.filter_checks.age_secs,
        },
        "provenance": {
            "id": eh.provenance.id,
            "forgotten": eh.provenance.forgotten,
            "redacted": eh.provenance.redacted,
            "expired": eh.provenance.expired,
            "superseded_by": eh.provenance.superseded_by,
            "superseded_at_ms": eh.provenance.superseded_at_ms,
            "superseded_reason": eh.provenance.superseded_reason,
            "latest_id": eh.provenance.latest_id,
            "supersedes": eh.provenance.supersedes,
            "supersede_chain": eh.supersede_chain,
        },
    });
    if let Some(ref r) = eh.hit.entry.repo {
        obj["repo"] = json!(r);
    }
    if let Some(ref a) = eh.hit.entry.author {
        obj["author"] = json!(a);
    }
    if let Some(ref ag) = eh.hit.entry.agent {
        obj["agent"] = json!(ag);
    }
    if !eh.hit.entry.tags.is_empty() {
        obj["tags"] = json!(eh.hit.entry.tags);
    }
    if let Some(ref sb) = eh.hit.superseded_by {
        obj["superseded_by"] = json!(sb);
    }
    if !eh.hit.supersedes.is_empty() {
        obj["supersedes"] = json!(eh.hit.supersedes);
    }
    obj
}

pub fn explain_result_to_json(res: &ExplainResult) -> Value {
    let ids: Vec<&str> = res.hits.iter().map(|h| h.hit.entry.id.as_str()).collect();
    json!({
        "store_type": "log",
        "query": res.query,
        "query_terms": res.query_terms,
        "mode": mode_name(res.mode),
        "elapsed_ms": res.elapsed_ms,
        "shards_scanned": res.shards_scanned,
        "total_entries": res.total_entries,
        "live_entries": res.live_entries,
        "filtered": {
            "forgotten": res.filtered_forgotten,
            "expired": res.filtered_expired,
            "superseded": res.filtered_superseded,
            "metadata": res.filtered_metadata,
            "redacted": res.filtered_redacted,
        },
        "ids": ids,
        "hits": res.hits.iter().map(explain_hit_to_json).collect::<Vec<_>>(),
    })
}

pub fn print_explain_human(res: &ExplainResult) {
    println!(
        "Query: {:?} | mode={} | terms=[{}] | shards={} | live={}/{} | {:.2}ms",
        res.query,
        mode_name(res.mode),
        res.query_terms.join(", "),
        res.shards_scanned,
        res.live_entries,
        res.total_entries,
        res.elapsed_ms
    );
    if res.hits.is_empty() {
        println!("(no matching hits)");
        return;
    }
    for (idx, eh) in res.hits.iter().enumerate() {
        let bm25_s = eh
            .bm25_score
            .map(|s| format!("{s:.4}(#{})", eh.bm25_rank.unwrap_or(0)))
            .unwrap_or_else(|| "-".into());
        let vec_s = eh
            .vector_score
            .map(|s| format!("{s:.4}(#{})", eh.vector_rank.unwrap_or(0)))
            .unwrap_or_else(|| "-".into());
        let terms_s = if eh.matched_terms.is_empty() {
            "none".into()
        } else {
            eh.matched_terms
                .iter()
                .map(|t| format!("{}(tf={})", t.term, t.tf))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "{:>2}. {} score={:.4} [bm25={}, vec={}] project={} age={}s",
            idx + 1,
            eh.hit.entry.id,
            eh.final_score,
            bm25_s,
            vec_s,
            eh.hit.entry.project,
            eh.filter_checks.age_secs
        );
        println!("    terms: {terms_s}");
        if eh.supersede_chain.len() > 1 || eh.provenance.redacted {
            println!(
                "    provenance: chain=[{}] redacted={} superseded_by={}",
                eh.supersede_chain.join(" -> "),
                eh.provenance.redacted,
                eh.provenance.superseded_by.as_deref().unwrap_or("none")
            );
        }
        println!("    turn({}): {}", eh.hit.role, eh.hit.snippet.replace('\n', " "));
    }
}

pub fn run_archive_explain(
    dir: &Path,
    query_text: &str,
    mode: Mode,
    k: usize,
    repo_filter: Option<&str>,
    as_json: bool,
) -> Result<()> {
    let t0 = Instant::now();
    let ms = MultiStore::open(dir)?;
    let q = Query::new(query_text, mode, k);
    let hits = match repo_filter {
        Some(rf) => ms.search_with_repo(&q, rf)?,
        None => ms.search(&q)?,
    };
    let diag_k = (k.saturating_mul(16)).max(100).min(ms.total_docs() as usize);
    let mut kw_leg: HashMap<String, (f32, usize)> = HashMap::new();
    let mut vec_leg: HashMap<String, (f32, usize)> = HashMap::new();
    if mode == Mode::Hybrid && diag_k > 0 {
        let kw_hits = match repo_filter {
            Some(rf) => ms.search_with_repo(&Query::new(query_text, Mode::Keyword, diag_k), rf)?,
            None => ms.search(&Query::new(query_text, Mode::Keyword, diag_k))?,
        };
        for (rank, h) in kw_hits.into_iter().enumerate() {
            kw_leg.insert(h.id, (h.score, rank + 1));
        }
        let vec_hits = match repo_filter {
            Some(rf) => ms.search_with_repo(&Query::new(query_text, Mode::Vector, diag_k), rf)?,
            None => ms.search(&Query::new(query_text, Mode::Vector, diag_k))?,
        };
        for (rank, h) in vec_hits.into_iter().enumerate() {
            vec_leg.insert(h.id, (h.score, rank + 1));
        }
    }
    let bloom = ms.diagnose_bloom(query_text);
    let tombstones = ms.tombstone_count()?;
    let mut q_terms: Vec<String> = Vec::new();
    for tok in query_text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let low = tok.to_ascii_lowercase();
        if !low.is_empty() && !q_terms.contains(&low) {
            q_terms.push(low);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut hit_vals = Vec::with_capacity(hits.len());
    for (rank, h) in hits.iter().enumerate() {
        let doc_repo = ms.doc_repo(&h.id)?;
        let doc_text = ms.get(&h.id)?.unwrap_or_default();
        let low_text = doc_text.to_lowercase();
        let matched_terms: Vec<Value> = q_terms
            .iter()
            .filter_map(|t| {
                let tf = low_text.matches(t.as_str()).count();
                if tf > 0 {
                    Some(json!({"term": t, "tf": tf}))
                } else {
                    None
                }
            })
            .collect();
        let (bm25, bm25_rank, vec_s, vec_rank) = match mode {
            Mode::Keyword => (Some(h.score), Some(rank + 1), None, None),
            Mode::Vector => (None, None, Some(h.score), Some(rank + 1)),
            Mode::Hybrid => {
                let kw = kw_leg.get(&h.id).copied();
                let vc = vec_leg.get(&h.id).copied();
                (
                    kw.map(|x| x.0),
                    kw.map(|x| x.1),
                    vc.map(|x| x.0),
                    vc.map(|x| x.1),
                )
            }
        };
        hit_vals.push(json!({
            "id": h.id,
            "repo": doc_repo,
            "score": h.score,
            "score_breakdown": {
                "final": h.score,
                "bm25": bm25,
                "bm25_rank": bm25_rank,
                "vector": vec_s,
                "vector_rank": vec_rank,
            },
            "matched_terms": matched_terms,
        }));
    }

    if as_json {
        let out = json!({
            "store_type": "archive",
            "query": query_text,
            "query_terms": q_terms,
            "mode": mode_name(mode),
            "repo_filter": repo_filter,
            "elapsed_ms": elapsed_ms,
            "shards_total": ms.num_shards(),
            "shards_scanned": ms.num_shards().saturating_sub(bloom.bloom_skipped_shards),
            "bloom_skipped_shards": bloom.bloom_skipped_shards,
            "tombstones_active": tombstones,
            "ids": hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            "hits": hit_vals,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!(
            "Archive query: {:?} | mode={} | shards={}/{} | tombstones={} | {:.2}ms",
            query_text,
            mode_name(mode),
            ms.num_shards().saturating_sub(bloom.bloom_skipped_shards),
            ms.num_shards(),
            tombstones,
            elapsed_ms
        );
        for (idx, hv) in hit_vals.iter().enumerate() {
            println!(
                "{:>2}. {} score={:.4} repo={} bm25={} vec={}",
                idx + 1,
                hv["id"].as_str().unwrap_or(""),
                hv["score"].as_f64().unwrap_or(0.0),
                hv["repo"].as_str().unwrap_or("-"),
                hv["score_breakdown"]["bm25"],
                hv["score_breakdown"]["vector"],
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// schema
// ---------------------------------------------------------------------------

pub fn schema_value(log: Option<&mut LogStore>, project_pin: Option<&str>) -> Result<Value> {
    let mut out = json!({
        "database": "excellentdb",
        "version": env!("CARGO_PKG_VERSION"),
        "codec": active_codec_name(),
        "tables": {
            "entries": {
                "description": "One row per live append (excludes forgotten and expired entries).",
                "columns": [
                    {"name": "id", "type": "string", "nullable": false, "filterable": true, "description": "Entry id (<session>#<seq>)"},
                    {"name": "session", "type": "string", "nullable": false, "filterable": true},
                    {"name": "project", "type": "string", "nullable": false, "filterable": true},
                    {"name": "repo", "type": "string", "nullable": true, "filterable": true, "description": "Repository (e.g. org/repo)"},
                    {"name": "author", "type": "string", "nullable": true, "filterable": true},
                    {"name": "agent", "type": "string", "nullable": true, "filterable": true},
                    {"name": "tags", "type": "string[]", "nullable": false, "filterable": true, "description": "Use CONTAINS for exact tag membership"},
                    {"name": "seq", "type": "integer", "nullable": false, "filterable": true},
                    {"name": "ts", "type": "integer", "nullable": false, "filterable": true, "aliases": ["at_ms"], "description": "Unix ms (accepts ISO-8601/relative comparisons)"},
                    {"name": "logged_at", "type": "string", "nullable": false, "filterable": true, "aliases": ["at"], "description": "ISO-8601 UTC timestamp"},
                    {"name": "turns", "type": "integer", "nullable": false, "filterable": true},
                    {"name": "superseded", "type": "boolean", "nullable": false, "filterable": true},
                    {"name": "superseded_by", "type": "string", "nullable": true, "filterable": true},
                    {"name": "supersedes", "type": "string[]", "nullable": true, "filterable": true},
                    {"name": "redacted", "type": "boolean", "nullable": false, "filterable": true}
                ]
            },
            "sessions": {
                "description": "Per-session rollups over live entries (newest first by default).",
                "columns": [
                    {"name": "session", "type": "string", "nullable": false, "filterable": true, "aliases": ["id"]},
                    {"name": "project", "type": "string", "nullable": false, "filterable": true},
                    {"name": "repo", "type": "string", "nullable": true, "filterable": true},
                    {"name": "author", "type": "string", "nullable": true, "filterable": true},
                    {"name": "agent", "type": "string", "nullable": true, "filterable": true},
                    {"name": "tags", "type": "string[]", "nullable": false, "filterable": true},
                    {"name": "entries", "type": "integer", "nullable": false, "filterable": true},
                    {"name": "turns", "type": "integer", "nullable": false, "filterable": true},
                    {"name": "first_ms", "type": "integer", "nullable": false, "filterable": true, "aliases": ["started_ms"]},
                    {"name": "last_ms", "type": "integer", "nullable": false, "filterable": true, "aliases": ["ts", "at_ms"]},
                    {"name": "started_at", "type": "string", "nullable": false, "filterable": true},
                    {"name": "last_at", "type": "string", "nullable": false, "filterable": true, "aliases": ["logged_at"]},
                    {"name": "superseded", "type": "boolean", "nullable": false, "filterable": true},
                    {"name": "superseded_by", "type": "string", "nullable": true, "filterable": true}
                ]
            },
            "turns": {
                "description": "Every live turn verbatim after redaction ([REDACTED] applied before filtering).",
                "columns": [
                    {"name": "id", "type": "string", "nullable": false, "filterable": true, "aliases": ["entry_id"]},
                    {"name": "session", "type": "string", "nullable": false, "filterable": true},
                    {"name": "project", "type": "string", "nullable": false, "filterable": true},
                    {"name": "repo", "type": "string", "nullable": true, "filterable": true},
                    {"name": "author", "type": "string", "nullable": true, "filterable": true},
                    {"name": "agent", "type": "string", "nullable": true, "filterable": true},
                    {"name": "tags", "type": "string[]", "nullable": false, "filterable": true},
                    {"name": "seq", "type": "integer", "nullable": false, "filterable": true},
                    {"name": "turn", "type": "integer", "nullable": false, "filterable": true, "aliases": ["turn_idx"]},
                    {"name": "role", "type": "string", "nullable": false, "filterable": true},
                    {"name": "text", "type": "string", "nullable": false, "filterable": true},
                    {"name": "chars", "type": "integer", "nullable": false, "filterable": true, "aliases": ["len"]},
                    {"name": "ts", "type": "integer", "nullable": false, "filterable": true, "aliases": ["at_ms"]},
                    {"name": "logged_at", "type": "string", "nullable": false, "filterable": true, "aliases": ["at"]},
                    {"name": "superseded", "type": "boolean", "nullable": false, "filterable": true},
                    {"name": "superseded_by", "type": "string", "nullable": true, "filterable": true}
                ]
            }
        },
        "sql": {
            "read_only": true,
            "grammar": "SELECT [DISTINCT] * | cols | COUNT(*)|COUNT([DISTINCT] col)|SUM|MIN|MAX|AVG FROM entries|sessions|turns [WHERE ...] [GROUP BY ...] [HAVING ...] [ORDER BY ... [ASC|DESC]] [LIMIT N] [OFFSET M]",
            "operators": ["=", "!=", "<>", ">", ">=", "<", "<=", "LIKE", "ILIKE", "CONTAINS", "IN (...)", "IS NULL", "IS NOT NULL", "AND", "OR", "NOT"],
            "aggregates": ["COUNT(*)", "COUNT(col)", "COUNT(DISTINCT col)", "SUM(col)", "MIN(col)", "MAX(col)", "AVG(col)"],
            "time_formats": ["ISO-8601 date (2026-12-01)", "ISO-8601 datetime (2026-12-01T12:00:00Z)", "relative (7d, 24h, 30m, 2w, today, yesterday, now)", "unix_ms"],
            "examples": [
                "SELECT agent, COUNT(*) FROM sessions WHERE project = 'excellent' AND ts >= '2026-12-01' GROUP BY agent ORDER BY count DESC LIMIT 10",
                "SELECT id, session, text FROM turns WHERE text LIKE '%migration%' LIMIT 20"
            ]
        },
        "filters": [
            "--project NAME",
            "--repo REPO (exact, org/, or org*)",
            "--author NAME",
            "--agent NAME",
            "--tag TAG (repeatable)",
            "--since TIME",
            "--until TIME",
            "--include-superseded",
            "--ttl-days N"
        ],
        "cli_commands": [
            "search", "explain", "sql", "sessions", "get", "query",
            "schema", "stats", "health", "export", "import", "setup", "mcp",
            "forget", "redact", "supersede", "compact"
        ],
        "mcp_tools": {
            "read_only": ["log_search", "log_read", "log_sessions", "log_sql", "log_schema", "log_stats", "log_health"],
            "write": ["log_append", "log_forget", "log_redact", "log_supersede", "log_compact"]
        }
    });

    if let Some(log) = log {
        let st = log.stats(project_pin)?;
        out["store"] = json!({
            "store_type": "log",
            "entries_live": st.entries_live,
            "sessions_live": st.sessions_live,
            "turns_live": st.turns_live,
            "projects": st.projects.keys().collect::<Vec<_>>(),
            "agents": st.agents.keys().collect::<Vec<_>>(),
            "repos": st.repos.keys().collect::<Vec<_>>(),
            "tags": st.tags.keys().collect::<Vec<_>>(),
        });
    }
    Ok(out)
}

pub fn run_schema(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut as_json) = (None, false);
    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{SCHEMA_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--json" => as_json = true,
            _ => return Err(super::unknown(a, "schema")),
        }
    }

    let mut val = if let Some(s) = store {
        let p = PathBuf::from(&s);
        if p.join("state.json").exists() {
            let mut log = LogStore::open(&p)?;
            schema_value(Some(&mut log), None)?
        } else if is_archive_store(&p) {
            let ms = MultiStore::open(&p)?;
            let mut v = schema_value(None, None)?;
            v["store"] = json!({
                "store_type": "archive",
                "docs": ms.total_docs(),
                "shards": ms.num_shards(),
                "tombstones": ms.tombstone_count()?,
            });
            v
        } else {
            return Err(Error::NotFound(format!("store not found at {}", p.display())));
        }
    } else if let Ok(default_dir) = super::log_dir(None) {
        if default_dir.join("state.json").exists() {
            let mut log = LogStore::open(&default_dir)?;
            schema_value(Some(&mut log), None)?
        } else {
            schema_value(None, None)?
        }
    } else {
        schema_value(None, None)?
    };

    if as_json {
        println!("{}", serde_json::to_string_pretty(&val)?);
    } else {
        println!(
            "ExcellentDB v{} (codec: {}) — Read-Only SQL & Structured Search Schema",
            val["version"].as_str().unwrap_or(""),
            val["codec"].as_str().unwrap_or("")
        );
        println!();
        for tname in ["entries", "sessions", "turns"] {
            let t = &val["tables"][tname];
            println!("TABLE {tname} — {}", t["description"].as_str().unwrap_or(""));
            if let Some(cols) = t["columns"].as_array() {
                let names: Vec<String> = cols
                    .iter()
                    .map(|c| {
                        let n = c["name"].as_str().unwrap_or("");
                        let ty = c["type"].as_str().unwrap_or("");
                        let opt = if c["nullable"].as_bool().unwrap_or(false) { "?" } else { "" };
                        format!("{n}:{ty}{opt}")
                    })
                    .collect();
                println!("  {}", names.join(", "));
            }
        }
        println!();
        println!("SQL (read-only): {}", val["sql"]["grammar"].as_str().unwrap_or(""));
        println!(
            "Filters:         {}",
            val["filters"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join("  "))
                .unwrap_or_default()
        );
        if let Some(st) = val.get_mut("store") {
            if !st.is_null() {
                println!("Active store:    {st}");
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// stats (live LogStore)
// ---------------------------------------------------------------------------

pub fn log_stats_json(store_label: Option<&str>, st: &LogStats, include_disk: bool) -> Value {
    let mut out = json!({
        "store_type": "log",
        "codec": active_codec_name(),
        "entries_total": st.entries_total,
        "entries_live": st.entries_live,
        "sessions": st.sessions_live,
        "turns": st.turns_live,
        "projects": st.projects,
        "agents": st.agents,
        "repos": st.repos,
        "tags": st.tags,
        "tombstones": st.tombstones,
        "redacted_entries": st.redacted_entries,
        "redaction_ops": st.redaction_ops,
        "superseded": st.superseded_entries,
        "expired": st.expired_entries,
        "shards": st.shards,
        "sealed_shards": st.sealed_shards,
        "has_tail_shard": st.has_tail_shard,
        "generation": st.generation,
        "lifecycle_chain_len": st.lifecycle_records,
        "lifecycle_valid": st.lifecycle_valid,
        "lifecycle_head_sig": st.lifecycle_head_sig,
    });
    if let Some(lbl) = store_label {
        out["store"] = json!(lbl);
    }
    if include_disk {
        out["bytes_on_disk"] = json!(st.bytes_on_disk);
        out["pending_bytes"] = json!(st.pending_bytes);
        out["raw_doc_bytes"] = json!(st.raw_doc_bytes);
        out["compressed_doc_bytes"] = json!(st.compressed_doc_bytes);
        out["compression_ratio"] = json!(st.compression_ratio);
    }
    out
}

pub fn print_log_stats(store_label: &str, st: &LogStats, as_json: bool) -> Result<()> {
    if as_json {
        let out = log_stats_json(Some(store_label), st, true);
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("Store:            {store_label} (live log)");
        println!("Codec:            {}", active_codec_name());
        println!(
            "Entries:          {} live ({} total)",
            st.entries_live, st.entries_total
        );
        println!("Sessions:         {}", st.sessions_live);
        println!("Turns:            {}", st.turns_live);
        println!(
            "Projects:         {} ({})",
            st.projects.len(),
            format_counts_preview(&st.projects)
        );
        if !st.agents.is_empty() {
            println!(
                "Agents:           {} ({})",
                st.agents.len(),
                format_counts_preview(&st.agents)
            );
        }
        println!(
            "Lifecycle:        tombstones={}, redactions={} ({} ops), superseded={}, expired={}",
            st.tombstones, st.redacted_entries, st.redaction_ops, st.superseded_entries, st.expired_entries
        );
        println!(
            "Shards:           {} ({} sealed, tail={}), generation={}",
            st.shards, st.sealed_shards, st.has_tail_shard, st.generation
        );
        println!(
            "Disk usage:       {} bytes ({:.2} MB, pending {} bytes, compression {:.2}x)",
            st.bytes_on_disk,
            st.bytes_on_disk as f64 / 1e6,
            st.pending_bytes,
            st.compression_ratio
        );
        println!(
            "Audit chain:      {} record(s), valid={}",
            st.lifecycle_records, st.lifecycle_valid
        );
    }
    Ok(())
}

fn format_counts_preview(map: &std::collections::BTreeMap<String, usize>) -> String {
    if map.is_empty() {
        return "none".into();
    }
    map.iter()
        .take(8)
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// health
// ---------------------------------------------------------------------------

pub fn health_report_to_json(report: &HealthReport) -> Value {
    json!({
        "ok": report.ok,
        "store_type": report.store_type,
        "checks": report.checks.iter().map(|c| json!({
            "name": c.name,
            "ok": c.ok,
            "detail": c.detail,
        })).collect::<Vec<_>>(),
        "warnings": report.warnings,
    })
}

pub fn check_archive_dir_health(dir: &Path) -> HealthReport {
    let mut checks: Vec<HealthCheck> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut all_ok = true;

    let mut add = |name: &str, ok: bool, detail: String| {
        if !ok {
            all_ok = false;
        }
        checks.push(HealthCheck {
            name: name.to_owned(),
            ok,
            detail,
        });
    };

    let manifest_path = dir.join("manifest.json");
    let shard_dirs: Vec<(String, PathBuf)> = if manifest_path.exists() {
        match fs::read(&manifest_path)
            .map_err(Error::from)
            .and_then(|b| Manifest::from_json_bytes(&b))
        {
            Ok(m) => {
                add(
                    "manifest",
                    true,
                    format!("{} shard(s), {} total docs", m.shards.len(), m.total_docs),
                );
                m.shards
                    .into_iter()
                    .map(|s| {
                        let p = dir.join(&s.name);
                        (s.name, p)
                    })
                    .collect()
            }
            Err(e) => {
                add("manifest", false, format!("corrupt manifest.json: {e}"));
                return HealthReport {
                    ok: false,
                    store_type: "archive".to_owned(),
                    checks,
                    warnings,
                };
            }
        }
    } else {
        vec![(".".to_owned(), dir.to_path_buf())]
    };

    let mut total_docs = 0usize;
    let mut total_tombstones = 0usize;
    let mut shard_errs: Vec<String> = Vec::new();
    for (name, sdir) in &shard_dirs {
        let meta_path = sdir.join(META_FILE);
        let meta = match fs::read(&meta_path)
            .map_err(Error::from)
            .and_then(|b| decode_meta(&b))
        {
            Ok(m) => {
                total_docs += m.num_docs as usize;
                Some(m)
            }
            Err(e) => {
                shard_errs.push(format!("{name}/{META_FILE}: {e}"));
                None
            }
        };
        for req in ["docs.bin", "docs.idx", "dict.bin", "postings.bin"] {
            if !sdir.join(req).is_file() {
                shard_errs.push(format!("{name}/{req} missing"));
            }
        }
        let ts_p = sdir.join(TOMBSTONES_FILE);
        if ts_p.exists() {
            match fs::read(&ts_p)
                .map_err(Error::from)
                .and_then(|b| decode_tombstones(&b))
            {
                Ok(ts) => total_tombstones += ts.len(),
                Err(e) => shard_errs.push(format!("{name}/{TOMBSTONES_FILE}: {e}")),
            }
        }
        let repos_p = sdir.join(REPOS_FILE);
        if repos_p.exists() {
            match fs::read(&repos_p)
                .map_err(Error::from)
                .and_then(|b| decode_repos(&b))
            {
                Ok(ri) => {
                    if let Some(ref m) = meta {
                        if ri.num_docs() != m.num_docs as usize {
                            shard_errs.push(format!(
                                "{name}/{REPOS_FILE} doc count {} != meta {}",
                                ri.num_docs(),
                                m.num_docs
                            ));
                        }
                    }
                }
                Err(e) => shard_errs.push(format!("{name}/{REPOS_FILE}: {e}")),
            }
        }
    }
    if shard_errs.is_empty() {
        add(
            "shards",
            true,
            format!("{} shard(s) verified ({total_docs} docs)", shard_dirs.len()),
        );
    } else {
        add("shards", false, shard_errs.join("; "));
    }

    if manifest_path.exists() {
        let root_ts = dir.join(TOMBSTONES_FILE);
        if root_ts.exists() {
            match fs::read(&root_ts)
                .map_err(Error::from)
                .and_then(|b| decode_tombstones(&b))
            {
                Ok(ts) => {
                    total_tombstones += ts.len();
                    add(
                        "tombstones",
                        true,
                        format!("root tombstones.bin decoded ({} entries)", ts.len()),
                    );
                }
                Err(e) => add("tombstones", false, format!("corrupt root tombstones.bin: {e}")),
            }
        } else {
            add("tombstones", true, format!("{total_tombstones} shard tombstone(s)"));
        }
    }

    let ratio_pct = if total_docs > 0 {
        (total_tombstones as f64 / total_docs as f64) * 100.0
    } else {
        0.0
    };
    if total_docs > 0 && ratio_pct >= 20.0 {
        warnings.push(format!(
            "tombstone ratio is {ratio_pct:.1}% ({total_tombstones}/{total_docs}); run `excellentdb compact`"
        ));
    }
    add(
        "compaction_ratio",
        true,
        format!("tombstones={total_tombstones}/{total_docs} ({ratio_pct:.1}%)"),
    );

    HealthReport {
        ok: all_ok,
        store_type: "archive".to_owned(),
        checks,
        warnings,
    }
}

pub fn run_health(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut as_json) = (None, false);
    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HEALTH_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--json" => as_json = true,
            _ => return Err(super::unknown(a, "health")),
        }
    }

    let dir = super::log_dir(store)?;
    let report = if is_archive_store(&dir) {
        check_archive_dir_health(&dir)
    } else {
        check_log_dir_health(&dir)
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&health_report_to_json(&report))?
        );
    } else {
        println!(
            "Health: {} ({}, store={})",
            if report.ok { "OK" } else { "FAILED" },
            report.store_type,
            dir.display()
        );
        for c in &report.checks {
            println!(
                "  [{}] {}: {}",
                if c.ok { "PASS" } else { "FAIL" },
                c.name,
                c.detail
            );
        }
        for w in &report.warnings {
            println!("  [WARN] {w}");
        }
    }

    if !report.ok {
        process::exit(1);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// export
// ---------------------------------------------------------------------------

pub fn run_export(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut out_file) = (None, None);
    let mut format = String::from("jsonl");
    let (mut project, mut repo, mut author, mut agent) = (None, None, None, None);
    let mut tags: Vec<String> = Vec::new();
    let (mut since_raw, mut until_raw) = (None, None);
    let mut include_superseded = true;

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{EXPORT_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--format" => format = value()?,
            "--project" => project = Some(value()?),
            "--repo" => repo = Some(value()?),
            "--author" => author = Some(value()?),
            "--agent" => agent = Some(value()?),
            "--tag" => tags.push(value()?),
            "--since" => since_raw = Some(value()?),
            "--until" => until_raw = Some(value()?),
            "--exclude-superseded" => include_superseded = false,
            "--out" => out_file = Some(value()?),
            _ => return Err(super::unknown(a, "export")),
        }
    }

    let format_low = format.to_ascii_lowercase();
    if format_low != "jsonl" && format_low != "json" {
        return Err(Error::InvalidInput(format!(
            "unsupported --format {format:?} (expected jsonl or json)"
        )));
    }

    let dir = super::log_dir(store)?;
    let to_stdout = out_file.is_none() || out_file.as_deref() == Some("-");

    if is_archive_store(&dir) {
        let ms = MultiStore::open(&dir)?;
        let mut buf: Vec<u8> = Vec::new();
        let mut docs_exported = 0usize;
        let mut turns_exported = 0u64;
        let mut items: Vec<Value> = Vec::new();
        ms.for_each_live_doc(repo.as_deref(), |id, doc_repo, steps| {
            let steps_json: Vec<Value> = steps
                .into_iter()
                .map(|t| json!({"r": "user", "t": t}))
                .collect();
            turns_exported += steps_json.len() as u64;
            let rec = json!({
                "id": id,
                "repo": doc_repo.unwrap_or(""),
                "steps": steps_json,
            });
            if format_low == "json" {
                items.push(rec);
            } else {
                let mut line = rec.to_string();
                line.push('\n');
                buf.extend_from_slice(line.as_bytes());
            }
            docs_exported += 1;
            Ok(())
        })?;
        if format_low == "json" {
            let s = serde_json::to_string_pretty(&items)?;
            buf.extend_from_slice(s.as_bytes());
            buf.push(b'\n');
        }
        write_export_bytes(out_file.as_deref(), &buf)?;
        if !to_stdout {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "store_type": "archive",
                    "format": format_low,
                    "exported_entries": docs_exported,
                    "exported_turns": turns_exported,
                    "out": out_file,
                })
            );
        }
        return Ok(());
    }

    let now = now_unix_ms();
    let opts = ExportOptions {
        project,
        repo,
        author,
        agent,
        tags,
        since_ms: since_raw
            .as_deref()
            .map(|s| parse_time_ms(s, now))
            .transpose()?,
        until_ms: until_raw
            .as_deref()
            .map(|s| parse_until_ms(s, now))
            .transpose()?,
        include_superseded,
        as_of_ms: Some(now),
    };
    let mut log = LogStore::open(&dir)?;

    if format_low == "jsonl" {
        if to_stdout {
            let stdout = io::stdout();
            let mut w = BufWriter::new(stdout.lock());
            log.export_jsonl(&opts, &mut w)?;
        } else {
            let out_path = PathBuf::from(out_file.as_deref().unwrap());
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let tmp = out_path.with_extension("export.tmp");
            let res = {
                let mut w = BufWriter::new(File::create(&tmp)?);
                log.export_jsonl(&opts, &mut w)?
            };
            fs::rename(&tmp, &out_path)?;
            println!(
                "{}",
                json!({
                    "ok": true,
                    "store_type": "log",
                    "format": "jsonl",
                    "exported_entries": res.exported_entries,
                    "exported_turns": res.exported_turns,
                    "skipped_forgotten": res.skipped_forgotten,
                    "skipped_expired": res.skipped_expired,
                    "skipped_superseded": res.skipped_superseded,
                    "skipped_filtered": res.skipped_filtered,
                    "out": out_path.display().to_string(),
                })
            );
        }
    } else {
        let mut raw = Vec::new();
        let res = log.export_jsonl(&opts, &mut raw)?;
        let items: Vec<Value> = raw
            .split(|&b| b == b'\n')
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_slice::<Value>(l).map_err(Error::from))
            .collect::<Result<_>>()?;
        let mut payload = serde_json::to_vec_pretty(&items)?;
        payload.push(b'\n');
        write_export_bytes(out_file.as_deref(), &payload)?;
        if !to_stdout {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "store_type": "log",
                    "format": "json",
                    "exported_entries": res.exported_entries,
                    "exported_turns": res.exported_turns,
                    "skipped_forgotten": res.skipped_forgotten,
                    "skipped_expired": res.skipped_expired,
                    "skipped_superseded": res.skipped_superseded,
                    "skipped_filtered": res.skipped_filtered,
                    "out": out_file,
                })
            );
        }
    }
    Ok(())
}

fn write_export_bytes(out_file: Option<&str>, data: &[u8]) -> Result<()> {
    match out_file {
        None | Some("-") => {
            let mut out = io::stdout().lock();
            out.write_all(data)?;
            out.flush()?;
        }
        Some(path) => {
            let p = Path::new(path);
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let tmp = p.with_extension("export.tmp");
            fs::write(&tmp, data)?;
            fs::rename(&tmp, p)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// --help --json
// ---------------------------------------------------------------------------

pub fn help_json() -> Value {
    json!({
        "name": "excellentdb",
        "version": env!("CARGO_PKG_VERSION"),
        "codec": active_codec_name(),
        "description": "Compact, lossless database for coding-agent traces with hybrid search, read-only SQL, and signed lifecycle controls.",
        "commands": [
            {"name": "search", "category": "query", "summary": "Search logs or archive stores (kw|vec|hybrid) with rich metadata filters and optional --explain"},
            {"name": "explain", "category": "query", "summary": "Show per-hit score breakdown (BM25/vector), matched terms, filter checks, and supersede provenance"},
            {"name": "sql", "category": "query", "summary": "Run strictly read-only SQL SELECT queries over entries, sessions, or turns"},
            {"name": "sessions", "category": "query", "summary": "List live sessions with project, repo, author, agent, tag, and time-range filters"},
            {"name": "get", "category": "query", "summary": "Retrieve a full trace or session losslessly by ID"},
            {"name": "query", "category": "query", "summary": "Run batch query evaluations with optional metadata/repo filters"},
            {"name": "schema", "category": "inspect", "summary": "Self-describe tables, columns, types, filters, SQL grammar, and MCP tools"},
            {"name": "stats", "category": "inspect", "summary": "Show store statistics for live logs or archive stores (entries, sessions, tombstones, compression, lifecycle chain)"},
            {"name": "health", "category": "inspect", "summary": "Verify lifecycle SHA-256 hash chain, shards, manifest, tombstones, and compaction ratio"},
            {"name": "export", "category": "data", "summary": "Export live traces as JSONL/JSON honoring tombstones, TTL expiry, and redactions"},
            {"name": "import", "category": "data", "summary": "Import Claude Code, Codex, Cursor, Grok, Antigravity, or JSONL traces"},
            {"name": "setup", "category": "everyday", "summary": "Connect Claude Code and Codex MCP servers and import past sessions"},
            {"name": "mcp", "category": "everyday", "summary": "Run local stdio MCP server with --read-only and --project pinning"},
            {"name": "forget", "category": "lifecycle", "summary": "Tombstone and immediately hide entries/sessions from search, get, SQL, export, and MCP"},
            {"name": "redact", "category": "lifecycle", "summary": "Replace a turn or secret pattern with verbatim [REDACTED] immediately"},
            {"name": "supersede", "category": "lifecycle", "summary": "Replace an older trace/session with a newer one while preserving provenance"},
            {"name": "compact", "category": "lifecycle", "summary": "Physically rewrite shards and logs to purge tombstoned/expired/redacted bytes"},
            {"name": "ingest", "category": "archive", "summary": "Build immutable archive store from JSONL traces"}
        ],
        "sql_tables": ["entries", "sessions", "turns"],
        "mcp_tools": {
            "read_only": ["log_search", "log_read", "log_sessions", "log_sql", "log_schema", "log_stats", "log_health"],
            "write": ["log_append", "log_forget", "log_redact", "log_supersede", "log_compact"]
        }
    })
}

// ---------------------------------------------------------------------------
// ASCII table formatter
// ---------------------------------------------------------------------------

fn format_cell(v: &Value, max_w: usize) -> String {
    let raw = match v {
        Value::Null => "-".to_owned(),
        Value::String(s) => s.replace('\n', " "),
        Value::Array(arr) => arr
            .iter()
            .map(|x| x.as_str().map(str::to_owned).unwrap_or_else(|| x.to_string()))
            .collect::<Vec<_>>()
            .join(","),
        other => other.to_string(),
    };
    if raw.chars().count() > max_w {
        let mut cut: String = raw.chars().take(max_w.saturating_sub(1)).collect();
        cut.push('…');
        cut
    } else {
        raw
    }
}

fn print_ascii_table(cols: &[String], rows: &[Vec<Value>], max_col_w: usize) {
    let formatted: Vec<Vec<String>> = rows
        .iter()
        .map(|r| r.iter().map(|v| format_cell(v, max_col_w)).collect())
        .collect();
    let mut widths: Vec<usize> = cols.iter().map(|c| c.chars().count()).collect();
    for r in &formatted {
        for (i, cell) in r.iter().enumerate() {
            if i < widths.len() {
                widths[i] = widths[i].max(cell.chars().count());
            }
        }
    }
    let print_row = |cells: &[String]| {
        let line: Vec<String> = cells
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{:<width$}", c, width = widths[i]))
            .collect();
        println!("{}", line.join("  "));
    };
    print_row(cols);
    let sep: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
    println!("{}", sep.join("  "));
    for r in &formatted {
        print_row(r);
    }
}

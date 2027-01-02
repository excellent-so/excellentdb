// SPDX-License-Identifier: Apache-2.0

//! Lifecycle CLI commands: `forget`, `redact`, `supersede`, and `compact`.
//!
//! Works transparently on live [`LogStore`] directories (`state.json`) and, for `forget` and
//! `compact`, also on sealed immutable archive stores (`meta.bin` or `manifest.json`) via the
//! shard-level `tombstones.bin` sidecar and physical rewrite helpers.

use std::path::Path;

use excellentdb::log::{
    CompactOptions, ForgetOptions, ForgetTarget, LogStore, RedactRequest,
};
use excellentdb::{
    add_tombstones, compact_store, compact_store_in_place, Error, Mode, MultiStore, Query, Result,
    META_FILE,
};
use serde_json::json;

const FORGET_HELP: &str = "\
excellentdb forget: hide forgotten sessions or traces immediately from search, get, and MCP

USAGE:
  excellentdb forget [--store DIR] (--id ID | --session SESSION | --prefix PREFIX | --query TEXT)
                     [--project NAME] [--reason TEXT] [--actor NAME]

OPTIONS:
  --store DIR      Store folder (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --id ID          Forget an exact entry/document ID (e.g. session#2 or trace-id)
  --session NAME   Forget every entry belonging to a session (live log stores)
  --prefix PREFIX  Forget all entries/docs whose ID (or session) starts with PREFIX
  --query TEXT     Forget all live entries/docs matching TEXT
  --project NAME   Limit matching to one project (live log stores)
  --reason TEXT    Optional audit reason recorded in the signed lifecycle journal
  --actor NAME     Actor label recorded in the signed lifecycle journal (default: cli)";

const REDACT_HELP: &str = "\
excellentdb redact: replace a turn or secret pattern with verbatim [REDACTED]

USAGE:
  excellentdb redact [--store DIR] [--id ID | --session SESSION] [--turn N] [--pattern SECRET]
                     [--project NAME] [--reason TEXT] [--actor NAME]

OPTIONS:
  --store DIR      Log folder (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --id ID          Restrict redaction to one entry ID (session#seq)
  --session NAME   Restrict redaction to one session
  --turn N         0-based turn index (within entry if --id is set, else within session)
  --pattern TEXT   Exact secret text to replace verbatim with [REDACTED] (never logged verbatim)
  --project NAME   Limit matching to one project
  --reason TEXT    Optional audit reason
  --actor NAME     Actor label (default: cli)

NOTE: Run `excellentdb compact` afterwards to physically erase redacted bytes from disk.";

const SUPERSEDE_HELP: &str = "\
excellentdb supersede: replace an older entry/session with a newer one while keeping provenance

USAGE:
  excellentdb supersede [--store DIR] --old ID --new ID [--reason TEXT] [--actor NAME]

OPTIONS:
  --store DIR      Log folder (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --old ID         Older entry ID or session ID to supersede (excluded from default search)
  --new ID         Newer replacement entry ID or session ID
  --reason TEXT    Optional reason for superseding
  --actor NAME     Actor label (default: cli)";

const COMPACT_HELP: &str = "\
excellentdb compact: physically purge forgotten/expired entries and redacted bytes from disk

USAGE:
  excellentdb compact [--store DIR] [--ttl-days N] [--project NAME] [--out DIR] [--actor NAME]

OPTIONS:
  --store DIR      Store folder (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --ttl-days N     Also purge entries older than N days during compaction (live log stores)
  --project NAME   Scope --ttl-days sweep to one project (live log stores)
  --out DIR        Write compacted archive store to a separate output directory (archive stores)
  --actor NAME     Actor label recorded in the signed lifecycle journal (default: cli)";

fn is_archive_store(dir: &Path) -> bool {
    !dir.join("state.json").exists()
        && (dir.join("manifest.json").exists() || dir.join(META_FILE).exists())
}

pub fn run_forget(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut id, mut session, mut prefix, mut query) = (None, None, None, None, None);
    let (mut project, mut reason, mut actor) = (None, None, String::from("cli"));

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{FORGET_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--id" => id = Some(value()?),
            "--session" => session = Some(value()?),
            "--prefix" => prefix = Some(value()?),
            "--query" | "--q" => query = Some(value()?),
            "--project" => project = Some(value()?),
            "--reason" => reason = Some(value()?),
            "--actor" => actor = value()?,
            _ => return Err(super::unknown(a, "forget")),
        }
    }

    let targets_set = usize::from(id.is_some())
        + usize::from(session.is_some())
        + usize::from(prefix.is_some())
        + usize::from(query.is_some());
    if targets_set != 1 {
        return Err(Error::InvalidInput(
            "specify exactly one of --id, --session, --prefix, or --query".into(),
        ));
    }

    let dir = super::log_dir(store)?;
    if is_archive_store(&dir) {
        let ms = MultiStore::open(&dir)?;
        let mut matched: Vec<String> = Vec::new();
        if let Some(id_val) = id {
            if ms.get(&id_val)?.is_some() {
                matched.push(id_val);
            }
        } else if let Some(sess_val) = session {
            let pfx = format!("{sess_val}#");
            let total = ms.total_docs() as usize;
            let all_hits = ms.search(&Query::new(&sess_val, Mode::Keyword, total.max(1)))?;
            for h in all_hits {
                if h.id == sess_val || h.id.starts_with(&pfx) {
                    matched.push(h.id);
                }
            }
        } else if let Some(pfx) = prefix {
            // Enumerate matching doc IDs from shard metas directly.
            matched = collect_archive_ids_with_prefix(&dir, &pfx)?;
        } else if let Some(q) = query {
            let total = ms.total_docs() as usize;
            let hits = ms.search(&Query::new(&q, Mode::Keyword, total.max(1)))?;
            matched = hits.into_iter().map(|h| h.id).collect();
        }
        matched.sort_unstable();
        matched.dedup();
        let updated = add_tombstones(&dir, &[], &matched)?;
        let out = json!({
            "ok": true,
            "op": "forget",
            "store_type": "archive",
            "affected_docs": matched.len(),
            "matched_ids": matched,
            "total_tombstones": updated.len(),
        });
        println!("{out}");
        return Ok(());
    }

    let target = if let Some(v) = id {
        ForgetTarget::Id(v)
    } else if let Some(v) = session {
        ForgetTarget::Session(v)
    } else if let Some(v) = prefix {
        ForgetTarget::Prefix(v)
    } else {
        ForgetTarget::Query(query.unwrap())
    };
    let mut log = LogStore::open(&dir)?;
    let res = log.forget(
        target,
        &ForgetOptions {
            project,
            reason,
            actor: Some(actor),
        },
    )?;
    let out = json!({
        "ok": true,
        "op": "forget",
        "store_type": "log",
        "seq": res.seq,
        "at_ms": res.at_ms,
        "sig": res.sig,
        "affected_entries": res.affected_entries,
        "affected_sessions": res.affected_sessions,
        "matched_ids": res.matched_ids,
    });
    println!("{out}");
    Ok(())
}

pub fn run_redact(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut id, mut session, mut turn, mut pattern) = (None, None, None, None, None);
    let (mut project, mut reason, mut actor) = (None, None, String::from("cli"));

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{REDACT_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--id" => id = Some(value()?),
            "--session" => session = Some(value()?),
            "--turn" => {
                let s = value()?;
                turn = Some(
                    s.parse::<usize>()
                        .map_err(|_| Error::InvalidInput(format!("invalid --turn: {s}")))?,
                );
            }
            "--pattern" => pattern = Some(value()?),
            "--project" => project = Some(value()?),
            "--reason" => reason = Some(value()?),
            "--actor" => actor = value()?,
            _ => return Err(super::unknown(a, "redact")),
        }
    }

    let dir = super::log_dir(store)?;
    let mut log = LogStore::open(&dir)?;
    let res = log.redact(&RedactRequest {
        id,
        session,
        turn,
        pattern,
        project,
        reason,
        actor: Some(actor),
    })?;
    let out = json!({
        "ok": true,
        "op": "redact",
        "seq": res.seq,
        "at_ms": res.at_ms,
        "sig": res.sig,
        "affected_entries": res.affected_entries,
        "affected_turns": res.affected_turns,
        "replacements": res.replacements,
        "matched_ids": res.matched_ids,
    });
    println!("{out}");
    Ok(())
}

pub fn run_supersede(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut old_id, mut new_id, mut reason, mut actor) =
        (None, None, None, None, String::from("cli"));

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{SUPERSEDE_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--old" => old_id = Some(value()?),
            "--new" => new_id = Some(value()?),
            "--reason" => reason = Some(value()?),
            "--actor" => actor = value()?,
            _ => return Err(super::unknown(a, "supersede")),
        }
    }

    let old_id = old_id.ok_or_else(|| Error::InvalidInput("--old ID is required".into()))?;
    let new_id = new_id.ok_or_else(|| Error::InvalidInput("--new ID is required".into()))?;
    let dir = super::log_dir(store)?;
    let mut log = LogStore::open(&dir)?;
    let res = log.supersede_with_actor(&old_id, &new_id, reason.as_deref(), &actor, None)?;
    let out = json!({
        "ok": true,
        "op": "supersede",
        "seq": res.seq,
        "at_ms": res.at_ms,
        "sig": res.sig,
        "old_id": res.old_id,
        "new_id": res.new_id,
        "affected_entries": res.affected_entries,
        "superseded_ids": res.superseded_ids,
    });
    println!("{out}");
    Ok(())
}

pub fn run_compact(args: &[String]) -> Result<()> {
    let mut it = args.iter();
    let (mut store, mut ttl_days, mut project, mut out_dir, mut actor) =
        (None, None, None, None, String::from("cli"));

    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")))
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{COMPACT_HELP}");
                return Ok(());
            }
            "--store" => store = Some(value()?),
            "--ttl-days" => {
                let s = value()?;
                ttl_days = Some(
                    s.parse::<u64>()
                        .map_err(|_| Error::InvalidInput(format!("invalid --ttl-days: {s}")))?,
                );
            }
            "--project" => project = Some(value()?),
            "--out" => out_dir = Some(value()?),
            "--actor" => actor = value()?,
            _ => return Err(super::unknown(a, "compact")),
        }
    }

    let dir = super::log_dir(store)?;
    if is_archive_store(&dir) {
        let st = match out_dir {
            Some(dst) => compact_store(&dir, dst)?,
            None => compact_store_in_place(&dir)?,
        };
        let out = json!({
            "ok": true,
            "op": "compact",
            "store_type": "archive",
            "docs_before": st.docs_before,
            "docs_after": st.docs_after,
            "docs_dropped": st.docs_dropped,
            "bytes_before": st.bytes_before,
            "bytes_after": st.bytes_after,
            "bytes_freed": st.bytes_freed,
        });
        println!("{out}");
        return Ok(());
    }

    let mut log = LogStore::open(&dir)?;
    let res = log.compact_with_options(&CompactOptions {
        ttl_days,
        project,
        as_of_ms: None,
        actor: Some(actor),
    })?;
    let out = json!({
        "ok": true,
        "op": "compact",
        "store_type": "log",
        "generation": res.generation,
        "entries_before": res.entries_before,
        "entries_after": res.entries_after,
        "entries_dropped": res.entries_dropped,
        "sessions_dropped": res.sessions_dropped,
        "redactions_materialized": res.redactions_materialized,
        "bytes_before": res.bytes_before,
        "bytes_after": res.bytes_after,
        "bytes_freed": res.bytes_freed,
        "sig": res.sig,
    });
    println!("{out}");
    Ok(())
}

fn collect_archive_ids_with_prefix(dir: &Path, prefix: &str) -> Result<Vec<String>> {
    use excellentdb::{decode_meta, Manifest};
    let mut out = Vec::new();
    let manifest_path = dir.join("manifest.json");
    if manifest_path.exists() {
        let manifest = Manifest::from_json_bytes(&std::fs::read(&manifest_path)?)?;
        for s in &manifest.shards {
            let meta = decode_meta(&std::fs::read(dir.join(&s.name).join(META_FILE))?)?;
            for id in meta.doc_ids {
                if id.starts_with(prefix) {
                    out.push(id);
                }
            }
        }
    } else {
        let meta = decode_meta(&std::fs::read(dir.join(META_FILE))?)?;
        for id in meta.doc_ids {
            if id.starts_with(prefix) {
                out.push(id);
            }
        }
    }
    Ok(out)
}

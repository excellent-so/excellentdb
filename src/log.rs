// SPDX-License-Identifier: Apache-2.0

//! An append-only session log on top of immutable shards, with signed lifecycle records
//! (`forget`, `redact`, `supersede`, `ttl`) and physical compaction (`compact`).
//!
//! [`crate::ingest()`] builds a store once from a finished corpus. [`LogStore`] is for a store that keeps growing:
//! each append is written to a pending JSONL file and synced to disk before it returns, and the next search indexes
//! whatever is pending into a small tail shard. Once the pending file reaches the seal size, its shard is kept for
//! good and a new pending file starts. Every search runs over all shards with corpus-wide statistics.
//!
//! `state.json` is the only commit point. It names the sealed shards, the tail shard, the pending file, and the
//! active lifecycle journal, and is replaced atomically so a crash at any step leaves the previous state readable.
//! One lock file serializes processes, so several agents can share a store.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::format::{
    decode_meta, decode_tombstones, matches_repo_filter, TombstoneSet, DICT_FILE, DOCS_FILE,
    DOCS_IDX_FILE, MANIFEST_FILE, META_FILE, POSTINGS_FILE, ROUTING_FILE, TOMBSTONES_FILE,
    TRIGRAMS_FILE,
};
use crate::ingest::{
    finalize_sharded_from_sidecars, ingest_reader_single_shard, BoilerplateTable, IngestOptions,
    ShardOptions, Step,
};
use crate::query::{Mode, Query};
use crate::shard::MultiStore;
use crate::text::tokenize;

const STATE_FILE: &str = "state.json";
const LOCK_FILE: &str = "lock";
const DEFAULT_LIFECYCLE_FILE: &str = "lifecycle.jsonl";
const FORMAT: &str = "excellentdb-log";
const VERSION: u64 = 1;
const ZERO_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const MS_PER_DAY: u64 = 86_400_000;

/// Replacement marker written verbatim in place of redacted turns or secret spans.
pub const REDACTED_MARKER: &str = "[REDACTED]";

/// Pending bytes at which the tail shard is sealed (default 16 MiB).
pub const DEFAULT_SEAL_BYTES: u64 = 16 * 1024 * 1024;

/// Optional rich metadata attached to a [`LogEntry`] at append/import time.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EntryMeta {
    pub repo: Option<String>,
    pub author: Option<String>,
    pub agent: Option<String>,
    pub tags: Vec<String>,
    /// Optional explicit Unix ms timestamp (defaults to wall clock).
    pub at_ms: Option<u64>,
}

/// One append: some turns of one session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    /// `<session>#<seq>`.
    pub id: String,
    pub session: String,
    pub project: String,
    /// Position of this append in its session, from 1.
    pub seq: u64,
    /// Unix milliseconds when it was appended.
    pub at_ms: u64,
    /// Turns in this append.
    pub turns: u64,
    /// Optional repository identifier (e.g. `org/repo`).
    pub repo: Option<String>,
    /// Optional human author identifier.
    pub author: Option<String>,
    /// Optional coding agent identifier (e.g. `claude`, `codex`, `gemini`).
    pub agent: Option<String>,
    /// Optional normalized tags attached to this entry.
    pub tags: Vec<String>,
}

impl LogEntry {
    /// Effective repository string: explicit `repo` if non-empty, else `project`.
    #[inline]
    pub fn effective_repo(&self) -> &str {
        self.repo
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(self.project.as_str())
    }
}

/// A search result with the entry it came from.
#[derive(Debug, Clone)]
pub struct LogHit {
    pub entry: LogEntry,
    pub score: f32,
    /// Role of the turn the snippet is from.
    pub role: String,
    pub snippet: String,
    /// Replacement ID if this entry (or its session) has been superseded.
    pub superseded_by: Option<String>,
    /// Older IDs superseded by this entry (or its session).
    pub supersedes: Vec<String>,
}

/// Per-session totals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogSession {
    pub session: String,
    pub project: String,
    pub entries: u64,
    pub turns: u64,
    pub first_ms: u64,
    pub last_ms: u64,
    pub superseded_by: Option<String>,
    pub repo: Option<String>,
    pub author: Option<String>,
    pub agent: Option<String>,
    pub tags: Vec<String>,
}

/// Options controlling read-time filtering in [`LogStore::search_with_options`].
#[derive(Debug, Clone, Default)]
pub struct SearchOptions {
    pub project: Option<String>,
    /// Exact or prefix repo filter (`org/repo`, `org/`, `org*`).
    pub repo: Option<String>,
    pub author: Option<String>,
    pub agent: Option<String>,
    /// Every tag in this list must be present on the entry (case-insensitive).
    pub tags: Vec<String>,
    /// Keep entries with `at_ms >= since_ms`.
    pub since_ms: Option<u64>,
    /// Keep entries with `at_ms <= until_ms`.
    pub until_ms: Option<u64>,
    /// Include superseded entries/sessions in search results (default `false`).
    pub include_superseded: bool,
    /// Optional search-time TTL window in days (`entry.at_ms + ttl_days * 86_400_000 <= now_ms` excluded).
    pub ttl_days: Option<u64>,
    /// Include entries expired by stored TTL policies (default `false`).
    pub include_expired: bool,
    /// Optional reference wall-clock timestamp in Unix ms (defaults to system clock).
    pub as_of_ms: Option<u64>,
}

/// Structured filter options for [`LogStore::sessions_with_options`].
#[derive(Debug, Clone, Default)]
pub struct SessionFilter {
    pub project: Option<String>,
    pub repo: Option<String>,
    pub author: Option<String>,
    pub agent: Option<String>,
    pub tags: Vec<String>,
    pub since_ms: Option<u64>,
    pub until_ms: Option<u64>,
    pub as_of_ms: Option<u64>,
}

/// Per-term match count and turn provenance inside an [`ExplainHit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermMatch {
    pub term: String,
    pub tf: usize,
    pub user_tf: usize,
    pub matched_turns: Vec<usize>,
}

/// Filter and recency evaluation summary for an [`ExplainHit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterChecks {
    pub project_match: bool,
    pub repo_match: bool,
    pub author_match: bool,
    pub agent_match: bool,
    pub tags_match: bool,
    pub time_range_match: bool,
    pub age_secs: u64,
}

/// Detailed score breakdown and provenance for a single search hit.
#[derive(Debug, Clone)]
pub struct ExplainHit {
    pub hit: LogHit,
    pub final_score: f32,
    pub bm25_score: Option<f32>,
    pub bm25_rank: Option<usize>,
    pub vector_score: Option<f32>,
    pub vector_rank: Option<usize>,
    pub matched_terms: Vec<TermMatch>,
    pub matched_turn: Option<usize>,
    pub filter_checks: FilterChecks,
    pub provenance: Provenance,
    pub supersede_chain: Vec<String>,
}

/// Full query execution explanation returned by [`LogStore::explain_search`].
#[derive(Debug, Clone)]
pub struct ExplainResult {
    pub query: String,
    pub query_terms: Vec<String>,
    pub mode: Mode,
    pub elapsed_ms: f64,
    pub shards_scanned: usize,
    pub total_entries: usize,
    pub live_entries: usize,
    pub filtered_forgotten: usize,
    pub filtered_expired: usize,
    pub filtered_superseded: usize,
    pub filtered_metadata: usize,
    pub filtered_redacted: usize,
    pub hits: Vec<ExplainHit>,
}

/// Comprehensive operational statistics for a live [`LogStore`].
#[derive(Debug, Clone)]
pub struct LogStats {
    pub entries_total: usize,
    pub entries_live: usize,
    pub sessions_live: usize,
    pub turns_live: u64,
    pub projects: BTreeMap<String, usize>,
    pub agents: BTreeMap<String, usize>,
    pub repos: BTreeMap<String, usize>,
    pub tags: BTreeMap<String, usize>,
    pub tombstones: usize,
    pub redacted_entries: usize,
    pub redaction_ops: usize,
    pub superseded_entries: usize,
    pub expired_entries: usize,
    pub sealed_shards: usize,
    pub has_tail_shard: bool,
    pub shards: usize,
    pub generation: u64,
    pub bytes_on_disk: u64,
    pub pending_bytes: u64,
    pub raw_doc_bytes: u64,
    pub compressed_doc_bytes: u64,
    pub compression_ratio: f64,
    pub lifecycle_records: usize,
    pub lifecycle_valid: bool,
    pub lifecycle_head_sig: String,
}

/// Single integrity check result in a [`HealthReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthCheck {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

/// Structured integrity and compaction health report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthReport {
    pub ok: bool,
    pub store_type: String,
    pub checks: Vec<HealthCheck>,
    pub warnings: Vec<String>,
}

/// Options controlling [`LogStore::export_jsonl`].
#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub project: Option<String>,
    pub repo: Option<String>,
    pub author: Option<String>,
    pub agent: Option<String>,
    pub tags: Vec<String>,
    pub since_ms: Option<u64>,
    pub until_ms: Option<u64>,
    pub include_superseded: bool,
    pub as_of_ms: Option<u64>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            project: None,
            repo: None,
            author: None,
            agent: None,
            tags: Vec::new(),
            since_ms: None,
            until_ms: None,
            include_superseded: true,
            as_of_ms: None,
        }
    }
}

/// Summary returned by [`LogStore::export_jsonl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportResult {
    pub exported_entries: usize,
    pub exported_turns: u64,
    pub skipped_forgotten: usize,
    pub skipped_expired: usize,
    pub skipped_superseded: usize,
    pub skipped_filtered: usize,
}

/// Internal live entry snapshot row used by the read-only SQL engine (`crate::sql`).
#[derive(Debug, Clone)]
pub(crate) struct SqlEntryRow {
    pub entry_idx: usize,
    pub entry: LogEntry,
    pub superseded_by: Option<String>,
    pub supersedes: Vec<String>,
    pub redacted: bool,
}

/// Target selector for [`LogStore::forget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForgetTarget {
    /// Exact entry ID (`session#seq`).
    Id(String),
    /// All entries belonging to a session ID.
    Session(String),
    /// All entries whose entry ID or session ID starts with this prefix.
    Prefix(String),
    /// All live entries matching this search query or literal substring.
    Query(String),
}

/// Options for [`LogStore::forget`].
#[derive(Debug, Clone, Default)]
pub struct ForgetOptions {
    pub project: Option<String>,
    pub reason: Option<String>,
    pub actor: Option<String>,
}

/// Audit summary returned by [`LogStore::forget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgetResult {
    pub seq: u64,
    pub at_ms: u64,
    pub sig: String,
    pub affected_entries: usize,
    pub affected_sessions: usize,
    pub matched_ids: Vec<String>,
}

/// Request passed to [`LogStore::redact`].
#[derive(Debug, Clone, Default)]
pub struct RedactRequest {
    /// Optional exact entry ID (`session#seq`).
    pub id: Option<String>,
    /// Optional session ID.
    pub session: Option<String>,
    /// Optional 0-based turn index (within the entry when `id` is set, else within the session).
    pub turn: Option<usize>,
    /// Optional exact secret pattern replaced verbatim with `[REDACTED]`.
    /// When `None`, `turn` with `id` or `session` is required and the whole turn becomes `[REDACTED]`.
    pub pattern: Option<String>,
    /// Optional project scope guard.
    pub project: Option<String>,
    pub reason: Option<String>,
    pub actor: Option<String>,
}

/// Audit summary returned by [`LogStore::redact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactResult {
    pub seq: u64,
    pub at_ms: u64,
    pub sig: String,
    pub affected_entries: usize,
    pub affected_turns: usize,
    pub replacements: usize,
    pub matched_ids: Vec<String>,
}

/// Audit summary returned by [`LogStore::supersede`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupersedeResult {
    pub seq: u64,
    pub at_ms: u64,
    pub sig: String,
    pub old_id: String,
    pub new_id: String,
    pub affected_entries: usize,
    pub superseded_ids: Vec<String>,
}

/// Provenance and lifecycle status of an entry or session ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance {
    pub id: String,
    pub superseded_by: Option<String>,
    pub superseded_at_ms: Option<u64>,
    pub superseded_reason: Option<String>,
    /// Latest non-superseded replacement ID reached by following the supersede chain.
    pub latest_id: Option<String>,
    /// Older IDs that directly supersede into this ID.
    pub supersedes: Vec<String>,
    pub forgotten: bool,
    pub redacted: bool,
    pub expired: bool,
}

/// Scope for a persistent TTL expiry policy recorded in `lifecycle.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TtlScope {
    Store,
    Project(String),
    Session(String),
    Entry(String),
}

/// Audit summary returned by [`LogStore::set_ttl`] / [`LogStore::set_ttl_ms`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtlResult {
    pub seq: u64,
    pub at_ms: u64,
    pub sig: String,
    pub ttl_days: u64,
    pub ttl_ms: u64,
}

/// Options for [`LogStore::compact_with_options`].
#[derive(Debug, Clone, Default)]
pub struct CompactOptions {
    /// Optional one-off TTL sweep in days during compaction.
    pub ttl_days: Option<u64>,
    /// Optional project scope for the one-off `ttl_days` sweep.
    pub project: Option<String>,
    /// Optional reference clock in Unix ms (defaults to system clock).
    pub as_of_ms: Option<u64>,
    pub actor: Option<String>,
}

/// Audit summary returned by [`LogStore::compact`] and [`LogStore::compact_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactResult {
    pub generation: u64,
    pub entries_before: usize,
    pub entries_after: usize,
    pub entries_dropped: usize,
    pub sessions_dropped: usize,
    pub redactions_materialized: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub bytes_freed: u64,
    pub sig: String,
}

/// Integrity verification result for the signed append-only lifecycle journal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LifecycleAudit {
    pub records: usize,
    pub valid: bool,
    pub head_sig: String,
}

#[derive(Debug, Clone)]
struct RedactSpanOp {
    turn: usize,
    full: bool,
    spans: Vec<(usize, usize)>,
}

#[derive(Debug, Clone)]
struct SupersedeInfo {
    replaced_by: String,
    at_ms: u64,
    reason: Option<String>,
    #[allow(dead_code)]
    seq: u64,
}

#[derive(Debug, Clone)]
struct StoredSupersede {
    old_id: String,
    new_id: String,
    old_ids: Vec<String>,
    reason: Option<String>,
    at_ms: u64,
}

#[derive(Debug, Clone)]
struct StoredTtl {
    scope: TtlScope,
    ttl_ms: u64,
}

#[derive(Debug, Clone, Default)]
struct LifecycleState {
    seq: u64,
    head_sig: String,
    read_bytes: u64,
    forgotten_ids: HashSet<String>,
    redactions_by_entry: HashMap<String, Vec<RedactSpanOp>>,
    superseded_by_entry: HashMap<String, SupersedeInfo>,
    superseded_by_session: HashMap<String, SupersedeInfo>,
    supersedes_map: HashMap<String, Vec<String>>,
    stored_supersedes: Vec<StoredSupersede>,
    store_ttl_ms: Option<u64>,
    project_ttl_ms: HashMap<String, u64>,
    session_ttl_ms: HashMap<String, u64>,
    entry_ttl_ms: HashMap<String, u64>,
}

impl LifecycleState {
    fn reset(&mut self) {
        self.seq = 0;
        self.head_sig.clear();
        self.read_bytes = 0;
        self.forgotten_ids.clear();
        self.redactions_by_entry.clear();
        self.superseded_by_entry.clear();
        self.superseded_by_session.clear();
        self.supersedes_map.clear();
        self.stored_supersedes.clear();
        self.store_ttl_ms = None;
        self.project_ttl_ms.clear();
        self.session_ttl_ms.clear();
        self.entry_ttl_ms.clear();
    }

    fn prev_hash(&self) -> &str {
        if self.head_sig.is_empty() {
            ZERO_HASH
        } else {
            &self.head_sig
        }
    }

    fn has_any_ttl(&self) -> bool {
        self.store_ttl_ms.is_some()
            || !self.project_ttl_ms.is_empty()
            || !self.session_ttl_ms.is_empty()
            || !self.entry_ttl_ms.is_empty()
    }

    fn effective_ttl_ms(&self, entry: &LogEntry, override_ttl_days: Option<u64>) -> Option<u64> {
        let mut best: Option<u64> = None;
        let mut consider = |ms: Option<u64>| {
            if let Some(m) = ms {
                best = Some(match best {
                    Some(cur) => cur.min(m),
                    None => m,
                });
            }
        };
        consider(self.entry_ttl_ms.get(&entry.id).copied());
        consider(self.session_ttl_ms.get(&entry.session).copied());
        consider(self.project_ttl_ms.get(&entry.project).copied());
        consider(self.store_ttl_ms);
        consider(override_ttl_days.map(|d| d.saturating_mul(MS_PER_DAY)));
        best
    }

    fn is_expired(&self, entry: &LogEntry, override_ttl_days: Option<u64>, now_ms: u64) -> bool {
        let Some(ttl_ms) = self.effective_ttl_ms(entry, override_ttl_days) else {
            return false;
        };
        entry.at_ms.saturating_add(ttl_ms) <= now_ms
    }

    fn superseded_info(&self, entry: &LogEntry) -> Option<&SupersedeInfo> {
        self.superseded_by_entry
            .get(&entry.id)
            .or_else(|| self.superseded_by_session.get(&entry.session))
    }

    fn supersedes_for_entry(&self, entry: &LogEntry) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(v) = self.supersedes_map.get(&entry.id) {
            out.extend(v.iter().cloned());
        }
        if let Some(v) = self.supersedes_map.get(&entry.session) {
            for s in v {
                if !out.contains(s) {
                    out.push(s.clone());
                }
            }
        }
        out
    }

    fn apply_record(&mut self, v: &Value) -> Result<()> {
        let bad = || Error::Format("unreadable lifecycle record".into());
        let seq = v["seq"].as_u64().ok_or_else(bad)?;
        let at_ms = v["at_ms"].as_u64().ok_or_else(bad)?;
        let sig = v["sig"].as_str().ok_or_else(bad)?;
        let op = v["op"].as_str().ok_or_else(bad)?;
        let payload = &v["payload"];

        match op {
            "forget" => {
                if let Some(ids) = payload["matched_ids"].as_array() {
                    for id in ids {
                        if let Some(s) = id.as_str() {
                            self.forgotten_ids.insert(s.to_owned());
                        }
                    }
                }
            }
            "redact" => {
                if let Some(targets) = payload["targets"].as_array() {
                    for t in targets {
                        let id = t["id"].as_str().ok_or_else(bad)?;
                        let turn = t["turn"].as_u64().ok_or_else(bad)? as usize;
                        let full = t["full"].as_bool().unwrap_or(false);
                        let mut spans = Vec::new();
                        if let Some(arr) = t["spans"].as_array() {
                            for sp in arr {
                                let a = sp[0].as_u64().ok_or_else(bad)? as usize;
                                let b = sp[1].as_u64().ok_or_else(bad)? as usize;
                                spans.push((a, b));
                            }
                        }
                        self.redactions_by_entry
                            .entry(id.to_owned())
                            .or_default()
                            .push(RedactSpanOp { turn, full, spans });
                    }
                }
            }
            "supersede" => {
                let old_id = payload["old"].as_str().ok_or_else(bad)?.to_owned();
                let new_id = payload["new"].as_str().ok_or_else(bad)?.to_owned();
                let reason = payload["reason"].as_str().map(str::to_owned);
                let mut old_ids = Vec::new();
                if let Some(arr) = payload["old_ids"].as_array() {
                    for x in arr {
                        if let Some(s) = x.as_str() {
                            old_ids.push(s.to_owned());
                        }
                    }
                }
                let info = SupersedeInfo {
                    replaced_by: new_id.clone(),
                    at_ms,
                    reason: reason.clone(),
                    seq,
                };
                for eid in &old_ids {
                    self.superseded_by_entry.insert(eid.clone(), info.clone());
                }
                if !old_id.contains('#') {
                    self.superseded_by_session.insert(old_id.clone(), info);
                }
                let rev = self.supersedes_map.entry(new_id.clone()).or_default();
                if !rev.contains(&old_id) {
                    rev.push(old_id.clone());
                }
                self.stored_supersedes.push(StoredSupersede {
                    old_id,
                    new_id,
                    old_ids,
                    reason,
                    at_ms,
                });
            }
            "ttl" => {
                let scope_type = payload["scope"].as_str().ok_or_else(bad)?;
                let ttl_ms = payload["ttl_ms"].as_u64().ok_or_else(bad)?;
                let target = payload["target"].as_str();
                match scope_type {
                    "store" => {
                        self.store_ttl_ms = if ttl_ms == 0 { None } else { Some(ttl_ms) };
                    }
                    "project" => {
                        let p = target.ok_or_else(bad)?.to_owned();
                        if ttl_ms == 0 {
                            self.project_ttl_ms.remove(&p);
                        } else {
                            self.project_ttl_ms.insert(p, ttl_ms);
                        }
                    }
                    "session" => {
                        let s = target.ok_or_else(bad)?.to_owned();
                        if ttl_ms == 0 {
                            self.session_ttl_ms.remove(&s);
                        } else {
                            self.session_ttl_ms.insert(s, ttl_ms);
                        }
                    }
                    "entry" => {
                        let id = target.ok_or_else(bad)?.to_owned();
                        if ttl_ms == 0 {
                            self.entry_ttl_ms.remove(&id);
                        } else {
                            self.entry_ttl_ms.insert(id, ttl_ms);
                        }
                    }
                    _ => return Err(bad()),
                }
            }
            "compact" => {}
            _ => return Err(bad()),
        }

        self.seq = seq;
        self.head_sig = sig.to_owned();
        Ok(())
    }

    fn active_ttls(&self) -> Vec<StoredTtl> {
        let mut out = Vec::new();
        if let Some(ms) = self.store_ttl_ms {
            out.push(StoredTtl {
                scope: TtlScope::Store,
                ttl_ms: ms,
            });
        }
        let mut projects: Vec<_> = self.project_ttl_ms.iter().collect();
        projects.sort_by_key(|(k, _)| *k);
        for (p, &ms) in projects {
            out.push(StoredTtl {
                scope: TtlScope::Project(p.clone()),
                ttl_ms: ms,
            });
        }
        let mut sessions: Vec<_> = self.session_ttl_ms.iter().collect();
        sessions.sort_by_key(|(k, _)| *k);
        for (s, &ms) in sessions {
            out.push(StoredTtl {
                scope: TtlScope::Session(s.clone()),
                ttl_ms: ms,
            });
        }
        let mut entries: Vec<_> = self.entry_ttl_ms.iter().collect();
        entries.sort_by_key(|(k, _)| *k);
        for (e, &ms) in entries {
            out.push(StoredTtl {
                scope: TtlScope::Entry(e.clone()),
                ttl_ms: ms,
            });
        }
        out
    }

    fn apply_redactions(&self, entry_id: &str, turns: &mut [Step]) {
        let Some(ops) = self.redactions_by_entry.get(entry_id) else {
            return;
        };
        for op in ops {
            let Some(step) = turns.get_mut(op.turn) else {
                continue;
            };
            if op.full {
                step.text = REDACTED_MARKER.to_owned();
            } else {
                for &(start, end) in op.spans.iter().rev() {
                    if start <= end
                        && end <= step.text.len()
                        && step.text.is_char_boundary(start)
                        && step.text.is_char_boundary(end)
                    {
                        step.text.replace_range(start..end, REDACTED_MARKER);
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
struct State {
    next: u64,
    sealed: Vec<String>,
    tail: Option<String>,
    /// Pending bytes the tail shard covers.
    tail_bytes: u64,
    pending: String,
    /// Monotonic compaction generation (0 for uncompacted logs).
    generation: u64,
    /// Minimum entries file number to scan (1 for uncompacted logs).
    min_entries: u64,
    /// Active append-only lifecycle journal filename.
    lifecycle: String,
}

impl State {
    fn shards(&self) -> Vec<String> {
        self.sealed.iter().chain(self.tail.iter()).cloned().collect()
    }

    fn lifecycle_file(&self) -> &str {
        if self.lifecycle.is_empty() {
            DEFAULT_LIFECYCLE_FILE
        } else {
            &self.lifecycle
        }
    }

    fn to_json(&self) -> Value {
        let mut obj = json!({
            "format": FORMAT,
            "version": VERSION,
            "next": self.next,
            "sealed": self.sealed,
            "tail": self.tail,
            "tail_bytes": self.tail_bytes,
            "pending": self.pending,
        });
        if self.generation > 0 {
            obj["generation"] = json!(self.generation);
        }
        if self.min_entries > 1 {
            obj["min_entries"] = json!(self.min_entries);
        }
        if !self.lifecycle.is_empty() && self.lifecycle != DEFAULT_LIFECYCLE_FILE {
            obj["lifecycle"] = json!(self.lifecycle);
        }
        obj
    }

    fn from_json(v: &Value) -> Result<Self> {
        let bad = || Error::Format("state.json is not a readable excellentdb log state".into());
        if v["format"] != FORMAT || v["version"].as_u64() != Some(VERSION) {
            return Err(Error::Format(
                "not an ExcellentDB log, or a newer version of one".into(),
            ));
        }
        Ok(Self {
            next: v["next"].as_u64().ok_or_else(bad)?,
            sealed: v["sealed"]
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|s| s.as_str().map(str::to_owned).ok_or_else(bad))
                .collect::<Result<_>>()?,
            tail: v["tail"].as_str().map(str::to_owned),
            tail_bytes: v["tail_bytes"].as_u64().ok_or_else(bad)?,
            pending: v["pending"].as_str().ok_or_else(bad)?.to_owned(),
            generation: v["generation"].as_u64().unwrap_or(0),
            min_entries: v["min_entries"].as_u64().unwrap_or(1).max(1),
            lifecycle: v["lifecycle"]
                .as_str()
                .unwrap_or(DEFAULT_LIFECYCLE_FILE)
                .to_owned(),
        })
    }
}

/// An append-only, searchable log of agent sessions in one directory.
pub struct LogStore {
    root: PathBuf,
    seal_bytes: u64,
    state: State,
    entries: Vec<LogEntry>,
    /// For each entry, its pending file's number and its line's offset there.
    places: Vec<(u64, u64)>,
    by_id: HashMap<String, usize>,
    by_session: HashMap<String, Vec<usize>>,
    /// Entries files already read (one per pending file ever used) and how far.
    read: HashMap<String, u64>,
    lifecycle: LifecycleState,
    store: Option<(Vec<String>, MultiStore)>,
}

struct Lock(File);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

impl LogStore {
    /// Open the log in `root`, creating it if the directory is new or empty.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(root, DEFAULT_SEAL_BYTES)
    }

    /// [`LogStore::open`] with another seal size.
    pub fn open_with(root: impl AsRef<Path>, seal_bytes: u64) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        if !root.join(STATE_FILE).exists() && root.is_dir() {
            let foreign = fs::read_dir(&root)?
                .filter_map(|e| e.ok())
                .any(|e| {
                    e.file_name() != LOCK_FILE
                        && !e.file_name().to_string_lossy().ends_with(".tmp")
                });
            // Another program may have made the log since the first look; its state file comes before its other files.
            if foreign && !root.join(STATE_FILE).exists() {
                return Err(Error::InvalidInput(format!(
                    "{} has files in it and is not an ExcellentDB log; choose an empty directory",
                    root.display()
                )));
            }
        }
        create_private_dir(&root)?;
        let mut log = Self {
            root,
            seal_bytes: seal_bytes.max(1),
            state: State {
                min_entries: 1,
                lifecycle: DEFAULT_LIFECYCLE_FILE.to_owned(),
                ..State::default()
            },
            entries: Vec::new(),
            places: Vec::new(),
            by_id: HashMap::new(),
            by_session: HashMap::new(),
            read: HashMap::new(),
            lifecycle: LifecycleState::default(),
            store: None,
        };
        let _lock = log.lock()?;
        if !log.root.join(STATE_FILE).exists() {
            log.write_state(State {
                next: 1,
                pending: pending_name(1),
                min_entries: 1,
                lifecycle: DEFAULT_LIFECYCLE_FILE.to_owned(),
                ..State::default()
            })?;
        }
        log.refresh()?;
        Ok(log)
    }

    /// Append turns to a session and sync them to disk. Returns the new entry.
    pub fn append(&mut self, session: &str, project: &str, turns: &[Step]) -> Result<LogEntry> {
        self.append_with_meta(session, project, turns, &EntryMeta::default())
    }

    /// Append turns with optional metadata (`repo`, `author`, `agent`, `tags`, `at_ms`) and sync to disk.
    pub fn append_with_meta(
        &mut self,
        session: &str,
        project: &str,
        turns: &[Step],
        meta: &EntryMeta,
    ) -> Result<LogEntry> {
        let _lock = self.lock()?;
        self.refresh()?;
        let e = self.write_entry(session, project, turns, meta)?;
        self.sync_pending()?;
        self.seal_if_full()?;
        Ok(e)
    }

    /// Bring a session up to `turns`: append only the turns after the ones already logged. Returns `None` when
    /// nothing is new. Fails if the logged turns are not a prefix of `turns`. Call [`LogStore::sync`] after a batch.
    pub fn sync_session(
        &mut self,
        session: &str,
        project: &str,
        turns: &[Step],
    ) -> Result<Option<LogEntry>> {
        self.sync_session_with_meta(session, project, turns, &EntryMeta::default())
    }

    /// [`LogStore::sync_session`] with optional metadata (`repo`, `author`, `agent`, `tags`, `at_ms`).
    pub fn sync_session_with_meta(
        &mut self,
        session: &str,
        project: &str,
        turns: &[Step],
        meta: &EntryMeta,
    ) -> Result<Option<LogEntry>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let have = self.session_turns_locked(session, now_ms())?;
        if have.len() > turns.len() || have != turns[..have.len()] {
            return Err(Error::InvalidInput(format!(
                "session {session} was logged with different turns; log the new version under another session id"
            )));
        }
        if have.len() == turns.len() {
            return Ok(None);
        }
        let e = self.write_entry(session, project, &turns[have.len()..], meta)?;
        self.seal_if_full()?;
        Ok(Some(e))
    }

    /// Sync pending appends to disk.
    pub fn sync(&mut self) -> Result<()> {
        let _lock = self.lock()?;
        self.refresh()?;
        self.sync_pending()
    }

    /// Search every live logged turn, newest appends included. `project` keeps only that project's entries.
    /// Automatically honors tombstones, redactions, superseding, and TTL policies.
    pub fn search(
        &mut self,
        text: &str,
        mode: Mode,
        k: usize,
        project: Option<&str>,
    ) -> Result<Vec<LogHit>> {
        self.search_with_options(
            text,
            mode,
            k,
            &SearchOptions {
                project: project.map(str::to_owned),
                ..SearchOptions::default()
            },
        )
    }

    /// Search with full lifecycle control (`include_superseded`, `ttl_days`, `include_expired`, `as_of_ms`).
    pub fn search_with_options(
        &mut self,
        text: &str,
        mode: Mode,
        k: usize,
        opts: &SearchOptions,
    ) -> Result<Vec<LogHit>> {
        let _lock = self.lock()?;
        self.refresh()?;
        self.index_pending()?;
        if self.entries.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let now = opts.as_of_ms.unwrap_or_else(now_ms);
        self.open_store()?;
        let total = self.entries.len();
        let has_filters = opts.project.is_some()
            || opts.repo.is_some()
            || opts.author.is_some()
            || opts.agent.is_some()
            || !opts.tags.is_empty()
            || opts.since_ms.is_some()
            || opts.until_ms.is_some()
            || !self.lifecycle.forgotten_ids.is_empty()
            || !self.lifecycle.redactions_by_entry.is_empty()
            || (!opts.include_superseded
                && (!self.lifecycle.superseded_by_entry.is_empty()
                    || !self.lifecycle.superseded_by_session.is_empty()))
            || (!opts.include_expired
                && (opts.ttl_days.is_some() || self.lifecycle.has_any_ttl()));

        let mut want = if has_filters {
            (k.saturating_mul(8)).min(total)
        } else {
            k.min(total)
        };
        let store = &self.store.as_ref().expect("opened above").1;
        loop {
            let hits = store.search(&Query::new(text, mode, want))?;
            let exhausted = want >= total;
            let mut out = Vec::with_capacity(k.min(hits.len()));
            for h in &hits {
                let Some(&i) = self.by_id.get(&h.id) else {
                    continue;
                };
                let entry = &self.entries[i];
                if self.lifecycle.forgotten_ids.contains(&entry.id) {
                    continue;
                }
                if !entry_matches_search_filters(entry, opts) {
                    continue;
                }
                if !opts.include_superseded && self.lifecycle.superseded_info(entry).is_some() {
                    continue;
                }
                if !opts.include_expired
                    && self.lifecycle.is_expired(entry, opts.ttl_days, now)
                {
                    continue;
                }
                let Some(raw_doc) = store.get(&entry.id)? else {
                    continue;
                };
                let raw_turns = decode(&raw_doc)?;
                let turns = if self.lifecycle.redactions_by_entry.contains_key(&entry.id) {
                    let mut clean = raw_turns.clone();
                    self.lifecycle.apply_redactions(&entry.id, &mut clean);
                    if !redacted_turns_still_match(text, &raw_turns, &clean) {
                        continue;
                    }
                    clean
                } else {
                    raw_turns
                };
                let (role, snippet) = snippet(&turns, text);
                let superseded_by = self
                    .lifecycle
                    .superseded_info(entry)
                    .map(|s| s.replaced_by.clone());
                let supersedes = self.lifecycle.supersedes_for_entry(entry);
                out.push(LogHit {
                    entry: entry.clone(),
                    score: h.score,
                    role,
                    snippet,
                    superseded_by,
                    supersedes,
                });
                if out.len() >= k {
                    return Ok(out);
                }
            }
            if exhausted {
                return Ok(out);
            }
            want = want.saturating_mul(4).min(total);
        }
    }

    /// Execute a search and return full per-hit score breakdowns, term frequencies, filter checks,
    /// shard count, timing, and verbatim supersede provenance chains.
    pub fn explain_search(
        &mut self,
        text: &str,
        mode: Mode,
        k: usize,
        opts: &SearchOptions,
    ) -> Result<ExplainResult> {
        let t0 = Instant::now();
        let _lock = self.lock()?;
        self.refresh()?;
        self.index_pending()?;
        let now = opts.as_of_ms.unwrap_or_else(now_ms);
        let query_terms = unique_query_terms(text);
        let total_entries = self.entries.len();
        let live_entries = self
            .entries
            .iter()
            .filter(|e| {
                !self.lifecycle.forgotten_ids.contains(&e.id)
                    && !self.lifecycle.is_expired(e, opts.ttl_days, now)
            })
            .count();
        if total_entries == 0 || k == 0 {
            return Ok(ExplainResult {
                query: text.to_owned(),
                query_terms,
                mode,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                shards_scanned: 0,
                total_entries,
                live_entries,
                filtered_forgotten: 0,
                filtered_expired: 0,
                filtered_superseded: 0,
                filtered_metadata: 0,
                filtered_redacted: 0,
                hits: Vec::new(),
            });
        }

        self.open_store()?;
        let shards_scanned = self.state.shards().len();
        let store = &self.store.as_ref().expect("opened above").1;

        // Precompute auxiliary leg scores for hybrid breakdown (only invoked in explain mode).
        let diag_k = (k.saturating_mul(16)).max(100).min(total_entries);
        let mut kw_leg: HashMap<String, (f32, usize)> = HashMap::new();
        let mut vec_leg: HashMap<String, (f32, usize)> = HashMap::new();
        if mode == Mode::Hybrid {
            for (rank, h) in store.search(&Query::new(text, Mode::Keyword, diag_k))?.into_iter().enumerate() {
                kw_leg.insert(h.id, (h.score, rank + 1));
            }
            for (rank, h) in store.search(&Query::new(text, Mode::Vector, diag_k))?.into_iter().enumerate() {
                vec_leg.insert(h.id, (h.score, rank + 1));
            }
        }

        let mut want = (k.saturating_mul(8)).max(32).min(total_entries);
        let mut filtered_forgotten: usize;
        let mut filtered_expired: usize;
        let mut filtered_superseded: usize;
        let mut filtered_metadata: usize;
        let mut filtered_redacted: usize;
        let mut collected: Vec<(LogHit, Vec<Step>, Option<usize>, Option<f32>, Option<usize>, Option<f32>, Option<usize>)> =
            Vec::new();

        loop {
            let hits = store.search(&Query::new(text, mode, want))?;
            let exhausted = want >= total_entries;
            filtered_forgotten = 0;
            filtered_expired = 0;
            filtered_superseded = 0;
            filtered_metadata = 0;
            filtered_redacted = 0;
            collected.clear();

            for (raw_rank, h) in hits.iter().enumerate() {
                let Some(&i) = self.by_id.get(&h.id) else {
                    continue;
                };
                let entry = &self.entries[i];
                if self.lifecycle.forgotten_ids.contains(&entry.id) {
                    filtered_forgotten += 1;
                    continue;
                }
                if !opts.include_expired && self.lifecycle.is_expired(entry, opts.ttl_days, now) {
                    filtered_expired += 1;
                    continue;
                }
                if !opts.include_superseded && self.lifecycle.superseded_info(entry).is_some() {
                    filtered_superseded += 1;
                    continue;
                }
                if !entry_matches_search_filters(entry, opts) {
                    filtered_metadata += 1;
                    continue;
                }
                let Some(raw_doc) = store.get(&entry.id)? else {
                    continue;
                };
                let raw_turns = decode(&raw_doc)?;
                let turns = if self.lifecycle.redactions_by_entry.contains_key(&entry.id) {
                    let mut clean = raw_turns.clone();
                    self.lifecycle.apply_redactions(&entry.id, &mut clean);
                    if !redacted_turns_still_match(text, &raw_turns, &clean) {
                        filtered_redacted += 1;
                        continue;
                    }
                    clean
                } else {
                    raw_turns
                };
                let (matched_turn, role, snip) = snippet_with_turn(&turns, text);
                let superseded_by = self
                    .lifecycle
                    .superseded_info(entry)
                    .map(|s| s.replaced_by.clone());
                let supersedes = self.lifecycle.supersedes_for_entry(entry);
                let (bm25_score, bm25_rank, vector_score, vector_rank) = match mode {
                    Mode::Keyword => (Some(h.score), Some(raw_rank + 1), None, None),
                    Mode::Vector => (None, None, Some(h.score), Some(raw_rank + 1)),
                    Mode::Hybrid => {
                        let kw = kw_leg.get(&entry.id).copied();
                        let vc = vec_leg.get(&entry.id).copied();
                        (
                            kw.map(|x| x.0),
                            kw.map(|x| x.1),
                            vc.map(|x| x.0),
                            vc.map(|x| x.1),
                        )
                    }
                };
                let log_hit = LogHit {
                    entry: entry.clone(),
                    score: h.score,
                    role,
                    snippet: snip,
                    superseded_by,
                    supersedes,
                };
                collected.push((
                    log_hit,
                    turns,
                    matched_turn,
                    bm25_score,
                    bm25_rank,
                    vector_score,
                    vector_rank,
                ));
                if collected.len() >= k {
                    break;
                }
            }
            if collected.len() >= k || exhausted {
                break;
            }
            want = want.saturating_mul(4).min(total_entries);
        }

        let mut explain_hits = Vec::with_capacity(collected.len());
        for (hit, turns, matched_turn, bm25_score, bm25_rank, vector_score, vector_rank) in collected {
            let matched_terms = compute_term_matches(&turns, &query_terms);
            let provenance = self.provenance_locked(&hit.entry.id, now);
            let supersede_chain = self.supersede_chain_locked(&hit.entry.id);
            let filter_checks = FilterChecks {
                project_match: opts
                    .project
                    .as_deref()
                    .is_none_or(|p| hit.entry.project == p),
                repo_match: opts
                    .repo
                    .as_deref()
                    .is_none_or(|r| matches_repo_filter(hit.entry.effective_repo(), r)),
                author_match: opts.author.as_deref().is_none_or(|a| {
                    hit.entry
                        .author
                        .as_deref()
                        .is_some_and(|x| x.eq_ignore_ascii_case(a))
                }),
                agent_match: opts.agent.as_deref().is_none_or(|a| {
                    hit.entry
                        .agent
                        .as_deref()
                        .is_some_and(|x| x.eq_ignore_ascii_case(a))
                }),
                tags_match: opts.tags.iter().all(|want_tag| {
                    hit.entry
                        .tags
                        .iter()
                        .any(|t| t.eq_ignore_ascii_case(want_tag))
                }),
                time_range_match: opts.since_ms.is_none_or(|s| hit.entry.at_ms >= s)
                    && opts.until_ms.is_none_or(|u| hit.entry.at_ms <= u),
                age_secs: now.saturating_sub(hit.entry.at_ms) / 1000,
            };
            let final_score = hit.score;
            explain_hits.push(ExplainHit {
                hit,
                final_score,
                bm25_score,
                bm25_rank,
                vector_score,
                vector_rank,
                matched_terms,
                matched_turn,
                filter_checks,
                provenance,
                supersede_chain,
            });
        }

        Ok(ExplainResult {
            query: text.to_owned(),
            query_terms,
            mode,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            shards_scanned,
            total_entries,
            live_entries,
            filtered_forgotten,
            filtered_expired,
            filtered_superseded,
            filtered_metadata,
            filtered_redacted,
            hits: explain_hits,
        })
    }

    /// The entry with this id and its turns (with any active redactions applied).
    /// Returns `None` if the entry does not exist, has been forgotten, or is expired.
    pub fn get(&mut self, id: &str) -> Result<Option<(LogEntry, Vec<Step>)>> {
        self.get_as_of(id, now_ms())
    }

    /// Same as [`LogStore::get`] evaluated against an explicit timestamp `as_of_ms`.
    pub fn get_as_of(&mut self, id: &str, as_of_ms: u64) -> Result<Option<(LogEntry, Vec<Step>)>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let Some(&i) = self.by_id.get(id) else {
            return Ok(None);
        };
        let entry = self.entries[i].clone();
        if self.lifecycle.forgotten_ids.contains(&entry.id)
            || self.lifecycle.is_expired(&entry, None, as_of_ms)
        {
            return Ok(None);
        }
        let turns = self.read_turns_redacted_locked(&[i])?;
        Ok(Some((entry, turns)))
    }

    /// Every live turn of a session, in order (skipping forgotten/expired entries, with redactions applied).
    pub fn session_turns(&mut self, session: &str) -> Result<Vec<Step>> {
        let _lock = self.lock()?;
        self.refresh()?;
        self.session_turns_locked(session, now_ms())
    }

    /// Project name for a live session, if any live entries remain for it.
    pub fn session_project(&mut self, session: &str) -> Result<Option<String>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let now = now_ms();
        Ok(self.by_session.get(session).and_then(|ix| {
            ix.iter()
                .map(|&i| &self.entries[i])
                .find(|e| {
                    !self.lifecycle.forgotten_ids.contains(&e.id)
                        && !self.lifecycle.is_expired(e, None, now)
                })
                .map(|e| e.project.clone())
        }))
    }

    /// Live sessions, most recently appended first (excluding sessions whose entries are all forgotten/expired).
    pub fn sessions(&mut self, project: Option<&str>) -> Result<Vec<LogSession>> {
        self.sessions_with_options(&SessionFilter {
            project: project.map(str::to_owned),
            ..SessionFilter::default()
        })
    }

    /// Live sessions filtered by project, repo, author, agent, tags, and time window (`since_ms`/`until_ms`).
    pub fn sessions_with_options(&mut self, filter: &SessionFilter) -> Result<Vec<LogSession>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let now = filter.as_of_ms.unwrap_or_else(now_ms);
        let mut out: Vec<LogSession> = self
            .by_session
            .iter()
            .filter_map(|(session, ix)| {
                let live: Vec<&LogEntry> = ix
                    .iter()
                    .map(|&i| &self.entries[i])
                    .filter(|e| {
                        !self.lifecycle.forgotten_ids.contains(&e.id)
                            && !self.lifecycle.is_expired(e, None, now)
                    })
                    .collect();
                let first = *live.first()?;
                if filter.project.as_deref().is_some_and(|p| first.project != p) {
                    return None;
                }
                let last = *live.last()?;
                let repo = live
                    .iter()
                    .rev()
                    .find_map(|e| e.repo.as_deref().filter(|s| !s.is_empty()))
                    .map(str::to_owned);
                let author = live
                    .iter()
                    .rev()
                    .find_map(|e| e.author.as_deref().filter(|s| !s.is_empty()))
                    .map(str::to_owned);
                let agent = live
                    .iter()
                    .rev()
                    .find_map(|e| e.agent.as_deref().filter(|s| !s.is_empty()))
                    .map(str::to_owned);
                let mut tag_set: BTreeSet<String> = BTreeSet::new();
                for e in &live {
                    for t in &e.tags {
                        tag_set.insert(t.clone());
                    }
                }
                let tags: Vec<String> = tag_set.into_iter().collect();

                if let Some(ref rf) = filter.repo {
                    let eff = repo.as_deref().unwrap_or(first.project.as_str());
                    if !matches_repo_filter(eff, rf) {
                        return None;
                    }
                }
                if let Some(ref af) = filter.author {
                    if !author.as_deref().is_some_and(|a| a.eq_ignore_ascii_case(af)) {
                        return None;
                    }
                }
                if let Some(ref agf) = filter.agent {
                    if !agent.as_deref().is_some_and(|a| a.eq_ignore_ascii_case(agf)) {
                        return None;
                    }
                }
                if !filter.tags.is_empty()
                    && !filter
                        .tags
                        .iter()
                        .all(|want| tags.iter().any(|t| t.eq_ignore_ascii_case(want)))
                {
                    return None;
                }
                if filter.since_ms.is_some_and(|s| last.at_ms < s) {
                    return None;
                }
                if filter.until_ms.is_some_and(|u| first.at_ms > u) {
                    return None;
                }

                let superseded_by = self
                    .lifecycle
                    .superseded_by_session
                    .get(session)
                    .map(|s| s.replaced_by.clone())
                    .or_else(|| {
                        if live
                            .iter()
                            .all(|e| self.lifecycle.superseded_by_entry.contains_key(&e.id))
                        {
                            self.lifecycle
                                .superseded_by_entry
                                .get(&last.id)
                                .map(|s| s.replaced_by.clone())
                        } else {
                            None
                        }
                    });
                Some(LogSession {
                    session: session.clone(),
                    project: first.project.clone(),
                    entries: live.len() as u64,
                    turns: live.iter().map(|e| e.turns).sum(),
                    first_ms: first.at_ms,
                    last_ms: last.at_ms,
                    superseded_by,
                    repo,
                    author,
                    agent,
                    tags,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            b.last_ms
                .cmp(&a.last_ms)
                .then_with(|| a.session.cmp(&b.session))
        });
        Ok(out)
    }

    /// Collect comprehensive operational statistics for this [`LogStore`].
    /// When `project` is `Some(p)`, counts are strictly scoped to project `p`.
    pub fn stats(&mut self, project: Option<&str>) -> Result<LogStats> {
        let _lock = self.lock()?;
        self.refresh()?;
        let now = now_ms();

        let mut entries_total = 0usize;
        let mut entries_live = 0usize;
        let mut turns_live = 0u64;
        let mut sessions_set: HashSet<&str> = HashSet::new();
        let mut projects: BTreeMap<String, usize> = BTreeMap::new();
        let mut agents: BTreeMap<String, usize> = BTreeMap::new();
        let mut repos: BTreeMap<String, usize> = BTreeMap::new();
        let mut tags: BTreeMap<String, usize> = BTreeMap::new();
        let mut tombstones = 0usize;
        let mut redacted_entries = 0usize;
        let mut redaction_ops = 0usize;
        let mut superseded_entries = 0usize;
        let mut expired_entries = 0usize;

        for e in &self.entries {
            if project.is_some_and(|p| e.project != p) {
                continue;
            }
            entries_total += 1;
            if self.lifecycle.forgotten_ids.contains(&e.id) {
                tombstones += 1;
                continue;
            }
            if self.lifecycle.is_expired(e, None, now) {
                expired_entries += 1;
                continue;
            }
            entries_live += 1;
            turns_live += e.turns;
            sessions_set.insert(&e.session);
            *projects.entry(e.project.clone()).or_insert(0) += 1;
            if let Some(ref ag) = e.agent {
                if !ag.is_empty() {
                    *agents.entry(ag.clone()).or_insert(0) += 1;
                }
            }
            if let Some(ref rp) = e.repo {
                if !rp.is_empty() {
                    *repos.entry(rp.clone()).or_insert(0) += 1;
                }
            }
            for t in &e.tags {
                *tags.entry(t.clone()).or_insert(0) += 1;
            }
            if let Some(ops) = self.lifecycle.redactions_by_entry.get(&e.id) {
                if !ops.is_empty() {
                    redacted_entries += 1;
                    redaction_ops += ops.len();
                }
            }
            if self.lifecycle.superseded_info(e).is_some() {
                superseded_entries += 1;
            }
        }
        let sessions_live = sessions_set.len();
        drop(sessions_set);

        let audit = verify_lifecycle_file(&self.root.join(self.state.lifecycle_file()));
        let bytes_on_disk = if project.is_none() {
            dir_bytes(&self.root)?
        } else {
            0
        };
        let pending_bytes = if project.is_none() {
            fs::metadata(self.root.join(&self.state.pending)).map_or(0, |m| m.len())
        } else {
            0
        };

        let mut raw_doc_bytes = 0u64;
        let mut compressed_doc_bytes = 0u64;
        if project.is_none() && !self.state.shards().is_empty() && self.manifest_matches() {
            if self.open_store().is_ok() {
                if let Some((_, ref ms)) = self.store {
                    if let Ok((r, c)) = ms.raw_doc_bytes() {
                        raw_doc_bytes = r;
                        compressed_doc_bytes = c;
                    }
                }
            }
        }
        if raw_doc_bytes == 0 && pending_bytes > 0 {
            raw_doc_bytes = pending_bytes;
            compressed_doc_bytes = pending_bytes;
        }
        let compression_ratio = if compressed_doc_bytes > 0 {
            raw_doc_bytes as f64 / compressed_doc_bytes as f64
        } else {
            1.0
        };

        let sealed_shards = self.state.sealed.len();
        let has_tail_shard = self.state.tail.is_some();
        Ok(LogStats {
            entries_total,
            entries_live,
            sessions_live,
            turns_live,
            projects,
            agents,
            repos,
            tags,
            tombstones,
            redacted_entries,
            redaction_ops,
            superseded_entries,
            expired_entries,
            sealed_shards,
            has_tail_shard,
            shards: sealed_shards + usize::from(has_tail_shard),
            generation: self.state.generation,
            bytes_on_disk,
            pending_bytes,
            raw_doc_bytes,
            compressed_doc_bytes,
            compression_ratio,
            lifecycle_records: audit.records,
            lifecycle_valid: audit.valid,
            lifecycle_head_sig: audit.head_sig,
        })
    }

    /// Run full integrity verification (lifecycle SHA-256 chain, shards, manifest, tombstones, compaction ratio).
    pub fn health(&mut self) -> Result<HealthReport> {
        let _lock = self.lock()?;
        Ok(check_log_dir_health(&self.root))
    }

    /// Export live entries as JSONL, strictly honoring tombstones, TTL expiry, and redactions
    /// so forgotten or redacted secrets can never leak into exported output.
    pub fn export_jsonl(
        &mut self,
        opts: &ExportOptions,
        writer: &mut dyn Write,
    ) -> Result<ExportResult> {
        let _lock = self.lock()?;
        self.refresh()?;
        let now = opts.as_of_ms.unwrap_or_else(now_ms);
        let search_filter = SearchOptions {
            project: opts.project.clone(),
            repo: opts.repo.clone(),
            author: opts.author.clone(),
            agent: opts.agent.clone(),
            tags: opts.tags.clone(),
            since_ms: opts.since_ms,
            until_ms: opts.until_ms,
            include_superseded: opts.include_superseded,
            ..SearchOptions::default()
        };

        let mut exported_entries = 0usize;
        let mut exported_turns = 0u64;
        let mut skipped_forgotten = 0usize;
        let mut skipped_expired = 0usize;
        let mut skipped_superseded = 0usize;
        let mut skipped_filtered = 0usize;

        for i in 0..self.entries.len() {
            let entry = self.entries[i].clone();
            if self.lifecycle.forgotten_ids.contains(&entry.id) {
                skipped_forgotten += 1;
                continue;
            }
            if self.lifecycle.is_expired(&entry, None, now) {
                skipped_expired += 1;
                continue;
            }
            let sup_by = self
                .lifecycle
                .superseded_info(&entry)
                .map(|s| s.replaced_by.clone());
            if !opts.include_superseded && sup_by.is_some() {
                skipped_superseded += 1;
                continue;
            }
            if !entry_matches_search_filters(&entry, &search_filter) {
                skipped_filtered += 1;
                continue;
            }
            let turns = self.read_turns_redacted_locked(&[i])?;
            let steps: Vec<Value> = turns
                .iter()
                .map(|t| json!({"r": t.role, "t": t.text}))
                .collect();
            let mut rec = json!({
                "id": entry.id,
                "session": entry.session,
                "project": entry.project,
                "repo": entry.effective_repo(),
                "seq": entry.seq,
                "at_ms": entry.at_ms,
                "logged_at": format_iso_ms(entry.at_ms),
                "steps": steps,
            });
            if let Some(ref author) = entry.author {
                rec["author"] = json!(author);
            }
            if let Some(ref agent) = entry.agent {
                rec["agent"] = json!(agent);
            }
            if !entry.tags.is_empty() {
                rec["tags"] = json!(entry.tags);
            }
            if let Some(ref sb) = sup_by {
                rec["superseded_by"] = json!(sb);
            }
            let mut line = rec.to_string();
            line.push('\n');
            writer.write_all(line.as_bytes())?;
            exported_entries += 1;
            exported_turns += turns.len() as u64;
        }
        writer.flush()?;
        Ok(ExportResult {
            exported_entries,
            exported_turns,
            skipped_forgotten,
            skipped_expired,
            skipped_superseded,
            skipped_filtered,
        })
    }

    /// Snapshot live (non-forgotten, non-expired) entries for read-only SQL queries.
    pub(crate) fn snapshot_live_entries(
        &mut self,
        project: Option<&str>,
        as_of_ms: u64,
        ttl_days: Option<u64>,
        include_superseded: bool,
    ) -> Result<Vec<SqlEntryRow>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let mut rows = Vec::with_capacity(self.entries.len());
        for (i, e) in self.entries.iter().enumerate() {
            if project.is_some_and(|p| e.project != p) {
                continue;
            }
            if self.lifecycle.forgotten_ids.contains(&e.id) {
                continue;
            }
            if self.lifecycle.is_expired(e, ttl_days, as_of_ms) {
                continue;
            }
            let superseded_by = self
                .lifecycle
                .superseded_info(e)
                .map(|s| s.replaced_by.clone());
            if !include_superseded && superseded_by.is_some() {
                continue;
            }
            let supersedes = self.lifecycle.supersedes_for_entry(e);
            let redacted = self.lifecycle.redactions_by_entry.contains_key(&e.id);
            rows.push(SqlEntryRow {
                entry_idx: i,
                entry: e.clone(),
                superseded_by,
                supersedes,
                redacted,
            });
        }
        Ok(rows)
    }

    /// Read one entry's post-redaction turns (for lazy `turns` table scans in SQL).
    pub(crate) fn read_entry_turns_redacted(&mut self, entry_idx: usize) -> Result<Vec<Step>> {
        let _lock = self.lock()?;
        self.read_turns_redacted_locked(&[entry_idx])
    }

    /// Execute a strictly read-only SQL query directly against this `LogStore`.
    pub fn sql(
        &mut self,
        query: &str,
        opts: &crate::sql::SqlOptions,
    ) -> Result<crate::sql::SqlResult> {
        crate::sql::execute_sql(self, query, opts)
    }

    /// Number of live (non-forgotten, non-expired) entries, and bytes on disk.
    pub fn size(&mut self) -> Result<(usize, u64)> {
        let _lock = self.lock()?;
        self.refresh()?;
        let now = now_ms();
        let live = self
            .entries
            .iter()
            .filter(|e| {
                !self.lifecycle.forgotten_ids.contains(&e.id)
                    && !self.lifecycle.is_expired(e, None, now)
            })
            .count();
        Ok((live, dir_bytes(&self.root)?))
    }

    /// Append a signed tombstone record hiding matching entries immediately across search, get, and MCP.
    pub fn forget(
        &mut self,
        target: ForgetTarget,
        opts: &ForgetOptions,
    ) -> Result<ForgetResult> {
        let _lock = self.lock()?;
        self.refresh()?;
        let (target_type, target_str, matched_indices) = match &target {
            ForgetTarget::Id(id) => {
                let mut v = Vec::new();
                if let Some(&i) = self.by_id.get(id.as_str()) {
                    let e = &self.entries[i];
                    if !self.lifecycle.forgotten_ids.contains(&e.id)
                        && opts.project.as_deref().is_none_or(|p| e.project == p)
                    {
                        v.push(i);
                    }
                }
                ("id", id.clone(), v)
            }
            ForgetTarget::Session(session) => {
                let mut v = Vec::new();
                if let Some(ix) = self.by_session.get(session.as_str()) {
                    for &i in ix {
                        let e = &self.entries[i];
                        if !self.lifecycle.forgotten_ids.contains(&e.id)
                            && opts.project.as_deref().is_none_or(|p| e.project == p)
                        {
                            v.push(i);
                        }
                    }
                }
                ("session", session.clone(), v)
            }
            ForgetTarget::Prefix(prefix) => {
                if prefix.is_empty() {
                    return Err(Error::InvalidInput("forget prefix cannot be empty".into()));
                }
                let mut v = Vec::new();
                for (i, e) in self.entries.iter().enumerate() {
                    if !self.lifecycle.forgotten_ids.contains(&e.id)
                        && opts.project.as_deref().is_none_or(|p| e.project == p)
                        && (e.id.starts_with(prefix.as_str())
                            || e.session.starts_with(prefix.as_str()))
                    {
                        v.push(i);
                    }
                }
                ("prefix", prefix.clone(), v)
            }
            ForgetTarget::Query(q) => {
                let q_trim = q.trim();
                if q_trim.is_empty() {
                    return Err(Error::InvalidInput("forget query cannot be empty".into()));
                }
                let mut matched_set: BTreeSet<usize> = BTreeSet::new();
                // 1. Indexed keyword search if store has entries.
                if !self.entries.is_empty() {
                    self.index_pending()?;
                    self.open_store()?;
                    let store = &self.store.as_ref().expect("opened above").1;
                    let hits =
                        store.search(&Query::new(q_trim, Mode::Keyword, self.entries.len()))?;
                    for h in hits {
                        if let Some(&i) = self.by_id.get(&h.id) {
                            let e = &self.entries[i];
                            if !self.lifecycle.forgotten_ids.contains(&e.id)
                                && opts.project.as_deref().is_none_or(|p| e.project == p)
                            {
                                matched_set.insert(i);
                            }
                        }
                    }
                }
                // 2. Also scan live redacted turns for literal case-insensitive substring match
                //    so punctuation/non-tokenized needles are never missed.
                let q_low = q_trim.to_lowercase();
                let candidate_ix: Vec<usize> = (0..self.entries.len())
                    .filter(|&i| {
                        !matched_set.contains(&i)
                            && !self.lifecycle.forgotten_ids.contains(&self.entries[i].id)
                            && opts
                                .project
                                .as_deref()
                                .is_none_or(|p| self.entries[i].project == p)
                    })
                    .collect();
                for i in candidate_ix {
                    let turns = self.read_turns_redacted_locked(&[i])?;
                    if turns.iter().any(|t| t.text.to_lowercase().contains(&q_low)) {
                        matched_set.insert(i);
                    }
                }
                ("query", q_trim.to_owned(), matched_set.into_iter().collect())
            }
        };

        let matched_ids: Vec<String> = matched_indices
            .iter()
            .map(|&i| self.entries[i].id.clone())
            .collect();
        let affected_sessions: HashSet<&str> = matched_indices
            .iter()
            .map(|&i| self.entries[i].session.as_str())
            .collect();
        let affected_sessions_count = affected_sessions.len();
        let affected_entries = matched_ids.len();

        // Hash query targets so a secret searched in `forget --query` is never written verbatim to lifecycle.jsonl.
        let recorded_target = if target_type == "query" {
            format!("sha256:{}", sha256_hex(target_str.as_bytes()))
        } else {
            target_str
        };

        let payload = json!({
            "target_type": target_type,
            "target": recorded_target,
            "matched_ids": matched_ids,
            "reason": opts.reason,
        });
        let actor = opts.actor.as_deref().unwrap_or("api");
        let (seq, at_ms, sig) = self.append_lifecycle_record("forget", actor, payload)?;
        self.sync_root_tombstones_locked()?;

        Ok(ForgetResult {
            seq,
            at_ms,
            sig,
            affected_entries,
            affected_sessions: affected_sessions_count,
            matched_ids,
        })
    }

    /// Append a signed redaction record replacing a turn or exact secret pattern with verbatim `[REDACTED]`.
    /// Never writes the raw secret pattern plaintext into `lifecycle.jsonl`.
    pub fn redact(&mut self, req: &RedactRequest) -> Result<RedactResult> {
        let _lock = self.lock()?;
        self.refresh()?;

        if let Some(ref pat) = req.pattern {
            if pat.is_empty() {
                return Err(Error::InvalidInput("redact pattern cannot be empty".into()));
            }
        } else if req.turn.is_none() || (req.id.is_none() && req.session.is_none()) {
            return Err(Error::InvalidInput(
                "redact requires --pattern SECRET, or --turn N with --id or --session".into(),
            ));
        }
        if req.id.is_some() && req.session.is_some() {
            return Err(Error::InvalidInput(
                "specify either id or session for redact, not both".into(),
            ));
        }

        // Resolve (entry_idx, Option<local_turn_idx>) candidates.
        let mut candidates: Vec<(usize, Option<usize>)> = Vec::new();
        if let Some(ref id) = req.id {
            let Some(&i) = self.by_id.get(id.as_str()) else {
                return Err(Error::NotFound(id.clone()));
            };
            let e = &self.entries[i];
            if self.lifecycle.forgotten_ids.contains(&e.id)
                || req.project.as_deref().is_some_and(|p| e.project != p)
            {
                return Err(Error::NotFound(id.clone()));
            }
            if let Some(t) = req.turn {
                if (t as u64) >= e.turns {
                    return Err(Error::InvalidInput(format!(
                        "turn {t} out of range for {id} ({} turns)",
                        e.turns
                    )));
                }
            }
            candidates.push((i, req.turn));
        } else if let Some(ref session) = req.session {
            let Some(ix) = self.by_session.get(session.as_str()).cloned() else {
                return Err(Error::NotFound(session.clone()));
            };
            let live_ix: Vec<usize> = ix
                .into_iter()
                .filter(|&i| {
                    let e = &self.entries[i];
                    !self.lifecycle.forgotten_ids.contains(&e.id)
                        && req.project.as_deref().is_none_or(|p| e.project == p)
                })
                .collect();
            if live_ix.is_empty() {
                return Err(Error::NotFound(session.clone()));
            }
            if let Some(mut turn_offset) = req.turn {
                let mut found = None;
                for i in live_ix {
                    let n = self.entries[i].turns as usize;
                    if turn_offset < n {
                        found = Some((i, Some(turn_offset)));
                        break;
                    }
                    turn_offset -= n;
                }
                let Some(pair) = found else {
                    return Err(Error::InvalidInput(format!(
                        "turn {} out of range for session {session}",
                        req.turn.unwrap()
                    )));
                };
                candidates.push(pair);
            } else {
                for i in live_ix {
                    candidates.push((i, None));
                }
            }
        } else {
            for (i, e) in self.entries.iter().enumerate() {
                if !self.lifecycle.forgotten_ids.contains(&e.id)
                    && req.project.as_deref().is_none_or(|p| e.project == p)
                {
                    candidates.push((i, req.turn));
                }
            }
        }

        let mut target_values: Vec<Value> = Vec::new();
        let mut matched_ids: BTreeSet<String> = BTreeSet::new();
        let mut affected_turns = 0usize;
        let mut replacements = 0usize;

        for (i, only_turn) in candidates {
            let entry_id = self.entries[i].id.clone();
            let turns = self.read_turns_redacted_locked(&[i])?;
            let turn_range: Vec<usize> = match only_turn {
                Some(t) if t < turns.len() => vec![t],
                Some(_) => Vec::new(),
                None => (0..turns.len()).collect(),
            };
            for ti in turn_range {
                if let Some(ref pat) = req.pattern {
                    let spans: Vec<[usize; 2]> = turns[ti]
                        .text
                        .match_indices(pat.as_str())
                        .map(|(s, m)| [s, s + m.len()])
                        .collect();
                    if !spans.is_empty() {
                        affected_turns += 1;
                        replacements += spans.len();
                        matched_ids.insert(entry_id.clone());
                        target_values.push(json!({
                            "id": entry_id,
                            "turn": ti,
                            "full": false,
                            "spans": spans,
                        }));
                    }
                } else {
                    affected_turns += 1;
                    replacements += 1;
                    matched_ids.insert(entry_id.clone());
                    target_values.push(json!({
                        "id": entry_id,
                        "turn": ti,
                        "full": true,
                        "spans": [],
                    }));
                }
            }
        }

        let pattern_sha256 = req.pattern.as_deref().map(|p| sha256_hex(p.as_bytes()));
        let matched_vec: Vec<String> = matched_ids.into_iter().collect();
        let payload = json!({
            "pattern_sha256": pattern_sha256,
            "targets": target_values,
            "reason": req.reason,
        });
        let actor = req.actor.as_deref().unwrap_or("api");
        let (seq, at_ms, sig) = self.append_lifecycle_record("redact", actor, payload)?;

        Ok(RedactResult {
            seq,
            at_ms,
            sig,
            affected_entries: matched_vec.len(),
            affected_turns,
            replacements,
            matched_ids: matched_vec,
        })
    }

    /// Mark an older entry ID or session ID as superseded by a newer replacement ID.
    /// Excluded from default search while provenance remains inspectable via
    /// [`LogStore::provenance`] and `SearchOptions { include_superseded: true, .. }`.
    pub fn supersede(
        &mut self,
        old_id: &str,
        new_id: &str,
        reason: Option<&str>,
    ) -> Result<SupersedeResult> {
        self.supersede_with_actor(old_id, new_id, reason, "api", None)
    }

    /// [`LogStore::supersede`] with explicit actor and optional project scope check.
    pub fn supersede_with_actor(
        &mut self,
        old_id: &str,
        new_id: &str,
        reason: Option<&str>,
        actor: &str,
        project_scope: Option<&str>,
    ) -> Result<SupersedeResult> {
        let _lock = self.lock()?;
        self.refresh()?;
        if old_id.is_empty() || new_id.is_empty() {
            return Err(Error::InvalidInput("old_id and new_id must be non-empty".into()));
        }
        if old_id == new_id {
            return Err(Error::InvalidInput("an id cannot supersede itself".into()));
        }

        let old_entries = self.resolve_live_target_entries_locked(old_id, project_scope)?;
        if old_entries.is_empty() {
            return Err(Error::NotFound(old_id.to_owned()));
        }
        let new_entries = self.resolve_live_target_entries_locked(new_id, project_scope)?;
        if new_entries.is_empty() {
            return Err(Error::NotFound(new_id.to_owned()));
        }

        let superseded_ids: Vec<String> = old_entries
            .iter()
            .map(|&i| self.entries[i].id.clone())
            .collect();
        let affected_entries = superseded_ids.len();
        let payload = json!({
            "old": old_id,
            "new": new_id,
            "old_ids": superseded_ids,
            "reason": reason,
        });
        let (seq, at_ms, sig) = self.append_lifecycle_record("supersede", actor, payload)?;

        Ok(SupersedeResult {
            seq,
            at_ms,
            sig,
            old_id: old_id.to_owned(),
            new_id: new_id.to_owned(),
            affected_entries,
            superseded_ids,
        })
    }

    /// Inspect provenance and lifecycle status for an entry ID (`session#seq`) or session ID.
    pub fn provenance(&mut self, id: &str) -> Result<Provenance> {
        let _lock = self.lock()?;
        self.refresh()?;
        Ok(self.provenance_locked(id, now_ms()))
    }

    fn provenance_locked(&self, id: &str, now: u64) -> Provenance {
        let (sup_info, forgotten, redacted, expired) = if let Some(&i) = self.by_id.get(id) {
            let e = &self.entries[i];
            (
                self.lifecycle.superseded_info(e).cloned(),
                self.lifecycle.forgotten_ids.contains(&e.id),
                self.lifecycle.redactions_by_entry.contains_key(&e.id),
                self.lifecycle.is_expired(e, None, now),
            )
        } else if let Some(ix) = self.by_session.get(id) {
            let all_forgotten = ix
                .iter()
                .all(|&i| self.lifecycle.forgotten_ids.contains(&self.entries[i].id));
            let any_redacted = ix
                .iter()
                .any(|&i| self.lifecycle.redactions_by_entry.contains_key(&self.entries[i].id));
            let all_expired = ix
                .iter()
                .all(|&i| self.lifecycle.is_expired(&self.entries[i], None, now));
            let sup = self
                .lifecycle
                .superseded_by_session
                .get(id)
                .cloned()
                .or_else(|| {
                    ix.last()
                        .and_then(|&i| self.lifecycle.superseded_info(&self.entries[i]).cloned())
                });
            (sup, all_forgotten, any_redacted, all_expired)
        } else {
            (
                self.lifecycle
                    .superseded_by_entry
                    .get(id)
                    .or_else(|| self.lifecycle.superseded_by_session.get(id))
                    .cloned(),
                self.lifecycle.forgotten_ids.contains(id),
                self.lifecycle.redactions_by_entry.contains_key(id),
                false,
            )
        };

        // Follow supersede chain with cycle guard.
        let latest_id = if let Some(ref info) = sup_info {
            let mut cur = info.replaced_by.clone();
            let mut seen: HashSet<String> = HashSet::new();
            seen.insert(id.to_owned());
            while seen.insert(cur.clone()) {
                let next = self
                    .lifecycle
                    .superseded_by_entry
                    .get(&cur)
                    .or_else(|| self.lifecycle.superseded_by_session.get(&cur))
                    .or_else(|| {
                        cur.split_once('#')
                            .and_then(|(s, _)| self.lifecycle.superseded_by_session.get(s))
                    });
                match next {
                    Some(n) => cur = n.replaced_by.clone(),
                    None => break,
                }
            }
            Some(cur)
        } else {
            None
        };

        let mut supersedes = self
            .lifecycle
            .supersedes_map
            .get(id)
            .cloned()
            .unwrap_or_default();
        if let Some((sess, _)) = id.split_once('#') {
            if let Some(v) = self.lifecycle.supersedes_map.get(sess) {
                for s in v {
                    if !supersedes.contains(s) {
                        supersedes.push(s.clone());
                    }
                }
            }
        }

        Provenance {
            id: id.to_owned(),
            superseded_by: sup_info.as_ref().map(|s| s.replaced_by.clone()),
            superseded_at_ms: sup_info.as_ref().map(|s| s.at_ms),
            superseded_reason: sup_info.and_then(|s| s.reason),
            latest_id,
            supersedes,
            forgotten,
            redacted,
            expired,
        }
    }

    /// Build the ordered supersede lineage chain containing `id` (oldest -> ... -> id -> ... -> latest).
    fn supersede_chain_locked(&self, id: &str) -> Vec<String> {
        let mut ancestors: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        seen.insert(id.to_owned());
        let mut cur = id.to_owned();
        loop {
            let prev = self
                .lifecycle
                .supersedes_map
                .get(&cur)
                .and_then(|v| v.first().cloned())
                .or_else(|| {
                    cur.split_once('#').and_then(|(s, _)| {
                        self.lifecycle
                            .supersedes_map
                            .get(s)
                            .and_then(|v| v.first().cloned())
                    })
                });
            match prev {
                Some(p) if seen.insert(p.clone()) => {
                    ancestors.push(p.clone());
                    cur = p;
                }
                _ => break,
            }
        }
        ancestors.reverse();
        ancestors.push(id.to_owned());

        let mut cur = id.to_owned();
        loop {
            let next = self
                .lifecycle
                .superseded_by_entry
                .get(&cur)
                .or_else(|| self.lifecycle.superseded_by_session.get(&cur))
                .or_else(|| {
                    cur.split_once('#')
                        .and_then(|(s, _)| self.lifecycle.superseded_by_session.get(s))
                });
            match next {
                Some(n) if seen.insert(n.replaced_by.clone()) => {
                    ancestors.push(n.replaced_by.clone());
                    cur = n.replaced_by.clone();
                }
                _ => break,
            }
        }
        ancestors
    }

    /// Record a persistent TTL expiry policy in days (`0` clears the policy for `scope`).
    pub fn set_ttl(&mut self, scope: TtlScope, ttl_days: u64, actor: Option<&str>) -> Result<TtlResult> {
        self.set_ttl_ms(scope, ttl_days.saturating_mul(MS_PER_DAY), actor)
    }

    /// Record a persistent TTL expiry policy in milliseconds (`0` clears the policy for `scope`).
    pub fn set_ttl_ms(&mut self, scope: TtlScope, ttl_ms: u64, actor: Option<&str>) -> Result<TtlResult> {
        let _lock = self.lock()?;
        self.refresh()?;
        let (scope_str, target) = match &scope {
            TtlScope::Store => ("store", None),
            TtlScope::Project(p) => ("project", Some(p.as_str())),
            TtlScope::Session(s) => ("session", Some(s.as_str())),
            TtlScope::Entry(e) => ("entry", Some(e.as_str())),
        };
        let payload = json!({
            "scope": scope_str,
            "target": target,
            "ttl_ms": ttl_ms,
        });
        let (seq, at_ms, sig) =
            self.append_lifecycle_record("ttl", actor.unwrap_or("api"), payload)?;
        Ok(TtlResult {
            seq,
            at_ms,
            sig,
            ttl_days: ttl_ms / MS_PER_DAY,
            ttl_ms,
        })
    }

    /// Verify the cryptographic hash chain of all signed records in the active lifecycle journal.
    pub fn verify_lifecycle(&mut self) -> Result<LifecycleAudit> {
        let _lock = self.lock()?;
        self.refresh()?;
        Ok(verify_lifecycle_file(&self.root.join(self.state.lifecycle_file())))
    }

    /// Physically rewrite shards, entry indexes, pending files, and lifecycle journal to erase all
    /// tombstoned/expired sessions and redacted secret bytes from disk, atomically swapping state.
    pub fn compact(&mut self) -> Result<CompactResult> {
        self.compact_with_options(&CompactOptions::default())
    }

    /// [`LogStore::compact`] with optional TTL sweep and explicit timestamp.
    pub fn compact_with_options(&mut self, opts: &CompactOptions) -> Result<CompactResult> {
        let _lock = self.lock()?;
        self.refresh()?;
        let now = opts.as_of_ms.unwrap_or_else(now_ms);
        let bytes_before = dir_bytes(&self.root)?;
        let entries_before = self.entries.len();

        let all_sessions_before: HashSet<String> = self
            .entries
            .iter()
            .map(|e| e.session.clone())
            .collect();

        // Collect all surviving entries with post-redaction turns materialized.
        let mut surviving: Vec<(LogEntry, Vec<Step>)> = Vec::with_capacity(self.entries.len());
        let mut surviving_ids: HashSet<String> = HashSet::new();
        let mut surviving_sessions: HashSet<String> = HashSet::new();
        let mut redactions_materialized = 0usize;

        for i in 0..self.entries.len() {
            let entry = self.entries[i].clone();
            let sweep_ttl = if opts.project.as_deref().is_none_or(|p| entry.project == p) {
                opts.ttl_days
            } else {
                None
            };
            if self.lifecycle.forgotten_ids.contains(&entry.id)
                || self.lifecycle.is_expired(&entry, sweep_ttl, now)
            {
                continue;
            }
            if let Some(ops) = self.lifecycle.redactions_by_entry.get(&entry.id) {
                redactions_materialized += ops.len();
            }
            let turns = self.read_turns_redacted_locked(&[i])?;
            surviving_ids.insert(entry.id.clone());
            surviving_sessions.insert(entry.session.clone());
            surviving.push((entry, turns));
        }

        let entries_after = surviving.len();
        let entries_dropped = entries_before.saturating_sub(entries_after);
        let sessions_dropped = all_sessions_before.len().saturating_sub(surviving_sessions.len());

        let old_state = self.state.clone();
        let old_head_sig = self.lifecycle.prev_hash().to_owned();
        let current_pending_num = number(&old_state.pending)?;
        let new_gen = old_state.generation + 1;
        let sealed_entries_num = current_pending_num + 1;
        let new_pending_num = current_pending_num + 2;

        // 1. Build fresh sealed shard(s) containing ONLY surviving, post-redaction entries.
        let mut next_shard_num = old_state.next.max(1);
        let mut new_sealed: Vec<String> = Vec::new();
        if !surviving.is_empty() {
            let mut batch_lines: Vec<String> = Vec::new();
            let mut batch_bytes: u64 = 0;

            let flush_batch = |lines: &mut Vec<String>,
                               next_num: &mut u64,
                               sealed: &mut Vec<String>,
                               root: &Path|
             -> Result<()> {
                if lines.is_empty() {
                    return Ok(());
                }
                let shard_name = format!("shard-{:06}", *next_num);
                *next_num += 1;
                let tmp_jsonl = root.join(format!("compact-{shard_name}.jsonl.tmp"));
                {
                    let mut f = private(OpenOptions::new().create(true).truncate(true).write(true))
                        .open(&tmp_jsonl)?;
                    for l in lines.iter() {
                        f.write_all(l.as_bytes())?;
                    }
                    f.sync_all()?;
                }
                let dir = root.join(&shard_name);
                if dir.exists() {
                    fs::remove_dir_all(&dir)?;
                }
                let sidecar = root.join("sidecars").join(format!("{shard_name}.sc"));
                let options = ShardOptions {
                    ingest: IngestOptions {
                        boilerplate: Some(Arc::new(BoilerplateTable::empty())),
                        ..IngestOptions::default()
                    },
                    ..ShardOptions::default()
                };
                let res = ingest_reader_single_shard(
                    File::open(&tmp_jsonl)?,
                    &dir,
                    &shard_name,
                    sidecar,
                    &options,
                );
                let _ = fs::remove_file(&tmp_jsonl);
                res?;
                sealed.push(shard_name);
                lines.clear();
                Ok(())
            };

            for (entry, turns) in &surviving {
                let line = format_doc_line(entry, turns);
                let len = line.len() as u64;
                if !batch_lines.is_empty() && batch_bytes + len > self.seal_bytes {
                    flush_batch(&mut batch_lines, &mut next_shard_num, &mut new_sealed, &self.root)?;
                    batch_bytes = 0;
                }
                batch_lines.push(line);
                batch_bytes += len;
            }
            flush_batch(&mut batch_lines, &mut next_shard_num, &mut new_sealed, &self.root)?;

            // Publish fresh root manifest/routing/trigrams from ONLY the new shards' sidecars.
            let sidecars: Vec<PathBuf> = new_sealed.iter().map(|n| self.sidecar(n)).collect();
            let publish = self.root.join("publish.tmp");
            if publish.exists() {
                fs::remove_dir_all(&publish)?;
            }
            finalize_sharded_from_sidecars(&sidecars, &publish, self.seal_bytes)?;
            for name in [ROUTING_FILE, TRIGRAMS_FILE, MANIFEST_FILE] {
                if publish.join(name).exists() {
                    fs::rename(publish.join(name), self.root.join(name))?;
                }
            }
            fs::remove_dir_all(&publish)?;
        }

        // 2. Write fresh entries-{sealed_entries_num:06}.jsonl atomically (surviving entries only).
        let new_entries_name = entries_name(sealed_entries_num);
        {
            let tmp = self.root.join(format!("{new_entries_name}.tmp"));
            let mut f = private(OpenOptions::new().create(true).truncate(true).write(true))
                .open(&tmp)?;
            for (e, _) in &surviving {
                let line = format_entry_line(e, 0);
                f.write_all(line.as_bytes())?;
            }
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, self.root.join(&new_entries_name))?;
        }

        // 3. Write fresh signed lifecycle-{new_gen:06}.jsonl keeping live supersede provenance + active TTLs + compact audit record.
        let new_lifecycle_name = format!("lifecycle-{new_gen:06}.jsonl");
        let compact_sig = {
            let tmp = self.root.join(format!("{new_lifecycle_name}.tmp"));
            let mut f = private(OpenOptions::new().create(true).truncate(true).write(true))
                .open(&tmp)?;
            let mut seq = 0u64;
            let mut prev = ZERO_HASH.to_owned();
            let actor = opts.actor.as_deref().unwrap_or("api");

            let mut write_rec = |op: &str, rec_at_ms: u64, payload: Value| -> Result<String> {
                seq += 1;
                let sig = compute_lifecycle_sig(seq, rec_at_ms, &prev, actor, op, &payload);
                let mut line = json!({
                    "seq": seq,
                    "at_ms": rec_at_ms,
                    "prev_hash": prev,
                    "actor": actor,
                    "op": op,
                    "payload": payload,
                    "sig": sig,
                })
                .to_string();
                line.push('\n');
                f.write_all(line.as_bytes())?;
                prev = sig.clone();
                Ok(sig)
            };

            // Preserve still-relevant supersede provenance records.
            for sup in &self.lifecycle.stored_supersedes {
                let kept_old_ids: Vec<String> = sup
                    .old_ids
                    .iter()
                    .filter(|id| surviving_ids.contains(*id))
                    .cloned()
                    .collect();
                let new_alive = surviving_ids.contains(&sup.new_id)
                    || surviving_sessions.contains(&sup.new_id);
                if !kept_old_ids.is_empty() && new_alive {
                    write_rec(
                        "supersede",
                        sup.at_ms,
                        json!({
                            "old": sup.old_id,
                            "new": sup.new_id,
                            "old_ids": kept_old_ids,
                            "reason": sup.reason,
                        }),
                    )?;
                }
            }

            // Preserve active TTL policies (dropping ones for purged sessions/entries).
            for ttl in self.lifecycle.active_ttls() {
                let (scope_str, target, keep) = match &ttl.scope {
                    TtlScope::Store => ("store", None, true),
                    TtlScope::Project(p) => ("project", Some(p.as_str()), true),
                    TtlScope::Session(s) => {
                        ("session", Some(s.as_str()), surviving_sessions.contains(s))
                    }
                    TtlScope::Entry(e) => ("entry", Some(e.as_str()), surviving_ids.contains(e)),
                };
                if keep {
                    write_rec(
                        "ttl",
                        now,
                        json!({
                            "scope": scope_str,
                            "target": target,
                            "ttl_ms": ttl.ttl_ms,
                        }),
                    )?;
                }
            }

            let sig = write_rec(
                "compact",
                now,
                json!({
                    "generation": new_gen,
                    "compacted_from_head_sig": old_head_sig,
                    "entries_before": entries_before,
                    "entries_after": entries_after,
                    "entries_dropped": entries_dropped,
                    "sessions_dropped": sessions_dropped,
                    "redactions_materialized": redactions_materialized,
                }),
            )?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, self.root.join(&new_lifecycle_name))?;
            sig
        };

        // 4. Atomically commit new state.json (single crash-safe commit point!).
        self.store = None;
        let next_state = State {
            next: next_shard_num,
            sealed: new_sealed.clone(),
            tail: None,
            tail_bytes: 0,
            pending: pending_name(new_pending_num),
            generation: new_gen,
            min_entries: sealed_entries_num,
            lifecycle: new_lifecycle_name.clone(),
        };
        self.write_state(next_state)?;

        // 5. Physically delete ALL obsolete pre-compaction shards, sidecars, pending/entries/lifecycle/tombstones files.
        let keep_shards: HashSet<&str> = new_sealed.iter().map(String::as_str).collect();
        if let Ok(rd) = fs::read_dir(&self.root) {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                let path = ent.path();
                if name.starts_with("shard-") && !keep_shards.contains(name.as_str()) {
                    let _ = fs::remove_dir_all(&path);
                } else if let Some(n) = name
                    .strip_prefix("pending-")
                    .and_then(|s| s.strip_suffix(".jsonl"))
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    if n < new_pending_num {
                        let _ = fs::remove_file(&path);
                    }
                } else if let Some(n) = name
                    .strip_prefix("entries-")
                    .and_then(|s| s.strip_suffix(".jsonl"))
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    if n < sealed_entries_num {
                        let _ = fs::remove_file(&path);
                    }
                } else if (name == DEFAULT_LIFECYCLE_FILE
                    || (name.starts_with("lifecycle-") && name.ends_with(".jsonl")))
                    && name != new_lifecycle_name
                {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        let sidecars_dir = self.root.join("sidecars");
        if let Ok(rd) = fs::read_dir(&sidecars_dir) {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                let keep = name
                    .strip_suffix(".sc")
                    .is_some_and(|s| keep_shards.contains(s));
                if !keep {
                    let _ = fs::remove_file(ent.path());
                }
            }
        }
        let _ = fs::remove_file(self.root.join(TOMBSTONES_FILE));
        if new_sealed.is_empty() {
            for f in [MANIFEST_FILE, ROUTING_FILE, TRIGRAMS_FILE] {
                let _ = fs::remove_file(self.root.join(f));
            }
        }

        // 6. Reset in-memory indexes cleanly from the freshly committed compacted state.
        self.clear_in_memory();
        self.refresh()?;

        let bytes_after = dir_bytes(&self.root)?;
        let bytes_freed = bytes_before.saturating_sub(bytes_after);

        Ok(CompactResult {
            generation: new_gen,
            entries_before,
            entries_after,
            entries_dropped,
            sessions_dropped,
            redactions_materialized,
            bytes_before,
            bytes_after,
            bytes_freed,
            sig: compact_sig,
        })
    }

    fn clear_in_memory(&mut self) {
        self.entries.clear();
        self.places.clear();
        self.by_id.clear();
        self.by_session.clear();
        self.read.clear();
        self.lifecycle.reset();
        self.store = None;
    }

    fn resolve_live_target_entries_locked(
        &self,
        id_or_session: &str,
        project_scope: Option<&str>,
    ) -> Result<Vec<usize>> {
        if let Some(&i) = self.by_id.get(id_or_session) {
            let e = &self.entries[i];
            if !self.lifecycle.forgotten_ids.contains(&e.id)
                && project_scope.is_none_or(|p| e.project == p)
            {
                return Ok(vec![i]);
            }
            return Ok(Vec::new());
        }
        if let Some(ix) = self.by_session.get(id_or_session) {
            let live: Vec<usize> = ix
                .iter()
                .copied()
                .filter(|&i| {
                    let e = &self.entries[i];
                    !self.lifecycle.forgotten_ids.contains(&e.id)
                        && project_scope.is_none_or(|p| e.project == p)
                })
                .collect();
            return Ok(live);
        }
        Ok(Vec::new())
    }

    fn append_lifecycle_record(
        &mut self,
        op: &str,
        actor: &str,
        payload: Value,
    ) -> Result<(u64, u64, String)> {
        let seq = self.lifecycle.seq + 1;
        let at_ms = now_ms();
        let prev_hash = self.lifecycle.prev_hash().to_owned();
        let sig = compute_lifecycle_sig(seq, at_ms, &prev_hash, actor, op, &payload);
        let record = json!({
            "seq": seq,
            "at_ms": at_ms,
            "prev_hash": prev_hash,
            "actor": actor,
            "op": op,
            "payload": payload,
            "sig": sig,
        });
        let mut line = record.to_string();
        line.push('\n');

        let path = self.root.join(self.state.lifecycle_file());
        let mut f = private(OpenOptions::new().create(true).append(true)).open(&path)?;
        let known = self.lifecycle.read_bytes;
        if f.metadata()?.len() != known {
            OpenOptions::new().write(true).open(&path)?.set_len(known)?;
        }
        f.write_all(line.as_bytes())?;
        f.sync_data()?;
        self.lifecycle.read_bytes = known + line.len() as u64;
        self.lifecycle.apply_record(&record)?;
        Ok((seq, at_ms, sig))
    }

    fn sync_root_tombstones_locked(&mut self) -> Result<()> {
        if !self.root.join(MANIFEST_FILE).exists() {
            return Ok(());
        }
        let ts_path = self.root.join(TOMBSTONES_FILE);
        if self.lifecycle.forgotten_ids.is_empty() {
            let _ = fs::remove_file(&ts_path);
            if let Some((_, ref store)) = self.store {
                store.set_tombstones(TombstoneSet::new());
            }
            return Ok(());
        }
        let ts = TombstoneSet::from_ids(self.lifecycle.forgotten_ids.iter().cloned());
        ts.save(&ts_path)?;
        if let Some((_, ref store)) = self.store {
            store.set_tombstones(ts);
        }
        Ok(())
    }

    fn lock(&self) -> Result<Lock> {
        let f = private(OpenOptions::new().create(true).truncate(false).write(true))
            .open(self.root.join(LOCK_FILE))?;
        f.lock()?;
        Ok(Lock(f))
    }

    /// Reload state another process may have changed, and read entries & lifecycle records added since.
    fn refresh(&mut self) -> Result<()> {
        let next_state =
            State::from_json(&serde_json::from_slice(&fs::read(self.root.join(STATE_FILE))?)?)?;
        if next_state.generation != self.state.generation
            || next_state.lifecycle != self.state.lifecycle
            || next_state.min_entries != self.state.min_entries
        {
            self.clear_in_memory();
        }
        self.state = next_state;

        // Read entries files from `min_entries` up to the current pending file number.
        let current = number(&self.state.pending)?;
        let start = self.state.min_entries.max(1);
        for n in start..=current {
            let name = entries_name(n);
            let from = self.read.get(&name).copied().unwrap_or(0);
            if n < current && self.read.contains_key(&entries_name(n + 1)) {
                continue; // read to the end already: a file with a successor never grows
            }
            let Ok(mut f) = File::open(self.root.join(&name)) else {
                continue;
            };
            f.seek(SeekFrom::Start(from))?;
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            let whole = buf.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
            for line in buf[..whole].split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                let v: Value = serde_json::from_slice(line)?;
                let offset = v[6]
                    .as_u64()
                    .ok_or_else(|| Error::Format("unreadable line in an entries file".into()))?;
                self.add_entry(entry_from_json(&v)?, (n, offset));
            }
            self.read.insert(name, from + whole as u64);
        }
        self.recover_pending()?;
        self.refresh_lifecycle()
    }

    fn refresh_lifecycle(&mut self) -> Result<()> {
        let path = self.root.join(self.state.lifecycle_file());
        let Ok(mut f) = File::open(&path) else {
            return Ok(());
        };
        let len = f.metadata()?.len();
        if len < self.lifecycle.read_bytes {
            self.lifecycle.reset();
        }
        if len == self.lifecycle.read_bytes {
            return Ok(());
        }
        let from = self.lifecycle.read_bytes;
        f.seek(SeekFrom::Start(from))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        let whole = buf.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
        for line in buf[..whole].split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let v: Value = serde_json::from_slice(line)?;
            self.lifecycle.apply_record(&v)?;
        }
        self.lifecycle.read_bytes = from + whole as u64;
        if let Some((_, ref store)) = self.store {
            if self.lifecycle.forgotten_ids.is_empty() {
                store.set_tombstones(TombstoneSet::new());
            } else {
                store.set_tombstones(TombstoneSet::from_ids(
                    self.lifecycle.forgotten_ids.iter().cloned(),
                ));
            }
        }
        Ok(())
    }

    /// After a crash the pending file can hold a torn last line, or entries its entries file never got.
    fn recover_pending(&mut self) -> Result<()> {
        let path = self.root.join(&self.state.pending);
        let Ok(mut f) = OpenOptions::new().read(true).write(true).open(&path) else {
            return Ok(());
        };
        let len = f.metadata()?.len();
        let key = self.state.pending.clone();
        if self.read.get(&key) == Some(&len) {
            return Ok(());
        }
        let from = self.read.get(&key).copied().unwrap_or(0).min(len);
        f.seek(SeekFrom::Start(from))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        let whole = buf.iter().rposition(|&b| b == b'\n').map_or(0, |p| p + 1);
        if whole < buf.len() {
            f.set_len(from + whole as u64)?;
        }
        let number = number(&key)?;
        let mut offset = from;
        for line in buf[..whole].split_inclusive(|&b| b == b'\n') {
            let e = entry_from_doc(&serde_json::from_slice(line)?)?;
            if !self.by_id.contains_key(&e.id) {
                self.write_entry_line(&e, offset)?;
                self.add_entry(e, (number, offset));
            }
            offset += line.len() as u64;
        }
        self.read.insert(key, from + whole as u64);
        Ok(())
    }

    fn add_entry(&mut self, e: LogEntry, place: (u64, u64)) {
        if self.by_id.contains_key(&e.id) {
            return;
        }
        let i = self.entries.len();
        self.by_id.insert(e.id.clone(), i);
        self.by_session.entry(e.session.clone()).or_default().push(i);
        self.entries.push(e);
        self.places.push(place);
    }

    fn write_entry(
        &mut self,
        session: &str,
        project: &str,
        turns: &[Step],
        meta: &EntryMeta,
    ) -> Result<LogEntry> {
        if session.is_empty() || session.len() > 200 || session.contains(['#', '\n']) {
            return Err(Error::InvalidInput(
                "a session id needs 1 to 200 bytes, with no # or line break".into(),
            ));
        }
        if turns.is_empty() || turns.iter().all(|t| t.text.trim().is_empty()) {
            return Err(Error::InvalidInput(
                "nothing to log: every turn is empty".into(),
            ));
        }
        let prior = self.by_session.get(session);
        if let Some(ix) = prior {
            let was = &self.entries[ix[0]].project;
            if was != project {
                return Err(Error::InvalidInput(format!(
                    "session {session} belongs to project {was:?}, not {project:?}"
                )));
            }
        }
        let max_seq = prior.map_or(0, |ix| {
            ix.iter()
                .map(|&i| self.entries[i].seq)
                .max()
                .unwrap_or(0)
        });
        let seq = max_seq + 1;
        let norm_opt = |o: &Option<String>| {
            o.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let tags = normalize_tags(&meta.tags);
        let entry = LogEntry {
            id: format!("{session}#{seq}"),
            session: session.to_owned(),
            project: project.to_owned(),
            seq,
            at_ms: meta.at_ms.unwrap_or_else(now_ms),
            turns: turns.len() as u64,
            repo: norm_opt(&meta.repo),
            author: norm_opt(&meta.author),
            agent: norm_opt(&meta.agent),
            tags,
        };
        let line = format_doc_line(&entry, turns);
        let mut f = private(OpenOptions::new().create(true).append(true))
            .open(self.root.join(&self.state.pending))?;
        let offset = f.metadata()?.len();
        f.write_all(line.as_bytes())?;
        self.write_entry_line(&entry, offset)?;
        self.read
            .insert(self.state.pending.clone(), offset + line.len() as u64);
        self.add_entry(entry.clone(), (number(&self.state.pending)?, offset));
        Ok(entry)
    }

    fn write_entry_line(&mut self, e: &LogEntry, offset: u64) -> Result<()> {
        let name = entries_name(number(&self.state.pending)?);
        let path = self.root.join(&name);
        let mut f = private(OpenOptions::new().create(true).append(true)).open(&path)?;
        // A torn line from a crash would swallow this one: cut back to what was read. Through its own handle, because
        // Windows refuses to shorten a file that was opened only for appending.
        let known = self.read.get(&name).copied().unwrap_or(0);
        if f.metadata()?.len() != known {
            OpenOptions::new().write(true).open(&path)?.set_len(known)?;
        }
        let line = format_entry_line(e, offset);
        f.write_all(line.as_bytes())?;
        self.read.insert(name, known + line.len() as u64);
        Ok(())
    }

    fn sync_pending(&self) -> Result<()> {
        // Opened for writing: Windows refuses to flush a file that was opened only for reading.
        if let Ok(f) = OpenOptions::new()
            .write(true)
            .open(self.root.join(&self.state.pending))
        {
            f.sync_data()?;
        }
        Ok(())
    }

    /// Keep the pending file, and so every later index of it, small.
    fn seal_if_full(&mut self) -> Result<()> {
        if self
            .read
            .get(&self.state.pending)
            .is_some_and(|&n| n >= self.seal_bytes)
        {
            self.sync_pending()?;
            self.index_pending()?;
        }
        Ok(())
    }

    /// Index what is pending into a new tail shard, and seal it when it is big enough.
    fn index_pending(&mut self) -> Result<()> {
        let pending = self.root.join(&self.state.pending);
        let bytes = fs::metadata(&pending).map_or(0, |m| m.len());
        if bytes == self.state.tail_bytes && self.manifest_matches() {
            return Ok(());
        }
        let mut next = self.state.clone();
        if bytes != self.state.tail_bytes {
            let name = format!("shard-{:06}", next.next);
            next.next += 1;
            let dir = self.root.join(&name);
            if dir.exists() {
                fs::remove_dir_all(&dir)?; // left by a crash before its state was committed
            }
            let options = ShardOptions {
                ingest: IngestOptions {
                    boilerplate: Some(Arc::new(BoilerplateTable::empty())),
                    ..IngestOptions::default()
                },
                ..ShardOptions::default()
            };
            ingest_reader_single_shard(
                File::open(&pending)?,
                &dir,
                &name,
                self.sidecar(&name),
                &options,
            )?;
            if bytes >= self.seal_bytes {
                next.sealed.push(name);
                next.tail = None;
                next.tail_bytes = 0;
                next.pending = pending_name(number(&self.state.pending)? + 1);
            } else {
                next.tail = Some(name);
                next.tail_bytes = bytes;
            }
        }
        let sidecars: Vec<PathBuf> = next.shards().iter().map(|n| self.sidecar(n)).collect();
        let publish = self.root.join("publish.tmp");
        if publish.exists() {
            fs::remove_dir_all(&publish)?;
        }
        finalize_sharded_from_sidecars(&sidecars, &publish, self.seal_bytes)?;
        for name in [ROUTING_FILE, TRIGRAMS_FILE, MANIFEST_FILE] {
            if publish.join(name).exists() {
                fs::rename(publish.join(name), self.root.join(name))?;
            }
        }
        fs::remove_dir_all(&publish)?;
        self.store = None;
        let old = std::mem::take(&mut self.state);
        self.write_state(next)?;
        self.sync_root_tombstones_locked()?;
        // Only after the commit: what the old state used and the new one doesn't.
        if let Some(tail) = old
            .tail
            .filter(|t| self.state.tail.as_ref() != Some(t) && !self.state.sealed.contains(t))
        {
            let _ = fs::remove_dir_all(self.root.join(&tail));
            let _ = fs::remove_file(self.sidecar(&tail));
        }
        if old.pending != self.state.pending {
            let _ = fs::remove_file(self.root.join(&old.pending));
        }
        Ok(())
    }

    /// Whether the published root files describe exactly the shards in the state (a crash can leave them ahead).
    fn manifest_matches(&self) -> bool {
        let shards = self.state.shards();
        if shards.is_empty() {
            return true;
        }
        if self.store.as_ref().is_some_and(|(s, _)| *s == shards) {
            return true;
        }
        let Ok(bytes) = fs::read(self.root.join(MANIFEST_FILE)) else {
            return false;
        };
        crate::shard::Manifest::from_json_bytes(&bytes).is_ok_and(|m| {
            m.shards
                .iter()
                .map(|s| s.name.as_str())
                .eq(shards.iter().map(String::as_str))
        })
    }

    fn sidecar(&self, shard: &str) -> PathBuf {
        self.root.join("sidecars").join(format!("{shard}.sc"))
    }

    fn write_state(&mut self, state: State) -> Result<()> {
        let tmp = self.root.join("state.json.tmp");
        let mut f =
            private(OpenOptions::new().create(true).truncate(true).write(true)).open(&tmp)?;
        f.write_all(state.to_json().to_string().as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, self.root.join(STATE_FILE))?;
        self.state = state;
        Ok(())
    }

    fn session_turns_locked(&mut self, session: &str, as_of_ms: u64) -> Result<Vec<Step>> {
        let ix: Vec<usize> = self
            .by_session
            .get(session)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&i| {
                let e = &self.entries[i];
                !self.lifecycle.forgotten_ids.contains(&e.id)
                    && !self.lifecycle.is_expired(e, None, as_of_ms)
            })
            .collect();
        self.read_turns_redacted_locked(&ix)
    }

    /// Turns of these entries with all active redactions applied.
    fn read_turns_redacted_locked(&mut self, ix: &[usize]) -> Result<Vec<Step>> {
        let current = number(&self.state.pending)?;
        if ix.iter().any(|&i| self.places[i].0 != current) {
            if !self.manifest_matches() {
                self.index_pending()?;
            }
            self.open_store()?;
        }
        // Indexing can seal the file these places were in, so look again.
        let current = number(&self.state.pending)?;
        let mut out = Vec::new();
        for &i in ix {
            let (file, offset) = self.places[i];
            let id = self.entries[i].id.clone();
            let mut entry_turns = if file == current {
                let mut f = File::open(self.root.join(&self.state.pending))?;
                f.seek(SeekFrom::Start(offset))?;
                let mut line = String::new();
                BufReader::new(f).read_line(&mut line)?;
                let v: Value = serde_json::from_str(&line)?;
                if v["id"] != id.as_str() {
                    return Err(Error::Format(format!(
                        "the pending file doesn't hold {id} where expected"
                    )));
                }
                steps_of(&v)?
            } else {
                self.open_store()?;
                let store = &self.store.as_ref().expect("opened above").1;
                decode(&store.get(&id)?.ok_or_else(|| Error::NotFound(id.clone()))?)?
            };
            self.lifecycle.apply_redactions(&id, &mut entry_turns);
            out.extend(entry_turns);
        }
        Ok(out)
    }

    /// Open the published shards, or keep the ones already open if they are current.
    fn open_store(&mut self) -> Result<()> {
        let shards = self.state.shards();
        if self.store.as_ref().is_none_or(|(s, _)| *s != shards) {
            let ms = MultiStore::open(&self.root)?;
            if !self.lifecycle.forgotten_ids.is_empty() {
                ms.set_tombstones(TombstoneSet::from_ids(
                    self.lifecycle.forgotten_ids.iter().cloned(),
                ));
            }
            self.store = Some((shards, ms));
        }
        Ok(())
    }
}

fn format_doc_line(entry: &LogEntry, turns: &[Step]) -> String {
    // The store returns a document as its steps joined by line breaks, without roles. The first step is a header
    // with each turn's role and byte length, so turns come back exactly.
    let mut header = json!({
        "session": entry.session,
        "seq": entry.seq,
        "at": entry.at_ms,
        "turns": turns.iter().map(|t| json!([t.role, t.text.len()])).collect::<Vec<_>>(),
    });
    if let Some(ref repo) = entry.repo {
        header["repo"] = json!(repo);
    }
    if let Some(ref author) = entry.author {
        header["author"] = json!(author);
    }
    if let Some(ref agent) = entry.agent {
        header["agent"] = json!(agent);
    }
    if !entry.tags.is_empty() {
        header["tags"] = json!(entry.tags);
    }
    let mut steps = vec![json!({"r": "meta", "t": header.to_string()})];
    steps.extend(turns.iter().map(|t| json!({"r": t.role, "t": t.text})));
    let mut line = json!({"id": entry.id, "repo": entry.project, "steps": steps}).to_string();
    line.push('\n');
    line
}

fn format_entry_line(e: &LogEntry, offset: u64) -> String {
    let mut line = if e.repo.is_none() && e.author.is_none() && e.agent.is_none() && e.tags.is_empty() {
        json!([e.id, e.session, e.project, e.seq, e.at_ms, e.turns, offset]).to_string()
    } else {
        let mut meta = serde_json::Map::new();
        if let Some(ref r) = e.repo {
            meta.insert("repo".into(), json!(r));
        }
        if let Some(ref a) = e.author {
            meta.insert("author".into(), json!(a));
        }
        if let Some(ref ag) = e.agent {
            meta.insert("agent".into(), json!(ag));
        }
        if !e.tags.is_empty() {
            meta.insert("tags".into(), json!(e.tags));
        }
        json!([e.id, e.session, e.project, e.seq, e.at_ms, e.turns, offset, Value::Object(meta)])
            .to_string()
    };
    line.push('\n');
    line
}

fn normalize_tags(tags: &[String]) -> Vec<String> {
    let mut set: BTreeSet<String> = BTreeSet::new();
    for t in tags {
        let trimmed = t.trim();
        if !trimmed.is_empty() {
            set.insert(trimmed.to_owned());
        }
    }
    set.into_iter().collect()
}

fn parse_tags_value(v: &Value) -> Vec<String> {
    let Some(arr) = v.as_array() else {
        return Vec::new();
    };
    let raw: Vec<String> = arr
        .iter()
        .filter_map(|x| x.as_str().map(str::to_owned))
        .collect();
    normalize_tags(&raw)
}

fn entry_matches_search_filters(entry: &LogEntry, opts: &SearchOptions) -> bool {
    if opts.project.as_deref().is_some_and(|p| entry.project != p) {
        return false;
    }
    if opts
        .repo
        .as_deref()
        .is_some_and(|r| !matches_repo_filter(entry.effective_repo(), r))
    {
        return false;
    }
    if opts.author.as_deref().is_some_and(|a| {
        !entry
            .author
            .as_deref()
            .is_some_and(|x| x.eq_ignore_ascii_case(a))
    }) {
        return false;
    }
    if opts.agent.as_deref().is_some_and(|a| {
        !entry
            .agent
            .as_deref()
            .is_some_and(|x| x.eq_ignore_ascii_case(a))
    }) {
        return false;
    }
    if !opts.tags.is_empty()
        && !opts
            .tags
            .iter()
            .all(|want| entry.tags.iter().any(|t| t.eq_ignore_ascii_case(want)))
    {
        return false;
    }
    if opts.since_ms.is_some_and(|s| entry.at_ms < s) {
        return false;
    }
    if opts.until_ms.is_some_and(|u| entry.at_ms > u) {
        return false;
    }
    true
}

/// Verify whether an entry that has pending uncompacted redactions still legitimately matches `query`
/// after redaction has been applied. Ensures zero stale search hits for redacted secrets before compaction.
fn redacted_turns_still_match(query: &str, raw_turns: &[Step], clean_turns: &[Step]) -> bool {
    let q_trim = query.trim();
    if q_trim.is_empty() {
        return false;
    }
    let raw_low = raw_turns
        .iter()
        .map(|t| t.text.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    let clean_low = clean_turns
        .iter()
        .map(|t| t.text.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    let q_low = q_trim.to_lowercase();

    // If the entire query is a single token/identifier (like a secret key) that existed in the raw
    // turns and disappeared after redaction, exclude immediately even if a sub-word like "secret" remains.
    if !q_low.chars().any(char::is_whitespace)
        && raw_low.contains(&q_low)
        && !clean_low.contains(&q_low)
    {
        return false;
    }

    let mut q_tokens: Vec<String> = Vec::new();
    tokenize(query, |t| q_tokens.push(t.to_owned()));
    q_tokens.sort_unstable();
    q_tokens.dedup();
    if q_tokens.is_empty() {
        return clean_low.contains(&q_low);
    }

    let mut clean_tokens: HashSet<String> = HashSet::new();
    for t in clean_turns {
        tokenize(&t.text, |tok| {
            clean_tokens.insert(tok.to_owned());
        });
    }
    let mut raw_tokens: HashSet<String> = HashSet::new();
    for t in raw_turns {
        tokenize(&t.text, |tok| {
            raw_tokens.insert(tok.to_owned());
        });
    }

    let clean_matches = q_tokens
        .iter()
        .filter(|tok| clean_tokens.contains(tok.as_str()))
        .count();
    if clean_matches == 0 {
        return false;
    }

    // If every whitespace word in the query that matched raw was eliminated, exclude.
    let mut ws_words_matched_raw = 0usize;
    let mut ws_words_eliminated = 0usize;
    for w in q_low.split_whitespace() {
        if raw_low.contains(w) {
            ws_words_matched_raw += 1;
            if !clean_low.contains(w) {
                ws_words_eliminated += 1;
            }
        }
    }
    if ws_words_matched_raw > 0 && ws_words_eliminated == ws_words_matched_raw {
        return false;
    }

    true
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn compute_lifecycle_sig(
    seq: u64,
    at_ms: u64,
    prev_hash: &str,
    actor: &str,
    op: &str,
    payload: &Value,
) -> String {
    let canonical = format!(
        "excellentdb-lifecycle-v1|{seq}|{at_ms}|{prev_hash}|{actor}|{op}|{}",
        payload
    );
    sha256_hex(canonical.as_bytes())
}

/// Dependency-free FIPS 180-4 SHA-256 returning lowercase 64-char hex.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for word in h {
        for byte in word.to_be_bytes() {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

fn pending_name(n: u64) -> String {
    format!("pending-{n:06}.jsonl")
}

fn entries_name(n: u64) -> String {
    format!("entries-{n:06}.jsonl")
}

fn number(pending: &str) -> Result<u64> {
    pending
        .strip_prefix("pending-")
        .and_then(|s| s.strip_suffix(".jsonl"))
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Error::Format(format!("bad pending file name {pending:?}")))
}

fn entry_from_json(v: &Value) -> Result<LogEntry> {
    let bad = || Error::Format("unreadable line in an entries file".into());
    let s = |i: usize| v[i].as_str().map(str::to_owned).ok_or_else(bad);
    let n = |i: usize| v[i].as_u64().ok_or_else(bad);
    let meta = v.get(7).and_then(|m| m.as_object());
    let opt_str = |k: &str| {
        meta.and_then(|m| m.get(k))
            .and_then(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let tags = meta
        .and_then(|m| m.get("tags"))
        .map(parse_tags_value)
        .unwrap_or_default();
    Ok(LogEntry {
        id: s(0)?,
        session: s(1)?,
        project: s(2)?,
        seq: n(3)?,
        at_ms: n(4)?,
        turns: n(5)?,
        repo: opt_str("repo"),
        author: opt_str("author"),
        agent: opt_str("agent"),
        tags,
    })
}

fn entry_from_doc(v: &Value) -> Result<LogEntry> {
    let bad = || Error::Format("unreadable line in a pending file".into());
    let header: Value = serde_json::from_str(v["steps"][0]["t"].as_str().ok_or_else(bad)?)?;
    let opt_str = |k: &str| {
        header
            .get(k)
            .and_then(|x| x.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    let tags = header
        .get("tags")
        .map(parse_tags_value)
        .unwrap_or_default();
    Ok(LogEntry {
        id: v["id"].as_str().ok_or_else(bad)?.to_owned(),
        session: header["session"].as_str().ok_or_else(bad)?.to_owned(),
        project: v["repo"].as_str().ok_or_else(bad)?.to_owned(),
        seq: header["seq"].as_u64().ok_or_else(bad)?,
        at_ms: header["at"].as_u64().ok_or_else(bad)?,
        turns: header["turns"].as_array().ok_or_else(bad)?.len() as u64,
        repo: opt_str("repo"),
        author: opt_str("author"),
        agent: opt_str("agent"),
        tags,
    })
}

fn steps_of(v: &Value) -> Result<Vec<Step>> {
    v["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .skip(1)
        .map(|s| match (s["r"].as_str(), s["t"].as_str()) {
            (Some(r), Some(t)) => Ok(Step {
                role: r.to_owned(),
                text: t.to_owned(),
            }),
            _ => Err(Error::Format("unreadable turn in a pending file".into())),
        })
        .collect()
}

/// Split a stored document back into turns using its header.
fn decode(doc: &str) -> Result<Vec<Step>> {
    let bad = || Error::Format("a logged document has no readable header".into());
    let (head, mut rest) = doc.split_once('\n').ok_or_else(bad)?;
    let header: Value = serde_json::from_str(head)?;
    let mut out = Vec::new();
    for t in header["turns"].as_array().ok_or_else(bad)? {
        let (role, len) = (
            t[0].as_str().ok_or_else(bad)?,
            t[1].as_u64().ok_or_else(bad)? as usize,
        );
        let text = rest.get(..len).ok_or_else(bad)?;
        out.push(Step {
            role: role.to_owned(),
            text: text.to_owned(),
        });
        rest = rest[len..].strip_prefix('\n').unwrap_or(&rest[len..]);
    }
    Ok(out)
}

/// About 300 characters around the turn text that holds the most query words.
fn snippet(turns: &[Step], query: &str) -> (String, String) {
    let (_, role, s) = snippet_with_turn(turns, query);
    (role, s)
}

fn snippet_with_turn(turns: &[Step], query: &str) -> (Option<usize>, String, String) {
    const WIDTH: usize = 300;
    let words: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.len() > 1)
        .map(str::to_lowercase)
        .collect();
    let best = turns
        .iter()
        .enumerate()
        .map(|(idx, t)| {
            let low = t.text.to_lowercase();
            (
                words.iter().filter(|w| low.contains(w.as_str())).count(),
                idx,
                t,
                low,
            )
        })
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    let Some((_, turn_idx, turn, low)) = best else {
        return (None, String::new(), String::new());
    };
    // Lowercasing can change byte lengths, so count characters.
    let at = words
        .iter()
        .filter_map(|w| low.find(w.as_str()))
        .min()
        .unwrap_or(0);
    let start = low[..at].chars().count().saturating_sub(WIDTH / 4);
    let mut s: String = turn.text.chars().skip(start).take(WIDTH).collect();
    if start > 0 {
        s.insert(0, '…');
    }
    if turn.text.chars().count() > start + WIDTH {
        s.push('…');
    }
    (Some(turn_idx), turn.role.clone(), s)
}

fn unique_query_terms(query: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    tokenize(query, |tok| {
        if seen.insert(tok.to_owned()) {
            out.push(tok.to_owned());
        }
    });
    out
}

fn compute_term_matches(turns: &[Step], query_terms: &[String]) -> Vec<TermMatch> {
    if query_terms.is_empty() {
        return Vec::new();
    }
    let want: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
    let mut stats: HashMap<String, (usize, usize, Vec<usize>)> = HashMap::new();
    for (ti, step) in turns.iter().enumerate() {
        let is_user = step.role.eq_ignore_ascii_case("user");
        let mut seen_in_turn: HashSet<String> = HashSet::new();
        tokenize(&step.text, |tok| {
            if want.contains(tok) {
                let entry = stats
                    .entry(tok.to_owned())
                    .or_insert_with(|| (0, 0, Vec::new()));
                entry.0 += 1;
                if is_user {
                    entry.1 += 1;
                }
                if seen_in_turn.insert(tok.to_owned()) {
                    entry.2.push(ti);
                }
            }
        });
    }
    let mut out = Vec::new();
    for qt in query_terms {
        if let Some((tf, user_tf, matched_turns)) = stats.remove(qt) {
            out.push(TermMatch {
                term: qt.clone(),
                tf,
                user_tf,
                matched_turns,
            });
        }
    }
    out
}

fn verify_lifecycle_file(path: &Path) -> LifecycleAudit {
    let Ok(bytes) = fs::read(path) else {
        return LifecycleAudit {
            records: 0,
            valid: true,
            head_sig: ZERO_HASH.to_owned(),
        };
    };
    let mut prev = ZERO_HASH.to_owned();
    let mut expected_seq = 1u64;
    let mut count = 0usize;
    for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let Ok(v) = serde_json::from_slice::<Value>(line) else {
            return LifecycleAudit {
                records: count,
                valid: false,
                head_sig: prev,
            };
        };
        let (Some(seq), Some(at_ms), Some(prev_hash), Some(actor), Some(op), Some(sig)) = (
            v["seq"].as_u64(),
            v["at_ms"].as_u64(),
            v["prev_hash"].as_str(),
            v["actor"].as_str(),
            v["op"].as_str(),
            v["sig"].as_str(),
        ) else {
            return LifecycleAudit {
                records: count,
                valid: false,
                head_sig: prev,
            };
        };
        if seq != expected_seq || prev_hash != prev {
            return LifecycleAudit {
                records: count,
                valid: false,
                head_sig: prev,
            };
        }
        let expected_sig = compute_lifecycle_sig(seq, at_ms, prev_hash, actor, op, &v["payload"]);
        if sig != expected_sig {
            return LifecycleAudit {
                records: count,
                valid: false,
                head_sig: prev,
            };
        }
        prev = sig.to_owned();
        expected_seq += 1;
        count += 1;
    }
    LifecycleAudit {
        records: count,
        valid: true,
        head_sig: prev,
    }
}

/// Inspect a live [`LogStore`] directory without mutating it or aborting on corruption.
/// Always returns a structured [`HealthReport`] whose `ok` is `false` on any integrity failure.
pub fn check_log_dir_health(root: impl AsRef<Path>) -> HealthReport {
    let root = root.as_ref();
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

    // 1. state.json
    let state = match fs::read(root.join(STATE_FILE))
        .map_err(Error::from)
        .and_then(|b| Ok(serde_json::from_slice::<Value>(&b)?))
        .and_then(|v| State::from_json(&v))
    {
        Ok(s) => {
            add(
                "state_json",
                true,
                format!(
                    "valid (generation={}, sealed_shards={}, has_tail={})",
                    s.generation,
                    s.sealed.len(),
                    s.tail.is_some()
                ),
            );
            Some(s)
        }
        Err(e) => {
            add("state_json", false, format!("corrupt or missing state.json: {e}"));
            None
        }
    };

    let Some(state) = state else {
        return HealthReport {
            ok: false,
            store_type: "log".to_owned(),
            checks,
            warnings,
        };
    };

    // 2. lifecycle.jsonl SHA-256 hash chain
    let lc_path = root.join(state.lifecycle_file());
    let audit = verify_lifecycle_file(&lc_path);
    if audit.valid {
        add(
            "lifecycle_chain",
            true,
            format!(
                "{} signed record(s) verified (head={}..)",
                audit.records,
                &audit.head_sig[..12.min(audit.head_sig.len())]
            ),
        );
    } else {
        add(
            "lifecycle_chain",
            false,
            format!(
                "SHA-256 hash chain verification failed after {} valid record(s) in {}",
                audit.records,
                state.lifecycle_file()
            ),
        );
    }

    // Load lifecycle state (best-effort) to inspect compaction ratio & tombstone consistency.
    let mut lc_state = LifecycleState::default();
    if let Ok(bytes) = fs::read(&lc_path) {
        for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            if let Ok(v) = serde_json::from_slice::<Value>(line) {
                let _ = lc_state.apply_record(&v);
            }
        }
    }

    // 3. entries-*.jsonl files
    let mut entries_total = 0usize;
    let mut entries_bad = 0usize;
    let mut expired_count = 0usize;
    let now = now_ms();
    if let Ok(current) = number(&state.pending) {
        let start = state.min_entries.max(1);
        for n in start..=current {
            let path = root.join(entries_name(n));
            if let Ok(bytes) = fs::read(&path) {
                for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                    match serde_json::from_slice::<Value>(line)
                        .ok()
                        .and_then(|v| entry_from_json(&v).ok())
                    {
                        Some(e) => {
                            entries_total += 1;
                            if !lc_state.forgotten_ids.contains(&e.id)
                                && lc_state.is_expired(&e, None, now)
                            {
                                expired_count += 1;
                            }
                        }
                        None => entries_bad += 1,
                    }
                }
            }
        }
        if entries_bad == 0 {
            add(
                "entries_index",
                true,
                format!("{entries_total} entry record(s) readable"),
            );
        } else {
            add(
                "entries_index",
                false,
                format!("{entries_bad} corrupt line(s) in entries-*.jsonl"),
            );
        }
    } else {
        add(
            "entries_index",
            false,
            format!("invalid pending filename in state.json: {}", state.pending),
        );
    }

    // 4. Shards & manifest integrity
    let shards = state.shards();
    if shards.is_empty() {
        add("shards_and_manifest", true, "no indexed shards yet (pending only)".into());
    } else {
        let manifest_path = root.join(MANIFEST_FILE);
        let mut shard_errors: Vec<String> = Vec::new();
        match fs::read(&manifest_path)
            .map_err(Error::from)
            .and_then(|b| crate::shard::Manifest::from_json_bytes(&b))
        {
            Ok(m) => {
                let m_names: Vec<&str> = m.shards.iter().map(|s| s.name.as_str()).collect();
                let s_names: Vec<&str> = shards.iter().map(String::as_str).collect();
                if m_names != s_names {
                    shard_errors.push(format!(
                        "manifest.json shard list ({}) does not match state.json ({})",
                        m_names.len(),
                        s_names.len()
                    ));
                }
            }
            Err(e) => shard_errors.push(format!("manifest.json unreadable: {e}")),
        }
        for sh in &shards {
            let sdir = root.join(sh);
            if !sdir.is_dir() {
                shard_errors.push(format!("missing shard dir {sh}"));
                continue;
            }
            for req in [META_FILE, DOCS_FILE, DOCS_IDX_FILE, DICT_FILE, POSTINGS_FILE] {
                if !sdir.join(req).is_file() {
                    shard_errors.push(format!("{sh}/{req} missing"));
                }
            }
            if let Ok(mb) = fs::read(sdir.join(META_FILE)) {
                if let Err(e) = decode_meta(&mb) {
                    shard_errors.push(format!("{sh}/{META_FILE} corrupt: {e}"));
                }
            }
        }
        if shard_errors.is_empty() {
            add(
                "shards_and_manifest",
                true,
                format!("{} shard(s) and manifest verified", shards.len()),
            );
        } else {
            add("shards_and_manifest", false, shard_errors.join("; "));
        }
    }

    // 5. Tombstones sidecar integrity
    let ts_path = root.join(TOMBSTONES_FILE);
    if ts_path.exists() {
        match fs::read(&ts_path)
            .map_err(Error::from)
            .and_then(|b| decode_tombstones(&b))
        {
            Ok(ts) => {
                let ts_ids: HashSet<&str> = ts.doc_ids().iter().map(String::as_str).collect();
                let lc_ids: HashSet<&str> =
                    lc_state.forgotten_ids.iter().map(String::as_str).collect();
                if ts_ids != lc_ids {
                    warnings.push(format!(
                        "tombstones.bin ({} ids) differs from lifecycle journal ({} forgotten ids); run search or compact to resync",
                        ts_ids.len(),
                        lc_ids.len()
                    ));
                }
                add(
                    "tombstones",
                    true,
                    format!("tombstones.bin decoded ({} entries)", ts.len()),
                );
            }
            Err(e) => {
                add("tombstones", false, format!("corrupt tombstones.bin: {e}"));
            }
        }
    } else if !lc_state.forgotten_ids.is_empty() && !shards.is_empty() {
        warnings.push(format!(
            "{} forgotten entry(ies) recorded in lifecycle journal without root tombstones.bin",
            lc_state.forgotten_ids.len()
        ));
        add("tombstones", true, "no root tombstones.bin (enforced via lifecycle journal)".into());
    } else {
        add("tombstones", true, "0 active tombstones".into());
    }

    // 6. Compaction ratio & uncompacted redaction check
    let forgotten_cnt = lc_state.forgotten_ids.len();
    let redacted_cnt = lc_state.redactions_by_entry.len();
    let stale = forgotten_cnt + expired_count + redacted_cnt;
    let stale_pct = if entries_total > 0 {
        (stale as f64 / entries_total as f64) * 100.0
    } else {
        0.0
    };
    if redacted_cnt > 0 {
        warnings.push(format!(
            "{redacted_cnt} entry(ies) have pending redactions not yet physically purged; run `excellentdb compact`"
        ));
    }
    if entries_total > 0 && stale_pct >= 20.0 {
        warnings.push(format!(
            "stale/pending compaction ratio is {stale_pct:.1}% ({stale}/{entries_total} entries forgotten/expired/redacted); run `excellentdb compact`"
        ));
    }
    add(
        "compaction_ratio",
        true,
        format!(
            "stale={stale}/{entries_total} ({stale_pct:.1}%, forgotten={forgotten_cnt}, expired={expired_count}, redacted={redacted_cnt})"
        ),
    );

    HealthReport {
        ok: all_ok,
        store_type: "log".to_owned(),
        checks,
        warnings,
    }
}

/// Current wall-clock time as Unix milliseconds.
pub fn now_unix_ms() -> u64 {
    now_ms()
}

/// Format Unix milliseconds as an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_iso_ms(ms: u64) -> String {
    let (days, secs) = ((ms / 86_400_000) as i64, ms / 1000 % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

/// Parse a timestamp string into Unix milliseconds:
/// - Unix ms integer (e.g. `1764547200000`)
/// - Relative duration (`7d`, `24h`, `30m`, `60s`, `2w`, `500ms`, `now`, `today`, `yesterday`)
/// - ISO-8601 date or datetime (`2026-12-01`, `2026-12-01T12:30:00Z`, `2026-12-01 12:30:00+02:00`)
pub fn parse_time_ms(input: &str, now_ms: u64) -> Result<u64> {
    parse_time_ms_inner(input, now_ms, false)
}

/// Same as [`parse_time_ms`], except bare `YYYY-MM-DD` dates resolve to end-of-day UTC
/// (`23:59:59.999Z`) so `--until 2026-12-01` is inclusive of that calendar day.
pub fn parse_until_ms(input: &str, now_ms: u64) -> Result<u64> {
    parse_time_ms_inner(input, now_ms, true)
}

fn parse_time_ms_inner(input: &str, now_ms: u64, date_end_of_day: bool) -> Result<u64> {
    let raw = input.trim();
    if raw.is_empty() {
        return Err(Error::InvalidInput("empty timestamp".into()));
    }
    let low = raw.to_ascii_lowercase();
    if low == "now" {
        return Ok(now_ms);
    }
    if low == "today" {
        let start = (now_ms / MS_PER_DAY) * MS_PER_DAY;
        return Ok(if date_end_of_day {
            start.saturating_add(MS_PER_DAY - 1)
        } else {
            start
        });
    }
    if low == "yesterday" {
        let start = ((now_ms / MS_PER_DAY).saturating_sub(1)) * MS_PER_DAY;
        return Ok(if date_end_of_day {
            start.saturating_add(MS_PER_DAY - 1)
        } else {
            start
        });
    }
    if raw.bytes().all(|b| b.is_ascii_digit()) {
        return raw
            .parse::<u64>()
            .map_err(|_| Error::InvalidInput(format!("invalid unix ms timestamp: {raw}")));
    }

    // Relative duration: `7d`, `24h`, `-7d`, `7d ago`, `30m`, `60s`, `2w`, `500ms`.
    let rel = low
        .strip_prefix('-')
        .unwrap_or(&low)
        .strip_suffix("ago")
        .unwrap_or(low.strip_prefix('-').unwrap_or(&low))
        .trim();
    for (suffix, unit_ms) in [
        ("ms", 1u64),
        ("s", 1_000u64),
        ("m", 60_000u64),
        ("h", 3_600_000u64),
        ("d", MS_PER_DAY),
        ("w", 7 * MS_PER_DAY),
    ] {
        if let Some(num) = rel.strip_suffix(suffix) {
            let num = num.trim();
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                let n: u64 = num
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid relative time: {raw}")))?;
                return Ok(now_ms.saturating_sub(n.saturating_mul(unit_ms)));
            }
        }
    }

    parse_iso8601_ms(raw, date_end_of_day)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m_i = i64::from(m);
    let d_i = i64::from(d);
    let doy = (153 * (m_i + if m_i > 2 { -3 } else { 9 }) + 2) / 5 + d_i - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn parse_iso8601_ms(raw: &str, date_end_of_day: bool) -> Result<u64> {
    let bad = || {
        Error::InvalidInput(format!(
            "invalid timestamp {raw:?} (expected ISO-8601 like 2026-12-01, relative like 7d/24h, or unix ms)"
        ))
    };
    let b = raw.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return Err(bad());
    }
    let y: i64 = raw[0..4].parse().map_err(|_| bad())?;
    let m: u32 = raw[5..7].parse().map_err(|_| bad())?;
    let d: u32 = raw[8..10].parse().map_err(|_| bad())?;
    if !(1..=12).contains(&m) || d == 0 || d > days_in_month(y, m) {
        return Err(bad());
    }
    let days = days_from_civil(y, m, d);
    if days < 0 {
        return Err(bad());
    }
    let base_ms = (days as u64).saturating_mul(MS_PER_DAY);
    if raw.len() == 10 {
        return Ok(if date_end_of_day {
            base_ms.saturating_add(MS_PER_DAY - 1)
        } else {
            base_ms
        });
    }
    let sep = b[10];
    if sep != b'T' && sep != b't' && sep != b' ' {
        return Err(bad());
    }
    let rest = &raw[11..];
    // Split optional timezone suffix (`Z`, `+HH:MM`, `-HH:MM`).
    let (time_part, tz_offset_ms): (&str, i64) = if let Some(t) = rest
        .strip_suffix('Z')
        .or_else(|| rest.strip_suffix('z'))
    {
        (t, 0)
    } else if let Some(pos) = rest.rfind(['+', '-']) {
        let sign = if rest.as_bytes()[pos] == b'+' { 1i64 } else { -1i64 };
        let tz = &rest[pos + 1..];
        let (tzh, tzm): (u64, u64) = if let Some((h, m)) = tz.split_once(':') {
            (h.parse().map_err(|_| bad())?, m.parse().map_err(|_| bad())?)
        } else if tz.len() == 4 {
            (
                tz[0..2].parse().map_err(|_| bad())?,
                tz[2..4].parse().map_err(|_| bad())?,
            )
        } else {
            return Err(bad());
        };
        if tzh > 23 || tzm > 59 {
            return Err(bad());
        }
        (&rest[..pos], sign * ((tzh * 3600 + tzm * 60) as i64) * 1000)
    } else {
        (rest, 0)
    };

    let (hms, frac_ms): (&str, u64) = if let Some((lhs, frac)) = time_part.split_once('.') {
        if frac.is_empty() || !frac.bytes().all(|c| c.is_ascii_digit()) {
            return Err(bad());
        }
        let mut padded = frac.chars().take(3).collect::<String>();
        while padded.len() < 3 {
            padded.push('0');
        }
        (lhs, padded.parse::<u64>().map_err(|_| bad())?)
    } else {
        (time_part, 0)
    };

    let parts: Vec<&str> = hms.split(':').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return Err(bad());
    }
    let hh: u64 = parts[0].parse().map_err(|_| bad())?;
    let mm: u64 = parts[1].parse().map_err(|_| bad())?;
    let ss: u64 = if parts.len() == 3 {
        parts[2].parse().map_err(|_| bad())?
    } else {
        0
    };
    if hh > 23 || mm > 59 || ss > 59 {
        return Err(bad());
    }
    let local_ms = base_ms
        .saturating_add((hh * 3600 + mm * 60 + ss) * 1000)
        .saturating_add(frac_ms);
    let utc_ms = (local_ms as i128) - (tz_offset_ms as i128);
    if utc_ms < 0 {
        return Err(bad());
    }
    Ok(utc_ms as u64)
}

fn dir_bytes(dir: &Path) -> Result<u64> {
    let mut n = 0;
    for e in fs::read_dir(dir)? {
        let e = e?;
        let m = e.metadata()?;
        n += if m.is_dir() {
            dir_bytes(&e.path())?
        } else {
            m.len()
        };
    }
    Ok(n)
}

/// Logs hold private work, so only their owner can read them (on Unix; elsewhere the folder's own rules apply).
fn create_private_dir(dir: &Path) -> Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn private(o: &mut OpenOptions) -> &mut OpenOptions {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}

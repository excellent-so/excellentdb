// SPDX-License-Identifier: Apache-2.0

//! An append-only session log on top of immutable shards.
//!
//! [`crate::ingest()`] builds a store once from a finished corpus. [`LogStore`] is for a store that keeps growing:
//! each append is written to a pending JSONL file and synced to disk before it returns, and the next search indexes
//! whatever is pending into a small tail shard. Once the pending file reaches the seal size, its shard is kept for
//! good and a new pending file starts. Every search runs over all shards with corpus-wide statistics.
//!
//! `state.json` is the only commit point. It names the sealed shards, the tail shard and the pending file, and is
//! replaced atomically, so a crash at any step leaves the previous state readable. One lock file serializes
//! processes, so several agents can share a store.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::format::{MANIFEST_FILE, ROUTING_FILE, TRIGRAMS_FILE};
use crate::ingest::{
    finalize_sharded_from_sidecars, ingest_reader_single_shard, BoilerplateTable, IngestOptions,
    ShardOptions, Step,
};
use crate::query::{Mode, Query};
use crate::shard::MultiStore;

const STATE_FILE: &str = "state.json";
const LOCK_FILE: &str = "lock";
const FORMAT: &str = "excellentdb-log";
const VERSION: u64 = 1;

/// Pending bytes at which the tail shard is sealed (default 16 MiB).
pub const DEFAULT_SEAL_BYTES: u64 = 16 * 1024 * 1024;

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
}

/// A search result with the entry it came from.
#[derive(Debug, Clone)]
pub struct LogHit {
    pub entry: LogEntry,
    pub score: f32,
    /// Role of the turn the snippet is from.
    pub role: String,
    pub snippet: String,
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
}

#[derive(Debug, Clone, Default)]
struct State {
    next: u64,
    sealed: Vec<String>,
    tail: Option<String>,
    /// Pending bytes the tail shard covers.
    tail_bytes: u64,
    pending: String,
}

impl State {
    fn shards(&self) -> Vec<String> {
        self.sealed.iter().chain(self.tail.iter()).cloned().collect()
    }

    fn to_json(&self) -> Value {
        json!({"format": FORMAT, "version": VERSION, "next": self.next, "sealed": self.sealed,
               "tail": self.tail, "tail_bytes": self.tail_bytes, "pending": self.pending})
    }

    fn from_json(v: &Value) -> Result<Self> {
        let bad = || Error::Format("state.json is not a readable excellentdb log state".into());
        if v["format"] != FORMAT || v["version"].as_u64() != Some(VERSION) {
            return Err(Error::Format("not an ExcellentDB log, or a newer version of one".into()));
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
                .any(|e| e.file_name() != LOCK_FILE && !e.file_name().to_string_lossy().ends_with(".tmp"));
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
            state: State::default(),
            entries: Vec::new(),
            places: Vec::new(),
            by_id: HashMap::new(),
            by_session: HashMap::new(),
            read: HashMap::new(),
            store: None,
        };
        let _lock = log.lock()?;
        if !log.root.join(STATE_FILE).exists() {
            log.write_state(State {
                next: 1,
                pending: pending_name(1),
                ..State::default()
            })?;
        }
        log.refresh()?;
        Ok(log)
    }

    /// Append turns to a session and sync them to disk. Returns the new entry.
    pub fn append(&mut self, session: &str, project: &str, turns: &[Step]) -> Result<LogEntry> {
        let _lock = self.lock()?;
        self.refresh()?;
        let e = self.write_entry(session, project, turns)?;
        self.sync_pending()?;
        self.seal_if_full()?;
        Ok(e)
    }

    /// Bring a session up to `turns`: append only the turns after the ones already logged. Returns `None` when
    /// nothing is new. Fails if the logged turns are not a prefix of `turns`. Call [`LogStore::sync`] after a batch.
    pub fn sync_session(&mut self, session: &str, project: &str, turns: &[Step]) -> Result<Option<LogEntry>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let have = self.session_turns_locked(session)?;
        if have.len() > turns.len() || have != turns[..have.len()] {
            return Err(Error::InvalidInput(format!(
                "session {session} was logged with different turns; log the new version under another session id"
            )));
        }
        if have.len() == turns.len() {
            return Ok(None);
        }
        let e = self.write_entry(session, project, &turns[have.len()..])?;
        self.seal_if_full()?;
        Ok(Some(e))
    }

    /// Sync pending appends to disk.
    pub fn sync(&mut self) -> Result<()> {
        let _lock = self.lock()?;
        self.refresh()?;
        self.sync_pending()
    }

    /// Search every logged turn, newest appends included. `project` keeps only that project's entries.
    pub fn search(&mut self, text: &str, mode: Mode, k: usize, project: Option<&str>) -> Result<Vec<LogHit>> {
        let _lock = self.lock()?;
        self.refresh()?;
        self.index_pending()?;
        if self.entries.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        self.open_store()?;
        let store = &self.store.as_ref().expect("opened above").1;
        // The project filter runs after ranking, so widen until k survive or everything was ranked.
        let total = self.entries.len();
        let mut want = if project.is_some() { (k * 8).min(total) } else { k.min(total) };
        loop {
            let hits = store.search(&Query::new(text, mode, want))?;
            let exhausted = want >= total;
            let kept: Vec<_> = hits
                .iter()
                .filter_map(|h| self.by_id.get(&h.id).map(|&i| (i, h.score)))
                .filter(|(i, _)| project.is_none_or(|p| self.entries[*i].project == p))
                .take(k)
                .collect();
            if kept.len() == k || exhausted {
                return kept
                    .into_iter()
                    .map(|(i, score)| {
                        let entry = self.entries[i].clone();
                        let turns = decode(&store.get(&entry.id)?.ok_or_else(|| Error::NotFound(entry.id.clone()))?)?;
                        let (role, snippet) = snippet(&turns, text);
                        Ok(LogHit { entry, score, role, snippet })
                    })
                    .collect();
            }
            want = (want * 4).min(total);
        }
    }

    /// The entry with this id and its turns, exactly as they were appended.
    pub fn get(&mut self, id: &str) -> Result<Option<(LogEntry, Vec<Step>)>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let Some(&i) = self.by_id.get(id) else {
            return Ok(None);
        };
        let turns = self.read_turns(&[i])?;
        Ok(Some((self.entries[i].clone(), turns)))
    }

    /// Every turn of a session, in order.
    pub fn session_turns(&mut self, session: &str) -> Result<Vec<Step>> {
        let _lock = self.lock()?;
        self.refresh()?;
        self.session_turns_locked(session)
    }

    /// Sessions, most recently appended first.
    pub fn sessions(&mut self, project: Option<&str>) -> Result<Vec<LogSession>> {
        let _lock = self.lock()?;
        self.refresh()?;
        let mut out: Vec<LogSession> = self
            .by_session
            .iter()
            .map(|(session, ix)| {
                let first = &self.entries[ix[0]];
                LogSession {
                    session: session.clone(),
                    project: first.project.clone(),
                    entries: ix.len() as u64,
                    turns: ix.iter().map(|&i| self.entries[i].turns).sum(),
                    first_ms: first.at_ms,
                    last_ms: self.entries[*ix.last().expect("never empty")].at_ms,
                }
            })
            .filter(|s| project.is_none_or(|p| s.project == p))
            .collect();
        out.sort_by(|a, b| b.last_ms.cmp(&a.last_ms).then_with(|| a.session.cmp(&b.session)));
        Ok(out)
    }

    /// Number of entries, and bytes on disk.
    pub fn size(&mut self) -> Result<(usize, u64)> {
        let _lock = self.lock()?;
        self.refresh()?;
        Ok((self.entries.len(), dir_bytes(&self.root)?))
    }

    fn lock(&self) -> Result<Lock> {
        let f = private(OpenOptions::new().create(true).truncate(false).write(true)).open(self.root.join(LOCK_FILE))?;
        f.lock()?;
        Ok(Lock(f))
    }

    /// Reload state another process may have changed, and read entries added since.
    fn refresh(&mut self) -> Result<()> {
        self.state = State::from_json(&serde_json::from_slice(&fs::read(self.root.join(STATE_FILE))?)?)?;
        // The pending file number is in its name; every number from 1 up to it has an entries file.
        let current = number(&self.state.pending)?;
        for n in 1..=current {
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
                let offset = v[6].as_u64().ok_or_else(|| Error::Format("unreadable line in an entries file".into()))?;
                self.add_entry(entry_from_json(&v)?, (n, offset));
            }
            self.read.insert(name, from + whole as u64);
        }
        self.recover_pending()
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

    fn write_entry(&mut self, session: &str, project: &str, turns: &[Step]) -> Result<LogEntry> {
        if session.is_empty() || session.len() > 200 || session.contains(['#', '\n']) {
            return Err(Error::InvalidInput("a session id needs 1 to 200 bytes, with no # or line break".into()));
        }
        if turns.is_empty() || turns.iter().all(|t| t.text.trim().is_empty()) {
            return Err(Error::InvalidInput("nothing to log: every turn is empty".into()));
        }
        let prior = self.by_session.get(session);
        if let Some(ix) = prior {
            let was = &self.entries[ix[0]].project;
            if was != project {
                return Err(Error::InvalidInput(format!("session {session} belongs to project {was:?}, not {project:?}")));
            }
        }
        let seq = prior.map_or(0, |ix| ix.len() as u64) + 1;
        let entry = LogEntry {
            id: format!("{session}#{seq}"),
            session: session.to_owned(),
            project: project.to_owned(),
            seq,
            at_ms: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64),
            turns: turns.len() as u64,
        };
        // The store returns a document as its steps joined by line breaks, without roles. The first step is a header
        // with each turn's role and byte length, so turns come back exactly.
        let header = json!({"session": session, "seq": seq, "at": entry.at_ms,
            "turns": turns.iter().map(|t| json!([t.role, t.text.len()])).collect::<Vec<_>>()});
        let mut steps = vec![json!({"r": "meta", "t": header.to_string()})];
        steps.extend(turns.iter().map(|t| json!({"r": t.role, "t": t.text})));
        let mut line = json!({"id": entry.id, "repo": project, "steps": steps}).to_string();
        line.push('\n');
        let mut f = private(OpenOptions::new().create(true).append(true)).open(self.root.join(&self.state.pending))?;
        let offset = f.metadata()?.len();
        f.write_all(line.as_bytes())?;
        self.write_entry_line(&entry, offset)?;
        self.read.insert(self.state.pending.clone(), offset + line.len() as u64);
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
        let mut line = json!([e.id, e.session, e.project, e.seq, e.at_ms, e.turns, offset]).to_string();
        line.push('\n');
        f.write_all(line.as_bytes())?;
        self.read.insert(name, known + line.len() as u64);
        Ok(())
    }

    fn sync_pending(&self) -> Result<()> {
        // Opened for writing: Windows refuses to flush a file that was opened only for reading.
        if let Ok(f) = OpenOptions::new().write(true).open(self.root.join(&self.state.pending)) {
            f.sync_data()?;
        }
        Ok(())
    }

    /// Keep the pending file, and so every later index of it, small.
    fn seal_if_full(&mut self) -> Result<()> {
        if self.read.get(&self.state.pending).is_some_and(|&n| n >= self.seal_bytes) {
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
            ingest_reader_single_shard(File::open(&pending)?, &dir, &name, self.sidecar(&name), &options)?;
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
        // Only after the commit: what the old state used and the new one doesn't.
        if let Some(tail) = old.tail.filter(|t| self.state.tail.as_ref() != Some(t) && !self.state.sealed.contains(t)) {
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
        crate::shard::Manifest::from_json_bytes(&bytes)
            .is_ok_and(|m| m.shards.iter().map(|s| s.name.as_str()).eq(shards.iter().map(String::as_str)))
    }

    fn sidecar(&self, shard: &str) -> PathBuf {
        self.root.join("sidecars").join(format!("{shard}.sc"))
    }

    fn write_state(&mut self, state: State) -> Result<()> {
        let tmp = self.root.join("state.json.tmp");
        let mut f = private(OpenOptions::new().create(true).truncate(true).write(true)).open(&tmp)?;
        f.write_all(state.to_json().to_string().as_bytes())?;
        f.sync_all()?;
        fs::rename(&tmp, self.root.join(STATE_FILE))?;
        self.state = state;
        Ok(())
    }

    fn session_turns_locked(&mut self, session: &str) -> Result<Vec<Step>> {
        let ix = self.by_session.get(session).cloned().unwrap_or_default();
        self.read_turns(&ix)
    }

    /// Turns of these entries, from the pending file when they are there, else from their shard.
    fn read_turns(&mut self, ix: &[usize]) -> Result<Vec<Step>> {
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
            let id = &self.entries[i].id.clone();
            if file == current {
                let mut f = File::open(self.root.join(&self.state.pending))?;
                f.seek(SeekFrom::Start(offset))?;
                let mut line = String::new();
                BufReader::new(f).read_line(&mut line)?;
                let v: Value = serde_json::from_str(&line)?;
                if v["id"] != id.as_str() {
                    return Err(Error::Format(format!("the pending file doesn't hold {id} where expected")));
                }
                out.extend(steps_of(&v)?);
            } else {
                self.open_store()?;
                let store = &self.store.as_ref().expect("opened above").1;
                out.extend(decode(&store.get(id)?.ok_or_else(|| Error::NotFound(id.clone()))?)?);
            }
        }
        Ok(out)
    }

    /// Open the published shards, or keep the ones already open if they are current.
    fn open_store(&mut self) -> Result<()> {
        let shards = self.state.shards();
        if self.store.as_ref().is_none_or(|(s, _)| *s != shards) {
            self.store = Some((shards, MultiStore::open(&self.root)?));
        }
        Ok(())
    }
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
    Ok(LogEntry { id: s(0)?, session: s(1)?, project: s(2)?, seq: n(3)?, at_ms: n(4)?, turns: n(5)? })
}

fn entry_from_doc(v: &Value) -> Result<LogEntry> {
    let bad = || Error::Format("unreadable line in a pending file".into());
    let header: Value = serde_json::from_str(v["steps"][0]["t"].as_str().ok_or_else(bad)?)?;
    Ok(LogEntry {
        id: v["id"].as_str().ok_or_else(bad)?.to_owned(),
        session: header["session"].as_str().ok_or_else(bad)?.to_owned(),
        project: v["repo"].as_str().ok_or_else(bad)?.to_owned(),
        seq: header["seq"].as_u64().ok_or_else(bad)?,
        at_ms: header["at"].as_u64().ok_or_else(bad)?,
        turns: header["turns"].as_array().ok_or_else(bad)?.len() as u64,
    })
}

fn steps_of(v: &Value) -> Result<Vec<Step>> {
    v["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .skip(1)
        .map(|s| match (s["r"].as_str(), s["t"].as_str()) {
            (Some(r), Some(t)) => Ok(Step { role: r.to_owned(), text: t.to_owned() }),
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
        let (role, len) = (t[0].as_str().ok_or_else(bad)?, t[1].as_u64().ok_or_else(bad)? as usize);
        let text = rest.get(..len).ok_or_else(bad)?;
        out.push(Step { role: role.to_owned(), text: text.to_owned() });
        rest = rest[len..].strip_prefix('\n').unwrap_or(&rest[len..]);
    }
    Ok(out)
}

/// About 300 characters around the turn text that holds the most query words.
fn snippet(turns: &[Step], query: &str) -> (String, String) {
    const WIDTH: usize = 300;
    let words: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.len() > 1)
        .map(str::to_lowercase)
        .collect();
    let best = turns
        .iter()
        .map(|t| {
            let low = t.text.to_lowercase();
            (words.iter().filter(|w| low.contains(w.as_str())).count(), t, low)
        })
        .reduce(|a, b| if b.0 > a.0 { b } else { a });
    let Some((_, turn, low)) = best else {
        return (String::new(), String::new());
    };
    // Lowercasing can change byte lengths, so count characters.
    let at = words.iter().filter_map(|w| low.find(w.as_str())).min().unwrap_or(0);
    let start = low[..at].chars().count().saturating_sub(WIDTH / 4);
    let mut s: String = turn.text.chars().skip(start).take(WIDTH).collect();
    if start > 0 {
        s.insert(0, '…');
    }
    if turn.text.chars().count() > start + WIDTH {
        s.push('…');
    }
    (turn.role.clone(), s)
}

fn dir_bytes(dir: &Path) -> Result<u64> {
    let mut n = 0;
    for e in fs::read_dir(dir)? {
        let e = e?;
        let m = e.metadata()?;
        n += if m.is_dir() { dir_bytes(&e.path())? } else { m.len() };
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

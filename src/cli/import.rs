// SPDX-License-Identifier: Apache-2.0

//! `excellentdb import`: reads coding-agent session logs, never changing them, and saves each session to the log.
//! With `--print` it writes JSONL (`{"id","instance_id","repo","resolved","steps":[{"r","t"}]}`) for `ingest` instead.

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use excellentdb::log::{EntryMeta, LogStore};
use excellentdb::Error;
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Provider {
    Claude,
    Codex,
    Antigravity,
    Grok,
    Cursor,
}

impl Provider {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "claude" => Ok(Self::Claude),
            "codex" => Ok(Self::Codex),
            "agy" | "antigravity" => Ok(Self::Antigravity),
            "grok" => Ok(Self::Grok),
            "cursor" => Ok(Self::Cursor),
            other => Err(format!(
                "unknown agent '{other}' (expected claude, codex, cursor, grok or antigravity)"
            )),
        }
    }

    pub(super) const ALL: [Self; 5] = [Self::Claude, Self::Codex, Self::Cursor, Self::Grok, Self::Antigravity];

    pub(super) fn title(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex",
            Self::Antigravity => "Antigravity",
            Self::Grok => "Grok",
            Self::Cursor => "Cursor",
        }
    }

    pub(super) fn arg(self) -> &'static str {
        if self == Self::Antigravity { "antigravity" } else { self.as_str() }
    }

    /// Where this agent keeps its sessions, if that folder exists.
    pub(super) fn folder(self) -> Option<PathBuf> {
        let home = super::home().ok()?;
        let set = |var: &str, dir: &str| {
            env::var_os(var).filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| home.join(dir))
        };
        let dir = match self {
            Self::Claude => set("CLAUDE_CONFIG_DIR", ".claude").join("projects"),
            Self::Codex => set("CODEX_HOME", ".codex").join("sessions"),
            Self::Antigravity => home.join(".gemini/antigravity-cli/brain"),
            Self::Grok => home.join(".grok/sessions"),
            Self::Cursor => home.join(".cursor/projects"),
        };
        dir.is_dir().then_some(dir)
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Antigravity => "agy",
            Self::Grok => "grok",
            Self::Cursor => "cursor",
        }
    }
}

#[derive(Default)]
struct ImportStats {
    provider: String,
    files_seen: u64,
    files_imported: u64,
    files_skipped: u64,
    skip_reasons: BTreeMap<String, u64>,
    raw_bytes_imported: u64,
    raw_bytes_read: u64,
    decompressed_bytes_read: u64,
    text_bytes: u64,
    emitted_jsonl_bytes: u64,
    steps_total: u64,
    bad_json_lines: u64,
}

impl ImportStats {
    fn skip(&mut self, reason: &str) {
        self.files_skipped += 1;
        *self.skip_reasons.entry(reason.to_owned()).or_insert(0) += 1;
    }

    fn to_json(&self) -> Value {
        let approx_tokens = ((self.text_bytes as f64) / 3.7).round() as u64;
        json!({
            "provider": self.provider,
            "files_seen": self.files_seen,
            "files_imported": self.files_imported,
            "files_skipped": self.files_skipped,
            "skip_reasons": self.skip_reasons,
            "raw_bytes_imported": self.raw_bytes_imported,
            "raw_bytes_read": self.raw_bytes_read,
            "decompressed_bytes_read": self.decompressed_bytes_read,
            "text_bytes": self.text_bytes,
            "approx_tokens": approx_tokens,
            "token_model": "approx_utf8_bytes_div_3.7",
            "emitted_jsonl_bytes": self.emitted_jsonl_bytes,
            "steps_total": self.steps_total,
            "bad_json_lines": self.bad_json_lines,
        })
    }
}

struct StepOut {
    r: &'static str,
    t: String,
}

struct Config {
    provider: Provider,
    inputs: Vec<PathBuf>,
    stats_out: Option<PathBuf>,
    id_map: Option<PathBuf>,
}

/// Where imported sessions go.
enum Sink<'a> {
    Print(BufWriter<io::Stdout>),
    Log(&'a mut Saver),
}

/// Saves sessions to the log, counting what changed.
struct Saver {
    log: LogStore,
    project: Option<String>,
    added: u64,
    unchanged: u64,
    skipped: u64,
}

impl Saver {
    fn save(
        &mut self,
        id: &str,
        project: &str,
        steps: &Value,
        meta: &EntryMeta,
    ) -> excellentdb::Result<()> {
        let turns = super::mcp::turns_from(steps, "r", "t")?;
        match self
            .log
            .sync_session_with_meta(id, self.project.as_deref().unwrap_or(project), &turns, meta)
        {
            Ok(Some(_)) => self.added += 1,
            Ok(None) => self.unchanged += 1,
            Err(Error::InvalidInput(why)) => {
                self.skipped += 1;
                eprintln!("skipped {id}: {why}");
            }
            Err(e) => return Err(e),
        }
        Ok(())
    }

    /// JSONL already in this database's format, from a file or stdin.
    fn jsonl(&mut self, from: &str) -> excellentdb::Result<()> {
        let input: Box<dyn BufRead> = match from {
            "-" => Box::new(io::stdin().lock()),
            path => Box::new(BufReader::new(File::open(path)?)),
        };
        for (n, line) in input.lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(&line)?;
            let id = v["id"]
                .as_str()
                .ok_or_else(|| Error::InvalidInput(format!("line {}: no id", n + 1)))?;
            let session = v["session"].as_str().unwrap_or(id);
            let project = v["project"]
                .as_str()
                .or_else(|| v["repo"].as_str())
                .unwrap_or("");
            let tags: Vec<String> = v["tags"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            let meta = EntryMeta {
                repo: v["repo"].as_str().filter(|s| !s.is_empty()).map(str::to_owned),
                author: v["author"].as_str().filter(|s| !s.is_empty()).map(str::to_owned),
                agent: v["agent"].as_str().filter(|s| !s.is_empty()).map(str::to_owned),
                tags,
                at_ms: v["at_ms"].as_u64(),
            };
            self.save(session, project, &v["steps"], &meta)?;
        }
        Ok(())
    }
}

/// The name of the folder a session ran in, from the first `cwd` its log gives.
fn session_project(path: &Path) -> Option<String> {
    let lines = BufReader::new(File::open(path).ok()?).lines().take(50).map_while(Result::ok);
    let cwd = lines.filter(|l| l.contains("\"cwd\"")).find_map(|l| {
        let v: Value = serde_json::from_str(&l).ok()?;
        v["cwd"].as_str().or_else(|| v["payload"]["cwd"].as_str()).map(str::to_owned)
    })?;
    cwd.rsplit(['/', '\\']).find(|s| !s.is_empty()).map(str::to_owned)
}

const HELP: &str = "\
excellentdb import: save the sessions your agents already have

USAGE:
  excellentdb import <claude|codex|cursor|grok|antigravity>... [--store DIR]
  excellentdb import --jsonl FILE [--store DIR]

OPTIONS:
  --input DIR      Read this folder in place of the agent's own (repeatable; one agent at a time)
  --store DIR      The log's folder (default: EXCELLENTDB_STORE, else ~/.excellentdb)
  --project NAME   Save every session under this project (default: the folder each session ran in)
  --jsonl FILE     Read traces as JSONL, one a line; - reads them from stdin
  --print          Write JSONL to stdout and save nothing, for `excellentdb ingest --input -`
  --stats-out FILE Write counts as JSON
  --id-map FILE    Write a TSV of trace ids and the files they came from

Run it again any time: it adds only what is new. Your agents' own files are read, never changed.
Logs can hold passwords, keys and private code, and text is stored as it is found, unencrypted.";

pub fn run(args: &[String]) -> excellentdb::Result<()> {
    let mut args = args.iter();
    let (mut agents, mut inputs) = (Vec::new(), Vec::new());
    let (mut store, mut project, mut jsonl, mut print) = (None, None, None, false);
    let (mut stats_out, mut id_map) = (None, None);
    while let Some(a) = args.next() {
        let mut value = || args.next().cloned().ok_or_else(|| Error::InvalidInput(format!("{a} needs a value")));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--input" => inputs.push(PathBuf::from(value()?)),
            "--store" => store = Some(value()?),
            "--project" => project = Some(value()?),
            "--jsonl" => jsonl = Some(value()?),
            "--print" => print = true,
            "--stats-out" => stats_out = Some(PathBuf::from(value()?)),
            "--id-map" => id_map = Some(PathBuf::from(value()?)),
            _ if a.starts_with('-') => return Err(super::unknown(a, "import")),
            _ => {
                let p = Provider::parse(a).map_err(Error::InvalidInput)?;
                if !agents.contains(&p) {
                    agents.push(p);
                }
            }
        }
    }
    let bad = |why: &str| Err(Error::InvalidInput(why.into()));
    if agents.is_empty() && jsonl.is_none() {
        println!("Say which sessions to import, for example: excellentdb import claude\n\nFound on this computer:");
        for p in Provider::ALL {
            if let Some(dir) = p.folder() {
                println!("  {:<12} {} ({})", p.arg(), p.title(), dir.display());
            }
        }
        return bad("nothing imported");
    }
    if jsonl.is_some() && (!agents.is_empty() || !inputs.is_empty() || print) {
        return bad("--jsonl reads traces by itself; leave out the agent, --input and --print");
    }
    if agents.len() > 1 && (!inputs.is_empty() || stats_out.is_some() || id_map.is_some()) {
        return bad("--input, --stats-out and --id-map take one agent at a time");
    }

    let mut saver = match print {
        true => None,
        false => Some(Saver { log: LogStore::open(super::log_dir(store)?)?, project, added: 0, unchanged: 0, skipped: 0 }),
    };
    if let (Some(from), Some(s)) = (&jsonl, &mut saver) {
        s.jsonl(from)?;
    }
    for provider in agents {
        let inputs = match inputs.is_empty() {
            false => inputs.clone(),
            true => vec![provider.folder().ok_or_else(|| {
                Error::InvalidInput(format!("no {} sessions found; give their folder with --input", provider.title()))
            })?],
        };
        let sink = match &mut saver {
            Some(s) => Sink::Log(s),
            None => Sink::Print(BufWriter::with_capacity(1 << 20, io::stdout())),
        };
        let cfg = Config { provider, inputs, stats_out: stats_out.clone(), id_map: id_map.clone() };
        scan(cfg, sink).map_err(Error::InvalidInput)?;
    }
    if let Some(mut s) = saver {
        s.log.sync()?;
        println!("{}", json!({"added": s.added, "unchanged": s.unchanged, "skipped": s.skipped}));
    }
    Ok(())
}

/// Pure-Rust SHA-256 (FIPS 180-4) so trace IDs are deterministic path hashes with zero extra crates.
fn sha256(data: &[u8]) -> [u8; 32] {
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
    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, b) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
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

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn make_trace_id(provider: Provider, rel_key: &str) -> String {
    let mut input = String::with_capacity(provider.as_str().len() + 1 + rel_key.len());
    input.push_str(provider.as_str());
    input.push(':');
    input.push_str(rel_key);
    let digest = sha256(input.as_bytes());
    let mut hex = String::with_capacity(provider.as_str().len() + 1 + 20);
    hex.push_str(provider.as_str());
    hex.push('-');
    for b in &digest[..10] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn is_sensitive_segment(seg: &str) -> bool {
    let low = seg.to_ascii_lowercase();
    if matches!(
        low.as_str(),
        ".excellent"
            | ".config"
            | ".env"
            | "auth.json"
            | "config.toml"
            | "argv.json"
            | "mcp.json"
            | "hooks.json"
            | "cookies"
            | "cookies.sqlite"
    ) {
        return true;
    }
    if low.starts_with(".env.")
        || low.ends_with(".age")
        || low.ends_with(".key")
        || low.ends_with(".pem")
        || low.ends_with(".p12")
        || low.ends_with(".lock")
        || low.ends_with(".sqlite-wal")
        || low.ends_with(".sqlite-shm")
        || low.ends_with(".db-wal")
        || low.ends_with(".db-shm")
    {
        return true;
    }
    for bad in [
        "auth.json",
        "credential",
        "secret",
        "oauth",
        "token",
        "cookie",
        "apikey",
        "api_key",
        "private_key",
    ] {
        if low.contains(bad) {
            return true;
        }
    }
    false
}

fn path_has_sensitive_component(rel: &Path) -> bool {
    for comp in rel.components() {
        if let Component::Normal(os) = comp {
            if let Some(s) = os.to_str() {
                if is_sensitive_segment(s) {
                    return true;
                }
            }
        }
    }
    false
}

/// A file a sync service keeps online only: reading it would download it.
fn is_cloud_placeholder(meta: &fs::Metadata) -> bool {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::MetadataExt;
        meta.len() > 0 && meta.blocks() == 0
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const OFFLINE: u32 = 0x1000;
        const RECALL_ON_DATA_ACCESS: u32 = 0x40_0000;
        meta.file_attributes() & (OFFLINE | RECALL_ON_DATA_ACCESS) != 0
    }
    // Linux has no such mark, and some of its filesystems report no blocks for small or new files.
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let _ = meta;
        false
    }
}

fn collect_files(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(PathBuf, PathBuf)>,
    stats: &mut ImportStats,
) {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => {
            stats.skip("unreadable_dir");
            return;
        }
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for path in entries {
        let rel = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => {
                stats.files_seen += 1;
                stats.skip("stat_error");
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            stats.files_seen += 1;
            stats.skip("symlink");
            continue;
        }
        if meta.is_dir() {
            if path_has_sensitive_component(&rel) {
                stats.files_seen += 1;
                stats.skip("blocked_sensitive");
                continue;
            }
            collect_files(root, &path, out, stats);
        } else if meta.is_file() {
            stats.files_seen += 1;
            if path_has_sensitive_component(&rel) {
                stats.skip("blocked_sensitive");
                continue;
            }
            if is_cloud_placeholder(&meta) {
                stats.skip("cloud_placeholder");
                continue;
            }
            out.push((path, rel));
        } else {
            stats.files_seen += 1;
            stats.skip("non_regular_file");
        }
    }
}

fn push_step(steps: &mut Vec<StepOut>, role: &'static str, text: String) {
    if text.trim().is_empty() {
        return;
    }
    steps.push(StepOut { r: role, t: text });
}

fn extract_content_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut parts: Vec<String> = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.trim().is_empty() {
                        parts.push(s.to_owned());
                    }
                } else if let Some(obj) = item.as_object() {
                    let btype = obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
                    if btype == "image" || btype == "input_image" {
                        parts.push("[image]".to_owned());
                    } else if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                        if !t.trim().is_empty() {
                            parts.push(t.to_owned());
                        }
                    } else if let Some(t) = obj.get("content").and_then(|x| x.as_str()) {
                        if !t.trim().is_empty() {
                            parts.push(t.to_owned());
                        }
                    } else if let Some(t) = obj.get("thinking").and_then(|x| x.as_str()) {
                        if !t.trim().is_empty() {
                            parts.push(format!("[thinking] {t}"));
                        }
                    }
                }
            }
            parts.join("\n")
        }
        Value::Object(obj) => {
            if let Some(t) = obj.get("text").and_then(|x| x.as_str()) {
                t.to_owned()
            } else if let Some(t) = obj.get("content").and_then(|x| x.as_str()) {
                t.to_owned()
            } else {
                serde_json::to_string(val).unwrap_or_default()
            }
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn parse_claude_reader<R: Read>(reader: R, stats: &mut ImportStats) -> io::Result<Vec<StepOut>> {
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut line = String::new();
    let mut steps = Vec::new();
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.decompressed_bytes_read += n as u64;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                stats.bad_json_lines += 1;
                continue;
            }
        };
        let ltype = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match ltype {
            "user" => {
                if let Some(msg) = v.get("message") {
                    match msg.get("content") {
                        Some(Value::String(s)) => push_step(&mut steps, "user", s.clone()),
                        Some(Value::Array(arr)) => {
                            for block in arr {
                                let bt = block.get("type").and_then(|x| x.as_str()).unwrap_or("");
                                match bt {
                                    "text" => {
                                        if let Some(t) = block.get("text").and_then(|x| x.as_str())
                                        {
                                            push_step(&mut steps, "user", t.to_owned());
                                        }
                                    }
                                    "tool_result" => {
                                        if let Some(c) = block.get("content") {
                                            let txt = extract_content_text(c);
                                            push_step(&mut steps, "tool", txt);
                                        }
                                    }
                                    "image" => push_step(&mut steps, "user", "[image]".to_owned()),
                                    _ => {
                                        let txt = extract_content_text(block);
                                        push_step(&mut steps, "user", txt);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            "assistant" => {
                if let Some(msg) = v.get("message") {
                    match msg.get("content") {
                        Some(Value::String(s)) => push_step(&mut steps, "assistant", s.clone()),
                        Some(Value::Array(arr)) => {
                            for block in arr {
                                let bt = block.get("type").and_then(|x| x.as_str()).unwrap_or("");
                                match bt {
                                    "text" => {
                                        if let Some(t) = block.get("text").and_then(|x| x.as_str())
                                        {
                                            push_step(&mut steps, "assistant", t.to_owned());
                                        }
                                    }
                                    "thinking" => {
                                        if let Some(t) =
                                            block.get("thinking").and_then(|x| x.as_str())
                                        {
                                            if !t.trim().is_empty() {
                                                push_step(
                                                    &mut steps,
                                                    "assistant",
                                                    format!("[thinking] {t}"),
                                                );
                                            }
                                        }
                                    }
                                    "tool_use" => {
                                        let name = block
                                            .get("name")
                                            .and_then(|x| x.as_str())
                                            .unwrap_or("tool");
                                        let inp = block
                                            .get("input")
                                            .map(|x| serde_json::to_string(x).unwrap_or_default())
                                            .unwrap_or_default();
                                        push_step(
                                            &mut steps,
                                            "assistant",
                                            format!("[tool_call: {name}] {inp}"),
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            "system" => {
                if let Some(c) = v.get("content") {
                    let txt = extract_content_text(c);
                    push_step(&mut steps, "system", txt);
                }
            }
            _ => {}
        }
    }
    Ok(steps)
}

fn parse_codex_reader<R: Read>(reader: R, stats: &mut ImportStats) -> io::Result<Vec<StepOut>> {
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut line = String::new();
    let mut steps = Vec::new();
    let mut fallback_events = Vec::new();
    let mut saw_response_item = false;

    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.decompressed_bytes_read += n as u64;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                stats.bad_json_lines += 1;
                continue;
            }
        };
        let ltype = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match ltype {
            "response_item" => {
                let Some(pl) = v.get("payload") else { continue };
                let pt = pl.get("type").and_then(|x| x.as_str()).unwrap_or("");
                saw_response_item = true;
                match pt {
                    "message" => {
                        let role = match pl.get("role").and_then(|x| x.as_str()).unwrap_or("") {
                            "user" => "user",
                            "assistant" => "assistant",
                            "system" | "developer" => "system",
                            _ => "assistant",
                        };
                        if let Some(c) = pl.get("content") {
                            push_step(&mut steps, role, extract_content_text(c));
                        }
                    }
                    "agent_message" => {
                        let txt = pl
                            .get("content")
                            .or_else(|| pl.get("text"))
                            .or_else(|| pl.get("message"))
                            .map(extract_content_text)
                            .unwrap_or_default();
                        push_step(&mut steps, "assistant", txt);
                    }
                    "reasoning" => {
                        // Extract plain summary/content text only; skip opaque encrypted_content blobs.
                        let mut parts = Vec::new();
                        if let Some(sum) = pl.get("summary") {
                            let s = extract_content_text(sum);
                            if !s.trim().is_empty() {
                                parts.push(s);
                            }
                        }
                        if let Some(c) = pl.get("content") {
                            let s = extract_content_text(c);
                            if !s.trim().is_empty() {
                                parts.push(s);
                            }
                        }
                        if !parts.is_empty() {
                            push_step(
                                &mut steps,
                                "assistant",
                                format!("[reasoning] {}", parts.join("\n")),
                            );
                        }
                    }
                    "function_call" => {
                        let name = pl.get("name").and_then(|x| x.as_str()).unwrap_or("function");
                        let args = pl
                            .get("arguments")
                            .and_then(|x| x.as_str())
                            .unwrap_or_default();
                        push_step(
                            &mut steps,
                            "assistant",
                            format!("[tool_call: {name}] {args}"),
                        );
                    }
                    "custom_tool_call" => {
                        let name = pl.get("name").and_then(|x| x.as_str()).unwrap_or("tool");
                        let inp = pl
                            .get("input")
                            .map(extract_content_text)
                            .unwrap_or_default();
                        push_step(
                            &mut steps,
                            "assistant",
                            format!("[tool_call: {name}] {inp}"),
                        );
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        if let Some(out) = pl.get("output") {
                            push_step(&mut steps, "tool", extract_content_text(out));
                        }
                    }
                    "local_shell_call" | "web_search_call" => {
                        if let Some(act) = pl.get("action") {
                            let s = serde_json::to_string(act).unwrap_or_default();
                            push_step(&mut steps, "assistant", format!("[tool_call: {pt}] {s}"));
                        }
                    }
                    _ => {}
                }
            }
            "event_msg" => {
                if !saw_response_item {
                    if let Some(pl) = v.get("payload") {
                        match pl.get("type").and_then(|x| x.as_str()).unwrap_or("") {
                            "user_message" => {
                                if let Some(m) = pl.get("message").and_then(|x| x.as_str()) {
                                    push_step(&mut fallback_events, "user", m.to_owned());
                                }
                            }
                            "agent_message" => {
                                if let Some(m) = pl.get("message").and_then(|x| x.as_str()) {
                                    push_step(&mut fallback_events, "assistant", m.to_owned());
                                }
                            }
                            "agent_reasoning" => {
                                if let Some(m) = pl.get("text").and_then(|x| x.as_str()) {
                                    push_step(
                                        &mut fallback_events,
                                        "assistant",
                                        format!("[reasoning] {m}"),
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if steps.is_empty() && !fallback_events.is_empty() {
        return Ok(fallback_events);
    }
    Ok(steps)
}

fn parse_grok_reader<R: Read>(reader: R, stats: &mut ImportStats) -> io::Result<Vec<StepOut>> {
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut line = String::new();
    let mut steps = Vec::new();
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.decompressed_bytes_read += n as u64;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                stats.bad_json_lines += 1;
                continue;
            }
        };
        let ltype = v
            .get("type")
            .or_else(|| v.get("role"))
            .and_then(|x| x.as_str())
            .unwrap_or("");
        match ltype {
            "system" => {
                if let Some(c) = v.get("content") {
                    push_step(&mut steps, "system", extract_content_text(c));
                }
            }
            "user" => {
                if let Some(c) = v.get("content") {
                    push_step(&mut steps, "user", extract_content_text(c));
                }
            }
            "assistant" => {
                if let Some(c) = v.get("content") {
                    push_step(&mut steps, "assistant", extract_content_text(c));
                }
                if let Some(tcs) = v.get("tool_calls").and_then(|x| x.as_array()) {
                    for tc in tcs {
                        let name = tc.get("name").and_then(|x| x.as_str()).unwrap_or("tool");
                        let args = tc
                            .get("arguments")
                            .map(extract_content_text)
                            .unwrap_or_default();
                        push_step(
                            &mut steps,
                            "assistant",
                            format!("[tool_call: {name}] {args}"),
                        );
                    }
                }
            }
            "reasoning" => {
                // Skip encrypted_content; extract readable summary/content text only.
                let mut parts = Vec::new();
                if let Some(sum) = v.get("summary") {
                    let s = extract_content_text(sum);
                    if !s.trim().is_empty() {
                        parts.push(s);
                    }
                }
                if let Some(c) = v.get("content") {
                    let s = extract_content_text(c);
                    if !s.trim().is_empty() {
                        parts.push(s);
                    }
                }
                if !parts.is_empty() {
                    push_step(
                        &mut steps,
                        "assistant",
                        format!("[reasoning] {}", parts.join("\n")),
                    );
                }
            }
            "tool_result" | "tool" => {
                if let Some(c) = v.get("content") {
                    push_step(&mut steps, "tool", extract_content_text(c));
                }
            }
            "backend_tool_call" => {
                if let Some(k) = v.get("kind") {
                    let name = k
                        .get("name")
                        .or_else(|| k.get("tool_type"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("tool");
                    let inp = k.get("input").map(extract_content_text).unwrap_or_default();
                    push_step(&mut steps, "assistant", format!("[tool_call: {name}] {inp}"));
                }
            }
            _ => {}
        }
    }
    Ok(steps)
}

fn parse_agy_reader<R: Read>(reader: R, stats: &mut ImportStats) -> io::Result<Vec<StepOut>> {
    let mut br = BufReader::with_capacity(256 * 1024, reader);
    let mut line = String::new();
    let mut steps = Vec::new();
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.decompressed_bytes_read += n as u64;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                stats.bad_json_lines += 1;
                continue;
            }
        };
        let src = v.get("source").and_then(|x| x.as_str()).unwrap_or("");
        let typ = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        let role = if src == "USER_EXPLICIT" || typ == "USER_INPUT" {
            "user"
        } else if src == "SYSTEM" || typ == "SYSTEM_MESSAGE" {
            "system"
        } else if typ == "PLANNER_RESPONSE" {
            "assistant"
        } else {
            "tool"
        };
        if let Some(c) = v.get("content") {
            push_step(&mut steps, role, extract_content_text(c));
        }
    }
    Ok(steps)
}

fn parse_cursor_jsonl_reader<R: Read>(
    reader: R,
    stats: &mut ImportStats,
) -> io::Result<Vec<StepOut>> {
    let mut br = BufReader::with_capacity(128 * 1024, reader);
    let mut line = String::new();
    let mut steps = Vec::new();
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        stats.decompressed_bytes_read += n as u64;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => {
                stats.bad_json_lines += 1;
                continue;
            }
        };
        let role = match v
            .get("role")
            .or_else(|| v.get("type"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
        {
            "user" | "human" => "user",
            "assistant" | "ai" | "model" => "assistant",
            "system" => "system",
            "tool" | "tool_result" => "tool",
            _ => continue,
        };
        let txt = v
            .get("text")
            .or_else(|| v.get("content"))
            .or_else(|| v.get("message").and_then(|m| m.get("content")))
            .map(extract_content_text)
            .unwrap_or_default();
        push_step(&mut steps, role, txt);
    }
    Ok(steps)
}

/// Why a Cursor database can't be read: Windows and many Linux systems come without the `sqlite3` command.
const NO_SQLITE3: &str = "sqlite3_not_installed";

/// A read-only SQLite URI for a path. Windows paths need forward slashes and one before the drive: file:///C:/x
fn sqlite_uri(path: &Path) -> String {
    let mut p = path.to_string_lossy().into_owned();
    if cfg!(windows) {
        p = p.replace('\\', "/");
        if p.as_bytes().get(1) == Some(&b':') {
            p.insert_str(0, "///");
        }
    }
    let p = p.replace('%', "%25").replace('?', "%3f").replace('#', "%23");
    format!("file:{p}?mode=ro&immutable=1")
}

fn parse_cursor_sqlite_readonly(path: &Path) -> Result<Vec<(String, Vec<StepOut>)>, String> {
    let uri = sqlite_uri(path);
    let tbl_out = Command::new("sqlite3")
        .arg("-readonly")
        .arg(&uri)
        .arg("SELECT name FROM sqlite_master WHERE type='table';")
        .output()
        .map_err(|e| match e.kind() {
            io::ErrorKind::NotFound => NO_SQLITE3.to_owned(),
            _ => format!("sqlite3 invoke: {e}"),
        })?;
    if !tbl_out.status.success() {
        return Err("sqlite3_failed".to_owned());
    }
    let tables: HashSet<String> = String::from_utf8_lossy(&tbl_out.stdout)
        .lines()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect();

    let mut traces = Vec::new();
    if tables.contains("conversation_summaries") {
        let out = Command::new("sqlite3")
            .arg("-readonly")
            .arg("-json")
            .arg(&uri)
            .arg("SELECT conversationId, title, tldr, overview, summaryBullets FROM conversation_summaries;")
            .output()
            .map_err(|e| format!("sqlite3 query: {e}"))?;
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let Ok(Value::Array(rows)) = serde_json::from_str::<Value>(txt.trim()) {
                for row in rows {
                    let cid = row
                        .get("conversationId")
                        .and_then(|x| x.as_str())
                        .unwrap_or("row");
                    let mut steps = Vec::new();
                    for key in ["title", "tldr", "overview", "summaryBullets"] {
                        if let Some(s) = row.get(key).and_then(|x| x.as_str()) {
                            push_step(&mut steps, "assistant", s.to_owned());
                        }
                    }
                    if !steps.is_empty() {
                        traces.push((cid.to_owned(), steps));
                    }
                }
            }
        }
    }
    Ok(traces)
}

fn open_and_parse_zst<F>(path: &Path, parse_fn: F) -> io::Result<Vec<StepOut>>
where
    F: FnOnce(&mut dyn Read) -> io::Result<Vec<StepOut>>,
{
    let file = File::open(path)?;
    #[cfg(feature = "zstd-c")]
    {
        let mut dec = zstd::stream::read::Decoder::new(BufReader::with_capacity(256 * 1024, file))?;
        parse_fn(&mut dec)
    }
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    {
        let mut br = BufReader::with_capacity(256 * 1024, file);
        let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut br)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("ruzstd: {e}")))?;
        parse_fn(&mut dec)
    }
}

fn emit_trace(
    sink: &mut Sink,
    id_map: &mut Option<BufWriter<File>>,
    provider: Provider,
    trace_id: &str,
    source_path: &Path,
    raw_bytes: u64,
    steps: Vec<StepOut>,
    stats: &mut ImportStats,
) -> io::Result<()> {
    let text_bytes: u64 = steps.iter().map(|s| s.t.len() as u64).sum();
    if steps.is_empty() || text_bytes == 0 {
        stats.skip("empty_trace");
        return Ok(());
    }
    let steps_json: Vec<Value> = steps
        .iter()
        .map(|s| json!({"r": s.r, "t": s.t}))
        .collect();
    let rec = json!({
        "id": trace_id,
        "instance_id": trace_id,
        "repo": provider.as_str(),
        "resolved": 0,
        "steps": steps_json,
    });
    let line = serde_json::to_string(&rec)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
    match sink {
        Sink::Print(w) => {
            w.write_all(line.as_bytes())?;
            w.write_all(b"\n")?;
        }
        Sink::Log(s) => {
            let project = session_project(source_path);
            let project = project.as_deref().unwrap_or(provider.as_str());
            let meta = EntryMeta {
                agent: Some(provider.as_str().to_owned()),
                ..EntryMeta::default()
            };
            s.save(trace_id, project, &rec["steps"], &meta)
                .map_err(|e| io::Error::other(e.to_string()))?;
        }
    }

    stats.files_imported += 1;
    stats.raw_bytes_imported += raw_bytes;
    stats.text_bytes += text_bytes;
    stats.emitted_jsonl_bytes += (line.len() + 1) as u64;
    stats.steps_total += steps.len() as u64;

    if let Some(map_w) = id_map.as_mut() {
        writeln!(
            map_w,
            "{}\t{}\t{}\t{}",
            trace_id,
            source_path.display(),
            raw_bytes,
            text_bytes
        )?;
    }
    Ok(())
}

fn scan(cfg: Config, mut out: Sink) -> Result<(), String> {
    let mut stats = ImportStats {
        provider: cfg.provider.as_str().to_owned(),
        ..Default::default()
    };

    let mut id_map = match &cfg.id_map {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            Some(BufWriter::new(File::create(p).map_err(|e| e.to_string())?))
        }
        None => None,
    };

    let mut seen_ids: HashSet<String> = HashSet::new();

    for (root_idx, root) in cfg.inputs.iter().enumerate() {
        if !root.exists() {
            stats.skip("missing_input_root");
            continue;
        }
        // For grok: if user passes top-level ~/.grok, restrict to sessions/ subdir automatically.
        let scan_root = if cfg.provider == Provider::Grok && root.join("sessions").is_dir() {
            root.join("sessions")
        } else {
            root.clone()
        };

        let mut files: Vec<(PathBuf, PathBuf)> = Vec::new();
        collect_files(&scan_root, &scan_root, &mut files, &mut stats);

        for (path, rel) in files {
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let raw_bytes = match fs::metadata(&path) {
                Ok(m) => m.len(),
                Err(_) => {
                    stats.skip("stat_error");
                    continue;
                }
            };

            let rel_str = format!("r{root_idx}:{}", rel.to_string_lossy());

            match cfg.provider {
                Provider::Claude => {
                    if ext != "jsonl" {
                        stats.skip("non_jsonl");
                        continue;
                    }
                    stats.raw_bytes_read += raw_bytes;
                    let steps = match File::open(&path).and_then(|f| parse_claude_reader(f, &mut stats)) {
                        Ok(s) => s,
                        Err(_) => {
                            stats.skip("read_error");
                            continue;
                        }
                    };
                    let tid = make_trace_id(cfg.provider, &rel_str);
                    if seen_ids.insert(tid.clone()) {
                        emit_trace(
                            &mut out,
                            &mut id_map,
                            cfg.provider,
                            &tid,
                            &path,
                            raw_bytes,
                            steps,
                            &mut stats,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                Provider::Codex => {
                    let is_zst = ext == "zst";
                    let is_jsonl = ext == "jsonl";
                    if !is_zst && !is_jsonl {
                        stats.skip("non_session_file");
                        continue;
                    }
                    stats.raw_bytes_read += raw_bytes;
                    let steps_res = if is_zst {
                        open_and_parse_zst(&path, |r| parse_codex_reader(r, &mut stats))
                    } else {
                        File::open(&path).and_then(|f| parse_codex_reader(f, &mut stats))
                    };
                    let steps = match steps_res {
                        Ok(s) => s,
                        Err(_) => {
                            stats.skip("read_or_decompress_error");
                            continue;
                        }
                    };
                    let tid = make_trace_id(cfg.provider, &rel_str);
                    if seen_ids.insert(tid.clone()) {
                        emit_trace(
                            &mut out,
                            &mut id_map,
                            cfg.provider,
                            &tid,
                            &path,
                            raw_bytes,
                            steps,
                            &mut stats,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                Provider::Grok => {
                    if fname != "chat_history.jsonl" {
                        stats.skip("auxiliary_session_file");
                        continue;
                    }
                    stats.raw_bytes_read += raw_bytes;
                    let steps = match File::open(&path).and_then(|f| parse_grok_reader(f, &mut stats)) {
                        Ok(s) => s,
                        Err(_) => {
                            stats.skip("read_error");
                            continue;
                        }
                    };
                    let tid = make_trace_id(cfg.provider, &rel_str);
                    if seen_ids.insert(tid.clone()) {
                        emit_trace(
                            &mut out,
                            &mut id_map,
                            cfg.provider,
                            &tid,
                            &path,
                            raw_bytes,
                            steps,
                            &mut stats,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                Provider::Antigravity => {
                    // Canonical local transcript is transcript_full.jsonl; skip truncated mirror and chunk mirrors.
                    if fname != "transcript_full.jsonl" {
                        if fname == "transcript.jsonl"
                            || rel.to_string_lossy().contains("/chunks/")
                        {
                            stats.skip("mirror_or_chunk_file");
                        } else if ext == "db" {
                            stats.skip("protobuf_db_covered_by_transcript");
                        } else {
                            stats.skip("non_transcript_file");
                        }
                        continue;
                    }
                    stats.raw_bytes_read += raw_bytes;
                    let steps = match File::open(&path).and_then(|f| parse_agy_reader(f, &mut stats)) {
                        Ok(s) => s,
                        Err(_) => {
                            stats.skip("read_error");
                            continue;
                        }
                    };
                    let tid = make_trace_id(cfg.provider, &rel_str);
                    if seen_ids.insert(tid.clone()) {
                        emit_trace(
                            &mut out,
                            &mut id_map,
                            cfg.provider,
                            &tid,
                            &path,
                            raw_bytes,
                            steps,
                            &mut stats,
                        )
                        .map_err(|e| e.to_string())?;
                    }
                }
                Provider::Cursor => {
                    if ext == "jsonl" {
                        stats.raw_bytes_read += raw_bytes;
                        let steps = match File::open(&path)
                            .and_then(|f| parse_cursor_jsonl_reader(f, &mut stats))
                        {
                            Ok(s) => s,
                            Err(_) => {
                                stats.skip("read_error");
                                continue;
                            }
                        };
                        let tid = make_trace_id(cfg.provider, &rel_str);
                        if seen_ids.insert(tid.clone()) {
                            emit_trace(
                                &mut out,
                                &mut id_map,
                                cfg.provider,
                                &tid,
                                &path,
                                raw_bytes,
                                steps,
                                &mut stats,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                    } else if ext == "db" || ext == "sqlite" || ext == "vscdb" {
                        stats.raw_bytes_read += raw_bytes;
                        match parse_cursor_sqlite_readonly(&path) {
                            Ok(rows) if rows.is_empty() => {
                                stats.skip("empty_sqlite_db");
                            }
                            Ok(rows) => {
                                let per_row_bytes = raw_bytes / (rows.len() as u64).max(1);
                                for (cid, steps) in rows {
                                    let tid = make_trace_id(
                                        cfg.provider,
                                        &format!("{rel_str}#{cid}"),
                                    );
                                    if seen_ids.insert(tid.clone()) {
                                        emit_trace(
                                            &mut out,
                                            &mut id_map,
                                            cfg.provider,
                                            &tid,
                                            &path,
                                            per_row_bytes,
                                            steps,
                                            &mut stats,
                                        )
                                        .map_err(|e| e.to_string())?;
                                    }
                                }
                            }
                            Err(why) if why == NO_SQLITE3 => {
                                if !stats.skip_reasons.contains_key(NO_SQLITE3) {
                                    eprintln!("Cursor databases skipped: install the sqlite3 command to read them.");
                                }
                                stats.skip(NO_SQLITE3);
                            }
                            Err(_) => {
                                stats.skip("sqlite_unreadable");
                            }
                        }
                    } else {
                        stats.skip("non_session_file");
                    }
                }
            }
        }
    }

    let printing = match &mut out {
        Sink::Print(w) => w.flush().map(|_| true).map_err(|e| e.to_string())?,
        Sink::Log(_) => false,
    };
    if let Some(mut m) = id_map {
        m.flush().map_err(|e| e.to_string())?;
    }

    let stats_json = serde_json::to_string_pretty(&stats.to_json()).map_err(|e| e.to_string())?;
    if let Some(p) = cfg.stats_out {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(&p, format!("{stats_json}\n")).map_err(|e| e.to_string())?;
    } else if printing {
        eprintln!("{stats_json}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_uris_hold_any_path() {
        assert_eq!(sqlite_uri(Path::new("/a b/50%?#.db")), "file:/a b/50%25%3f%23.db?mode=ro&immutable=1");
        #[cfg(windows)]
        assert_eq!(sqlite_uri(Path::new(r"C:\work\me\x.db")), "file:///C:/work/me/x.db?mode=ro&immutable=1");
    }

    #[test]
    fn test_sensitive_filter() {
        assert!(path_has_sensitive_component(Path::new("auth.json")));
        assert!(path_has_sensitive_component(Path::new("foo/.env.local")));
        assert!(path_has_sensitive_component(Path::new("secret_key.age")));
        assert!(path_has_sensitive_component(Path::new("mcp_credentials.json")));
        assert!(path_has_sensitive_component(Path::new("sessions/a/chat.lock")));
        assert!(!path_has_sensitive_component(Path::new(
            "sessions/abc/chat_history.jsonl"
        )));
    }

    #[test]
    fn test_deterministic_trace_id_no_path_leak() {
        let a = make_trace_id(Provider::Claude, "r0:proj/sess.jsonl");
        let b = make_trace_id(Provider::Claude, "r0:proj/sess.jsonl");
        let c = make_trace_id(Provider::Codex, "r0:proj/sess.jsonl");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("claude-"));
        assert!(!a.contains("proj"));
        assert!(!a.contains("sess"));
    }

    #[test]
    fn test_parse_claude_and_codex_and_grok_and_agy() {
        let mut st = ImportStats::default();
        let claude_sample = concat!(
            r#"{"type":"user","message":{"role":"user","content":"Fix the parser"}}"#, "\n",
            r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"Inspecting code"},{"type":"tool_use","name":"read","input":{"f":"a.rs"}},{"type":"text","text":"Done."}]}}"#, "\n",
            r#"{"type":"user","message":{"role":"user","content":[{"type":"tool_result","content":"file contents"}]}}"#, "\n",
            r#"{"type":"api-request","params":{}}"#, "\n"
        );
        let steps = parse_claude_reader(claude_sample.as_bytes(), &mut st).unwrap();
        assert_eq!(steps.len(), 5);
        assert_eq!(steps[0].r, "user");
        assert_eq!(steps[1].r, "assistant");
        assert!(steps[1].t.starts_with("[thinking] "));
        assert!(steps[2].t.starts_with("[tool_call: read] "));
        assert_eq!(steps[4].r, "tool");

        let codex_sample = concat!(
            r#"{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"Run tests"}]}}"#, "\n",
            r#"{"type":"response_item","payload":{"type":"reasoning","summary":[{"type":"summary_text","text":"Check cargo"}],"encrypted_content":"SECRETBLOB"}}"#, "\n",
            r#"{"type":"response_item","payload":{"type":"custom_tool_call","name":"shell","input":"cargo test"}}"#, "\n",
            r#"{"type":"response_item","payload":{"type":"custom_tool_call_output","output":"ok"}}"#, "\n"
        );
        let csteps = parse_codex_reader(codex_sample.as_bytes(), &mut st).unwrap();
        assert_eq!(csteps.len(), 4);
        assert!(!csteps[1].t.contains("SECRETBLOB"));
        assert_eq!(csteps[3].r, "tool");

        let grok_sample = concat!(
            r#"{"type":"user","content":[{"type":"text","text":"Hello"}]}"#, "\n",
            r#"{"type":"reasoning","summary":[{"type":"text","text":"Plan"}],"encrypted_content":"BLOB"}"#, "\n",
            r#"{"type":"assistant","content":"Hi","tool_calls":[{"name":"bash","arguments":"ls"}]}"#, "\n",
            r#"{"type":"tool_result","content":"file.txt"}"#, "\n"
        );
        let gsteps = parse_grok_reader(grok_sample.as_bytes(), &mut st).unwrap();
        assert_eq!(gsteps.len(), 5);
        assert!(!gsteps[1].t.contains("BLOB"));

        let agy_sample = concat!(
            r#"{"source":"USER_EXPLICIT","type":"USER_INPUT","content":"Check status"}"#, "\n",
            r#"{"source":"MODEL","type":"PLANNER_RESPONSE","content":"Checking now"}"#, "\n",
            r#"{"source":"MODEL","type":"GENERIC","content":"exit 0"}"#, "\n"
        );
        let asteps = parse_agy_reader(agy_sample.as_bytes(), &mut st).unwrap();
        assert_eq!(asteps.len(), 3);
        assert_eq!(asteps[0].r, "user");
        assert_eq!(asteps[1].r, "assistant");
        assert_eq!(asteps[2].r, "tool");
    }
}

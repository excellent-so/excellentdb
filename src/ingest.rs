// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::Instant;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::assoc::{
    build_assoc_from_jsonl, build_assoc_from_traces, encode_sem_vectors, AssocBuildConfig,
    AssocModel, SemVectorsData, ASSOC_FILE, SEM_VECS_FILE,
};
use crate::keyfield::KeyfieldCorpusStats;
use crate::passage::{
    encode_passage_index, extract_doc_passage_groups_with_card, DocPassageGroups,
    PassageIndexBuilder, PASSAGES_FILE,
};
use crate::blob::LocalBlob;
use crate::bloom::BloomFilter;
use crate::codec;
use crate::error::{Error, Result};
use crate::format::{
    chunk_ids_to_runs, compress_dict_block_with, decode_boilerplate, decode_shard_sidecar,
    encode_boilerplate, encode_chunk_block_with, encode_dict_block_raw, encode_docs_idx,
    encode_meta, encode_postings_v12, encode_repos_indexed, encode_routing, encode_shard_sidecar,
    encode_trigrams, encode_vectors_v11, write_vectors_blocked_streaming, default_vec_block_docs,
    default_vectors_v12, BoilerplateData, ChunkBlockEntry, DictBlockMeta, DictBuildEntry, DocsIndex,
    RoutingData, ShardSidecar, StoreMeta, BLOOM_FILE, BOILERPLATE_FILE, DICT_BLOCK_SIZE,
    DICT_FILE, DOCS_FILE, DOCS_IDX_FILE, FORMAT_VERSION, INLINE_POSTING_MAX_DF, MAGIC_DICT,
    MAGIC_POSTINGS, MANIFEST_FILE, META_FILE, POSTINGS_FILE, REPOS_FILE, ROUTING_FILE,
    TRIGRAMS_FILE, VECTORS_FILE,
};
use crate::query::get_doc;
use crate::shard::{Manifest, ShardEntry};
use crate::text::{
    for_each_trigram, hash_trigram_bucket, hash_trigram_slot, hash_word_bucket, idf,
    l2_normalize_slice, quantize_i4_packed, tokenize, tokenize_primary, TRIGRAM_SLOTS,
    VEC_CHUNKS_PER_DOC, VEC_DIM, VEC_WORD_DIM,
};

const CHUNK_BLOCK_RAW_TARGET: usize = 1024 * 1024;
const SAMPLE_HEAD: usize = 8;
const SAMPLE_TAIL: usize = 8;
const INV_SHARDS: usize = 16;
const READER_CHUNK_MAX_BYTES: usize = 32 * 1024 * 1024;
const GROUP_MAX_STEP_BYTES: usize = 256 * 1024 * 1024;
const BOILERPLATE_SHINGLE_K: usize = 5;
const BOILERPLATE_DF_PCT: usize = 1;
const BOILERPLATE_MIN_DOCS: u32 = 10;

/// Default input text byte budget per shard (1 GiB).
pub const DEFAULT_SHARD_BYTES: u64 = 1024 * 1024 * 1024;
/// Default maximum Bloom filter size in bytes per shard (64 KiB).
pub const DEFAULT_BLOOM_MAX_BYTES: usize = 64 * 1024;

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline(always)]
    fn add_word(&mut self, w: u64) {
        self.hash = (self.hash.rotate_left(5) ^ w).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            self.add_word(w);
            i += 8;
        }
        if i + 4 <= bytes.len() {
            let w = u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as u64;
            self.add_word(w);
            i += 4;
        }
        while i < bytes.len() {
            self.add_word(bytes[i] as u64);
            i += 1;
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

/// Global corpus-level boilerplate shingle table (`boilerplate.bin`) built by a fast streaming
/// pass over all user steps and shared across every shard for layout-independent demotion.
#[derive(Debug, Clone)]
pub struct BoilerplateTable {
    pub shingle_k: u32,
    pub total_user_docs: u32,
    pub min_df: u32,
    shingles: FxHashSet<u64>,
}

impl BoilerplateTable {
    pub fn empty() -> Self {
        Self {
            shingle_k: BOILERPLATE_SHINGLE_K as u32,
            total_user_docs: 0,
            min_df: BOILERPLATE_MIN_DOCS,
            shingles: FxHashSet::default(),
        }
    }

    fn from_shingle_dfs(shingle_df: FxHashMap<u64, u32>, total_user_docs: u32) -> Self {
        let df_thresh = ((total_user_docs as usize) * BOILERPLATE_DF_PCT / 100) as u32;
        let min_df = df_thresh.max(BOILERPLATE_MIN_DOCS);
        let mut shingles = FxHashSet::default();
        if total_user_docs >= BOILERPLATE_MIN_DOCS {
            for (sh, df) in shingle_df {
                if df > min_df {
                    shingles.insert(sh);
                }
            }
        }
        Self {
            shingle_k: BOILERPLATE_SHINGLE_K as u32,
            total_user_docs,
            min_df,
            shingles,
        }
    }

    #[inline(always)]
    pub fn contains(&self, sh: u64) -> bool {
        self.shingles.contains(&sh)
    }

    pub fn len(&self) -> usize {
        self.shingles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shingles.is_empty()
    }

    pub fn sorted_shingles(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.shingles.iter().copied().collect();
        v.sort_unstable();
        v
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode_boilerplate(&BoilerplateData {
            shingle_k: self.shingle_k,
            total_user_docs: self.total_user_docs,
            min_df: self.min_df,
            sorted_shingles: self.sorted_shingles(),
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let data = decode_boilerplate(bytes)?;
        let mut shingles =
            FxHashSet::with_capacity_and_hasher(data.sorted_shingles.len(), Default::default());
        for h in data.sorted_shingles {
            shingles.insert(h);
        }
        Ok(Self {
            shingle_k: data.shingle_k,
            total_user_docs: data.total_user_docs,
            min_df: data.min_df,
            shingles,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<u64> {
        let bytes = self.to_bytes()?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, &bytes)?;
        Ok(bytes.len() as u64)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }
}

#[inline(always)]
fn fast_bytes_hash(bytes: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    h.write(bytes);
    let mut x = h.finish() ^ (bytes.len() as u64);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x
}

#[inline(always)]
pub(crate) fn fast_token_hash(bytes: &[u8]) -> u64 {
    fast_bytes_hash(bytes)
}

#[inline(always)]
pub(crate) fn shingle_hash_pub(hashes: &[u64]) -> u64 {
    shingle_hash(hashes)
}

pub(crate) fn parse_jsonl_trace_pub(line: &str) -> Result<Trace> {
    parse_jsonl_trace(line)
}

/// A single turn/step in an agent trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub role: String,
    pub text: String,
}

/// An agent trace document ready for ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    pub id: String,
    pub repo: String,
    pub steps: Vec<Step>,
}

/// Options controlling trace store ingestion.
#[derive(Debug, Clone)]
pub struct IngestOptions {
    /// Zstd compression level for chunk blocks in `docs.bin` (default: 9).
    pub compression_level: i32,
    /// Target trained zstd dictionary size in bytes; 0 disables dictionary training (default: 64 KiB).
    pub dict_bytes: usize,
    /// Maximum documents buffered per dedup/compression group (default: 2500).
    pub group_docs: usize,
    /// Whether to verify head+tail document roundtrips through `LocalBlob` after writing (default: true).
    pub verify_roundtrip: bool,
    /// Optional precomputed global boilerplate table (used by all shards for layout-independent
    /// boilerplate demotion and zero per-shard user-step buffering).
    pub boilerplate: Option<Arc<BoilerplateTable>>,
    /// Optional precomputed corpus-learned term association model (`assoc.bin`) for learned
    /// dense chunk vectors (`sem_vecs.bin`) and query-time term association expansion.
    pub assoc: Option<Arc<AssocModel>>,
    /// Optional lossless sidecar session cards (`session_id -> summary text`) indexed into
    /// `user_tf`/`total_tf`, `vectors.bin` slot 1, `passages.bin` (`GROUP_FLAG_CARD`), and one tail
    /// `sem_vecs.bin` vector (leaving `key_tf` un-diluted). Never written to `docs.bin` or cited by
    /// `resolve_passage_citation`.
    pub session_cards: Option<Arc<HashMap<String, String>>>,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            compression_level: 9,
            dict_bytes: 64 * 1024,
            group_docs: 2500,
            verify_roundtrip: true,
            boilerplate: None,
            assoc: None,
            session_cards: None,
        }
    }
}

/// Load sidecar session cards from a JSONL file.
///
/// Each non-empty line must be a JSON object containing `"id"` and a card text field (`"card"`,
/// falling back to `"summary"` or `"text"`). Empty/whitespace cards are skipped.
pub fn load_session_cards_jsonl(path: impl AsRef<Path>) -> Result<HashMap<String, String>> {
    let f = File::open(path.as_ref())?;
    let mut br = BufReader::with_capacity(1 << 20, f);
    let mut line = String::new();
    let mut cards = HashMap::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        if br.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
            Error::InvalidInput(format!("invalid session card JSON on line {line_no}: {e}"))
        })?;
        let Some(id) = v.get("id").and_then(|x| x.as_str()).map(str::trim) else {
            return Err(Error::InvalidInput(format!(
                "missing string 'id' in session card JSONL on line {line_no}"
            )));
        };
        if id.is_empty() {
            continue;
        }
        let text = v
            .get("card")
            .or_else(|| v.get("summary"))
            .or_else(|| v.get("text"))
            .and_then(|x| x.as_str())
            .map(str::trim)
            .unwrap_or("");
        if !text.is_empty() {
            cards.insert(id.to_owned(), text.to_owned());
        }
    }
    Ok(cards)
}

/// Summary metrics returned by [`ingest`] and [`ingest_jsonl`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IngestStats {
    pub docs: usize,
    pub secs: f64,
    pub store_bytes: u64,
}

/// Options controlling sharded trace store ingestion.
#[derive(Debug, Clone)]
pub struct ShardOptions {
    pub ingest: IngestOptions,
    /// Target input bytes per shard before flushing (default: 1 GiB).
    pub shard_bytes: u64,
    /// Maximum per-shard Bloom filter size in bytes; 0 disables Bloom filters (default: 128 KiB).
    pub bloom_max_bytes: usize,
}

impl Default for ShardOptions {
    fn default() -> Self {
        Self {
            ingest: IngestOptions::default(),
            shard_bytes: DEFAULT_SHARD_BYTES,
            bloom_max_bytes: DEFAULT_BLOOM_MAX_BYTES,
        }
    }
}

/// Summary metrics returned by [`ingest_sharded`], [`ingest_jsonl_sharded`], and [`ingest_reader_sharded`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardedIngestStats {
    pub docs: usize,
    pub shards: usize,
    pub secs: f64,
    pub store_bytes: u64,
    pub input_bytes: u64,
}

struct FinishedShard {
    stats: IngestStats,
    total_dl: u64,
    total_user_dl: u64,
    user_docs: u32,
    total_key_dl: u64,
    key_docs: u32,
    unique_terms: usize,
    dict_blocks: Vec<DictBlockMeta>,
    /// Terms appearing in > 50% of this shard's documents, with their exact shard DF,
    /// used to compute the exact global > 85% near-universal term list across shards.
    high_df_terms: Vec<(String, u32)>,
    bloom: BloomFilter,
    bloom_bytes: u64,
    trigram_df: Vec<u32>,
}

#[derive(Clone, Copy, Default)]
struct TermCounts {
    total_tf: u32,
    user_tf: u32,
    key_tf: u32,
    chunk_tf: [u16; VEC_CHUNKS_PER_DOC],
}

struct ProcessedDoc {
    id: String,
    repo: String,
    step_texts: Vec<String>,
    step_hashes: Vec<u64>,
    step_bytes: usize,
    doc_len: u32,
    user_doc_len: u32,
    key_doc_len: u32,
    passage_groups: DocPassageGroups,
    sem_scales: Vec<f32>,
    sem_vecs_i8: Vec<i8>,
    term_shards: [Vec<(String, TermCounts)>; INV_SHARDS],
    tri_slots: Vec<u16>,
    sample_text: Option<String>,
}

struct JsonCursor<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline(always)]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
                _ => break,
            }
        }
    }

    #[inline(always)]
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn scan_string_bounds(&mut self) -> Option<(usize, usize, bool)> {
        self.skip_ws();
        if self.peek()? != b'"' {
            return None;
        }
        let start = self.i;
        self.i += 1;
        let mut has_escape = false;
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'"' => {
                    let end = self.i;
                    self.i += 1;
                    return Some((start, end, has_escape));
                }
                b'\\' => {
                    has_escape = true;
                    self.i += 2;
                }
                _ => self.i += 1,
            }
        }
        None
    }

    fn parse_string(&mut self) -> Option<String> {
        let (start, end, has_escape) = self.scan_string_bounds()?;
        if !has_escape {
            std::str::from_utf8(&self.b[start + 1..end])
                .ok()
                .map(|s| s.to_owned())
        } else {
            serde_json::from_slice::<String>(&self.b[start..=end]).ok()
        }
    }

    fn skip_value(&mut self) -> Option<()> {
        self.skip_ws();
        match self.peek()? {
            b'"' => {
                self.scan_string_bounds()?;
                Some(())
            }
            b'{' => {
                self.i += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Some(());
                }
                loop {
                    self.scan_string_bounds()?;
                    self.skip_ws();
                    if self.peek()? != b':' {
                        return None;
                    }
                    self.i += 1;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.i += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Some(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            _ => {
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r' => break,
                        _ => self.i += 1,
                    }
                }
                Some(())
            }
        }
    }

    fn parse_steps(&mut self) -> Option<Vec<Step>> {
        self.skip_ws();
        if self.peek()? != b'[' {
            return None;
        }
        self.i += 1;
        let mut steps = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Some(steps);
        }
        loop {
            self.skip_ws();
            if self.peek()? != b'{' {
                return None;
            }
            self.i += 1;
            let mut role = String::new();
            let mut text = String::new();
            self.skip_ws();
            if self.peek() != Some(b'}') {
                loop {
                    let (ks, ke, kesc) = self.scan_string_bounds()?;
                    self.skip_ws();
                    if self.peek()? != b':' {
                        return None;
                    }
                    self.i += 1;
                    if !kesc && &self.b[ks + 1..ke] == b"r" {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            role = self.parse_string()?;
                        } else {
                            self.skip_value()?;
                        }
                    } else if !kesc && &self.b[ks + 1..ke] == b"t" {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            text = self.parse_string()?;
                        } else {
                            self.skip_value()?;
                        }
                    } else {
                        self.skip_value()?;
                    }
                    self.skip_ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
            } else {
                self.i += 1;
            }
            steps.push(Step { role, text });
            self.skip_ws();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Some(steps);
                }
                _ => return None,
            }
        }
    }

    fn parse_user_step_texts(&mut self) -> Option<Vec<String>> {
        self.skip_ws();
        if self.peek()? != b'[' {
            return None;
        }
        self.i += 1;
        let mut user_texts = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Some(user_texts);
        }
        loop {
            self.skip_ws();
            if self.peek()? != b'{' {
                return None;
            }
            self.i += 1;
            let mut is_user: Option<bool> = None;
            let mut text_bounds: Option<(usize, usize, bool)> = None;
            self.skip_ws();
            if self.peek() != Some(b'}') {
                loop {
                    let (ks, ke, kesc) = self.scan_string_bounds()?;
                    self.skip_ws();
                    if self.peek()? != b':' {
                        return None;
                    }
                    self.i += 1;
                    if !kesc && &self.b[ks + 1..ke] == b"r" {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            let (rs, re, resc) = self.scan_string_bounds()?;
                            let u = if !resc {
                                &self.b[rs + 1..re] == b"user"
                            } else {
                                serde_json::from_slice::<String>(&self.b[rs..=re])
                                    .ok()
                                    .as_deref()
                                    == Some("user")
                            };
                            is_user = Some(u);
                        } else {
                            self.skip_value()?;
                        }
                    } else if !kesc && &self.b[ks + 1..ke] == b"t" {
                        self.skip_ws();
                        if self.peek() == Some(b'"') {
                            if is_user == Some(false) {
                                self.scan_string_bounds()?;
                            } else {
                                text_bounds = Some(self.scan_string_bounds()?);
                            }
                        } else {
                            self.skip_value()?;
                        }
                    } else {
                        self.skip_value()?;
                    }
                    self.skip_ws();
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            break;
                        }
                        _ => return None,
                    }
                }
            } else {
                self.i += 1;
            }
            if is_user == Some(true) {
                if let Some((start, end, has_escape)) = text_bounds {
                    let s = if !has_escape {
                        std::str::from_utf8(&self.b[start + 1..end])
                            .ok()?
                            .to_owned()
                    } else {
                        serde_json::from_slice::<String>(&self.b[start..=end]).ok()?
                    };
                    user_texts.push(s);
                }
            }
            self.skip_ws();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Some(user_texts);
                }
                _ => return None,
            }
        }
    }
}

fn parse_jsonl_user_steps_fast(line: &str) -> Option<Vec<String>> {
    let mut cur = JsonCursor {
        b: line.as_bytes(),
        i: 0,
    };
    cur.skip_ws();
    if cur.peek()? != b'{' {
        return None;
    }
    cur.i += 1;
    let mut user_texts: Option<Vec<String>> = None;
    cur.skip_ws();
    if cur.peek() != Some(b'}') {
        loop {
            let (ks, ke, kesc) = cur.scan_string_bounds()?;
            cur.skip_ws();
            if cur.peek()? != b':' {
                return None;
            }
            cur.i += 1;
            if !kesc && &cur.b[ks + 1..ke] == b"steps" {
                user_texts = Some(cur.parse_user_step_texts()?);
            } else {
                cur.skip_value()?;
            }
            cur.skip_ws();
            match cur.peek()? {
                b',' => cur.i += 1,
                b'}' => break,
                _ => return None,
            }
        }
    }
    user_texts
}

fn parse_jsonl_user_steps(line: &str) -> Result<Vec<String>> {
    if let Some(u) = parse_jsonl_user_steps_fast(line) {
        return Ok(u);
    }
    let trace = parse_jsonl_trace(line)?;
    Ok(trace
        .steps
        .into_iter()
        .filter(|s| s.role == "user")
        .map(|s| s.text)
        .collect())
}

/// Extract sorted deduplicated 5-word shingle hashes from a slice of user step texts.
fn doc_unique_user_shingles(user_texts: &[impl AsRef<str>]) -> Vec<u64> {
    let mut out = Vec::new();
    let mut tok_hashes = Vec::new();
    for t in user_texts {
        tok_hashes.clear();
        tokenize_primary(t.as_ref(), |tok| {
            tok_hashes.push(fast_bytes_hash(tok.as_bytes()));
        });
        if tok_hashes.len() >= BOILERPLATE_SHINGLE_K {
            for w in tok_hashes.windows(BOILERPLATE_SHINGLE_K) {
                out.push(shingle_hash(w));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Stream a JSONL reader once (parsing only `user` steps) to compute the exact global
/// corpus-wide boilerplate shingle table (`df > max(10, 1% of user docs)`).
pub fn scan_boilerplate_reader<R: Read + Send>(reader: R) -> Result<BoilerplateTable> {
    let mut shingle_df: FxHashMap<u64, u32> = FxHashMap::default();
    let mut total_user_docs: u32 = 0;

    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<String>>>(1);
        s.spawn(move || {
            let mut br = BufReader::with_capacity(2 << 20, reader);
            let mut line_buf = String::new();
            loop {
                let mut lines: Vec<String> = Vec::new();
                let mut chunk_bytes: usize = 0;
                while lines.len() < 2500 && chunk_bytes < READER_CHUNK_MAX_BYTES {
                    line_buf.clear();
                    match br.read_line(&mut line_buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            let trimmed = line_buf.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            chunk_bytes += trimmed.len();
                            lines.push(trimmed.to_owned());
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e.into()));
                            return;
                        }
                    }
                }
                if lines.is_empty() {
                    break;
                }
                if tx.send(Ok(lines)).is_err() {
                    break;
                }
            }
        });

        for chunk_res in rx {
            let lines = chunk_res?;
            let extract_one = |line: &String| -> Result<(bool, Vec<u64>)> {
                let u_texts = parse_jsonl_user_steps(line)?;
                if u_texts.is_empty() {
                    return Ok((false, Vec::new()));
                }
                Ok((true, doc_unique_user_shingles(&u_texts)))
            };
            #[cfg(feature = "parallel")]
            let batch_res: Vec<Result<(bool, Vec<u64>)>> =
                lines.par_iter().map(extract_one).collect();
            #[cfg(not(feature = "parallel"))]
            let batch_res: Vec<Result<(bool, Vec<u64>)>> =
                lines.iter().map(extract_one).collect();

            for item in batch_res {
                let (has_user, shs) = item?;
                if has_user {
                    total_user_docs += 1;
                    for sh in shs {
                        *shingle_df.entry(sh).or_insert(0) += 1;
                    }
                    // Deterministic Lossy Counting cap (~96 MiB max at 1M+ sessions):
                    // decrement every shingle count by 1 when exceeding 4M entries until <= 2M.
                    const MAX_SHINGLE_DF_ENTRIES: usize = 4_000_000;
                    const PRUNE_SHINGLE_DF_TARGET: usize = 2_000_000;
                    if shingle_df.len() > MAX_SHINGLE_DF_ENTRIES {
                        while shingle_df.len() > PRUNE_SHINGLE_DF_TARGET {
                            shingle_df.retain(|_, c| {
                                *c -= 1;
                                *c > 0
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    })?;

    Ok(BoilerplateTable::from_shingle_dfs(
        shingle_df,
        total_user_docs,
    ))
}

/// Scan a JSONL file once (user steps only) to build the global [`BoilerplateTable`].
pub fn scan_boilerplate_jsonl(path: impl AsRef<Path>) -> Result<BoilerplateTable> {
    let f = File::open(path.as_ref())?;
    scan_boilerplate_reader(f)
}

/// Scan an in-memory slice of [`Trace`] values to build the global [`BoilerplateTable`].
pub fn scan_boilerplate_traces(traces: &[Trace]) -> BoilerplateTable {
    let extract_one = |tr: &Trace| -> (bool, Vec<u64>) {
        let u_texts: Vec<&str> = tr
            .steps
            .iter()
            .filter(|s| s.role == "user")
            .map(|s| s.text.as_str())
            .collect();
        if u_texts.is_empty() {
            return (false, Vec::new());
        }
        (true, doc_unique_user_shingles(&u_texts))
    };
    #[cfg(feature = "parallel")]
    let batch: Vec<(bool, Vec<u64>)> = traces.par_iter().map(extract_one).collect();
    #[cfg(not(feature = "parallel"))]
    let batch: Vec<(bool, Vec<u64>)> = traces.iter().map(extract_one).collect();

    let mut shingle_df: FxHashMap<u64, u32> = FxHashMap::default();
    let mut total_user_docs: u32 = 0;
    for (has_user, shs) in batch {
        if has_user {
            total_user_docs += 1;
            for sh in shs {
                *shingle_df.entry(sh).or_insert(0) += 1;
            }
        }
    }
    BoilerplateTable::from_shingle_dfs(shingle_df, total_user_docs)
}

fn parse_jsonl_trace_fast(line: &str) -> Option<Trace> {
    let mut cur = JsonCursor {
        b: line.as_bytes(),
        i: 0,
    };
    cur.skip_ws();
    if cur.peek()? != b'{' {
        return None;
    }
    cur.i += 1;
    let mut id: Option<String> = None;
    let mut repo = String::new();
    let mut steps: Option<Vec<Step>> = None;

    cur.skip_ws();
    if cur.peek() != Some(b'}') {
        loop {
            let (ks, ke, kesc) = cur.scan_string_bounds()?;
            cur.skip_ws();
            if cur.peek()? != b':' {
                return None;
            }
            cur.i += 1;
            let key = if !kesc { &cur.b[ks + 1..ke] } else { b"" };
            match key {
                b"id" => id = Some(cur.parse_string()?),
                b"repo" => {
                    cur.skip_ws();
                    if cur.peek() == Some(b'"') {
                        repo = cur.parse_string()?;
                    } else {
                        cur.skip_value()?;
                    }
                }
                b"steps" => steps = Some(cur.parse_steps()?),
                _ => cur.skip_value()?,
            }
            cur.skip_ws();
            match cur.peek()? {
                b',' => cur.i += 1,
                b'}' => break,
                _ => return None,
            }
        }
    }
    Some(Trace {
        id: id?,
        repo,
        steps: steps?,
    })
}

fn parse_jsonl_trace(line: &str) -> Result<Trace> {
    if let Some(t) = parse_jsonl_trace_fast(line) {
        return Ok(t);
    }
    let v: serde_json::Value = serde_json::from_str(line)?;
    let id = v
        .get("id")
        .and_then(|x| x.as_str())
        .ok_or_else(|| Error::InvalidInput("missing id".into()))?
        .to_owned();
    let repo = v
        .get("repo")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_owned();
    let steps_arr = v
        .get("steps")
        .and_then(|x| x.as_array())
        .ok_or_else(|| Error::InvalidInput("missing steps".into()))?;
    let mut steps = Vec::with_capacity(steps_arr.len());
    for step in steps_arr {
        let role = step
            .get("r")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        let text = step
            .get("t")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        steps.push(Step { role, text });
    }
    Ok(Trace { id, repo, steps })
}

/// Compute a compact token-level boilerplate mask (`true` = boilerplate) for one user turn
/// against `bp` using only a single temporary `Vec<u64>` of token hashes (no token strings).
pub(crate) fn user_step_boilerplate_mask(text: &str, bp: &BoilerplateTable) -> (Vec<bool>, usize) {
    let mut tok_hashes: Vec<u64> = Vec::new();
    tokenize_primary(text, |tok| {
        tok_hashes.push(fast_bytes_hash(tok.as_bytes()));
    });
    let n = tok_hashes.len();
    let mut is_tmpl = vec![false; n];
    if !bp.is_empty() && n >= BOILERPLATE_SHINGLE_K {
        for (i, w) in tok_hashes.windows(BOILERPLATE_SHINGLE_K).enumerate() {
            if bp.contains(shingle_hash(w)) {
                for j in i..i + BOILERPLATE_SHINGLE_K {
                    is_tmpl[j] = true;
                }
            }
        }
    }
    let distinct_cnt = is_tmpl.iter().filter(|&&b| !b).count();
    (is_tmpl, distinct_cnt)
}

/// Returns true when a `role="system"` step is a subagent task-assignment prompt
/// (`Message Type: NEW_TASK` / `Message Type: MESSAGE`).
#[inline]
pub fn is_operational_system_task_step(role: &str, text: &str) -> bool {
    if role != "system" {
        return false;
    }
    let trimmed = text.trim_start();
    trimmed.starts_with("Message Type: NEW_TASK") || trimmed.starts_with("Message Type: MESSAGE")
}

/// Strip repetitive subagent message envelope labels (`Message Type: ...`, `Task name:`,
/// `Sender:`, `Payload:`) while preserving task slugs and payload text.
pub fn strip_system_message_labels(text: &str) -> String {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("Message Type:") {
        return text.to_owned();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut in_payload = false;
    for line in trimmed.lines() {
        if in_payload {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
            continue;
        }
        let l = line.trim();
        if l.starts_with("Message Type:") {
            continue;
        }
        if let Some(rest) = l.strip_prefix("Task name:").or_else(|| l.strip_prefix("Sender:")) {
            let val = rest.trim().trim_start_matches("/root/").trim_start_matches("/root");
            if !val.is_empty() {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(val);
            }
            continue;
        }
        if let Some(rest) = l.strip_prefix("Payload:") {
            in_payload = true;
            let val = rest.trim();
            if !val.is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(val);
            }
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
}

/// Returns true when a `role="system"` step is clean operational prose (subagent task prompt,
/// final answer, or assistant reply) — excluding system-prompt/harness envelopes AND excluding
/// raw shell/JSON tool dumps (`Script completed`, `Wall time:`, `{`/`[`).
#[inline]
pub fn is_operational_system_prose_step(role: &str, text: &str) -> bool {
    if role != "system" {
        return false;
    }
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with('<')
        || trimmed.starts_with("You are ")
        || trimmed.starts_with("# AGENTS.md")
        || trimmed.starts_with("AGENTS.md")
        || trimmed.starts_with("agents-md:")
        || trimmed.starts_with("Fork started")
        || trimmed.starts_with("Remote Control")
        || trimmed.starts_with("Script completed")
        || trimmed.starts_with("Script failed")
        || trimmed.starts_with("Wall time:")
        || trimmed.starts_with("Chunk ID:")
        || trimmed.starts_with("Process exited")
        || trimmed.starts_with("Exit code:")
        || trimmed.starts_with("Command exited")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
    {
        return false;
    }
    true
}

#[inline]
pub(crate) fn is_tool_like_step(role: &str, text: &str) -> bool {
    if role == "user" {
        return false;
    }
    if matches!(role, "tool" | "tool_call" | "tool_result") {
        return true;
    }
    let trimmed = text.trim_start();
    if trimmed.is_empty() {
        return false;
    }
    // Assistant reasoning blocks and JSON-wrapped final answers are prose, not tool dumps.
    if trimmed.starts_with("[reasoning]") || trimmed.starts_with("{\"answer\"") {
        return false;
    }
    // Shell-runner tool output envelopes (Codex exec/script outputs).
    if trimmed.starts_with("Script completed")
        || trimmed.starts_with("Script failed")
        || trimmed.starts_with("Script running")
        || trimmed.starts_with("Chunk ID:")
        || trimmed.starts_with("Wall time:")
        || trimmed.starts_with("Process exited")
        || trimmed.starts_with("Command exited")
        || trimmed.starts_with("Total output lines:")
    {
        return true;
    }
    let b0 = trimmed.as_bytes()[0];
    if b0 == b'{' || b0 == b'[' {
        return true;
    }
    trimmed.starts_with("tool_use")
        || trimmed.starts_with("tool_result")
        || trimmed.starts_with("<tool")
        || trimmed.starts_with("function_call")
}

fn process_trace(
    trace: Trace,
    keep_text: bool,
    boilerplate: &BoilerplateTable,
    keyfield_stats: &KeyfieldCorpusStats,
    assoc: Option<&AssocModel>,
    session_cards: Option<&HashMap<String, String>>,
) -> ProcessedDoc {
    const FIRST_DISTINCT_TOKEN_BUDGET: usize = 512;

    // Extract deterministic zero-model per-session key terms before moving trace.steps.
    let key_terms = crate::keyfield::extract_session_key_terms(&trace, boilerplate, keyfield_stats);
    let card_text: Option<&str> = session_cards
        .and_then(|m| m.get(&trace.id))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());

    let mut step_texts: Vec<String> = Vec::with_capacity(trace.steps.len());
    let mut step_hashes: Vec<u64> = Vec::with_capacity(trace.steps.len());
    let mut step_roles: Vec<String> = Vec::with_capacity(trace.steps.len());
    let mut body_total_bytes: usize = 0;
    let mut step_bytes: usize = 0;

    for step in trace.steps {
        step_bytes += step.text.len();
        if (step.role != "user" && step.role != "system")
            || (is_operational_system_prose_step(&step.role, &step.text)
                && !is_operational_system_task_step(&step.role, &step.text))
        {
            body_total_bytes += step.text.len();
        }
        step_hashes.push(fast_bytes_hash(step.text.as_bytes()));
        step_roles.push(step.role);
        step_texts.push(step.text);
    }

    // Precompute per-user-step boilerplate masks, lead user turn, and Astra folded passage groups.
    let mut user_masks: Vec<Option<Vec<bool>>> = Vec::with_capacity(step_roles.len());
    let mut first_distinct_step: Option<usize> = None;
    let mut fallback_user_step: Option<usize> = None;

    for (role, t) in step_roles.iter().zip(step_texts.iter()) {
        if role == "user" {
            let (mask, distinct_cnt) = user_step_boilerplate_mask(t, boilerplate);
            let si = user_masks.len();
            if first_distinct_step.is_none() && distinct_cnt >= 4 {
                first_distinct_step = Some(si);
            } else if fallback_user_step.is_none() && distinct_cnt >= 1 {
                fallback_user_step = Some(si);
            }
            user_masks.push(Some(mask));
        } else {
            user_masks.push(None);
        }
    }
    let has_real_user = step_roles.iter().any(|r| r == "user");
    let mut fallback_sys_task_step: Option<usize> = None;
    if !has_real_user {
        for (si, (role, t)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
            if is_operational_system_task_step(role, t) {
                fallback_sys_task_step = Some(si);
                break;
            }
        }
    }
    let lead_user_step = first_distinct_step
        .or(fallback_user_step)
        .or(fallback_sys_task_step);
    let passage_groups = extract_doc_passage_groups_with_card(
        &step_roles,
        &step_texts,
        &user_masks,
        &trace.repo,
        card_text,
        is_tool_like_step,
    );

    // Slot 0 = first distinct cleaned user prompt + repo;
    // Slot 1 = all cleaned user turns + early assistant context + repo;
    // Slots 2..VEC_CHUNKS_PER_DOC = 6 equal-byte body chunks.
    let body_chunks = VEC_CHUNKS_PER_DOC - 2;
    let bytes_per_body_chunk = (body_total_bytes / body_chunks).max(1);
    let mut body_seen_bytes: usize = 0;

    let mut tf_map: FxHashMap<String, TermCounts> = FxHashMap::default();
    let mut doc_len: u32 = 0;
    let mut user_doc_len: u32 = 0;
    let mut tri_bits = [0u64; TRIGRAM_SLOTS / 64];

    for (step_i, (role, t)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if role == "user" {
            let mask = user_masks[step_i].as_deref().unwrap_or(&[]);
            let is_lead_turn = lead_user_step == Some(step_i);
            let mut lead_used: usize = 0;
            let mut tok_idx: usize = 0;
            tokenize_primary(t, |tok| {
                let is_tmpl = mask.get(tok_idx).copied().unwrap_or(false);
                tok_idx += 1;
                let is_lead =
                    if is_lead_turn && !is_tmpl && lead_used < FIRST_DISTINCT_TOKEN_BUDGET {
                        lead_used += 1;
                        true
                    } else {
                        false
                    };
                let mut add_user_tok = |piece: &str| {
                    doc_len += 1;
                    let entry = if let Some(e) = tf_map.get_mut(piece) {
                        e
                    } else {
                        tf_map.entry(piece.to_owned()).or_default()
                    };
                    entry.total_tf += 1;
                    if !is_tmpl {
                        let uw: u32 = if is_lead { 2 } else { 1 };
                        entry.user_tf += uw;
                        user_doc_len += uw;
                        if is_lead {
                            entry.chunk_tf[0] = entry.chunk_tf[0].saturating_add(1);
                        }
                        entry.chunk_tf[1] = entry.chunk_tf[1].saturating_add(3);
                    }
                };
                add_user_tok(tok);
                if tok.contains('_') {
                    for part in tok.split('_') {
                        if !part.is_empty() && part != tok {
                            add_user_tok(part);
                        }
                    }
                }
            });
            continue;
        }
        let weight: u32 = 1;
        let is_sys = role == "system";
        let is_op_sys_task = is_sys && !has_real_user && is_operational_system_task_step(role, t);
        let is_op_sys_prose = is_sys
            && !is_op_sys_task
            && is_operational_system_prose_step(role, t);
        let is_lead_sys_task = is_op_sys_task && lead_user_step == Some(step_i);
        let chunk_idx: Option<usize> = if is_sys && !is_op_sys_prose {
            None
        } else {
            let ci = 2 + (body_seen_bytes / bytes_per_body_chunk).min(body_chunks - 1);
            body_seen_bytes += t.len();
            Some(ci)
        };
        let in_lead = step_i <= 6 && (!is_sys || is_op_sys_prose);
        tokenize(t, |tok| {
            doc_len += weight;
            let entry = if let Some(e) = tf_map.get_mut(tok) {
                e
            } else {
                tf_map.entry(tok.to_owned()).or_default()
            };
            entry.total_tf += weight;
            if !is_op_sys_task {
                if let Some(ci) = chunk_idx {
                    entry.chunk_tf[ci] = entry.chunk_tf[ci].saturating_add(1);
                }
                if in_lead {
                    entry.chunk_tf[1] = entry.chunk_tf[1].saturating_add(1);
                }
            }
        });
        if is_op_sys_task {
            let cleaned = strip_system_message_labels(t);
            let mut sys_lead_used: usize = 0;
            tokenize(&cleaned, |tok| {
                let is_lead = if is_lead_sys_task && sys_lead_used < FIRST_DISTINCT_TOKEN_BUDGET {
                    sys_lead_used += 1;
                    true
                } else {
                    false
                };
                let entry = if let Some(e) = tf_map.get_mut(tok) {
                    e
                } else {
                    tf_map.entry(tok.to_owned()).or_default()
                };
                let uw: u32 = if is_lead { 2 } else { 1 };
                entry.user_tf += uw;
                user_doc_len += uw;
                if is_lead {
                    entry.chunk_tf[0] = entry.chunk_tf[0].saturating_add(1);
                }
                entry.chunk_tf[1] = entry.chunk_tf[1].saturating_add(3);
            });
        }
    }
    if !trace.repo.is_empty() {
        let weight: u32 = 4;
        tokenize(&trace.repo, |tok| {
            doc_len += weight;
            let entry = if let Some(e) = tf_map.get_mut(tok) {
                e
            } else {
                tf_map.entry(tok.to_owned()).or_default()
            };
            entry.total_tf += weight;
            entry.chunk_tf[0] = entry.chunk_tf[0].saturating_add(2);
            entry.chunk_tf[1] = entry.chunk_tf[1].saturating_add(2);
        });
    }

    let mut key_doc_len: u32 = 0;
    for (term, kw) in key_terms {
        if kw == 0 {
            continue;
        }
        key_doc_len += kw;
        let entry = tf_map.entry(term).or_default();
        entry.key_tf += kw;
        if entry.total_tf == 0 {
            // Ensure body posting tf >= 1 so encode_postings never underflows and body pass
            // always initializes term_nb[doc_idx] before user/key sub-streams run.
            entry.total_tf = 1;
            doc_len += 1;
        }
    }

    // Index optional lossless sidecar session card strictly into index fields (never docs.bin):
    // user_tf + total_tf + HashVec slot 1 (preserving curated key_tf / key_doc_len un-diluted).
    if let Some(card) = card_text {
        tokenize(card, |tok| {
            doc_len += 1;
            user_doc_len += 1;
            let entry = if let Some(e) = tf_map.get_mut(tok) {
                e
            } else {
                tf_map.entry(tok.to_owned()).or_default()
            };
            entry.total_tf += 1;
            entry.user_tf += 1;
            entry.chunk_tf[1] = entry.chunk_tf[1].saturating_add(2);
        });
    }

    // Track distinct trigram slots present in this doc for trigram DF.
    for term in tf_map.keys() {
        for_each_trigram(term, |tri| {
            let slot = hash_trigram_slot(tri);
            tri_bits[slot >> 6] |= 1u64 << (slot & 63);
        });
    }
    let mut tri_slots = Vec::new();
    for (wi, &word) in tri_bits.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            tri_slots.push(((wi << 6) | tz) as u16);
            w &= w - 1;
        }
    }

    let (sem_scales, sem_vecs_i8) = match assoc {
        Some(a) if !a.vocab.is_empty() && a.dim > 0 && a.pc1.len() == a.dim => {
            build_doc_sem_vecs(
                a,
                &step_roles,
                &step_texts,
                &user_masks,
                lead_user_step,
                &tf_map,
                card_text,
            )
        }
        _ => (Vec::new(), Vec::new()),
    };

    let mut term_shards: [Vec<(String, TermCounts)>; INV_SHARDS] = std::array::from_fn(|_| Vec::new());
    for (term, tc) in tf_map {
        let sh = (fast_bytes_hash(term.as_bytes()) as usize) & (INV_SHARDS - 1);
        term_shards[sh].push((term, tc));
    }

    let sample_text = if keep_text {
        Some(step_texts.join("\n"))
    } else {
        None
    };

    ProcessedDoc {
        id: trace.id,
        repo: trace.repo,
        step_texts,
        step_hashes,
        step_bytes,
        doc_len,
        user_doc_len,
        key_doc_len,
        passage_groups,
        sem_scales,
        sem_vecs_i8,
        term_shards,
        tri_slots,
        sample_text,
    }
}

#[inline(always)]
fn shingle_hash(hashes: &[u64]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    for &x in hashes {
        h = (h.rotate_left(7) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

struct IngestBuilder<'a> {
    store_dir: PathBuf,
    opts: &'a IngestOptions,
    t0: Instant,
    docs_writer: BufWriter<File>,
    docs_offset: u64,
    doc_ids: Vec<String>,
    repo_intern: FxHashMap<String, u32>,
    unique_repos: Vec<String>,
    doc_repo_ids: Vec<u32>,
    doc_lens: Vec<u32>,
    user_doc_lens: Vec<u32>,
    key_doc_lens: Vec<u32>,
    passage_builder: PassageIndexBuilder,
    sem_vec_doc_ids: Vec<u32>,
    sem_vec_scales: Vec<f32>,
    sem_vecs_i8: Vec<i8>,
    chunk_blocks: Vec<ChunkBlockEntry>,
    doc_runs: Vec<Vec<(u32, u32)>>,
    zstd_dict: Vec<u8>,
    chunk_encoder: Option<codec::PreparedEncoder>,
    dict_trained: bool,
    next_chunk_id: u32,
    total_dl: u64,
    total_user_dl: u64,
    user_docs: u32,
    total_key_dl: u64,
    key_docs: u32,
    inverted_shards: Vec<FxHashMap<String, Vec<(u32, TermCounts)>>>,
    trigram_df: Vec<u32>,
    sample_head: Vec<(String, String)>,
    sample_tail: VecDeque<(String, String)>,
}

impl<'a> IngestBuilder<'a> {
    fn new(store_dir: impl Into<PathBuf>, opts: &'a IngestOptions) -> Result<Self> {
        let store_dir = store_dir.into();
        let t0 = Instant::now();
        fs::create_dir_all(&store_dir)?;
        let docs_writer =
            BufWriter::with_capacity(1 << 20, File::create(store_dir.join(DOCS_FILE))?);
        Ok(Self {
            store_dir,
            opts,
            t0,
            docs_writer,
            docs_offset: 0,
            doc_ids: Vec::new(),
            repo_intern: FxHashMap::default(),
            unique_repos: Vec::new(),
            doc_repo_ids: Vec::new(),
            doc_lens: Vec::new(),
            user_doc_lens: Vec::new(),
            key_doc_lens: Vec::new(),
            passage_builder: PassageIndexBuilder::new(),
            sem_vec_doc_ids: Vec::new(),
            sem_vec_scales: Vec::new(),
            sem_vecs_i8: Vec::new(),
            chunk_blocks: Vec::new(),
            doc_runs: Vec::new(),
            zstd_dict: Vec::new(),
            chunk_encoder: None,
            dict_trained: false,
            next_chunk_id: 0,
            total_dl: 0,
            total_user_dl: 0,
            user_docs: 0,
            total_key_dl: 0,
            key_docs: 0,
            inverted_shards: (0..INV_SHARDS).map(|_| FxHashMap::default()).collect(),
            trigram_df: vec![0u32; TRIGRAM_SLOTS],
            sample_head: Vec::new(),
            sample_tail: VecDeque::with_capacity(SAMPLE_TAIL + 1),
        })
    }

    fn ingest_processed_group(&mut self, mut group_docs: Vec<ProcessedDoc>) -> Result<()> {
        if group_docs.is_empty() {
            return Ok(());
        }
        let batch_start = self.doc_ids.len();
        let group_n = group_docs.len();

        // Collect doc metadata and trigram DF in original global doc_idx order,
        // and pull per-shard term lists out for lock-free parallel merging.
        let mut shard_inputs: Vec<Vec<(u32, Vec<(String, TermCounts)>)>> =
            (0..INV_SHARDS).map(|_| Vec::with_capacity(group_n)).collect();

        for (local_i, doc) in group_docs.iter_mut().enumerate() {
            let doc_idx = (batch_start + local_i) as u32;
            if let Some(txt) = doc.sample_text.take() {
                if self.sample_head.len() < SAMPLE_HEAD {
                    self.sample_head.push((doc.id.clone(), txt));
                } else {
                    if self.sample_tail.len() == SAMPLE_TAIL {
                        self.sample_tail.pop_front();
                    }
                    self.sample_tail.push_back((doc.id.clone(), txt));
                }
            }
            self.doc_ids.push(std::mem::take(&mut doc.id));
            let repo_id = if let Some(&rid) = self.repo_intern.get(doc.repo.as_str()) {
                rid
            } else {
                let next = self.unique_repos.len() as u32;
                self.unique_repos.push(doc.repo.clone());
                self.repo_intern.insert(doc.repo.clone(), next);
                next
            };
            self.doc_repo_ids.push(repo_id);
            self.doc_lens.push(doc.doc_len);
            self.user_doc_lens.push(doc.user_doc_len);
            self.key_doc_lens.push(doc.key_doc_len);
            self.passage_builder
                .push_doc(doc_idx, std::mem::take(&mut doc.passage_groups));
            if !doc.sem_scales.is_empty() {
                let n_sv = doc.sem_scales.len();
                self.sem_vec_doc_ids
                    .extend(std::iter::repeat_n(doc_idx, n_sv));
                self.sem_vec_scales.extend(std::mem::take(&mut doc.sem_scales));
                self.sem_vecs_i8.extend(std::mem::take(&mut doc.sem_vecs_i8));
            }
            self.total_dl += doc.doc_len as u64;
            if doc.user_doc_len > 0 {
                self.total_user_dl += doc.user_doc_len as u64;
                self.user_docs += 1;
            }
            if doc.key_doc_len > 0 {
                self.total_key_dl += doc.key_doc_len as u64;
                self.key_docs += 1;
            }

            for &slot in &doc.tri_slots {
                self.trigram_df[slot as usize] += 1;
            }
            for sh in 0..INV_SHARDS {
                let v = std::mem::take(&mut doc.term_shards[sh]);
                if !v.is_empty() {
                    shard_inputs[sh].push((doc_idx, v));
                }
            }
        }

        // Merge all 16 inverted-index shards in parallel while preserving ascending doc_idx order.
        #[cfg(feature = "parallel")]
        self.inverted_shards
            .par_iter_mut()
            .zip(shard_inputs.into_par_iter())
            .for_each(|(map, entries)| {
                for (doc_idx, terms) in entries {
                    for (term, tc) in terms {
                        map.entry(term).or_default().push((doc_idx, tc));
                    }
                }
            });
        #[cfg(not(feature = "parallel"))]
        for (map, entries) in self.inverted_shards.iter_mut().zip(shard_inputs) {
            for (doc_idx, terms) in entries {
                for (term, tc) in terms {
                    map.entry(term).or_default().push((doc_idx, tc));
                }
            }
        }

        // Sort local docs by (repo, local_i) so same-repo traces land together in zstd blocks,
        // while deduplicating identical step chunks using precomputed parallel hashes + exact equality.
        let mut order: Vec<usize> = (0..group_n).collect();
        order.sort_unstable_by(|&a, &b| {
            group_docs[a]
                .repo
                .as_bytes()
                .cmp(group_docs[b].repo.as_bytes())
                .then_with(|| a.cmp(&b))
        });

        let group_chunk_base = self.next_chunk_id;
        let mut unique_chunks: Vec<String> = Vec::new();
        let mut dedup_map: FxHashMap<(u64, usize), Vec<u32>> = FxHashMap::default();
        let mut local_doc_runs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); group_n];

        for &li in &order {
            let steps = std::mem::take(&mut group_docs[li].step_texts);
            let hashes = std::mem::take(&mut group_docs[li].step_hashes);
            let mut cids: Vec<u32> = Vec::with_capacity(steps.len());
            for (step_t, h) in steps.into_iter().zip(hashes) {
                let b = step_t.as_bytes();
                let key = (h, b.len());
                let bucket = dedup_map.entry(key).or_default();
                let mut found_cid = None;
                for &existing_local in bucket.iter() {
                    if unique_chunks[existing_local as usize].as_bytes() == b {
                        found_cid = Some(group_chunk_base + existing_local);
                        break;
                    }
                }
                let cid = match found_cid {
                    Some(c) => c,
                    None => {
                        let local_cid = unique_chunks.len() as u32;
                        unique_chunks.push(step_t);
                        bucket.push(local_cid);
                        group_chunk_base + local_cid
                    }
                };
                cids.push(cid);
            }
            local_doc_runs[li] = chunk_ids_to_runs(&cids);
        }
        self.next_chunk_id += unique_chunks.len() as u32;
        self.doc_runs.extend(local_doc_runs);

        // Train a zstd dictionary deterministically on a compact sample of the first group's chunks.
        if !self.dict_trained {
            self.dict_trained = true;
            if self.opts.dict_bytes > 0 {
                let mut samples: Vec<&[u8]> = Vec::new();
                let mut sample_bytes = 0usize;
                let step = (unique_chunks.len() / 320).max(1);
                for ch in unique_chunks.iter().step_by(step) {
                    let b = ch.as_bytes();
                    if b.len() >= 128 && b.len() <= 8192 {
                        samples.push(b);
                        sample_bytes += b.len();
                        if sample_bytes >= 1536 * 1024 || samples.len() >= 256 {
                            break;
                        }
                    }
                }
                if samples.len() >= 32 && sample_bytes >= self.opts.dict_bytes * 4 {
                    self.zstd_dict = codec::train_dictionary(&samples, self.opts.dict_bytes);
                }
            }
            self.chunk_encoder = Some(codec::PreparedEncoder::new(
                self.opts.compression_level,
                &self.zstd_dict,
            ));
        }

        // Partition unique_chunks into ~1MB raw blocks and compress using prepared dictionary + reused CCtx.
        let mut block_ranges: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        while start < unique_chunks.len() {
            let mut end = start;
            let mut acc_bytes = 0usize;
            while end < unique_chunks.len() {
                let sz = unique_chunks[end].len();
                if end > start && acc_bytes + sz > CHUNK_BLOCK_RAW_TARGET {
                    break;
                }
                acc_bytes += sz;
                end += 1;
            }
            block_ranges.push((start, end));
            start = end;
        }

        let encoder = self.chunk_encoder.as_ref().expect("encoder initialized");

        #[cfg(feature = "parallel")]
        let comp_blocks: Vec<Result<(u32, Vec<u8>, u32)>> = block_ranges
            .par_iter()
            .map_init(
                || encoder.compressor(),
                |comp_res, &(s, e)| {
                    let comp = match comp_res {
                        Ok(c) => c,
                        Err(err) => return Err(Error::Codec(err.to_string())),
                    };
                    let slices: Vec<&[u8]> = unique_chunks[s..e]
                        .iter()
                        .map(|c| c.as_bytes())
                        .collect();
                    let (bytes, raw_len) = encode_chunk_block_with(&slices, comp)?;
                    Ok((group_chunk_base + s as u32, bytes, raw_len))
                },
            )
            .collect();
        #[cfg(not(feature = "parallel"))]
        let comp_blocks: Vec<Result<(u32, Vec<u8>, u32)>> = {
            let mut comp = encoder.compressor()?;
            block_ranges
                .iter()
                .map(|&(s, e)| {
                    let slices: Vec<&[u8]> = unique_chunks[s..e]
                        .iter()
                        .map(|c| c.as_bytes())
                        .collect();
                    let (bytes, raw_len) = encode_chunk_block_with(&slices, &mut comp)?;
                    Ok((group_chunk_base + s as u32, bytes, raw_len))
                })
                .collect()
        };

        for item in comp_blocks {
            let (first_cid, comp, raw_len) = item?;
            let comp_len = comp.len() as u32;
            self.docs_writer.write_all(&comp)?;
            self.chunk_blocks.push(ChunkBlockEntry {
                offset: self.docs_offset,
                comp_len,
                raw_len,
                first_chunk_id: first_cid,
            });
            self.docs_offset += comp_len as u64;
        }

        Ok(())
    }

    fn finish(self) -> Result<IngestStats> {
        Ok(self.finish_with_artifacts(0)?.stats)
    }

    fn finish_with_artifacts(mut self, bloom_max_bytes: usize) -> Result<FinishedShard> {
        self.docs_writer.flush()?;
        drop(self.docs_writer);

        let num_docs = self.doc_ids.len() as u32;
        let total_dl = self.total_dl;
        let avg_dl = if num_docs > 0 && total_dl > 0 {
            total_dl as f32 / num_docs as f32
        } else {
            1.0
        };
        let total_user_dl = self.total_user_dl;
        let user_docs = self.user_docs;
        let avg_user_dl = if user_docs > 0 && total_user_dl > 0 {
            total_user_dl as f32 / user_docs as f32
        } else {
            1.0
        };
        let total_key_dl = self.total_key_dl;
        let key_docs = self.key_docs;
        let avg_key_dl = if key_docs > 0 && total_key_dl > 0 {
            total_key_dl as f32 / key_docs as f32
        } else {
            1.0
        };
        let avg_passage_dl = 0.0f32;

        // Flatten inverted shards and sort terms deterministically by UTF-8 byte order.
        let total_terms: usize = self.inverted_shards.iter().map(|m| m.len()).sum();
        let mut terms: Vec<(String, Vec<(u32, TermCounts)>)> = Vec::with_capacity(total_terms);
        for shard in self.inverted_shards {
            terms.extend(shard);
        }
        #[cfg(feature = "parallel")]
        terms.par_sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        #[cfg(not(feature = "parallel"))]
        terms.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

        // Build per-shard Bloom filter while `terms` is live (zero extra term copies),
        // and collect high-DF terms (df > 20% of shard docs) for exact global >85% pruning.
        let unique_terms = terms.len();
        let high_df_thresh = (num_docs / 5).max(1);
        let mut high_df_terms: Vec<(String, u32)> = Vec::new();
        for (term, postings) in &terms {
            let df = postings.len() as u32;
            if df > high_df_thresh {
                high_df_terms.push((term.clone(), df));
            }
        }
        let mut bloom = BloomFilter::optimal(unique_terms, 8, bloom_max_bytes);
        let mut bloom_bytes = 0u64;
        if !bloom.is_empty() {
            for (term, _) in &terms {
                bloom.insert(term.as_bytes());
            }
            let encoded = bloom.encode();
            bloom_bytes = encoded.len() as u64;
            fs::write(self.store_dir.join(BLOOM_FILE), encoded)?;
        }

        // Pass 1 (parallel): encode postings per 512-term dict block into inline + external buffers.
        let num_dict_blocks = (terms.len() + DICT_BLOCK_SIZE - 1) / DICT_BLOCK_SIZE;
        struct BlockPostingStage {
            sep_key: String,
            inline_arena: Vec<u8>,
            ext_postings: Vec<u8>,
            /// (term_idx_in_chunk, df, is_inline, rel_offset, len)
            entries: Vec<(usize, u32, bool, u64, u32)>,
        }

        let build_block_stage = |bi: usize| -> BlockPostingStage {
            let start = bi * DICT_BLOCK_SIZE;
            let end = (start + DICT_BLOCK_SIZE).min(terms.len());
            let chunk = &terms[start..end];

            let mut inline_arena = Vec::with_capacity(8 * 1024);
            let mut ext_postings = Vec::with_capacity(16 * 1024);
            let mut post_buf = Vec::with_capacity(4096);
            let mut kw_postings_tmp = Vec::with_capacity(1024);
            let mut entries = Vec::with_capacity(chunk.len());

            for (ti, (_term, postings)) in chunk.iter().enumerate() {
                let df = postings.len() as u32;
                kw_postings_tmp.clear();
                kw_postings_tmp.extend(
                    postings
                        .iter()
                        .map(|&(d, tc)| (d, tc.total_tf, tc.user_tf, tc.key_tf, 0u64)),
                );
                post_buf.clear();
                encode_postings_v12(&kw_postings_tmp, false, &mut post_buf);
                if df <= INLINE_POSTING_MAX_DF {
                    let rel = inline_arena.len() as u64;
                    inline_arena.extend_from_slice(&post_buf);
                    entries.push((ti, df, true, rel, post_buf.len() as u32));
                } else {
                    let rel = ext_postings.len() as u64;
                    ext_postings.extend_from_slice(&post_buf);
                    entries.push((ti, df, false, rel, post_buf.len() as u32));
                }
            }

            // Shortest UTF-8 separator key strictly > prev_block_last and <= chunk[0].0.
            let cur_first = chunk[0].0.as_str();
            let sep_key = if bi == 0 {
                cur_first.to_owned()
            } else {
                let pb = terms[start - 1].0.as_bytes();
                let cb = cur_first.as_bytes();
                let lcp = pb.iter().zip(cb.iter()).take_while(|(a, b)| a == b).count();
                let mut sep_end = (lcp + 1).min(cb.len());
                while sep_end < cb.len() && (cb[sep_end] & 0xC0) == 0x80 {
                    sep_end += 1;
                }
                cur_first[..sep_end].to_owned()
            };

            BlockPostingStage {
                sep_key,
                inline_arena,
                ext_postings,
                entries,
            }
        };

        #[cfg(feature = "parallel")]
        let block_stages: Vec<BlockPostingStage> = (0..num_dict_blocks)
            .into_par_iter()
            .map(build_block_stage)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let block_stages: Vec<BlockPostingStage> = (0..num_dict_blocks)
            .map(build_block_stage)
            .collect();

        // Prefix-sum external posting offsets and stream postings.bin sequentially.
        let mut postings_writer = BufWriter::with_capacity(
            2 << 20,
            File::create(self.store_dir.join(POSTINGS_FILE))?,
        );
        postings_writer.write_all(MAGIC_POSTINGS)?;
        postings_writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
        let mut postings_offset: u64 = 8;
        let mut block_base_offsets: Vec<u64> = Vec::with_capacity(num_dict_blocks);
        for st in &block_stages {
            block_base_offsets.push(postings_offset);
            if !st.ext_postings.is_empty() {
                postings_writer.write_all(&st.ext_postings)?;
                postings_offset += st.ext_postings.len() as u64;
            }
        }
        postings_writer.flush()?;
        drop(postings_writer);

        // Pass 2 (parallel): assemble front-coded dict blocks with final offsets and compress.
        let dict_encoder = codec::PreparedEncoder::new(3, &[]);
        let terms_ref = &terms;
        let encode_dict_stage =
            |bi: usize, st: &BlockPostingStage, base_ext: u64, comp: &mut codec::BlockCompressor<'_>| -> Result<(String, Vec<u8>)> {
                let start = bi * DICT_BLOCK_SIZE;
                let build_entries: Vec<DictBuildEntry<'_>> = st
                    .entries
                    .iter()
                    .map(|&(ti, df, is_inline, rel, len)| {
                        let term = terms_ref[start + ti].0.as_str();
                        if is_inline {
                            let s = rel as usize;
                            DictBuildEntry::Inline {
                                term,
                                df,
                                postings: &st.inline_arena[s..s + len as usize],
                            }
                        } else {
                            DictBuildEntry::External {
                                term,
                                df,
                                post_offset: base_ext + rel,
                                post_len: len,
                            }
                        }
                    })
                    .collect();
                let mut raw_blk = Vec::with_capacity(8 * 1024);
                encode_dict_block_raw(&build_entries, &mut raw_blk);
                Ok((st.sep_key.clone(), compress_dict_block_with(&raw_blk, comp)?))
            };

        #[cfg(feature = "parallel")]
        let compressed_blocks: Vec<Result<(String, Vec<u8>)>> = block_stages
            .par_iter()
            .enumerate()
            .map_init(
                || dict_encoder.compressor(),
                |comp_res, (bi, st)| {
                    let comp = match comp_res {
                        Ok(c) => c,
                        Err(err) => return Err(Error::Codec(err.to_string())),
                    };
                    encode_dict_stage(bi, st, block_base_offsets[bi], comp)
                },
            )
            .collect();
        #[cfg(not(feature = "parallel"))]
        let compressed_blocks: Vec<Result<(String, Vec<u8>)>> = {
            let mut comp = dict_encoder.compressor()?;
            block_stages
                .iter()
                .enumerate()
                .map(|(bi, st)| encode_dict_stage(bi, st, block_base_offsets[bi], &mut comp))
                .collect()
        };
        drop(block_stages);

        let mut dict_writer =
            BufWriter::with_capacity(2 << 20, File::create(self.store_dir.join(DICT_FILE))?);
        dict_writer.write_all(MAGIC_DICT)?;
        dict_writer.write_all(&FORMAT_VERSION.to_le_bytes())?;
        let mut dict_offset: u64 = 8;

        let mut dict_blocks: Vec<DictBlockMeta> = Vec::with_capacity(compressed_blocks.len());
        for item in compressed_blocks {
            let (first_term, comp_blk) = item?;
            let blk_len = comp_blk.len() as u32;
            dict_writer.write_all(&comp_blk)?;
            dict_blocks.push(DictBlockMeta {
                first_term,
                offset: dict_offset,
                len: blk_len,
            });
            dict_offset += blk_len as u64;
        }

        dict_writer.flush()?;
        drop(dict_writer);

        // Build chunked hashed TF-IDF dense vectors in parallel doc stripes
        // (D = 2048: 1536 word + 512 trigram, 4-bit packed).
        // Each stripe owns a small cache-friendly f32 buffer and immediately quantizes to 4-bit.
        let trigram_idf: Vec<f32> = self
            .trigram_df
            .iter()
            .map(|&df| idf(num_docs, df))
            .collect();

        let n_docs_usize = num_docs as usize;
        let max_vec_df = (num_docs / 2).max(1);
        const STRIPE_DOCS: usize = 256;
        let num_stripes = (n_docs_usize + STRIPE_DOCS - 1) / STRIPE_DOCS;

        // Precompute word + trigram projections for multi-doc terms (df >= 4) once in parallel
        // so stripes never repeat trigram hashing on frequent terms.
        struct CachedTermProj {
            wb: u16,
            w_val: f32,
            tri_start: u32,
            tri_len: u16,
        }
        let mut multi_term_indices: Vec<usize> = Vec::new();
        for (ti, (_, postings)) in terms.iter().enumerate() {
            let df = postings.len() as u32;
            if df >= 4 && df <= max_vec_df {
                multi_term_indices.push(ti);
            }
        }
        let compute_term_proj = |&ti: &usize| -> (usize, u16, f32, Vec<(u16, f32)>) {
            let (term, postings) = &terms[ti];
            let df = postings.len() as u32;
            let w_idf = idf(num_docs, df);
            let (wb, ws) = hash_word_bucket(term);
            let mut tris: Vec<(u16, f32)> = Vec::with_capacity(16);
            let tri_count = for_each_trigram(term, |tri| {
                let slot = hash_trigram_slot(tri);
                let t_idf = trigram_idf[slot];
                let (tb, ts) = hash_trigram_bucket(tri);
                tris.push((tb as u16, ts * t_idf));
            });
            if tri_count > 0 {
                let scale = 1.0 / (tri_count as f32).sqrt();
                for c in &mut tris {
                    c.1 *= scale;
                }
            }
            (ti, wb as u16, ws * w_idf, tris)
        };
        #[cfg(feature = "parallel")]
        let precomp_raw: Vec<(usize, u16, f32, Vec<(u16, f32)>)> =
            multi_term_indices.par_iter().map(compute_term_proj).collect();
        #[cfg(not(feature = "parallel"))]
        let precomp_raw: Vec<(usize, u16, f32, Vec<(u16, f32)>)> =
            multi_term_indices.iter().map(compute_term_proj).collect();

        let mut cached_map: Vec<u32> = vec![u32::MAX; terms.len()];
        let mut cached_projs: Vec<CachedTermProj> = Vec::with_capacity(precomp_raw.len());
        let mut tri_pool: Vec<(u16, f32)> = Vec::with_capacity(precomp_raw.len() * 8);
        for (ti, wb, w_val, tris) in precomp_raw {
            let idx = cached_projs.len() as u32;
            let tri_start = tri_pool.len() as u32;
            let tri_len = tris.len().min(u16::MAX as usize) as u16;
            tri_pool.extend_from_slice(&tris[..tri_len as usize]);
            cached_projs.push(CachedTermProj {
                wb,
                w_val,
                tri_start,
                tri_len,
            });
            cached_map[ti] = idx;
        }

        let build_stripe = |si: usize| -> (Vec<u32>, Vec<f32>, Vec<u8>) {
            let doc_lo = si * STRIPE_DOCS;
            let doc_hi = (doc_lo + STRIPE_DOCS).min(n_docs_usize);
            let stripe_docs = doc_hi - doc_lo;
            let stripe_slots = stripe_docs * VEC_CHUNKS_PER_DOC;
            let mut local_vecs = vec![[0.0f32; VEC_DIM]; stripe_slots];
            let mut tri_tmp: Vec<(usize, f32)> = Vec::with_capacity(64);
            let lo_u32 = doc_lo as u32;
            let hi_u32 = doc_hi as u32;

            for (ti, (term, postings)) in terms.iter().enumerate() {
                let df = postings.len() as u32;
                if df == 0 || df > max_vec_df {
                    continue;
                }
                if postings[0].0 >= hi_u32 || postings[postings.len() - 1].0 < lo_u32 {
                    continue;
                }
                let start_pos = if postings[0].0 >= lo_u32 {
                    0
                } else {
                    postings.partition_point(|&(d, _)| d < lo_u32)
                };
                if start_pos >= postings.len() || postings[start_pos].0 >= hi_u32 {
                    continue;
                }

                let cidx = cached_map[ti];
                if cidx != u32::MAX {
                    let cp = &cached_projs[cidx as usize];
                    let wb = cp.wb as usize;
                    let w_val = cp.w_val;
                    let tris = &tri_pool[cp.tri_start as usize..cp.tri_start as usize + cp.tri_len as usize];
                    for &(doc_idx, tc) in &postings[start_pos..] {
                        if doc_idx >= hi_u32 {
                            break;
                        }
                        let base_slot = ((doc_idx - lo_u32) as usize) * VEC_CHUNKS_PER_DOC;
                        for c in 0..VEC_CHUNKS_PER_DOC {
                            let ctf = tc.chunk_tf[c];
                            if ctf == 0 {
                                continue;
                            }
                            let sub_tf = 1.0 + (ctf as f32).ln();
                            let v = &mut local_vecs[base_slot + c];
                            v[wb] += sub_tf * w_val;
                            for &(tb, tv) in tris {
                                v[tb as usize] += sub_tf * tv;
                            }
                        }
                    }
                } else {
                    let w_idf = idf(num_docs, df);
                    let (wb, ws) = hash_word_bucket(term);
                    let w_val = ws * w_idf;
                    tri_tmp.clear();
                    let tri_count = for_each_trigram(term, |tri| {
                        let slot = hash_trigram_slot(tri);
                        let t_idf = trigram_idf[slot];
                        let (tb, ts) = hash_trigram_bucket(tri);
                        tri_tmp.push((tb, ts * t_idf));
                    });
                    if tri_count > 0 {
                        let scale = 1.0 / (tri_count as f32).sqrt();
                        for c in &mut tri_tmp {
                            c.1 *= scale;
                        }
                    }
                    for &(doc_idx, tc) in &postings[start_pos..] {
                        if doc_idx >= hi_u32 {
                            break;
                        }
                        let base_slot = ((doc_idx - lo_u32) as usize) * VEC_CHUNKS_PER_DOC;
                        for c in 0..VEC_CHUNKS_PER_DOC {
                            let ctf = tc.chunk_tf[c];
                            if ctf == 0 {
                                continue;
                            }
                            let sub_tf = 1.0 + (ctf as f32).ln();
                            let v = &mut local_vecs[base_slot + c];
                            v[wb] += sub_tf * w_val;
                            for &(tb, tv) in &tri_tmp {
                                v[tb] += sub_tf * tv;
                            }
                        }
                    }
                }
            }

            let mut s_doc_ids = Vec::with_capacity(stripe_slots);
            let mut s_scales = Vec::with_capacity(stripe_slots);
            let mut s_vecs = Vec::with_capacity(stripe_slots * (VEC_DIM / 2));
            let mut q = [0u8; VEC_DIM / 2];
            for (slot_idx, v) in local_vecs.iter_mut().enumerate() {
                let wn = l2_normalize_slice(&mut v[..VEC_WORD_DIM]);
                let tn = l2_normalize_slice(&mut v[VEC_WORD_DIM..VEC_DIM]);
                if wn == 0.0 && tn == 0.0 {
                    continue;
                }
                for x in &mut v[VEC_WORD_DIM..VEC_DIM] {
                    *x *= 0.35;
                }
                if l2_normalize_slice(v) == 0.0 {
                    continue;
                }
                let sc = quantize_i4_packed(v, &mut q);
                let doc_id = lo_u32 + (slot_idx / VEC_CHUNKS_PER_DOC) as u32;
                s_doc_ids.push(doc_id);
                s_scales.push(sc);
                s_vecs.extend_from_slice(&q);
            }
            (s_doc_ids, s_scales, s_vecs)
        };

        #[cfg(feature = "parallel")]
        let stripe_outputs: Vec<(Vec<u32>, Vec<f32>, Vec<u8>)> = (0..num_stripes)
            .into_par_iter()
            .map(build_stripe)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let stripe_outputs: Vec<(Vec<u32>, Vec<f32>, Vec<u8>)> =
            (0..num_stripes).map(build_stripe).collect();

        drop(cached_map);
        drop(cached_projs);
        drop(tri_pool);

        // Optional corpus-learned semantic dense passage vectors (`sem_vecs.bin`), built
        // per-doc in parallel during `process_trace` using global `assoc.pc1`.
        let sem_vecs_opt = match self.opts.assoc.as_deref() {
            Some(assoc) if !assoc.vocab.is_empty() => {
                assoc.validate_pc1(&assoc.pc1)?;
                let d = assoc.dim;
                let expected_i8 = self.sem_vec_scales.len().saturating_mul(d);
                if self.sem_vecs_i8.len() != expected_i8 {
                    return Err(Error::Format(format!(
                        "sem_vecs i8 length mismatch: got {}, expected {}",
                        self.sem_vecs_i8.len(),
                        expected_i8
                    )));
                }
                Some(SemVectorsData {
                    num_vecs: self.sem_vec_doc_ids.len() as u32,
                    dim: d as u32,
                    pc1: assoc.pc1.clone(),
                    vec_doc_ids: std::mem::take(&mut self.sem_vec_doc_ids),
                    scales: std::mem::take(&mut self.sem_vec_scales),
                    vecs_i8: std::mem::take(&mut self.sem_vecs_i8),
                })
            }
            _ => None,
        };
        drop(terms);

        // Write docs.idx, meta.bin, vectors.bin, and optional sem_vecs.bin.
        let docs_idx = DocsIndex {
            zstd_dict: self.zstd_dict,
            blocks: self.chunk_blocks,
            doc_runs: self.doc_runs,
        };
        fs::write(self.store_dir.join(DOCS_IDX_FILE), encode_docs_idx(&docs_idx)?)?;
        let meta = StoreMeta {
            num_docs,
            avg_dl,
            avg_user_dl,
            avg_key_dl,
            avg_passage_dl,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: false,
            doc_ids: self.doc_ids,
            doc_lens: self.doc_lens,
            user_doc_lens: self.user_doc_lens,
            key_doc_lens: self.key_doc_lens,
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: dict_blocks.clone(),
        };
        fs::write(self.store_dir.join(META_FILE), encode_meta(&meta)?)?;
        let vec_path = self.store_dir.join(VECTORS_FILE);
        if default_vectors_v12() {
            write_vectors_blocked_streaming(
                &vec_path,
                VEC_DIM as u32,
                &trigram_idf,
                stripe_outputs,
                default_vec_block_docs(),
            )?;
        } else {
            let total_vecs: usize = stripe_outputs.iter().map(|s| s.0.len()).sum();
            let mut vec_doc_ids: Vec<u32> = Vec::with_capacity(total_vecs);
            let mut scales: Vec<f32> = Vec::with_capacity(total_vecs);
            let mut flat_vectors: Vec<u8> = Vec::with_capacity(total_vecs * (VEC_DIM / 2));
            for (ids, scs, vs) in stripe_outputs {
                vec_doc_ids.extend(ids);
                scales.extend(scs);
                flat_vectors.extend(vs);
            }
            let num_vecs = vec_doc_ids.len() as u32;
            fs::write(
                &vec_path,
                encode_vectors_v11(
                    num_vecs,
                    VEC_DIM as u32,
                    &trigram_idf,
                    &vec_doc_ids,
                    &scales,
                    &flat_vectors,
                )?,
            )?;
        }
        if let Some(sem_vecs) = sem_vecs_opt {
            fs::write(
                self.store_dir.join(SEM_VECS_FILE),
                encode_sem_vectors(&sem_vecs)?,
            )?;
        }
        let passage_index = self.passage_builder.finish(num_docs);
        fs::write(
            self.store_dir.join(PASSAGES_FILE),
            encode_passage_index(&passage_index)?,
        )?;
        if self.unique_repos.iter().any(|r| !r.is_empty()) {
            fs::write(
                self.store_dir.join(REPOS_FILE),
                encode_repos_indexed(&self.unique_repos, &self.doc_repo_ids)?,
            )?;
        }

        if self.opts.verify_roundtrip {
            let verify_blob = LocalBlob::open(&self.store_dir);
            for (id, expected) in self.sample_head.iter().chain(self.sample_tail.iter()) {
                let got = get_doc(&verify_blob, id)?
                    .ok_or_else(|| Error::Format(format!("roundtrip missing {id}")))?;
                if got != *expected {
                    return Err(Error::Format(format!("roundtrip mismatch for doc {id}")));
                }
            }
        }

        let store_bytes = dir_total_bytes(&self.store_dir)?;
        let secs = self.t0.elapsed().as_secs_f64();
        Ok(FinishedShard {
            stats: IngestStats {
                docs: n_docs_usize,
                secs,
                store_bytes,
            },
            total_dl,
            total_user_dl,
            user_docs,
            total_key_dl,
            key_docs,
            unique_terms,
            dict_blocks,
            high_df_terms,
            bloom,
            bloom_bytes,
            trigram_df: self.trigram_df,
        })
    }
}

/// Ingest an iterator of [`Trace`] values into `path`, creating the store directory if needed.
///
/// When `options.boilerplate` is `None`, runs a global boilerplate pass over the input traces
/// first (`scan_boilerplate_traces`) and saves `boilerplate.bin` into `path`.
pub fn ingest(
    traces: impl Iterator<Item = Trace>,
    path: impl AsRef<Path>,
    options: &IngestOptions,
) -> Result<IngestStats> {
    let path = path.as_ref();
    let owned_opts: Option<IngestOptions>;
    let mut boxed_iter: Box<dyn Iterator<Item = Trace>> =
        if options.boilerplate.is_some() && options.assoc.is_some() {
            owned_opts = None;
            Box::new(traces)
        } else {
            let all: Vec<Trace> = traces.collect();
            let mut o = options.clone();
            if o.boilerplate.is_none() {
                o.boilerplate = Some(Arc::new(scan_boilerplate_traces(&all)));
            }
            if o.assoc.is_none() {
                let bp = o.boilerplate.as_deref().unwrap();
                let assoc = build_assoc_from_traces(&all, bp, AssocBuildConfig::default());
                if !assoc.vocab.is_empty() {
                    o.assoc = Some(Arc::new(assoc));
                }
            }
            owned_opts = Some(o);
            Box::new(all.into_iter())
        };
    let eff_opts = owned_opts.as_ref().unwrap_or(options);
    let bp_ref: &BoilerplateTable = eff_opts
        .boilerplate
        .as_deref()
        .expect("boilerplate initialized");
    let empty_kf = KeyfieldCorpusStats::default();
    let assoc_ref: Option<&AssocModel> = eff_opts.assoc.as_deref();
    let cards_ref: Option<&HashMap<String, String>> = eff_opts.session_cards.as_deref();
    let kf_ref: &KeyfieldCorpusStats = assoc_ref
        .map(|a| &a.keyfield_stats)
        .unwrap_or(&empty_kf);

    let mut builder = IngestBuilder::new(path, eff_opts)?;
    bp_ref.save(path.join(BOILERPLATE_FILE))?;
    if let Some(ref assoc) = eff_opts.assoc {
        if !assoc.vocab.is_empty() {
            assoc.save(path.join(ASSOC_FILE))?;
        }
    }
    let group_size = eff_opts.group_docs.max(1);
    let mut batch: Vec<Trace> = Vec::with_capacity(group_size);
    let mut seen_docs: usize = 0;

    loop {
        batch.clear();
        while batch.len() < group_size {
            match boxed_iter.next() {
                Some(t) => batch.push(t),
                None => break,
            }
        }
        if batch.is_empty() {
            break;
        }

        let batch_len = batch.len();
        let batch_start = seen_docs;
        let drain_batch = std::mem::take(&mut batch);

        #[cfg(feature = "parallel")]
        let processed: Vec<ProcessedDoc> = drain_batch
            .into_par_iter()
            .enumerate()
            .map(|(i, trace)| {
                let global_idx = batch_start + i;
                let keep = options.verify_roundtrip
                    && (global_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= batch_len);
                process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref)
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let processed: Vec<ProcessedDoc> = drain_batch
            .into_iter()
            .enumerate()
            .map(|(i, trace)| {
                let global_idx = batch_start + i;
                let keep = options.verify_roundtrip
                    && (global_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= batch_len);
                process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref)
            })
            .collect();

        seen_docs += batch_len;
        builder.ingest_processed_group(processed)?;
    }

    builder.finish()
}

/// Ingest a JSONL file of traces (`{"id","repo","steps":[{"r","t"}]}`) into `store_dir`.
/// Pipelines file I/O on a scoped background thread with parallel parsing, tokenization,
/// sharded indexing, and compression.
///
/// When `options.boilerplate` is `None`, runs a fast streaming Pass 1 over `user` steps first
/// and persists `boilerplate.bin` in `store_dir` so Pass 2 streams with zero user-step buffering.
pub fn ingest_jsonl(
    input_path: impl AsRef<Path>,
    store_dir: impl AsRef<Path>,
    options: &IngestOptions,
) -> Result<IngestStats> {
    let input_path = input_path.as_ref();
    let store_dir = store_dir.as_ref();
    let owned_opts;
    let eff_opts = if options.boilerplate.is_some() && options.assoc.is_some() {
        options
    } else {
        let mut o = options.clone();
        if o.boilerplate.is_none() {
            o.boilerplate = Some(Arc::new(scan_boilerplate_jsonl(input_path)?));
        }
        if o.assoc.is_none() {
            let bp = o.boilerplate.as_deref().unwrap();
            let assoc = build_assoc_from_jsonl(input_path, bp, AssocBuildConfig::default())?;
            if !assoc.vocab.is_empty() {
                o.assoc = Some(Arc::new(assoc));
            }
        }
        owned_opts = o;
        &owned_opts
    };
    let bp_ref = eff_opts
        .boilerplate
        .as_deref()
        .expect("boilerplate initialized");
    let empty_kf = KeyfieldCorpusStats::default();
    let assoc_ref: Option<&AssocModel> = eff_opts.assoc.as_deref();
    let cards_ref: Option<&HashMap<String, String>> = eff_opts.session_cards.as_deref();
    let kf_ref: &KeyfieldCorpusStats = assoc_ref
        .map(|a| &a.keyfield_stats)
        .unwrap_or(&empty_kf);
    let input_file = File::open(input_path)?;
    let mut builder = IngestBuilder::new(store_dir, eff_opts)?;
    bp_ref.save(store_dir.join(BOILERPLATE_FILE))?;
    if let Some(ref assoc) = eff_opts.assoc {
        if !assoc.vocab.is_empty() {
            assoc.save(store_dir.join(ASSOC_FILE))?;
        }
    }
    let group_size = eff_opts.group_docs.max(1);
    let mut seen_docs: usize = 0;

    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<String>>>(1);
        s.spawn(move || {
            let mut reader = BufReader::with_capacity(2 << 20, input_file);
            let mut line_buf = String::new();
            loop {
                let mut batch = Vec::with_capacity(group_size);
                while batch.len() < group_size {
                    line_buf.clear();
                    match reader.read_line(&mut line_buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            let trimmed = line_buf.trim();
                            if !trimmed.is_empty() {
                                batch.push(trimmed.to_owned());
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e.into()));
                            return;
                        }
                    }
                }
                if batch.is_empty() {
                    break;
                }
                if tx.send(Ok(batch)).is_err() {
                    break;
                }
            }
        });

        for batch_res in rx {
            let batch = batch_res?;
            let batch_len = batch.len();
            let batch_start = seen_docs;

            let parse_and_process = |(i, line): (usize, &String)| -> Result<ProcessedDoc> {
                let global_idx = batch_start + i;
                let keep = eff_opts.verify_roundtrip
                    && (global_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= batch_len);
                let trace = parse_jsonl_trace(line)?;
                Ok(process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref))
            };

            #[cfg(feature = "parallel")]
            let processed_res: Vec<Result<ProcessedDoc>> = batch
                .par_iter()
                .enumerate()
                .map(parse_and_process)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let processed_res: Vec<Result<ProcessedDoc>> =
                batch.iter().enumerate().map(parse_and_process).collect();

            let mut group_docs = Vec::with_capacity(processed_res.len());
            for item in processed_res {
                group_docs.push(item?);
            }
            drop(batch);

            seen_docs += batch_len;
            builder.ingest_processed_group(group_docs)?;
        }
        Ok(())
    })?;

    builder.finish()
}

fn shard_dir_name(index_1based: usize) -> String {
    format!("shard-{index_1based:04}")
}

fn finalize_sharded_root(
    store_dir: &Path,
    options: &ShardOptions,
    shard_entries: Vec<ShardEntry>,
    routing_dict_blocks: Vec<Vec<DictBlockMeta>>,
    routing_blooms: Vec<BloomFilter>,
    high_df_counts: FxHashMap<String, u32>,
    global_trigram_df: &[u32],
    total_docs: usize,
    total_dl: u64,
    total_user_dl: u64,
    total_user_docs: u32,
    total_key_dl: u64,
    total_key_docs: u32,
    total_input_bytes: u64,
    t0: Instant,
) -> Result<ShardedIngestStats> {
    let num_shards = shard_entries.len();
    let total_docs_u32 = total_docs as u32;
    let avg_dl = if total_docs > 0 && total_dl > 0 {
        total_dl as f32 / total_docs as f32
    } else {
        1.0
    };
    let avg_user_dl = if total_user_docs > 0 && total_user_dl > 0 {
        total_user_dl as f32 / total_user_docs as f32
    } else {
        1.0
    };
    let avg_key_dl = if total_key_docs > 0 && total_key_dl > 0 {
        total_key_dl as f32 / total_key_docs as f32
    } else {
        1.0
    };

    let global_trigram_idf: Vec<f32> = global_trigram_df
        .iter()
        .map(|&df| idf(total_docs_u32, df))
        .collect();
    fs::write(
        store_dir.join(TRIGRAMS_FILE),
        encode_trigrams(&global_trigram_idf)?,
    )?;

    // Terms whose summed high-DF count strictly exceeds 85% of total_docs are guaranteed
    // to satisfy global_df > 85% (a lower bound on exact global_df, so zero false positives).
    let max_common_df = ((total_docs as u64) * 85 / 100) as u32;
    let mut near_universal: Vec<String> = high_df_counts
        .into_iter()
        .filter(|&(_, df)| df > max_common_df)
        .map(|(t, _)| t)
        .collect();
    near_universal.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));

    let routing = RoutingData {
        dict_blocks: routing_dict_blocks,
        near_universal,
        blooms: routing_blooms,
    };
    fs::write(store_dir.join(ROUTING_FILE), encode_routing(&routing)?)?;

    // Compute total store bytes across all shards + root files (works even if shard dirs
    // were uploaded and deleted locally in streaming mode).
    let shards_total_bytes: u64 = shard_entries.iter().map(|s| s.store_bytes).sum();
    let bp_path = store_dir.join(BOILERPLATE_FILE);
    let bp_bytes = if bp_path.exists() {
        fs::metadata(&bp_path)?.len()
    } else {
        0
    };
    let assoc_path = store_dir.join(ASSOC_FILE);
    let assoc_bytes = if assoc_path.exists() {
        fs::metadata(&assoc_path)?.len()
    } else {
        0
    };
    let root_non_manifest_bytes = fs::metadata(store_dir.join(TRIGRAMS_FILE))?.len()
        + fs::metadata(store_dir.join(ROUTING_FILE))?.len()
        + bp_bytes
        + assoc_bytes;
    let pre_manifest_bytes = shards_total_bytes + root_non_manifest_bytes;
    let mut manifest = Manifest {
        format_version: 1,
        codec: codec::active_codec_name().to_owned(),
        shard_bytes_target: options.shard_bytes,
        total_docs: total_docs_u32,
        total_weighted_dl: total_dl,
        avg_weighted_doc_len: avg_dl,
        total_user_dl,
        user_docs: total_user_docs,
        avg_user_doc_len: avg_user_dl,
        total_key_dl,
        key_docs: total_key_docs,
        avg_key_doc_len: avg_key_dl,
        total_store_bytes: pre_manifest_bytes,
        total_input_bytes,
        has_routing: true,
        has_assoc: assoc_bytes > 0,
        has_passages: shard_entries
            .iter()
            .all(|s| store_dir.join(&s.name).join(PASSAGES_FILE).exists())
            || (total_user_docs > 0
                && !shard_entries
                    .iter()
                    .any(|s| store_dir.join(&s.name).exists())),
        shards: shard_entries,
    };
    let manifest_json = manifest.to_json_pretty()?;
    manifest.total_store_bytes = pre_manifest_bytes + manifest_json.len() as u64;
    let manifest_json = manifest.to_json_pretty()?;
    fs::write(store_dir.join(MANIFEST_FILE), &manifest_json)?;

    let store_bytes = pre_manifest_bytes + manifest_json.len() as u64;
    let secs = t0.elapsed().as_secs_f64();
    Ok(ShardedIngestStats {
        docs: total_docs,
        shards: num_shards,
        secs,
        store_bytes,
        input_bytes: total_input_bytes,
    })
}

/// Summary returned by [`ingest_reader_single_shard`].
#[derive(Debug, Clone)]
pub struct SingleShardIngestStats {
    pub entry: ShardEntry,
    pub sidecar_bytes: u64,
    pub secs: f64,
}

/// Stream JSONL traces from `reader` (e.g. `stdin`) into ONE standalone immutable shard directory
/// `shard_dir` and write a compact binary [`ShardSidecar`] to `sidecar_path`.
///
/// Designed for bounded-disk streaming pipelines: after sealing, uploading, and verifying
/// `shard_dir`, the caller can delete `shard_dir` and keep only the small `sidecar_path`
/// (~100-200 KiB) until [`finalize_sharded_from_sidecars`] builds the global root metadata.
pub fn ingest_reader_single_shard<R: Read + Send>(
    reader: R,
    shard_dir: impl AsRef<Path>,
    shard_name: impl Into<String>,
    sidecar_path: impl AsRef<Path>,
    options: &ShardOptions,
) -> Result<SingleShardIngestStats> {
    let bp_ref = options.ingest.boilerplate.as_deref().ok_or_else(|| {
        Error::InvalidInput(
            "ingest_reader_single_shard requires a global BoilerplateTable in options.ingest.boilerplate \
             (run `excellentdb scan-boilerplate` or `scan_boilerplate_reader`/`scan_boilerplate_jsonl` first)"
                .into(),
        )
    })?;
    let empty_kf = KeyfieldCorpusStats::default();
    let assoc_ref: Option<&AssocModel> = options.ingest.assoc.as_deref();
    let cards_ref: Option<&HashMap<String, String>> = options.ingest.session_cards.as_deref();
    let kf_ref: &KeyfieldCorpusStats = assoc_ref
        .map(|a| &a.keyfield_stats)
        .unwrap_or(&empty_kf);
    let t0 = Instant::now();
    let shard_dir = shard_dir.as_ref();
    let sidecar_path = sidecar_path.as_ref();
    let shard_name = shard_name.into();
    let group_docs = options.ingest.group_docs.max(1);

    let mut builder = IngestBuilder::new(shard_dir, &options.ingest)?;
    let mut cur_docs: usize = 0;
    let mut input_bytes: u64 = 0;
    let mut pending_group: Vec<ProcessedDoc> = Vec::new();
    let mut pending_step_bytes: usize = 0;

    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<Result<(Vec<String>, u64)>>(1);
        s.spawn(move || {
            let mut br = BufReader::with_capacity(2 << 20, reader);
            let mut line_buf = String::new();
            loop {
                let mut lines: Vec<String> = Vec::new();
                let mut chunk_bytes: u64 = 0;
                while lines.len() < group_docs && (chunk_bytes as usize) < READER_CHUNK_MAX_BYTES {
                    line_buf.clear();
                    match br.read_line(&mut line_buf) {
                        Ok(0) => break,
                        Ok(_) => {
                            let trimmed = line_buf.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            chunk_bytes += trimmed.len() as u64;
                            lines.push(trimmed.to_owned());
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e.into()));
                            return;
                        }
                    }
                }
                if lines.is_empty() {
                    break;
                }
                if tx.send(Ok((lines, chunk_bytes))).is_err() {
                    break;
                }
            }
        });

        for chunk_res in rx {
            let (lines, cbytes) = chunk_res?;
            let chunk_len = lines.len();
            let doc_base = cur_docs;

            let parse_and_process = |(i, line): (usize, &String)| -> Result<ProcessedDoc> {
                let shard_local_idx = doc_base + i;
                let keep = options.ingest.verify_roundtrip
                    && (shard_local_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= chunk_len);
                let trace = parse_jsonl_trace(line)?;
                Ok(process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref))
            };

            #[cfg(feature = "parallel")]
            let processed_res: Vec<Result<ProcessedDoc>> = lines
                .par_iter()
                .enumerate()
                .map(parse_and_process)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let processed_res: Vec<Result<ProcessedDoc>> =
                lines.iter().enumerate().map(parse_and_process).collect();

            drop(lines);
            for item in processed_res {
                let doc = item?;
                pending_step_bytes += doc.step_bytes;
                pending_group.push(doc);
            }
            cur_docs += chunk_len;
            input_bytes += cbytes;

            if pending_group.len() >= group_docs || pending_step_bytes >= GROUP_MAX_STEP_BYTES {
                let grp = std::mem::take(&mut pending_group);
                pending_step_bytes = 0;
                builder.ingest_processed_group(grp)?;
            }
        }
        Ok(())
    })?;

    if !pending_group.is_empty() {
        builder.ingest_processed_group(pending_group)?;
    }

    let fin = builder.finish_with_artifacts(options.bloom_max_bytes)?;
    let docs_u32 = fin.stats.docs as u32;
    let avg_dl = if docs_u32 > 0 && fin.total_dl > 0 {
        fin.total_dl as f32 / docs_u32 as f32
    } else {
        1.0
    };

    let entry = ShardEntry {
        name: shard_name.clone(),
        docs: docs_u32,
        total_weighted_dl: fin.total_dl,
        avg_weighted_doc_len: avg_dl,
        store_bytes: fin.stats.store_bytes,
        input_bytes,
        dict_blocks: fin.dict_blocks.len(),
        unique_terms: fin.unique_terms,
        bloom_bytes: fin.bloom_bytes,
    };

    let sidecar = ShardSidecar {
        name: shard_name,
        docs: docs_u32,
        total_weighted_dl: fin.total_dl,
        avg_weighted_doc_len: avg_dl,
        total_user_dl: fin.total_user_dl,
        user_docs: fin.user_docs,
        total_key_dl: fin.total_key_dl,
        key_docs: fin.key_docs,
        store_bytes: fin.stats.store_bytes,
        input_bytes,
        unique_terms: fin.unique_terms,
        bloom_bytes: fin.bloom_bytes,
        dict_blocks: fin.dict_blocks,
        bloom: fin.bloom,
        high_df_terms: fin.high_df_terms,
        trigram_df: fin.trigram_df,
    };
    let encoded_sc = encode_shard_sidecar(&sidecar)?;
    if let Some(parent) = sidecar_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(sidecar_path, &encoded_sc)?;

    Ok(SingleShardIngestStats {
        entry,
        sidecar_bytes: encoded_sc.len() as u64,
        secs: t0.elapsed().as_secs_f64(),
    })
}

/// Build global `manifest.json`, `routing.bin`, and `trigrams.bin` in `out_dir` from a list of
/// per-shard sidecar files produced by [`ingest_reader_single_shard`].
pub fn finalize_sharded_from_sidecars(
    sidecar_paths: &[PathBuf],
    out_dir: impl AsRef<Path>,
    shard_bytes_target: u64,
) -> Result<ShardedIngestStats> {
    let t0 = Instant::now();
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;
    if sidecar_paths.is_empty() {
        return Err(Error::InvalidInput(
            "finalize_sharded_from_sidecars requires at least one sidecar file".into(),
        ));
    }

    let mut sidecars: Vec<ShardSidecar> = Vec::with_capacity(sidecar_paths.len());
    for p in sidecar_paths {
        let bytes = fs::read(p)?;
        sidecars.push(decode_shard_sidecar(&bytes)?);
    }
    sidecars.sort_by(|a, b| a.name.cmp(&b.name));

    let mut shard_entries = Vec::with_capacity(sidecars.len());
    let mut routing_dict_blocks = Vec::with_capacity(sidecars.len());
    let mut routing_blooms = Vec::with_capacity(sidecars.len());
    let mut high_df_counts: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_trigram_df = vec![0u32; TRIGRAM_SLOTS];
    let mut total_docs: usize = 0;
    let mut total_dl: u64 = 0;
    let mut total_user_dl: u64 = 0;
    let mut total_user_docs: u32 = 0;
    let mut total_key_dl: u64 = 0;
    let mut total_key_docs: u32 = 0;
    let mut total_input_bytes: u64 = 0;

    for sc in sidecars {
        for (g, &d) in global_trigram_df.iter_mut().zip(sc.trigram_df.iter()) {
            *g = g.saturating_add(d);
        }
        for (t, df) in sc.high_df_terms {
            *high_df_counts.entry(t).or_insert(0) += df;
        }
        total_docs += sc.docs as usize;
        total_dl += sc.total_weighted_dl;
        total_user_dl += sc.total_user_dl;
        total_user_docs = total_user_docs.saturating_add(sc.user_docs);
        total_key_dl += sc.total_key_dl;
        total_key_docs = total_key_docs.saturating_add(sc.key_docs);
        total_input_bytes += sc.input_bytes;
        shard_entries.push(ShardEntry {
            name: sc.name,
            docs: sc.docs,
            total_weighted_dl: sc.total_weighted_dl,
            avg_weighted_doc_len: sc.avg_weighted_doc_len,
            store_bytes: sc.store_bytes,
            input_bytes: sc.input_bytes,
            dict_blocks: sc.dict_blocks.len(),
            unique_terms: sc.unique_terms,
            bloom_bytes: sc.bloom_bytes,
        });
        routing_dict_blocks.push(sc.dict_blocks);
        routing_blooms.push(sc.bloom);
    }

    let opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: shard_bytes_target,
        bloom_max_bytes: DEFAULT_BLOOM_MAX_BYTES,
    };
    finalize_sharded_root(
        out_dir,
        &opts,
        shard_entries,
        routing_dict_blocks,
        routing_blooms,
        high_df_counts,
        &global_trigram_df,
        total_docs,
        total_dl,
        total_user_dl,
        total_user_docs,
        total_key_dl,
        total_key_docs,
        total_input_bytes,
        t0,
    )
}

/// Ingest a streaming JSONL reader (file or `stdin`) into immutable shards under `store_dir`
/// (`DIR/shard-0001`, ...) plus `DIR/manifest.json`, `DIR/routing.bin`, and `DIR/trigrams.bin`.
///
/// Peak RAM is bounded by a single shard regardless of total stream length.
pub fn ingest_reader_sharded<R: Read + Send>(
    reader: R,
    store_dir: impl AsRef<Path>,
    options: &ShardOptions,
) -> Result<ShardedIngestStats> {
    let bp_ref = options.ingest.boilerplate.as_deref().ok_or_else(|| {
        Error::InvalidInput(
            "ingest_reader_sharded requires a global BoilerplateTable in options.ingest.boilerplate \
             (run `excellentdb scan-boilerplate` or `scan_boilerplate_reader`/`scan_boilerplate_jsonl` first)"
                .into(),
        )
    })?;
    let t0 = Instant::now();
    let store_dir = store_dir.as_ref();
    fs::create_dir_all(store_dir)?;

    let shard_target = options.shard_bytes.max(1);
    let group_docs = options.ingest.group_docs.max(1);

    struct ReaderChunk {
        lines: Vec<String>,
        input_bytes: u64,
        flush_shard: bool,
    }

    let mut shard_entries: Vec<ShardEntry> = Vec::new();
    let mut routing_dict_blocks: Vec<Vec<DictBlockMeta>> = Vec::new();
    let mut routing_blooms: Vec<BloomFilter> = Vec::new();
    let mut high_df_counts: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_trigram_df = vec![0u32; TRIGRAM_SLOTS];
    let mut total_docs: usize = 0;
    let mut total_dl: u64 = 0;
    let mut total_user_dl: u64 = 0;
    let mut total_user_docs: u32 = 0;
    let mut total_key_dl: u64 = 0;
    let mut total_key_docs: u32 = 0;
    let mut total_input_bytes: u64 = 0;

    let mut shard_idx: usize = 0;
    let mut cur_shard_name = String::new();
    let mut cur_shard_input_bytes: u64 = 0;
    let mut cur_shard_docs: usize = 0;
    let mut pending_group: Vec<ProcessedDoc> = Vec::new();
    let mut pending_step_bytes: usize = 0;

    let finish_active_shard = |builder: &mut Option<IngestBuilder<'_>>,
                               cur_shard_name: &mut String,
                               cur_shard_input_bytes: &mut u64,
                               cur_shard_docs: &mut usize,
                               shard_entries: &mut Vec<ShardEntry>,
                               routing_dict_blocks: &mut Vec<Vec<DictBlockMeta>>,
                               routing_blooms: &mut Vec<BloomFilter>,
                               high_df_counts: &mut FxHashMap<String, u32>,
                               global_trigram_df: &mut [u32],
                               total_docs: &mut usize,
                               total_dl: &mut u64,
                               total_user_dl: &mut u64,
                               total_user_docs: &mut u32,
                               total_key_dl: &mut u64,
                               total_key_docs: &mut u32,
                               total_input_bytes: &mut u64|
     -> Result<()> {
        if let Some(b) = builder.take() {
            let fin = b.finish_with_artifacts(options.bloom_max_bytes)?;
            let docs_u32 = fin.stats.docs as u32;
            let avg_dl = if docs_u32 > 0 && fin.total_dl > 0 {
                fin.total_dl as f32 / docs_u32 as f32
            } else {
                1.0
            };
            for (g, &d) in global_trigram_df.iter_mut().zip(fin.trigram_df.iter()) {
                *g = g.saturating_add(d);
            }
            for (t, df) in fin.high_df_terms {
                *high_df_counts.entry(t).or_insert(0) += df;
            }
            *total_docs += fin.stats.docs;
            *total_dl += fin.total_dl;
            *total_user_dl += fin.total_user_dl;
            *total_user_docs = total_user_docs.saturating_add(fin.user_docs);
            *total_key_dl += fin.total_key_dl;
            *total_key_docs = total_key_docs.saturating_add(fin.key_docs);
            *total_input_bytes += *cur_shard_input_bytes;
            shard_entries.push(ShardEntry {
                name: std::mem::take(cur_shard_name),
                docs: docs_u32,
                total_weighted_dl: fin.total_dl,
                avg_weighted_doc_len: avg_dl,
                store_bytes: fin.stats.store_bytes,
                input_bytes: *cur_shard_input_bytes,
                dict_blocks: fin.dict_blocks.len(),
                unique_terms: fin.unique_terms,
                bloom_bytes: fin.bloom_bytes,
            });
            routing_dict_blocks.push(fin.dict_blocks);
            routing_blooms.push(fin.bloom);
            *cur_shard_input_bytes = 0;
            *cur_shard_docs = 0;
        }
        Ok(())
    };

    std::thread::scope(|s| -> Result<()> {
        let (tx, rx) = mpsc::sync_channel::<Result<ReaderChunk>>(1);
        s.spawn(move || {
            let mut br = BufReader::with_capacity(2 << 20, reader);
            let mut line_buf = String::new();
            let mut shard_acc_bytes: u64 = 0;
            let mut shard_acc_docs: usize = 0;
            loop {
                let mut lines: Vec<String> = Vec::new();
                let mut chunk_bytes: u64 = 0;
                let mut flush_shard = false;
                let mut eof = false;

                while lines.len() < group_docs && (chunk_bytes as usize) < READER_CHUNK_MAX_BYTES {
                    line_buf.clear();
                    match br.read_line(&mut line_buf) {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(_) => {
                            let trimmed = line_buf.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            let len = trimmed.len() as u64;
                            lines.push(trimmed.to_owned());
                            chunk_bytes += len;
                            shard_acc_bytes += len;
                            shard_acc_docs += 1;
                            if shard_acc_bytes >= shard_target && shard_acc_docs > 0 {
                                flush_shard = true;
                                shard_acc_bytes = 0;
                                shard_acc_docs = 0;
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(e.into()));
                            return;
                        }
                    }
                }
                if lines.is_empty() {
                    break;
                }
                if tx
                    .send(Ok(ReaderChunk {
                        lines,
                        input_bytes: chunk_bytes,
                        flush_shard,
                    }))
                    .is_err()
                {
                    break;
                }
                if eof {
                    break;
                }
            }
        });

        let mut builder: Option<IngestBuilder<'_>> = None;
        let empty_kf = KeyfieldCorpusStats::default();
        let assoc_ref: Option<&AssocModel> = options.ingest.assoc.as_deref();
        let cards_ref: Option<&HashMap<String, String>> = options.ingest.session_cards.as_deref();
        let kf_ref: &KeyfieldCorpusStats = assoc_ref
            .map(|a| &a.keyfield_stats)
            .unwrap_or(&empty_kf);
        bp_ref.save(store_dir.join(BOILERPLATE_FILE))?;
        if let Some(ref assoc) = options.ingest.assoc {
            if !assoc.vocab.is_empty() {
                assoc.save(store_dir.join(ASSOC_FILE))?;
            }
        }

        for chunk_res in rx {
            let chunk = chunk_res?;
            let chunk_len = chunk.lines.len();
            let shard_doc_base = cur_shard_docs;

            let parse_and_process = |(i, line): (usize, &String)| -> Result<ProcessedDoc> {
                let shard_local_idx = shard_doc_base + i;
                let keep = options.ingest.verify_roundtrip
                    && (shard_local_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= chunk_len);
                let trace = parse_jsonl_trace(line)?;
                Ok(process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref))
            };

            #[cfg(feature = "parallel")]
            let processed_res: Vec<Result<ProcessedDoc>> = chunk
                .lines
                .par_iter()
                .enumerate()
                .map(parse_and_process)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let processed_res: Vec<Result<ProcessedDoc>> = chunk
                .lines
                .iter()
                .enumerate()
                .map(parse_and_process)
                .collect();

            drop(chunk.lines);

            for item in processed_res {
                let doc = item?;
                pending_step_bytes += doc.step_bytes;
                pending_group.push(doc);
            }
            cur_shard_docs += chunk_len;
            cur_shard_input_bytes += chunk.input_bytes;

            let need_group_flush = pending_group.len() >= group_docs
                || pending_step_bytes >= GROUP_MAX_STEP_BYTES
                || chunk.flush_shard;

            if need_group_flush && !pending_group.is_empty() {
                if builder.is_none() {
                    shard_idx += 1;
                    cur_shard_name = shard_dir_name(shard_idx);
                    builder = Some(IngestBuilder::new(
                        store_dir.join(&cur_shard_name),
                        &options.ingest,
                    )?);
                }
                let grp = std::mem::take(&mut pending_group);
                pending_step_bytes = 0;
                builder.as_mut().unwrap().ingest_processed_group(grp)?;
            }

            if chunk.flush_shard {
                finish_active_shard(
                    &mut builder,
                    &mut cur_shard_name,
                    &mut cur_shard_input_bytes,
                    &mut cur_shard_docs,
                    &mut shard_entries,
                    &mut routing_dict_blocks,
                    &mut routing_blooms,
                    &mut high_df_counts,
                    &mut global_trigram_df,
                    &mut total_docs,
                    &mut total_dl,
                    &mut total_user_dl,
                    &mut total_user_docs,
                    &mut total_key_dl,
                    &mut total_key_docs,
                    &mut total_input_bytes,
                )?;
            }
        }

        if !pending_group.is_empty() {
            if builder.is_none() {
                shard_idx += 1;
                cur_shard_name = shard_dir_name(shard_idx);
                builder = Some(IngestBuilder::new(
                    store_dir.join(&cur_shard_name),
                    &options.ingest,
                )?);
            }
            let grp = std::mem::take(&mut pending_group);
            builder.as_mut().unwrap().ingest_processed_group(grp)?;
        }
        finish_active_shard(
            &mut builder,
            &mut cur_shard_name,
            &mut cur_shard_input_bytes,
            &mut cur_shard_docs,
            &mut shard_entries,
            &mut routing_dict_blocks,
            &mut routing_blooms,
            &mut high_df_counts,
            &mut global_trigram_df,
            &mut total_docs,
            &mut total_dl,
            &mut total_user_dl,
            &mut total_user_docs,
            &mut total_key_dl,
            &mut total_key_docs,
            &mut total_input_bytes,
        )?;
        Ok(())
    })?;

    finalize_sharded_root(
        store_dir,
        options,
        shard_entries,
        routing_dict_blocks,
        routing_blooms,
        high_df_counts,
        &global_trigram_df,
        total_docs,
        total_dl,
        total_user_dl,
        total_user_docs,
        total_key_dl,
        total_key_docs,
        total_input_bytes,
        t0,
    )
}

/// Ingest a JSONL file into immutable shards under `store_dir`.
///
/// Runs a fast streaming Pass 1 over all `user` steps (when `options.ingest.boilerplate` is
/// `None`) to build a layout-independent global [`BoilerplateTable`] stored once at
/// `store_dir/boilerplate.bin` and reused across every shard.
pub fn ingest_jsonl_sharded(
    input_path: impl AsRef<Path>,
    store_dir: impl AsRef<Path>,
    options: &ShardOptions,
) -> Result<ShardedIngestStats> {
    let input_path = input_path.as_ref();
    let owned_opts;
    let eff_opts = if options.ingest.boilerplate.is_some() && options.ingest.assoc.is_some() {
        options
    } else {
        let mut o = options.clone();
        if o.ingest.boilerplate.is_none() {
            o.ingest.boilerplate = Some(Arc::new(scan_boilerplate_jsonl(input_path)?));
        }
        if o.ingest.assoc.is_none() {
            let bp = o.ingest.boilerplate.as_deref().unwrap();
            let assoc = build_assoc_from_jsonl(input_path, bp, AssocBuildConfig::default())?;
            if !assoc.vocab.is_empty() {
                o.ingest.assoc = Some(Arc::new(assoc));
            }
        }
        owned_opts = o;
        &owned_opts
    };
    let file = File::open(input_path)?;
    ingest_reader_sharded(file, store_dir, eff_opts)
}

/// Ingest an iterator of [`Trace`] values into immutable shards under `store_dir`.
///
/// When `options.ingest.boilerplate` is `None`, runs a global boilerplate pass over the input
/// traces first (`scan_boilerplate_traces`) and saves `boilerplate.bin` into `store_dir`.
pub fn ingest_sharded(
    traces: impl Iterator<Item = Trace>,
    store_dir: impl AsRef<Path>,
    options: &ShardOptions,
) -> Result<ShardedIngestStats> {
    let t0 = Instant::now();
    let store_dir = store_dir.as_ref();
    fs::create_dir_all(store_dir)?;
    let owned_opts: Option<ShardOptions>;
    let mut boxed_iter: Box<dyn Iterator<Item = Trace>> =
        if options.ingest.boilerplate.is_some() && options.ingest.assoc.is_some() {
            owned_opts = None;
            Box::new(traces)
        } else {
            let all: Vec<Trace> = traces.collect();
            let mut o = options.clone();
            if o.ingest.boilerplate.is_none() {
                o.ingest.boilerplate = Some(Arc::new(scan_boilerplate_traces(&all)));
            }
            if o.ingest.assoc.is_none() {
                let bp = o.ingest.boilerplate.as_deref().unwrap();
                let assoc = build_assoc_from_traces(&all, bp, AssocBuildConfig::default());
                if !assoc.vocab.is_empty() {
                    o.ingest.assoc = Some(Arc::new(assoc));
                }
            }
            owned_opts = Some(o);
            Box::new(all.into_iter())
        };
    let eff_opts = owned_opts.as_ref().unwrap_or(options);
    let bp_ref: &BoilerplateTable = eff_opts
        .ingest
        .boilerplate
        .as_deref()
        .expect("boilerplate initialized");
    let empty_kf = KeyfieldCorpusStats::default();
    let assoc_ref: Option<&AssocModel> = eff_opts.ingest.assoc.as_deref();
    let cards_ref: Option<&HashMap<String, String>> = eff_opts.ingest.session_cards.as_deref();
    let kf_ref: &KeyfieldCorpusStats = assoc_ref
        .map(|a| &a.keyfield_stats)
        .unwrap_or(&empty_kf);
    bp_ref.save(store_dir.join(BOILERPLATE_FILE))?;
    if let Some(ref assoc) = eff_opts.ingest.assoc {
        if !assoc.vocab.is_empty() {
            assoc.save(store_dir.join(ASSOC_FILE))?;
        }
    }

    let shard_target = eff_opts.shard_bytes.max(1);
    let group_docs = eff_opts.ingest.group_docs.max(1);

    let mut shard_entries: Vec<ShardEntry> = Vec::new();
    let mut routing_dict_blocks: Vec<Vec<DictBlockMeta>> = Vec::new();
    let mut routing_blooms: Vec<BloomFilter> = Vec::new();
    let mut high_df_counts: FxHashMap<String, u32> = FxHashMap::default();
    let mut global_trigram_df = vec![0u32; TRIGRAM_SLOTS];
    let mut total_docs: usize = 0;
    let mut total_dl: u64 = 0;
    let mut total_user_dl: u64 = 0;
    let mut total_user_docs: u32 = 0;
    let mut total_key_dl: u64 = 0;
    let mut total_key_docs: u32 = 0;
    let mut total_input_bytes: u64 = 0;

    let mut shard_idx: usize = 0;
    let mut cur_shard_name = String::new();
    let mut cur_shard_input_bytes: u64 = 0;
    let mut cur_shard_docs: usize = 0;
    let mut builder: Option<IngestBuilder<'_>> = None;

    loop {
        let mut batch: Vec<Trace> = Vec::new();
        let mut batch_bytes: u64 = 0;
        let mut flush_shard = false;

        while batch.len() < group_docs && (batch_bytes as usize) < GROUP_MAX_STEP_BYTES {
            match boxed_iter.next() {
                Some(t) => {
                    let t_bytes = (t.id.len()
                        + t.repo.len()
                        + t.steps.iter().map(|s| s.text.len()).sum::<usize>())
                        as u64;
                    batch.push(t);
                    batch_bytes += t_bytes;
                    cur_shard_input_bytes += t_bytes;
                    if cur_shard_input_bytes >= shard_target {
                        flush_shard = true;
                        break;
                    }
                }
                None => break,
            }
        }
        if batch.is_empty() {
            break;
        }

        let batch_len = batch.len();
        let shard_doc_base = cur_shard_docs;

        #[cfg(feature = "parallel")]
        let processed: Vec<ProcessedDoc> = batch
            .into_par_iter()
            .enumerate()
            .map(|(i, trace)| {
                let shard_local_idx = shard_doc_base + i;
                let keep = options.ingest.verify_roundtrip
                    && (shard_local_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= batch_len);
                process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref)
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let processed: Vec<ProcessedDoc> = batch
            .into_iter()
            .enumerate()
            .map(|(i, trace)| {
                let shard_local_idx = shard_doc_base + i;
                let keep = options.ingest.verify_roundtrip
                    && (shard_local_idx < SAMPLE_HEAD || i + SAMPLE_TAIL >= batch_len);
                process_trace(trace, keep, bp_ref, kf_ref, assoc_ref, cards_ref)
            })
            .collect();

        cur_shard_docs += batch_len;
        if builder.is_none() {
            shard_idx += 1;
            cur_shard_name = shard_dir_name(shard_idx);
            builder = Some(IngestBuilder::new(
                store_dir.join(&cur_shard_name),
                &eff_opts.ingest,
            )?);
        }
        builder.as_mut().unwrap().ingest_processed_group(processed)?;

        if flush_shard {
            if let Some(b) = builder.take() {
                let fin = b.finish_with_artifacts(options.bloom_max_bytes)?;
                let docs_u32 = fin.stats.docs as u32;
                let avg_dl = if docs_u32 > 0 && fin.total_dl > 0 {
                    fin.total_dl as f32 / docs_u32 as f32
                } else {
                    1.0
                };
                for (g, &d) in global_trigram_df.iter_mut().zip(fin.trigram_df.iter()) {
                    *g = g.saturating_add(d);
                }
                for (t, df) in fin.high_df_terms {
                    *high_df_counts.entry(t).or_insert(0) += df;
                }
                total_docs += fin.stats.docs;
                total_dl += fin.total_dl;
                total_user_dl += fin.total_user_dl;
                total_user_docs = total_user_docs.saturating_add(fin.user_docs);
                total_key_dl += fin.total_key_dl;
                total_key_docs = total_key_docs.saturating_add(fin.key_docs);
                total_input_bytes += cur_shard_input_bytes;
                shard_entries.push(ShardEntry {
                    name: std::mem::take(&mut cur_shard_name),
                    docs: docs_u32,
                    total_weighted_dl: fin.total_dl,
                    avg_weighted_doc_len: avg_dl,
                    store_bytes: fin.stats.store_bytes,
                    input_bytes: cur_shard_input_bytes,
                    dict_blocks: fin.dict_blocks.len(),
                    unique_terms: fin.unique_terms,
                    bloom_bytes: fin.bloom_bytes,
                });
                routing_dict_blocks.push(fin.dict_blocks);
                routing_blooms.push(fin.bloom);
                cur_shard_input_bytes = 0;
                cur_shard_docs = 0;
            }
        }
    }

    if let Some(b) = builder.take() {
        let fin = b.finish_with_artifacts(options.bloom_max_bytes)?;
        let docs_u32 = fin.stats.docs as u32;
        let avg_dl = if docs_u32 > 0 && fin.total_dl > 0 {
            fin.total_dl as f32 / docs_u32 as f32
        } else {
            1.0
        };
        for (g, &d) in global_trigram_df.iter_mut().zip(fin.trigram_df.iter()) {
            *g = g.saturating_add(d);
        }
        for (t, df) in fin.high_df_terms {
            *high_df_counts.entry(t).or_insert(0) += df;
        }
        total_docs += fin.stats.docs;
        total_dl += fin.total_dl;
        total_user_dl += fin.total_user_dl;
        total_user_docs = total_user_docs.saturating_add(fin.user_docs);
        total_key_dl += fin.total_key_dl;
        total_key_docs = total_key_docs.saturating_add(fin.key_docs);
        total_input_bytes += cur_shard_input_bytes;
        shard_entries.push(ShardEntry {
            name: std::mem::take(&mut cur_shard_name),
            docs: docs_u32,
            total_weighted_dl: fin.total_dl,
            avg_weighted_doc_len: avg_dl,
            store_bytes: fin.stats.store_bytes,
            input_bytes: cur_shard_input_bytes,
            dict_blocks: fin.dict_blocks.len(),
            unique_terms: fin.unique_terms,
            bloom_bytes: fin.bloom_bytes,
        });
        routing_dict_blocks.push(fin.dict_blocks);
        routing_blooms.push(fin.bloom);
    }

    finalize_sharded_root(
        store_dir,
        options,
        shard_entries,
        routing_dict_blocks,
        routing_blooms,
        high_df_counts,
        &global_trigram_df,
        total_docs,
        total_dl,
        total_user_dl,
        total_user_docs,
        total_key_dl,
        total_key_docs,
        total_input_bytes,
        t0,
    )
}

/// Build complementary SIF-debiased semantic vectors (`sem_vecs.bin`) for one document:
///   1. All 9 baseline anchor/coarse slots (`lead_user`, `user_all+early`, `whole_doc`, and
///      the 6 coarse body chunks `chunk_tf[2..8]`) at full `1.0x` scale — guaranteeing zero
///      regression on lead-turn (`r4`) and coarse topical matches.
///   2. Up to `MAX_SEM_PASSAGES` (`16`) medium-coarse chronological exchange/passage vectors
///      (`>= 250` in-vocab tokens, user turns weighted 3x and starting fresh exchange boundaries,
///      prose steps unclipped, giant >24 KB tool steps head+tail bounded, `0.15` adjacent
///      smoothing) scaled by `SEM_PASSAGE_SCALE` (`0.95`) so fine passages only win max-cosine
///      when they clearly beat the coarse anchors without inflating distractor max-variance.
///
/// Every vector sums in ascending `vid` order for 100% deterministic parallel==serial byte identity.
fn build_doc_sem_vecs(
    assoc: &AssocModel,
    step_roles: &[String],
    step_texts: &[String],
    user_masks: &[Option<Vec<bool>>],
    _lead_user_step: Option<usize>,
    tf_map: &FxHashMap<String, TermCounts>,
    session_card: Option<&str>,
) -> (Vec<f32>, Vec<i8>) {
    use crate::text::quantize_i8;

    const MAX_SEM_PASSAGES: usize = 16;
    const SEM_PASSAGE_MIN_TOKS: usize = 250;
    const SEM_PASSAGE_SMOOTH: f32 = 0.15;
    const SEM_PASSAGE_SCALE: f32 = 0.95;
    const SEM_TOOL_HEAD_BYTES: usize = 16_384;
    const SEM_TOOL_TAIL_BYTES: usize = 8_192;

    let d = assoc.dim;
    let pc1 = &assoc.pc1;
    let eff_total = assoc.total_docs.max(1);

    let mut out_scales: Vec<f32> = Vec::with_capacity(24);
    let mut out_i8: Vec<i8> = Vec::with_capacity(24 * d);
    let mut acc = vec![0.0f32; d];
    let mut qbuf = vec![0i8; d];

    // Finalize raw weighted mean vector: subtract global pc1, L2-normalize, quantize to i8.
    let emit_vec = |v: &mut [f32],
                    scale_mult: f32,
                    qbuf: &mut [i8],
                    out_scales: &mut Vec<f32>,
                    out_i8: &mut Vec<i8>| {
        let mut proj = 0.0f32;
        for i in 0..d {
            proj += v[i] * pc1[i];
        }
        for i in 0..d {
            v[i] -= proj * pc1[i];
        }
        if l2_normalize_slice(v) <= 1e-12 {
            return;
        }
        let sc = quantize_i8(v, qbuf) * scale_mult;
        out_scales.push(sc);
        out_i8.extend_from_slice(qbuf);
    };

    // Build un-normalized mean vector from ascending-vid `(vid, weight)` pairs.
    let build_mean_from_weighted = |pairs: &[(usize, f32)], dst: &mut [f32]| -> bool {
        dst.fill(0.0);
        let mut wsum = 0.0f32;
        for &(vid, w) in pairs {
            if w <= 0.0 {
                continue;
            }
            let (tv_i8, tsc) = assoc.term_vec_i8(vid);
            if tsc == 0.0 {
                continue;
            }
            let factor = w * tsc;
            for i in 0..d {
                dst[i] += (tv_i8[i] as f32) * factor;
            }
            wsum += w;
        }
        if wsum <= 1e-12 {
            return false;
        }
        let inv = 1.0 / wsum;
        for x in dst.iter_mut() {
            *x *= inv;
        }
        true
    };

    // 1. Baseline 9 anchor/coarse slots: chunk_tf[0..8] + whole_doc (full 1.0x scale).
    const BASE_SLOTS: usize = VEC_CHUNKS_PER_DOC + 1;
    let mut slot_pairs: [Vec<(usize, f32)>; BASE_SLOTS] = std::array::from_fn(|_| Vec::new());
    for (term, tc) in tf_map {
        let Some(vid) = assoc.term_id(term) else {
            continue;
        };
        let t_idf = idf(eff_total, assoc.vocab_df[vid]);
        if t_idf <= 0.0 {
            continue;
        }
        for c in 0..VEC_CHUNKS_PER_DOC {
            let ctf = tc.chunk_tf[c];
            if ctf > 0 {
                slot_pairs[c].push((vid, (1.0 + (ctf as f32).ln()) * t_idf));
            }
        }
        let whole_tf = tc.total_tf as f32 + 2.5 * (tc.user_tf as f32);
        if whole_tf > 0.0 {
            slot_pairs[VEC_CHUNKS_PER_DOC].push((vid, (1.0 + whole_tf.ln()) * t_idf));
        }
    }
    for pairs in &mut slot_pairs {
        if pairs.is_empty() {
            continue;
        }
        pairs.sort_unstable_by_key(|x| x.0);
        if build_mean_from_weighted(pairs, &mut acc) {
            emit_vec(&mut acc, 1.0, &mut qbuf, &mut out_scales, &mut out_i8);
        }
    }

    // 2. Chronological exchange/passage vectors (<= MAX_SEM_PASSAGES, scaled by SEM_PASSAGE_SCALE).
    let mut stream: Vec<(u32, u8)> = Vec::with_capacity(1024);
    let mut exchange_boundaries: Vec<usize> = Vec::new();
    let mut turn_vids: Vec<u32> = Vec::new();

    for (step_i, (role, text)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if text.is_empty() || (role == "system" && !is_operational_system_prose_step(role, text)) {
            continue;
        }
        if is_operational_system_task_step(role, text) {
            let step_start = stream.len();
            turn_vids.clear();
            let cleaned = strip_system_message_labels(text);
            tokenize(&cleaned, |tok| {
                if let Some(vid) = assoc.term_id(tok) {
                    let v32 = vid as u32;
                    stream.push((v32, 3));
                    turn_vids.push(v32);
                }
            });
            if turn_vids.len() >= 4 && step_start > 0 {
                turn_vids.sort_unstable();
                let mut uniq = 0usize;
                let mut prev = u32::MAX;
                for &v in &turn_vids {
                    if v != prev {
                        uniq += 1;
                        prev = v;
                    }
                }
                if uniq >= 4 {
                    exchange_boundaries.push(step_start);
                }
            }
            continue;
        }
        if role == "user" {
            let mask = user_masks[step_i].as_deref().unwrap_or(&[]);
            let step_start = stream.len();
            turn_vids.clear();
            let mut tok_idx = 0usize;
            tokenize_primary(text, |tok| {
                let is_tmpl = mask.get(tok_idx).copied().unwrap_or(false);
                tok_idx += 1;
                if is_tmpl {
                    return;
                }
                if let Some(vid) = assoc.term_id(tok) {
                    let v32 = vid as u32;
                    stream.push((v32, 3));
                    turn_vids.push(v32);
                }
                if tok.contains('_') {
                    for part in tok.split('_') {
                        if !part.is_empty() && part != tok {
                            if let Some(vid) = assoc.term_id(part) {
                                let v32 = vid as u32;
                                stream.push((v32, 3));
                                turn_vids.push(v32);
                            }
                        }
                    }
                }
            });
            if turn_vids.len() >= 4 && step_start > 0 {
                turn_vids.sort_unstable();
                let mut uniq = 0usize;
                let mut prev = u32::MAX;
                for &v in &turn_vids {
                    if v != prev {
                        uniq += 1;
                        prev = v;
                    }
                }
                if uniq >= 4 {
                    exchange_boundaries.push(step_start);
                }
            }
            continue;
        }

        // Keep prose steps unclipped (critical for long single-step assistant replies);
        // bound only giant tool dumps (>24 KB) to head 16 KB + tail 8 KB.
        let mut emit_body_slice = |slice: &str| {
            tokenize(slice, |tok| {
                if let Some(vid) = assoc.term_id(tok) {
                    stream.push((vid as u32, 1));
                }
            });
        };
        if is_tool_like_step(role, text) && text.len() > SEM_TOOL_HEAD_BYTES + SEM_TOOL_TAIL_BYTES {
            let mut h_end = SEM_TOOL_HEAD_BYTES.min(text.len());
            while h_end > 0 && !text.is_char_boundary(h_end) {
                h_end -= 1;
            }
            let mut t_start = text.len().saturating_sub(SEM_TOOL_TAIL_BYTES);
            while t_start < text.len() && !text.is_char_boundary(t_start) {
                t_start += 1;
            }
            emit_body_slice(&text[..h_end]);
            if t_start > h_end {
                emit_body_slice(&text[t_start..]);
            }
        } else {
            emit_body_slice(text);
        }
    }

    // Only emit chronological exchange passages when the session has >= 2 passages worth of tokens
    // or at least one mid-session exchange boundary (very short docs are covered by the 9 base slots).
    let n_toks = stream.len();
    if n_toks >= SEM_PASSAGE_MIN_TOKS || (n_toks >= 80 && !exchange_boundaries.is_empty()) {
        let target = (n_toks / MAX_SEM_PASSAGES).max(SEM_PASSAGE_MIN_TOKS);
        let half_target = (target / 2).max(40);
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(MAX_SEM_PASSAGES + 4);
        let mut span_start = 0usize;
        let mut b_idx = 0usize;
        while b_idx < exchange_boundaries.len() && exchange_boundaries[b_idx] == 0 {
            b_idx += 1;
        }
        let mut cur = 0usize;
        while cur < n_toks {
            if b_idx < exchange_boundaries.len() && cur == exchange_boundaries[b_idx] {
                b_idx += 1;
                if cur > span_start && cur - span_start >= half_target {
                    spans.push((span_start, cur));
                    span_start = cur;
                }
            }
            cur += 1;
            if cur - span_start >= target {
                spans.push((span_start, cur));
                span_start = cur;
                while b_idx < exchange_boundaries.len() && exchange_boundaries[b_idx] <= cur {
                    b_idx += 1;
                }
            }
        }
        if span_start < n_toks {
            if let Some(last) = spans.last_mut() {
                if n_toks - span_start < (target / 3).max(24) {
                    last.1 = n_toks;
                } else {
                    spans.push((span_start, n_toks));
                }
            } else {
                spans.push((span_start, n_toks));
            }
        }
        while spans.len() > MAX_SEM_PASSAGES {
            let mut best_i = 0usize;
            let mut best_len = usize::MAX;
            for i in 0..(spans.len() - 1) {
                let comb = spans[i + 1].1 - spans[i].0;
                if comb < best_len {
                    best_len = comb;
                    best_i = i;
                }
            }
            spans[best_i].1 = spans[best_i + 1].1;
            spans.remove(best_i + 1);
        }

        if spans.len() >= 2 {
            let mut raw_vecs: Vec<Vec<f32>> = Vec::with_capacity(spans.len());
            let mut weighted: Vec<(usize, f32)> = Vec::with_capacity(256);
            for (lo, hi) in spans {
                let slice = &mut stream[lo..hi];
                slice.sort_unstable_by_key(|x| x.0);
                weighted.clear();
                let mut cur_v = slice[0].0;
                let mut cur_w = slice[0].1 as u32;
                for &(v, w) in &slice[1..] {
                    if v == cur_v {
                        cur_w += w as u32;
                    } else {
                        let vid = cur_v as usize;
                        let t_idf = idf(eff_total, assoc.vocab_df[vid]);
                        if t_idf > 0.0 {
                            weighted.push((vid, (1.0 + (cur_w as f32).ln()) * t_idf));
                        }
                        cur_v = v;
                        cur_w = w as u32;
                    }
                }
                let vid = cur_v as usize;
                let t_idf = idf(eff_total, assoc.vocab_df[vid]);
                if t_idf > 0.0 {
                    weighted.push((vid, (1.0 + (cur_w as f32).ln()) * t_idf));
                }
                let mut rv = vec![0.0f32; d];
                if build_mean_from_weighted(&weighted, &mut rv) {
                    raw_vecs.push(rv);
                }
            }

            let m = raw_vecs.len();
            for p in 0..m {
                acc.copy_from_slice(&raw_vecs[p]);
                if SEM_PASSAGE_SMOOTH > 0.0 && m >= 2 {
                    if p > 0 {
                        let prev = &raw_vecs[p - 1];
                        for i in 0..d {
                            acc[i] += SEM_PASSAGE_SMOOTH * prev[i];
                        }
                    }
                    if p + 1 < m {
                        let next = &raw_vecs[p + 1];
                        for i in 0..d {
                            acc[i] += SEM_PASSAGE_SMOOTH * next[i];
                        }
                    }
                }
                emit_vec(&mut acc, SEM_PASSAGE_SCALE, &mut qbuf, &mut out_scales, &mut out_i8);
            }
        }
    }

    // 3. Optional dedicated sidecar session-card vector at the tail (scale 1.0) so card
    // semantics boost doc-level max-cosine without disturbing base anchors or passage slices.
    if let Some(card) = session_card {
        let mut card_tf: FxHashMap<usize, u32> = FxHashMap::default();
        tokenize(card, |tok| {
            if let Some(vid) = assoc.term_id(tok) {
                *card_tf.entry(vid).or_insert(0) += 1;
            }
        });
        if !card_tf.is_empty() {
            let mut card_pairs: Vec<(usize, f32)> = card_tf
                .into_iter()
                .filter_map(|(vid, tf)| {
                    let t_idf = idf(eff_total, assoc.vocab_df[vid]);
                    if t_idf > 0.0 {
                        Some((vid, (1.0 + (tf as f32).ln()) * t_idf))
                    } else {
                        None
                    }
                })
                .collect();
            if !card_pairs.is_empty() {
                card_pairs.sort_unstable_by_key(|x| x.0);
                if build_mean_from_weighted(&card_pairs, &mut acc) {
                    emit_vec(&mut acc, 1.0, &mut qbuf, &mut out_scales, &mut out_i8);
                }
            }
        }
    }

    (out_scales, out_i8)
}

fn dir_total_bytes(dir: &Path) -> Result<u64> {
    let mut total = 0u64;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            total += meta.len();
        } else if meta.is_dir() {
            total += dir_total_bytes(&entry.path())?;
        }
    }
    Ok(total)
}

#[cfg(test)]
mod system_prose_tests {
    use super::*;

    #[test]
    fn operational_system_prose_classifier_separates_envelopes_and_shell_dumps() {
        assert!(!is_operational_system_prose_step(
            "system",
            "<skills_instructions>\n## Skills"
        ));
        assert!(!is_operational_system_prose_step(
            "system",
            "You are Codex, an agent based on GPT-6."
        ));
        assert!(!is_operational_system_prose_step(
            "system",
            "You are Grok 4.7 released by xAI."
        ));
        assert!(!is_operational_system_prose_step(
            "system",
            "Script completed\nWall time 1.2 seconds\nOutput: ok"
        ));
        assert!(!is_operational_system_prose_step(
            "system",
            "Wall time: 1.5 seconds\nOutput: ok"
        ));
        assert!(!is_operational_system_prose_step(
            "system",
            "{\"agents\":[{\"agent_name\":\"/root\"}]}"
        ));
        assert!(!is_operational_system_prose_step("user", "hello"));

        let nt = "Message Type: NEW_TASK\nTask name: /root/o6_independent_review\nSender: /root\nPayload:\nAudit spool journal commits.";
        assert!(is_operational_system_task_step("system", nt));
        assert!(is_operational_system_prose_step("system", nt));
        let cleaned = strip_system_message_labels(nt);
        assert!(cleaned.contains("o6_independent_review"));
        assert!(cleaned.contains("Audit spool journal commits."));
        assert!(!cleaned.contains("Message Type"));
        assert!(!cleaned.contains("Payload"));

        let reply = "**NOT READY** for O6 implementation acceptance. Reviewed 21 paths.";
        assert!(!is_operational_system_task_step("system", reply));
        assert!(is_operational_system_prose_step("system", reply));
    }

    #[test]
    fn subagent_trace_without_user_role_recovers_task_and_prose_in_all_legs() {
        let trace = Trace {
            id: "subagent-1".into(),
            repo: "micro".into(),
            steps: vec![
                Step {
                    role: "system".into(),
                    text: "<multi_agent_role>You are an agent in a team.</multi_agent_role>".into(),
                },
                Step {
                    role: "system".into(),
                    text: "Message Type: NEW_TASK\nTask name: /root/o6_independent_review\nSender: /root\nPayload:\nInspect o6 spool journal commits.".into(),
                },
                Step {
                    role: "system".into(),
                    text: "Script completed\nWall time 1.0 seconds\nOutput:\nnoisy_shell_blob_token".into(),
                },
                Step {
                    role: "system".into(),
                    text: "Verified o6 spool journal commits and found two regression blockers.".into(),
                },
            ],
        };
        let doc = process_trace(
            trace,
            false,
            &BoilerplateTable::empty(),
            &KeyfieldCorpusStats::default(),
            None,
            None,
        );
        assert!(doc.user_doc_len > 0, "user-less subagent must populate fallback user_doc_len");
        assert!(doc.key_doc_len > 0, "user-less subagent must populate key_doc_len");
        assert!(
            doc.passage_groups.group_meta.iter().any(|&m| (m & 0x03) == crate::passage::GROUP_FLAG_USER),
            "NEW_TASK must emit a USER passage group"
        );
        assert!(
            doc.passage_groups.group_meta.iter().any(|&m| (m & 0x03) == crate::passage::GROUP_FLAG_PROSE),
            "operational system reply must emit a PROSE passage group"
        );
        // Raw Script completed shell dump must NOT appear in passages.bin
        let shell_fp = crate::passage::passage_term_fp(&crate::passage::fold_inflection("noisy_shell_blob_token"));
        assert!(
            !doc.passage_groups.group_fps.iter().any(|g| g.iter().any(|&(fp, _)| fp == shell_fp)),
            "raw Script completed shell dump must remain excluded from passage groups"
        );
    }
}

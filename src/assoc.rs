// SPDX-License-Identifier: Apache-2.0
//
// Corpus-learned term associations built at ingest with zero external models:
//   - Bounded-memory Pass 1: Lossy Counting / Misra-Gries DF map (`df_map` capped at
//     `max_df_map_entries`, default 500k; documented error `0 <= true_df - est_df <= max_error`)
//     plus corpus-derived keyfield statistics (boring path segments >30% of paths, shell
//     commands, and tool names — zero corpus-specific hand lists).
//   - Sliding-window (+ optional session-level) co-occurrence over boilerplate-stripped text,
//     with every row sorted by column ID before summation (zero HashMap iteration order in sums).
//   - Context-smoothed Shifted PPMI (Levy, Goldberg & Dagan, 2015).
//   - Deterministic dimensionality reduction via Truncated Randomized Symmetric SVD
//     (Halko-Martinsson-Tropp subspace iteration + exact Jacobi eigendecomposition) or
//     Sparse Random Indexing, bit-identical across processes and parallel vs serial builds.
//   - Global SIF first principal component (`pc1`, length == `dim`) computed corpus-wide and
//     stored in `assoc.bin` so every shard subtracts the exact same global `pc1`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::codec;
use crate::error::{Error, Result};
use crate::format::{read_varint_u32_checked, write_varint_u32};
use crate::ingest::{BoilerplateTable, Trace};
use crate::keyfield::{collect_doc_keyfield_stats, finalize_keyfield_stats, KeyfieldCorpusStats};
use crate::text::{hash64, idf, l2_normalize_slice, quantize_i8, tokenize_primary};

pub const ASSOC_FILE: &str = "assoc.bin";
pub const SEM_VECS_FILE: &str = "sem_vecs.bin";
pub const MAGIC_ASSOC: &[u8; 4] = b"TSPA";
pub const MAGIC_SEM_VECS: &[u8; 4] = b"TSPS";
pub const ASSOC_VERSION_V1: u32 = 1;
pub const ASSOC_VERSION: u32 = 2;
pub const SEM_VECS_VERSION: u32 = 1;

pub const DEFAULT_ASSOC_DIM: usize = 128;
/// Levy-Goldberg-Dagan singular-value exponent (`|lambda|^p`) for Truncated SVD term vectors.
/// `p = 0.25` dampens dominant corpus/template eigenvalues relative to `p = 0.50` while
/// preserving spectral ranking across topic dimensions.
const ASSOC_SVD_SINGULAR_POWER: f64 = 0.25;
/// Mu & Viswanath "All-but-the-Top" postprocessing: remove the mean and top `D = 2`
/// principal components from L2-normalized term vectors before final quantization (`eff_dim >= 8`).
const ASSOC_ABTT_TOP_PCS: usize = 2;
const ASSOC_ABTT_MIN_DIM: usize = 8;
const ASSOC_ABTT_MIN_VOCAB: usize = 24;
pub const DEFAULT_ASSOC_MAX_VOCAB: usize = 16_384;
/// Default upper bound on Pass-1 DF map entries (~36 MiB peak RAM even on 1M+ sessions).
pub const DEFAULT_DF_MAP_MAX_ENTRIES: usize = 500_000;
/// Maximum number of per-document sparse summaries retained for global `pc1` estimation (~4 MiB).
const MAX_PC1_SAMPLE_DOCS: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssocMethod {
    TruncatedSvd,
    RandomIndexing,
}

#[derive(Debug, Clone, Copy)]
pub struct AssocBuildConfig {
    pub dim: usize,
    pub max_vocab: usize,
    pub window: usize,
    pub min_df: u32,
    pub max_df_pct: u32,
    pub shift_k: f32,
    pub context_alpha: f32,
    pub doc_cooc_weight: f32,
    pub method: AssocMethod,
    pub seed: u64,
    /// Upper bound on Pass-1 `df_map` entries before Lossy Counting decrement-pruning fires.
    /// Error bound: `0 <= true_df - est_df <= max_error <= total_insertions / max_df_map_entries`.
    pub max_df_map_entries: usize,
}

impl Default for AssocBuildConfig {
    fn default() -> Self {
        Self {
            dim: DEFAULT_ASSOC_DIM,
            max_vocab: DEFAULT_ASSOC_MAX_VOCAB,
            window: 10,
            min_df: 3,
            max_df_pct: 45,
            shift_k: 1.0,
            context_alpha: 0.75,
            doc_cooc_weight: 0.35,
            method: AssocMethod::TruncatedSvd,
            seed: 0x5453_5041_5356_4401,
            max_df_map_entries: DEFAULT_DF_MAP_MAX_ENTRIES,
        }
    }
}

/// Deterministic bounded-memory frequency counter (Misra-Gries / Lossy Counting decrement prune).
///
/// Whenever `map.len() > high_water`, every entry is decremented by 1 and entries reaching 0 are
/// removed (`max_error += 1`), repeating until `map.len() <= high_water / 2`.
///
/// **Guarantee:**
/// - `map.len() <= high_water` after every [`insert_add`] call.
/// - For every key `k`: `0 <= true_count(k) - est_count(k) <= max_error`.
/// - `max_error <= total_mass / (high_water / 2)`: each prune pass removes at least `high_water / 2`
///   units of mass, since it stops once `map.len() <= high_water / 2`.
/// - 100% deterministic (independent of `HashMap` iteration order).
#[derive(Debug, Clone)]
pub(crate) struct BoundedCounter<V> {
    map: HashMap<String, V>,
    high_water: usize,
    low_water: usize,
    max_error: u64,
}

impl BoundedCounter<u32> {
    pub(crate) fn new_u32(high_water: usize) -> Self {
        let hw = high_water.max(64);
        Self {
            map: HashMap::with_capacity(hw.min(65_536)),
            high_water: hw,
            low_water: (hw / 2).max(32),
            max_error: 0,
        }
    }

    #[inline]
    pub(crate) fn inc(&mut self, key: String) {
        if let Some(c) = self.map.get_mut(&key) {
            *c = c.saturating_add(1);
            return;
        }
        self.map.insert(key, 1);
        if self.map.len() > self.high_water {
            self.prune();
        }
    }

    fn prune(&mut self) {
        while self.map.len() > self.low_water {
            self.map.retain(|_, c| {
                *c -= 1;
                *c > 0
            });
            self.max_error += 1;
        }
    }

    pub(crate) fn max_error(&self) -> u32 {
        self.max_error.min(u32::MAX as u64) as u32
    }

    pub(crate) fn into_map(self) -> HashMap<String, u32> {
        self.map
    }

    pub(crate) fn as_map(&self) -> &HashMap<String, u32> {
        &self.map
    }
}

impl BoundedCounter<u64> {
    pub(crate) fn new_u64(high_water: usize) -> Self {
        let hw = high_water.max(64);
        Self {
            map: HashMap::with_capacity(hw.min(32_768)),
            high_water: hw,
            low_water: (hw / 2).max(32),
            max_error: 0,
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, key: String, delta: u64) {
        if delta == 0 {
            return;
        }
        if let Some(c) = self.map.get_mut(&key) {
            *c = c.saturating_add(delta);
            return;
        }
        self.map.insert(key, delta);
        if self.map.len() > self.high_water {
            self.prune();
        }
    }

    fn prune(&mut self) {
        while self.map.len() > self.low_water {
            let min_val = self.map.values().copied().min().unwrap_or(1).max(1);
            self.map.retain(|_, c| {
                *c = c.saturating_sub(min_val);
                *c > 0
            });
            self.max_error = self.max_error.saturating_add(min_val);
        }
    }

    pub(crate) fn as_map(&self) -> &HashMap<String, u64> {
        &self.map
    }
}

/// Compact corpus-learned term embedding table + global SIF `pc1` + corpus-derived keyfield
/// statistics stored once at store root (`assoc.bin`).
#[derive(Debug, Clone)]
pub struct AssocModel {
    pub dim: usize,
    pub total_docs: u32,
    /// Global SIF first principal component (always length `dim`; all zeros if empty/v1).
    pub pc1: Vec<f32>,
    /// Corpus-derived keyfield filter/vocabulary statistics (zero hand-coded corpus lists).
    pub keyfield_stats: KeyfieldCorpusStats,
    /// Alphabetically sorted vocabulary.
    pub vocab: Vec<String>,
    /// Per-vocab document frequency.
    pub vocab_df: Vec<u32>,
    /// Flat row-major `vocab.len() * dim` i8 unit vectors (each row has scale `scales[i]`).
    pub vecs_i8: Vec<i8>,
    pub scales: Vec<f32>,
    /// Diagnostic: Pass-1 Lossy Counting max DF underestimation error (0 if unpruned).
    pub df_prune_max_error: u32,
    /// Fast lookup map (built on load/construct).
    term_to_id: HashMap<String, usize>,
}

/// Learned dense chunk vectors stored per shard (`sem_vecs.bin`).
#[derive(Debug, Clone)]
pub struct SemVectorsData {
    pub num_vecs: u32,
    pub dim: u32,
    /// Copy of global first principal component (length `dim`; authoritative copy is `AssocModel.pc1`).
    pub pc1: Vec<f32>,
    pub vec_doc_ids: Vec<u32>,
    pub scales: Vec<f32>,
    /// Flat row-major `num_vecs * dim` i8 quantized vectors.
    pub vecs_i8: Vec<i8>,
}

const STOPWORDS: &[&str] = &[
    "about", "after", "again", "all", "also", "and", "any", "are", "because", "been", "before",
    "being", "between", "both", "but", "can", "could", "did", "does", "doing", "done", "each",
    "even", "for", "from", "get", "had", "has", "have", "here", "how", "into", "its", "just",
    "like", "make", "may", "might", "more", "most", "much", "need", "new", "not", "now", "one",
    "only", "other", "our", "out", "over", "own", "same", "shall", "she", "should", "some",
    "still", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "too", "two", "under", "use", "used", "using", "very", "want",
    "was", "way", "well", "were", "what", "when", "where", "which", "while", "who", "why", "will",
    "with", "would", "you", "your",
];

#[inline]
pub fn is_stopword(term: &str) -> bool {
    STOPWORDS.binary_search(&term).is_ok()
}

#[inline]
pub fn is_assoc_term(term: &str) -> bool {
    let b = term.as_bytes();
    if b.len() < 2 || b.len() > 36 {
        return false;
    }
    if is_stopword(term) {
        return false;
    }
    let mut has_alpha = false;
    let mut all_hex = true;
    for &c in b {
        if c.is_ascii_alphabetic() {
            has_alpha = true;
        }
        if !(c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
            all_hex = false;
        }
    }
    if !has_alpha {
        return false;
    }
    if all_hex && b.len() >= 10 {
        return false;
    }
    true
}

struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32_signed(&mut self) -> f32 {
        // Uniform in [-1, 1] with zero mean.
        let bits = self.next_u64() >> 40;
        (bits as f32) * (2.0 / ((1u64 << 24) as f32)) - 1.0
    }
}

fn write_sorted_string_list(list: &[String], raw: &mut Vec<u8>) {
    write_varint_u32(list.len() as u32, raw);
    let mut prev: &[u8] = b"";
    for s in list {
        let b = s.as_bytes();
        let lcp = prev.iter().zip(b.iter()).take_while(|(a, c)| a == c).count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, raw);
        write_varint_u32(suf.len() as u32, raw);
        raw.extend_from_slice(suf);
        prev = b;
    }
}

fn read_sorted_string_list(raw: &[u8], pos: &mut usize) -> Result<Vec<String>> {
    let n = read_varint_u32_checked(raw, pos)? as usize;
    if n > raw.len().saturating_sub(*pos) / 2 {
        return Err(Error::Format("corrupt assoc string list count".into()));
    }
    let mut out = Vec::with_capacity(n);
    let mut buf = Vec::with_capacity(64);
    for _ in 0..n {
        let lcp = read_varint_u32_checked(raw, pos)? as usize;
        let slen = read_varint_u32_checked(raw, pos)? as usize;
        if lcp > buf.len() || slen > raw.len().saturating_sub(*pos) {
            return Err(Error::Format("corrupt assoc string list entry".into()));
        }
        buf.truncate(lcp);
        buf.extend_from_slice(&raw[*pos..*pos + slen]);
        *pos += slen;
        let s = std::str::from_utf8(&buf)
            .map_err(|e| Error::Format(e.to_string()))?
            .to_owned();
        out.push(s);
    }
    Ok(out)
}

impl AssocModel {
    pub fn from_parts(
        dim: usize,
        total_docs: u32,
        pc1: Vec<f32>,
        keyfield_stats: KeyfieldCorpusStats,
        vocab: Vec<String>,
        vocab_df: Vec<u32>,
        vecs_i8: Vec<i8>,
        scales: Vec<f32>,
        df_prune_max_error: u32,
    ) -> Self {
        assert_eq!(
            pc1.len(),
            dim,
            "AssocModel pc1 length ({}) must equal dim ({dim})",
            pc1.len()
        );
        let mut term_to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            term_to_id.insert(t.clone(), i);
        }
        Self {
            dim,
            total_docs,
            pc1,
            keyfield_stats,
            vocab,
            vocab_df,
            vecs_i8,
            scales,
            df_prune_max_error,
            term_to_id,
        }
    }

    /// Validate that a `pc1` slice matches `self.dim` (and has all finite values).
    pub fn validate_pc1(&self, pc1: &[f32]) -> Result<()> {
        if pc1.len() != self.dim {
            return Err(Error::Format(format!(
                "pc1 length mismatch: got {}, expected assoc.dim {}",
                pc1.len(),
                self.dim
            )));
        }
        if pc1.iter().any(|x| !x.is_finite()) {
            return Err(Error::Format("non-finite value in pc1".into()));
        }
        Ok(())
    }

    #[inline]
    pub fn has_nonzero_pc1(&self) -> bool {
        self.pc1.iter().any(|&x| x != 0.0)
    }

    #[inline]
    pub fn term_id(&self, term: &str) -> Option<usize> {
        self.term_to_id.get(term).copied()
    }

    #[inline]
    pub fn term_vec_i8(&self, id: usize) -> (&[i8], f32) {
        let s = id * self.dim;
        (&self.vecs_i8[s..s + self.dim], self.scales[id])
    }

    /// Compute normalized f32 embedding for a bag of `(term, weight)` items.
    /// Returns an error if `pc1` is provided with length != `self.dim`.
    pub fn embed_weighted<'a>(
        &self,
        items: impl Iterator<Item = (&'a str, f32)>,
        pc1: Option<&[f32]>,
    ) -> Result<Option<Vec<f32>>> {
        let d = self.dim;
        if let Some(p) = pc1 {
            self.validate_pc1(p)?;
        }
        let mut acc = vec![0.0f32; d];
        let mut count = 0usize;
        for (term, w) in items {
            if w <= 0.0 {
                continue;
            }
            if let Some(tid) = self.term_id(term) {
                let (v, sc) = self.term_vec_i8(tid);
                let factor = w * sc;
                for i in 0..d {
                    acc[i] += (v[i] as f32) * factor;
                }
                count += 1;
            }
        }
        if count == 0 {
            return Ok(None);
        }
        if let Some(p) = pc1 {
            let mut proj = 0.0f32;
            for i in 0..d {
                proj += acc[i] * p[i];
            }
            for i in 0..d {
                acc[i] -= proj * p[i];
            }
        }
        if l2_normalize_slice(&mut acc) <= 1e-12 {
            return Ok(None);
        }
        Ok(Some(acc))
    }

    /// Expand a query with associated corpus terms using a blend of query-centroid cosine
    /// and max per-term cosine similarity in `E`.
    /// Returns up to `top_m` `(term, score)` pairs sorted deterministically.
    pub fn expand_query(
        &self,
        orig_terms: &[(&str, f32)],
        top_m: usize,
        min_sim: f32,
        centroid_mix: f32,
    ) -> Vec<(String, f32)> {
        if top_m == 0 || self.vocab.is_empty() || orig_terms.is_empty() {
            return Vec::new();
        }
        let d = self.dim;
        let mut q_ids: Vec<(usize, f32)> = Vec::new();
        let mut centroid = vec![0.0f32; d];
        for &(t, w) in orig_terms {
            if is_stopword(t) || w <= 0.0 {
                continue;
            }
            if let Some(tid) = self.term_id(t) {
                let ew = w;
                q_ids.push((tid, ew));
                let (v, sc) = self.term_vec_i8(tid);
                let factor = ew * sc;
                for i in 0..d {
                    centroid[i] += (v[i] as f32) * factor;
                }
            }
        }
        if q_ids.is_empty() || l2_normalize_slice(&mut centroid) <= 1e-12 {
            return Vec::new();
        }

        let mut c_i8 = vec![0i8; d];
        let c_sc = quantize_i8(&centroid, &mut c_i8);
        let max_df = ((self.total_docs as u64) * 35 / 100).max(20) as u32;

        let mut q_vecs_f: Vec<(&[i8], f32, f32)> = Vec::with_capacity(q_ids.len());
        let max_qw = q_ids.iter().map(|x| x.1).fold(0.0f32, f32::max).max(1e-6);
        for &(tid, w) in &q_ids {
            let (v, sc) = self.term_vec_i8(tid);
            q_vecs_f.push((v, sc, w / max_qw));
        }

        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(top_m * 4);
        let v_len = self.vocab.len();
        for vid in 0..v_len {
            if self.vocab_df[vid] > max_df || self.vocab_df[vid] == 0 {
                continue;
            }
            if q_ids.iter().any(|&(qid, _)| qid == vid) {
                continue;
            }
            let (vv, vsc) = self.term_vec_i8(vid);
            let mut c_dot = 0i32;
            for i in 0..d {
                c_dot += (c_i8[i] as i32) * (vv[i] as i32);
            }
            let sim_c = (c_dot as f32) * c_sc * vsc;

            let sim = if centroid_mix >= 0.999 {
                sim_c
            } else {
                let mut best_term = 0.0f32;
                for &(qv, qsc, qw_norm) in &q_vecs_f {
                    let mut t_dot = 0i32;
                    for i in 0..d {
                        t_dot += (qv[i] as i32) * (vv[i] as i32);
                    }
                    let ts = (t_dot as f32) * qsc * vsc * qw_norm;
                    if ts > best_term {
                        best_term = ts;
                    }
                }
                centroid_mix * sim_c + (1.0 - centroid_mix) * best_term
            };

            if sim >= min_sim {
                cands.push((vid, sim));
            }
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(top_m);
        cands
            .into_iter()
            .map(|(vid, sim)| (self.vocab[vid].clone(), sim))
            .collect()
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.validate_pc1(&self.pc1)?;
        let v = self.vocab.len();
        let mut raw = Vec::with_capacity(16 + self.dim * 4 + v * (10 + self.dim) + 2048);
        raw.extend_from_slice(&(self.dim as u32).to_le_bytes());
        raw.extend_from_slice(&self.total_docs.to_le_bytes());
        raw.extend_from_slice(&(v as u32).to_le_bytes());
        // v2 header extension: global pc1 (exact length `dim`) + corpus-derived keyfield lists.
        for &p in &self.pc1 {
            raw.extend_from_slice(&p.to_le_bytes());
        }
        write_sorted_string_list(&self.keyfield_stats.boring_path_segs, &mut raw);
        write_sorted_string_list(&self.keyfield_stats.learned_commands, &mut raw);
        write_sorted_string_list(&self.keyfield_stats.learned_tools, &mut raw);

        let mut prev: &[u8] = b"";
        for (term, &df) in self.vocab.iter().zip(self.vocab_df.iter()) {
            let b = term.as_bytes();
            let lcp = prev.iter().zip(b.iter()).take_while(|(a, c)| a == c).count();
            let suf = &b[lcp..];
            write_varint_u32(lcp as u32, &mut raw);
            write_varint_u32(suf.len() as u32, &mut raw);
            raw.extend_from_slice(suf);
            write_varint_u32(df, &mut raw);
            prev = b;
        }
        for &sc in &self.scales {
            raw.extend_from_slice(&sc.to_le_bytes());
        }
        for &x in &self.vecs_i8 {
            raw.push(x as u8);
        }
        let comp = codec::compress(&raw, 9)?;
        let mut out = Vec::with_capacity(12 + comp.len());
        out.extend_from_slice(MAGIC_ASSOC);
        out.extend_from_slice(&ASSOC_VERSION.to_le_bytes());
        out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp);
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        const MAX_ASSOC_RAW: usize = 256 * 1024 * 1024;
        if bytes.len() < 12 {
            return Err(Error::Format("truncated assoc header".into()));
        }
        if &bytes[0..4] != MAGIC_ASSOC {
            return Err(Error::Format("bad assoc magic".into()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != ASSOC_VERSION_V1 && ver != ASSOC_VERSION {
            return Err(Error::Format(format!("unsupported assoc version {ver}")));
        }
        let raw_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if raw_len > MAX_ASSOC_RAW {
            return Err(Error::Format("assoc raw_len exceeds limit".into()));
        }
        let raw = codec::decompress(&bytes[12..], raw_len)?;
        if raw.len() < 12 {
            return Err(Error::Format("truncated assoc payload".into()));
        }
        let dim = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        let total_docs = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let v = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if dim == 0 || dim > 1024 {
            return Err(Error::Format("invalid assoc dim".into()));
        }
        let mut pos = 12usize;
        let (pc1, keyfield_stats) = if ver >= ASSOC_VERSION {
            let need_pc1 = dim
                .checked_mul(4)
                .ok_or_else(|| Error::Format("assoc pc1 size overflow".into()))?;
            if need_pc1 > raw.len().saturating_sub(pos) {
                return Err(Error::Format("truncated assoc pc1".into()));
            }
            let mut pc1 = Vec::with_capacity(dim);
            for _ in 0..dim {
                let val = f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
                if !val.is_finite() {
                    return Err(Error::Format("non-finite assoc pc1".into()));
                }
                pc1.push(val);
                pos += 4;
            }
            let boring_path_segs = read_sorted_string_list(&raw, &mut pos)?;
            let learned_commands = read_sorted_string_list(&raw, &mut pos)?;
            let learned_tools = read_sorted_string_list(&raw, &mut pos)?;
            (
                pc1,
                KeyfieldCorpusStats {
                    boring_path_segs,
                    learned_commands,
                    learned_tools,
                },
            )
        } else {
            (vec![0.0f32; dim], KeyfieldCorpusStats::default())
        };

        if pc1.len() != dim {
            return Err(Error::Format("assoc pc1 length mismatch".into()));
        }

        if v > raw.len().saturating_sub(pos) / 3 {
            return Err(Error::Format("corrupt assoc vocab_len".into()));
        }
        let mut vocab = Vec::with_capacity(v);
        let mut vocab_df = Vec::with_capacity(v);
        let mut tbuf = Vec::with_capacity(64);
        for _ in 0..v {
            let lcp = read_varint_u32_checked(&raw, &mut pos)? as usize;
            let slen = read_varint_u32_checked(&raw, &mut pos)? as usize;
            if lcp > tbuf.len() || slen > raw.len().saturating_sub(pos) {
                return Err(Error::Format("corrupt assoc vocab entry".into()));
            }
            tbuf.truncate(lcp);
            tbuf.extend_from_slice(&raw[pos..pos + slen]);
            pos += slen;
            let s = std::str::from_utf8(&tbuf)
                .map_err(|e| Error::Format(e.to_string()))?
                .to_owned();
            let df = read_varint_u32_checked(&raw, &mut pos)?;
            vocab.push(s);
            vocab_df.push(df);
        }
        let need_scales = v
            .checked_mul(4)
            .ok_or_else(|| Error::Format("assoc scales overflow".into()))?;
        let need_vecs = v
            .checked_mul(dim)
            .ok_or_else(|| Error::Format("assoc vecs overflow".into()))?;
        let need_tail = need_scales
            .checked_add(need_vecs)
            .ok_or_else(|| Error::Format("assoc tail overflow".into()))?;
        if need_tail > raw.len().saturating_sub(pos) {
            return Err(Error::Format("truncated assoc vectors".into()));
        }
        let mut scales = Vec::with_capacity(v);
        for _ in 0..v {
            scales.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let mut vecs_i8 = Vec::with_capacity(need_vecs);
        for &b in &raw[pos..pos + need_vecs] {
            vecs_i8.push(b as i8);
        }
        Ok(Self::from_parts(
            dim,
            total_docs,
            pc1,
            keyfield_stats,
            vocab,
            vocab_df,
            vecs_i8,
            scales,
            0,
        ))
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

pub fn encode_sem_vectors(data: &SemVectorsData) -> Result<Vec<u8>> {
    let n = data.num_vecs as usize;
    let d = data.dim as usize;
    if data.pc1.len() != d {
        return Err(Error::Format(format!(
            "sem_vecs pc1 length ({}) != dim ({d})",
            data.pc1.len()
        )));
    }
    let mut raw = Vec::with_capacity(12 + d * 4 + n * (8 + d));
    raw.extend_from_slice(&data.num_vecs.to_le_bytes());
    raw.extend_from_slice(&data.dim.to_le_bytes());
    for &p in &data.pc1 {
        raw.extend_from_slice(&p.to_le_bytes());
    }
    for &di in &data.vec_doc_ids {
        raw.extend_from_slice(&di.to_le_bytes());
    }
    for &sc in &data.scales {
        raw.extend_from_slice(&sc.to_le_bytes());
    }
    for &v in &data.vecs_i8 {
        raw.push(v as u8);
    }
    let comp = codec::compress(&raw, 9)?;
    let mut out = Vec::with_capacity(12 + comp.len());
    out.extend_from_slice(MAGIC_SEM_VECS);
    out.extend_from_slice(&SEM_VECS_VERSION.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_sem_vectors(bytes: &[u8]) -> Result<SemVectorsData> {
    const MAX_SEM_RAW: usize = 512 * 1024 * 1024;
    if bytes.len() < 12 {
        return Err(Error::Format("truncated sem_vecs header".into()));
    }
    if &bytes[0..4] != MAGIC_SEM_VECS {
        return Err(Error::Format("bad sem_vecs magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != SEM_VECS_VERSION {
        return Err(Error::Format(format!("unsupported sem_vecs version {ver}")));
    }
    let raw_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if raw_len > MAX_SEM_RAW {
        return Err(Error::Format("sem_vecs raw_len exceeds limit".into()));
    }
    let raw = codec::decompress(&bytes[12..], raw_len)?;
    if raw.len() < 8 {
        return Err(Error::Format("truncated sem_vecs payload".into()));
    }
    let num_vecs = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let dim = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let n = num_vecs as usize;
    let d = dim as usize;
    if d == 0 || d > 1024 {
        return Err(Error::Format("invalid sem_vecs dim".into()));
    }
    let need = 8usize
        .checked_add(d * 4)
        .and_then(|x| x.checked_add(n.checked_mul(8 + d)?))
        .ok_or_else(|| Error::Format("sem_vecs size overflow".into()))?;
    if raw.len() < need {
        return Err(Error::Format("truncated sem_vecs body".into()));
    }
    let mut pos = 8usize;
    let mut pc1 = Vec::with_capacity(d);
    for _ in 0..d {
        let val = f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        if !val.is_finite() {
            return Err(Error::Format("non-finite sem_vecs pc1".into()));
        }
        pc1.push(val);
        pos += 4;
    }
    let mut vec_doc_ids = Vec::with_capacity(n);
    for _ in 0..n {
        vec_doc_ids.push(u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let mut scales = Vec::with_capacity(n);
    for _ in 0..n {
        scales.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let mut vecs_i8 = Vec::with_capacity(n * d);
    for &b in &raw[pos..pos + n * d] {
        vecs_i8.push(b as i8);
    }
    Ok(SemVectorsData {
        num_vecs,
        dim,
        pc1,
        vec_doc_ids,
        scales,
        vecs_i8,
    })
}

/// Compute top principal component (unit vector) of a slice of `d`-dim f32 vectors via
/// deterministic f64 power iteration (Arora et al. SIF first-PC removal).
pub fn compute_first_pc(vecs: &[Vec<f32>], dim: usize) -> Vec<f32> {
    if vecs.is_empty() || dim == 0 {
        return vec![0.0f32; dim];
    }
    let mut rng = SplitMix64(0x5349_4650_4331_0001);
    let mut pc: Vec<f64> = (0..dim).map(|_| rng.next_f32_signed() as f64).collect();
    let norm0 = pc.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm0 <= 1e-12 {
        return vec![0.0f32; dim];
    }
    for x in &mut pc {
        *x /= norm0;
    }
    let mut next = vec![0.0f64; dim];
    for _ in 0..8 {
        next.fill(0.0);
        for v in vecs {
            if v.len() != dim {
                continue;
            }
            let mut dot = 0.0f64;
            for i in 0..dim {
                dot += (v[i] as f64) * pc[i];
            }
            for i in 0..dim {
                next[i] += dot * (v[i] as f64);
            }
        }
        let nrm = next.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if nrm <= 1e-12 {
            return vec![0.0f32; dim];
        }
        for i in 0..dim {
            pc[i] = next[i] / nrm;
        }
    }
    // Canonicalize sign deterministically (first component with |x| > 1e-6 is positive).
    if let Some(&first_nz) = pc.iter().find(|&&x| x.abs() > 1e-6) {
        if first_nz < 0.0 {
            for x in &mut pc {
                *x = -*x;
            }
        }
    }
    let mut out: Vec<f32> = pc.into_iter().map(|x| x as f32).collect();
    if l2_normalize_slice(&mut out) <= 1e-12 {
        return vec![0.0f32; dim];
    }
    out
}

/// Deterministic reservoir collector for global SIF `pc1` estimation during Pass 2.
struct Pc1SampleReservoir {
    samples: Vec<Vec<(u32, f32)>>,
    seen: usize,
    cap: usize,
    rng: SplitMix64,
}

impl Pc1SampleReservoir {
    fn new(cap: usize, seed: u64) -> Self {
        Self {
            samples: Vec::with_capacity(cap.min(4096)),
            seen: 0,
            cap,
            rng: SplitMix64(seed ^ 0x5043_3152_4553_5601),
        }
    }

    fn push(&mut self, top_terms: Vec<(u32, f32)>) {
        if top_terms.is_empty() || self.cap == 0 {
            return;
        }
        let idx = self.seen;
        self.seen += 1;
        if self.samples.len() < self.cap {
            self.samples.push(top_terms);
        } else {
            let slot = (self.rng.next_u64() as usize) % (idx + 1);
            if slot < self.cap {
                self.samples[slot] = top_terms;
            }
        }
    }

    fn compute_global_pc1(self, vecs_i8: &[i8], scales: &[f32], dim: usize) -> Vec<f32> {
        if self.samples.is_empty() || dim == 0 {
            return vec![0.0f32; dim];
        }
        let mut doc_vecs: Vec<Vec<f32>> = Vec::with_capacity(self.samples.len());
        for terms in self.samples {
            let mut acc = vec![0.0f32; dim];
            let mut wsum = 0.0f32;
            for (vid, w) in terms {
                let u = vid as usize;
                let sc = scales[u];
                if sc == 0.0 || w <= 0.0 {
                    continue;
                }
                let base = u * dim;
                let factor = w * sc;
                for i in 0..dim {
                    acc[i] += (vecs_i8[base + i] as f32) * factor;
                }
                wsum += w;
            }
            if wsum > 1e-12 {
                let inv = 1.0 / wsum;
                for x in &mut acc {
                    *x *= inv;
                }
                doc_vecs.push(acc);
            }
        }
        compute_first_pc(&doc_vecs, dim)
    }
}

/// Build an [`AssocModel`] from a slice of cleaned document token sequences
/// (`doc_steps[doc] = Vec<Vec<String>>` where user turns are already boilerplate-stripped).
pub fn build_assoc_from_doc_steps(
    doc_steps: &[Vec<Vec<String>>],
    cfg: AssocBuildConfig,
) -> AssocModel {
    build_assoc_from_doc_steps_impl(
        doc_steps,
        KeyfieldCorpusStats::default(),
        cfg,
        cfg!(feature = "parallel"),
    )
}

pub(crate) fn build_assoc_from_doc_steps_impl(
    doc_steps: &[Vec<Vec<String>>],
    keyfield_stats: KeyfieldCorpusStats,
    cfg: AssocBuildConfig,
    use_parallel: bool,
) -> AssocModel {
    let total_docs = doc_steps.len() as u32;
    if total_docs == 0 || cfg.dim == 0 || cfg.max_vocab == 0 {
        let d = cfg.dim.max(1);
        return AssocModel::from_parts(
            d,
            total_docs,
            vec![0.0f32; d],
            keyfield_stats,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
        );
    }

    // 1. Bounded document frequency count (deterministic Lossy Counting).
    let mut df_counter = BoundedCounter::new_u32(cfg.max_df_map_entries);
    let mut doc_seen: Vec<&str> = Vec::with_capacity(1024);
    for steps in doc_steps {
        doc_seen.clear();
        for toks in steps {
            for t in toks {
                if is_assoc_term(t) {
                    doc_seen.push(t.as_str());
                }
            }
        }
        doc_seen.sort_unstable();
        doc_seen.dedup();
        for &t in &doc_seen {
            df_counter.inc(t.to_owned());
        }
    }
    let df_prune_max_error = df_counter.max_error();
    let df_map = df_counter.into_map();

    let (vocab, vocab_df) = select_vocab(df_map, total_docs, cfg);
    let v_len = vocab.len();
    if v_len < 4 {
        return AssocModel::from_parts(
            cfg.dim,
            total_docs,
            vec![0.0f32; cfg.dim],
            keyfield_stats,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            df_prune_max_error,
        );
    }

    let vocab_idf: Vec<f32> = vocab_df.iter().map(|&df| idf(total_docs, df)).collect();
    let mut term_to_id: HashMap<&str, u32> = HashMap::with_capacity(v_len);
    for (i, t) in vocab.iter().enumerate() {
        term_to_id.insert(t.as_str(), i as u32);
    }

    // 2. Sliding-window + optional session-level co-occurrence (bounded per row) + global pc1 sample.
    const ROW_PRUNE_AT: usize = 512;
    const ROW_KEEP: usize = 256;
    let mut rows: Vec<HashMap<u32, f32>> = vec![HashMap::new(); v_len];
    let mut step_vids: Vec<u32> = Vec::with_capacity(1024);
    let mut doc_tf: HashMap<u32, u32> = HashMap::with_capacity(512);
    let mut pc1_res = Pc1SampleReservoir::new(MAX_PC1_SAMPLE_DOCS, cfg.seed);

    for steps in doc_steps {
        doc_tf.clear();
        for toks in steps {
            step_vids.clear();
            for t in toks {
                if let Some(&vid) = term_to_id.get(t.as_str()) {
                    step_vids.push(vid);
                    *doc_tf.entry(vid).or_insert(0) += 1;
                }
            }
            let slen = step_vids.len();
            for i in 0..slen {
                let u = step_vids[i];
                let end = (i + 1 + cfg.window).min(slen);
                for j in (i + 1)..end {
                    let v = step_vids[j];
                    if u == v {
                        continue;
                    }
                    let w = 1.0f32 / ((j - i) as f32);
                    *rows[u as usize].entry(v).or_insert(0.0) += w;
                    *rows[v as usize].entry(u).or_insert(0.0) += w;
                }
            }
        }
        if !doc_tf.is_empty() {
            let mut top_d: Vec<(u32, f32)> = doc_tf
                .iter()
                .map(|(&vid, &tf)| (vid, (1.0 + (tf as f32).ln()) * vocab_idf[vid as usize]))
                .collect();
            top_d.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            top_d.truncate(32);
            if cfg.doc_cooc_weight > 0.0 && top_d.len() >= 2 {
                let dw = cfg.doc_cooc_weight;
                for i in 0..top_d.len() {
                    let u = top_d[i].0;
                    for j in (i + 1)..top_d.len() {
                        let v = top_d[j].0;
                        *rows[u as usize].entry(v).or_insert(0.0) += dw;
                        *rows[v as usize].entry(u).or_insert(0.0) += dw;
                    }
                }
            }
            pc1_res.push(top_d);
        }
        for (&vid, _) in &doc_tf {
            let r = &mut rows[vid as usize];
            if r.len() > ROW_PRUNE_AT {
                let mut pairs: Vec<(u32, f32)> = r.drain().collect();
                pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                pairs.truncate(ROW_KEEP);
                for (k, val) in pairs {
                    r.insert(k, val);
                }
            }
        }
    }

    finish_assoc_from_rows(
        rows,
        vocab,
        vocab_df,
        total_docs,
        keyfield_stats,
        pc1_res,
        df_prune_max_error,
        cfg,
        use_parallel,
    )
}

fn select_vocab(
    df_map: HashMap<String, u32>,
    total_docs: u32,
    cfg: AssocBuildConfig,
) -> (Vec<String>, Vec<u32>) {
    let min_df = cfg.min_df.min(total_docs.max(1));
    let max_df = ((total_docs as u64 * cfg.max_df_pct as u64) / 100).max(20) as u32;
    let mut cand: Vec<(String, u32, f32)> = df_map
        .into_iter()
        .filter(|&(_, df)| df >= min_df && df <= max_df)
        .map(|(t, df)| {
            let score = (df as f32) * idf(total_docs, df);
            (t, df, score)
        })
        .collect();
    cand.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    cand.truncate(cfg.max_vocab);
    cand.sort_unstable_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let vocab = cand.iter().map(|x| x.0.clone()).collect();
    let vocab_df = cand.iter().map(|x| x.1).collect();
    (vocab, vocab_df)
}

fn compute_random_indexing(
    m_sym: &[Vec<(u32, f32)>],
    dim: usize,
    seed: u64,
    use_parallel: bool,
) -> Vec<f32> {
    let v_len = m_sym.len();
    const NONZEROS: usize = 8;
    let val = 1.0f32 / (NONZEROS as f32).sqrt();
    let mut r_idx = vec![[(0u16, 0.0f32); NONZEROS]; v_len];
    for j in 0..v_len {
        let mut rng = SplitMix64(hash64(seed, &(j as u64).to_le_bytes()));
        for s in 0..NONZEROS {
            let h = rng.next_u64();
            let col = ((h as usize) % dim) as u16;
            let sign = if (h >> 63) == 0 { val } else { -val };
            r_idx[j][s] = (col, sign);
        }
    }
    let build_row = |u: usize| -> Vec<f32> {
        let mut row = vec![0.0f32; dim];
        for &(col, sv) in &r_idx[u] {
            row[col as usize] += 1.5 * sv;
        }
        for &(v, w) in &m_sym[u] {
            for &(col, sv) in &r_idx[v as usize] {
                row[col as usize] += w * sv;
            }
        }
        row
    };
    let rows: Vec<Vec<f32>> = {
        #[cfg(feature = "parallel")]
        {
            if use_parallel {
                (0..v_len).into_par_iter().map(build_row).collect()
            } else {
                (0..v_len).map(build_row).collect()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = use_parallel;
            (0..v_len).map(build_row).collect()
        }
    };

    let mut flat = Vec::with_capacity(v_len * dim);
    for r in rows {
        flat.extend_from_slice(&r);
    }
    flat
}

/// Sparse-matrix × dense-matrix multiply: `Y (V x k) = M_sym * X (V x k)`.
fn spmm(m_sym: &[Vec<(u32, f32)>], x: &[f32], k: usize, use_parallel: bool) -> Vec<f32> {
    let v_len = m_sym.len();
    let mul_row = |u: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; k];
        for &(v, w) in &m_sym[u] {
            let xv = &x[(v as usize) * k..(v as usize + 1) * k];
            for c in 0..k {
                out[c] += w * xv[c];
            }
        }
        out
    };
    let rows: Vec<Vec<f32>> = {
        #[cfg(feature = "parallel")]
        {
            if use_parallel {
                (0..v_len).into_par_iter().map(mul_row).collect()
            } else {
                (0..v_len).map(mul_row).collect()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = use_parallel;
            (0..v_len).map(mul_row).collect()
        }
    };

    let mut y = Vec::with_capacity(v_len * k);
    for r in rows {
        y.extend_from_slice(&r);
    }
    y
}

/// Modified Gram-Schmidt column orthonormalization of row-major `V x k` matrix `q`,
/// transposed to contiguous column-major layout so inner dot/axpy loops auto-vectorize (SIMD).
fn orthonormalize_cols(q: &mut [f32], v_len: usize, k: usize) {
    let mut cols: Vec<Vec<f32>> = vec![vec![0.0f32; v_len]; k];
    for r in 0..v_len {
        let row = &q[r * k..(r + 1) * k];
        for c in 0..k {
            cols[c][r] = row[c];
        }
    }
    for c in 0..k {
        let (left, right) = cols.split_at_mut(c);
        let col_c = &mut right[0];
        for prev in left.iter() {
            let mut dot = 0.0f64;
            for (&p, &x) in prev.iter().zip(col_c.iter()) {
                dot += (p as f64) * (x as f64);
            }
            let d = dot as f32;
            for (&p, x) in prev.iter().zip(col_c.iter_mut()) {
                *x -= d * p;
            }
        }
        let mut norm2 = 0.0f64;
        for &x in col_c.iter() {
            let xf = x as f64;
            norm2 += xf * xf;
        }
        let norm = norm2.sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for x in col_c.iter_mut() {
                *x *= inv;
            }
        } else {
            col_c.fill(0.0);
        }
    }
    for r in 0..v_len {
        let row = &mut q[r * k..(r + 1) * k];
        for c in 0..k {
            row[c] = cols[c][r];
        }
    }
}

/// Exact Jacobi symmetric eigendecomposition for small `k x k` matrix `a` (row-major f64).
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `c` of `v` is eigenvector `c`.
fn jacobi_symmetric_eigen(mut a: Vec<f64>, k: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    let max_sweeps = 25;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = a[p * k + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-12 {
                    continue;
                }
                let app = a[p * k + p];
                let aqq = a[q * k + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * k + p] = app - t * apq;
                a[q * k + q] = aqq + t * apq;
                a[p * k + q] = 0.0;
                a[q * k + p] = 0.0;

                for r in 0..k {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * k + p];
                    let arq = a[r * k + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * k + p] = nrp;
                    a[p * k + r] = nrp;
                    a[r * k + q] = nrq;
                    a[q * k + r] = nrq;
                }
                for r in 0..k {
                    let vrp = v[r * k + p];
                    let vrq = v[r * k + q];
                    v[r * k + p] = c * vrp - s * vrq;
                    v[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-10 {
            break;
        }
    }
    let evals = (0..k).map(|i| a[i * k + i]).collect();
    (evals, v)
}

/// Deterministic Truncated Randomized Symmetric SVD (`U * Sigma^0.5`).
fn compute_truncated_svd(
    m_sym: &[Vec<(u32, f32)>],
    dim: usize,
    seed: u64,
    use_parallel: bool,
) -> Vec<f32> {
    let v_len = m_sym.len();
    let k = (dim + 16).min(v_len);
    let mut rng = SplitMix64(seed);
    let mut q: Vec<f32> = (0..v_len * k).map(|_| rng.next_f32_signed()).collect();
    orthonormalize_cols(&mut q, v_len, k);

    // 2 subspace power iterations: Y = M_sym * Q, Q = qr(Y).
    for _ in 0..2 {
        let mut y = spmm(m_sym, &q, k, use_parallel);
        orthonormalize_cols(&mut y, v_len, k);
        q = y;
    }

    // Small k x k symmetric projection T = Q^T * (M_sym * Q).
    // Both parallel and serial sum over `r = 0..v_len` in exact ascending order for bit-identity.
    let mq = spmm(m_sym, &q, k, use_parallel);
    let mut t_mat = vec![0.0f64; k * k];
    let compute_t_row = |i: usize| -> Vec<f64> {
        let mut row_i = vec![0.0f64; k];
        for r in 0..v_len {
            let qi = q[r * k + i] as f64;
            let mqr = &mq[r * k..(r + 1) * k];
            for j in i..k {
                row_i[j] += qi * (mqr[j] as f64);
            }
        }
        row_i
    };
    let partial: Vec<Vec<f64>> = {
        #[cfg(feature = "parallel")]
        {
            if use_parallel {
                (0..k).into_par_iter().map(compute_t_row).collect()
            } else {
                (0..k).map(compute_t_row).collect()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..k).map(compute_t_row).collect()
        }
    };
    for (i, row_i) in partial.into_iter().enumerate() {
        for j in i..k {
            t_mat[i * k + j] = row_i[j];
            t_mat[j * k + i] = row_i[j];
        }
    }

    let (evals, evecs) = jacobi_symmetric_eigen(t_mat, k);
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_unstable_by(|&a, &b| {
        evals[b]
            .abs()
            .total_cmp(&evals[a].abs())
            .then_with(|| a.cmp(&b))
    });
    order.truncate(dim);

    // Levy-Goldberg-Dagan p = 0.25 singular-value weighting: E = Q * W_d * diag(|lambda|^0.25).
    let mut w_scaled = vec![0.0f32; k * dim];
    for (out_c, &eig_idx) in order.iter().enumerate() {
        let lam = evals[eig_idx].abs().powf(ASSOC_SVD_SINGULAR_POWER);
        for r in 0..k {
            w_scaled[r * dim + out_c] = (evecs[r * k + eig_idx] * lam) as f32;
        }
    }

    let project_row = |u: usize| -> Vec<f32> {
        let qr = &q[u * k..(u + 1) * k];
        let mut out = vec![0.0f32; dim];
        for r in 0..k {
            let qv = qr[r];
            let wr = &w_scaled[r * dim..(r + 1) * dim];
            for c in 0..dim {
                out[c] += qv * wr[c];
            }
        }
        out
    };
    let rows: Vec<Vec<f32>> = {
        #[cfg(feature = "parallel")]
        {
            if use_parallel {
                (0..v_len).into_par_iter().map(project_row).collect()
            } else {
                (0..v_len).map(project_row).collect()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..v_len).map(project_row).collect()
        }
    };

    let mut flat = Vec::with_capacity(v_len * dim);
    for r in rows {
        flat.extend_from_slice(&r);
    }
    flat
}

/// Extract cleaned token sequences per step from a [`Trace`] (stripping user boilerplate via `bp`).
fn extract_clean_steps_with_body_bp(
    trace: &Trace,
    bp: &BoilerplateTable,
    body_bp: &std::collections::HashSet<u64>,
) -> Vec<Vec<String>> {
    const MAX_USER_TOKS: usize = 3000;
    const MAX_BODY_TOKS: usize = 1000;
    const SHINGLE_K: usize = 5;
    let mut out = Vec::new();
    for step in &trace.steps {
        if step.role == "system" || step.text.is_empty() {
            continue;
        }
        let is_user = step.role == "user";
        let max_toks = if is_user { MAX_USER_TOKS } else { MAX_BODY_TOKS };
        let mut raw_toks: Vec<String> = Vec::new();
        tokenize_primary(&step.text, |tok| {
            if raw_toks.len() < max_toks {
                raw_toks.push(tok.to_owned());
            }
        });
        let n = raw_toks.len();
        let mut is_tmpl = vec![false; n];
        let has_bp = if is_user { !bp.is_empty() } else { !body_bp.is_empty() };
        if has_bp && n >= SHINGLE_K {
            let hashes: Vec<u64> = raw_toks
                .iter()
                .map(|t| crate::ingest::fast_token_hash(t.as_bytes()))
                .collect();
            for (i, w) in hashes.windows(SHINGLE_K).enumerate() {
                let sh = crate::ingest::shingle_hash_pub(w);
                let hit = if is_user { bp.contains(sh) } else { body_bp.contains(&sh) };
                if hit {
                    for j in i..i + SHINGLE_K {
                        is_tmpl[j] = true;
                    }
                }
            }
        }
        let mut cleaned = Vec::new();
        for (tok, tmpl) in raw_toks.into_iter().zip(is_tmpl) {
            if tmpl {
                continue;
            }
            if tok.contains('_') {
                for part in tok.split('_') {
                    if !part.is_empty() && part != tok {
                        cleaned.push(part.to_owned());
                    }
                }
            }
            cleaned.push(tok);
        }
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
    }
    out
}

/// Extract cleaned token sequences per step from a [`Trace`] (boilerplate-stripped user steps,
/// body steps capped at 1000 tokens each) for corpus-learned PPMI co-occurrence.
pub fn extract_clean_steps_for_assoc(trace: &Trace, bp: &BoilerplateTable) -> Vec<Vec<String>> {
    static EMPTY: std::sync::OnceLock<std::collections::HashSet<u64>> = std::sync::OnceLock::new();
    let empty = EMPTY.get_or_init(std::collections::HashSet::new);
    extract_clean_steps_with_body_bp(trace, bp, empty)
}

/// Build an [`AssocModel`] with strictly bounded RAM using two byte-capped streaming passes
/// over a JSONL file:
///   - Pass 1: Lossy Counting bounded per-term DF map + corpus-derived keyfield statistics
///     (boring path segments >30% of paths, shell commands, tool names).
///   - Pass 2: sliding-window + optional session-level co-occurrence + global `pc1` reservoir.
pub fn build_assoc_from_jsonl(
    path: impl AsRef<Path>,
    bp: &BoilerplateTable,
    cfg: AssocBuildConfig,
) -> Result<AssocModel> {
    build_assoc_from_jsonl_impl(path.as_ref(), bp, cfg, cfg!(feature = "parallel"))
}

pub(crate) fn build_assoc_from_jsonl_impl(
    path: &Path,
    bp: &BoilerplateTable,
    cfg: AssocBuildConfig,
    use_parallel: bool,
) -> Result<AssocModel> {
    const MAX_BATCH_DOCS: usize = 256;
    const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;

    if cfg.dim == 0 || cfg.max_vocab == 0 {
        let d = cfg.dim.max(1);
        return Ok(AssocModel::from_parts(
            d,
            0,
            vec![0.0f32; d],
            KeyfieldCorpusStats::default(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            0,
        ));
    }

    // Pass 1: stream traces in byte-capped batches, counting bounded per-term DF + keyfield stats.
    let mut df_counter = BoundedCounter::new_u32(cfg.max_df_map_entries);
    let mut path_seg_counter = BoundedCounter::new_u64(100_000);
    let mut cmd_df_counter = BoundedCounter::new_u32(50_000);
    let mut tool_df_counter = BoundedCounter::new_u32(50_000);
    let mut total_paths: u64 = 0;
    let mut total_docs: u32 = 0;
    {
        let f = File::open(path)?;
        let mut br = BufReader::with_capacity(2 << 20, f);
        let mut line = String::new();
        let mut batch: Vec<String> = Vec::with_capacity(MAX_BATCH_DOCS);
        loop {
            batch.clear();
            let mut batch_bytes = 0usize;
            while batch.len() < MAX_BATCH_DOCS && batch_bytes < MAX_BATCH_BYTES {
                line.clear();
                let n = br.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    batch_bytes += trimmed.len();
                    batch.push(trimmed.to_owned());
                }
            }
            if batch.is_empty() {
                break;
            }
            let extract_p1 = |ln: &String| -> Result<(Vec<String>, crate::keyfield::DocKeyfieldObs)> {
                let tr = crate::ingest::parse_jsonl_trace_pub(ln)?;
                let kf_obs = collect_doc_keyfield_stats(&tr);
                let steps = extract_clean_steps_for_assoc(&tr, bp);
                let mut seen: Vec<String> = Vec::new();
                for s in steps {
                    for t in s {
                        if is_assoc_term(&t) {
                            seen.push(t);
                        }
                    }
                }
                seen.sort_unstable();
                seen.dedup();
                Ok((seen, kf_obs))
            };
            let res: Vec<Result<(Vec<String>, crate::keyfield::DocKeyfieldObs)>> = {
                #[cfg(feature = "parallel")]
                {
                    if use_parallel {
                        batch.par_iter().map(extract_p1).collect()
                    } else {
                        batch.iter().map(extract_p1).collect()
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    batch.iter().map(extract_p1).collect()
                }
            };

            for item in res {
                let (terms, kf_obs) = item?;
                total_docs += 1;
                total_paths = total_paths.saturating_add(kf_obs.path_count as u64);
                for (seg, cnt) in kf_obs.path_seg_counts {
                    path_seg_counter.add(seg, cnt as u64);
                }
                for cmd in kf_obs.cmds {
                    cmd_df_counter.inc(cmd);
                }
                for tool in kf_obs.tools {
                    tool_df_counter.inc(tool);
                }
                for t in terms {
                    df_counter.inc(t);
                }
            }
        }
    }

    let keyfield_stats = finalize_keyfield_stats(
        total_docs,
        total_paths,
        path_seg_counter.as_map(),
        cmd_df_counter.as_map(),
        tool_df_counter.as_map(),
    );
    let df_prune_max_error = df_counter.max_error();
    let df_map = df_counter.into_map();

    let body_bp: std::collections::HashSet<u64> = std::collections::HashSet::new();

    if total_docs == 0 {
        return Ok(AssocModel::from_parts(
            cfg.dim,
            0,
            vec![0.0f32; cfg.dim],
            keyfield_stats,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            df_prune_max_error,
        ));
    }

    let (vocab, vocab_df) = select_vocab(df_map, total_docs, cfg);
    let v_len = vocab.len();
    if v_len < 4 {
        return Ok(AssocModel::from_parts(
            cfg.dim,
            total_docs,
            vec![0.0f32; cfg.dim],
            keyfield_stats,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            df_prune_max_error,
        ));
    }
    let vocab_idf: Vec<f32> = vocab_df.iter().map(|&df| idf(total_docs, df)).collect();
    let mut term_to_id: HashMap<String, u32> = HashMap::with_capacity(v_len);
    for (i, t) in vocab.iter().enumerate() {
        term_to_id.insert(t.clone(), i as u32);
    }

    // Pass 2: byte-capped streaming -> bounded per-row co-occurrence counts + global pc1 sample.
    const ROW_PRUNE_AT: usize = 512;
    const ROW_KEEP: usize = 256;
    let mut rows: Vec<HashMap<u32, f32>> = vec![HashMap::new(); v_len];
    let mut pc1_res = Pc1SampleReservoir::new(MAX_PC1_SAMPLE_DOCS, cfg.seed);
    {
        let f = File::open(path)?;
        let mut br = BufReader::with_capacity(2 << 20, f);
        let mut line = String::new();
        let mut batch: Vec<String> = Vec::with_capacity(MAX_BATCH_DOCS);
        let tmap_ref = &term_to_id;
        let bbp_ref = &body_bp;
        loop {
            batch.clear();
            let mut batch_bytes = 0usize;
            while batch.len() < MAX_BATCH_DOCS && batch_bytes < MAX_BATCH_BYTES {
                line.clear();
                let n = br.read_line(&mut line)?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    batch_bytes += trimmed.len();
                    batch.push(trimmed.to_owned());
                }
            }
            if batch.is_empty() {
                break;
            }
            let parse_vids = |ln: &String| -> Result<Vec<Vec<u32>>> {
                let tr = crate::ingest::parse_jsonl_trace_pub(ln)?;
                let steps = extract_clean_steps_with_body_bp(&tr, bp, bbp_ref);
                let mut out = Vec::with_capacity(steps.len());
                for s in steps {
                    let mut vids = Vec::with_capacity(s.len());
                    for t in s {
                        if let Some(&vid) = tmap_ref.get(&t) {
                            vids.push(vid);
                        }
                    }
                    if !vids.is_empty() {
                        out.push(vids);
                    }
                }
                Ok(out)
            };
            let docs_vids: Vec<Result<Vec<Vec<u32>>>> = {
                #[cfg(feature = "parallel")]
                {
                    if use_parallel {
                        batch.par_iter().map(parse_vids).collect()
                    } else {
                        batch.iter().map(parse_vids).collect()
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    batch.iter().map(parse_vids).collect()
                }
            };

            let mut doc_tf: HashMap<u32, u32> = HashMap::with_capacity(512);
            for item in docs_vids {
                let steps_vids = item?;
                doc_tf.clear();
                for step_vids in &steps_vids {
                    let slen = step_vids.len();
                    for i in 0..slen {
                        let u = step_vids[i];
                        *doc_tf.entry(u).or_insert(0) += 1;
                        let end = (i + 1 + cfg.window).min(slen);
                        for j in (i + 1)..end {
                            let v = step_vids[j];
                            if u == v {
                                continue;
                            }
                            let w = 1.0f32 / ((j - i) as f32);
                            *rows[u as usize].entry(v).or_insert(0.0) += w;
                            *rows[v as usize].entry(u).or_insert(0.0) += w;
                        }
                    }
                }
                if !doc_tf.is_empty() {
                    let mut top_d: Vec<(u32, f32)> = doc_tf
                        .iter()
                        .map(|(&vid, &tf)| (vid, (1.0 + (tf as f32).ln()) * vocab_idf[vid as usize]))
                        .collect();
                    top_d.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    top_d.truncate(32);
                    if cfg.doc_cooc_weight > 0.0 && top_d.len() >= 2 {
                        let dw = cfg.doc_cooc_weight;
                        for i in 0..top_d.len() {
                            let u = top_d[i].0;
                            for j in (i + 1)..top_d.len() {
                                let v = top_d[j].0;
                                *rows[u as usize].entry(v).or_insert(0.0) += dw;
                                *rows[v as usize].entry(u).or_insert(0.0) += dw;
                            }
                        }
                    }
                    pc1_res.push(top_d);
                }
                for (&vid, _) in &doc_tf {
                    let r = &mut rows[vid as usize];
                    if r.len() > ROW_PRUNE_AT {
                        let mut pairs: Vec<(u32, f32)> = r.drain().collect();
                        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        pairs.truncate(ROW_KEEP);
                        for (k, val) in pairs {
                            r.insert(k, val);
                        }
                    }
                }
            }
        }
    }

    Ok(finish_assoc_from_rows(
        rows,
        vocab,
        vocab_df,
        total_docs,
        keyfield_stats,
        pc1_res,
        df_prune_max_error,
        cfg,
        use_parallel,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish_assoc_from_rows(
    rows: Vec<HashMap<u32, f32>>,
    vocab: Vec<String>,
    vocab_df: Vec<u32>,
    total_docs: u32,
    keyfield_stats: KeyfieldCorpusStats,
    pc1_res: Pc1SampleReservoir,
    df_prune_max_error: u32,
    cfg: AssocBuildConfig,
    use_parallel: bool,
) -> AssocModel {
    let v_len = vocab.len();
    // Determinism: sort every co-occurrence row by column ID BEFORE summing so HashMap
    // iteration order never enters any floating-point sum.
    let sorted_rows: Vec<Vec<(u32, f32)>> = rows
        .into_iter()
        .map(|r| {
            let mut v: Vec<(u32, f32)> = r.into_iter().collect();
            v.sort_unstable_by_key(|x| x.0);
            v
        })
        .collect();

    let mut row_sums = vec![0.0f64; v_len];
    for (u, r) in sorted_rows.iter().enumerate() {
        let mut s = 0.0f64;
        for &(_, w) in r {
            s += w as f64;
        }
        row_sums[u] = s;
    }
    let alpha = cfg.context_alpha as f64;
    let row_pow: Vec<f64> = row_sums
        .iter()
        .map(|&s| if s > 0.0 { s.powf(alpha) } else { 0.0 })
        .collect();
    let total_alpha: f64 = row_pow.iter().sum();
    let log_shift = (cfg.shift_k.max(1e-6) as f64).ln();

    const K_PPMI: usize = 64;
    let mut ppmi_asym: Vec<Vec<(u32, f32)>> = vec![Vec::new(); v_len];
    for (u, r) in sorted_rows.into_iter().enumerate() {
        let cu = row_sums[u];
        if cu <= 0.0 || total_alpha <= 0.0 {
            continue;
        }
        let mut entries: Vec<(u32, f32)> = Vec::new();
        for (v, c_uv) in r {
            if c_uv < 1.5 {
                continue;
            }
            let cv_a = row_pow[v as usize];
            if cv_a <= 0.0 {
                continue;
            }
            let pmi = ((c_uv as f64) * total_alpha / (cu * cv_a)).ln() - log_shift;
            if pmi > 0.0 {
                entries.push((v, pmi as f32));
            }
        }
        entries.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entries.truncate(K_PPMI);
        ppmi_asym[u] = entries;
    }

    let mut sym_maps: Vec<HashMap<u32, f32>> = vec![HashMap::new(); v_len];
    for (u, entries) in ppmi_asym.into_iter().enumerate() {
        for (v, val) in entries {
            *sym_maps[u].entry(v).or_insert(0.0) += 0.5 * val;
            *sym_maps[v as usize].entry(u as u32).or_insert(0.0) += 0.5 * val;
        }
    }
    let m_sym: Vec<Vec<(u32, f32)>> = sym_maps
        .into_iter()
        .map(|m| {
            let mut v: Vec<(u32, f32)> = m.into_iter().collect();
            v.sort_unstable_by_key(|x| x.0);
            v
        })
        .collect();

    let eff_dim = cfg.dim.min(v_len);
    let dense = match cfg.method {
        AssocMethod::RandomIndexing => compute_random_indexing(&m_sym, eff_dim, cfg.seed, use_parallel),
        AssocMethod::TruncatedSvd => compute_truncated_svd(&m_sym, eff_dim, cfg.seed, use_parallel),
    };

    // All-but-the-Top (Mu & Viswanath) isotropy postprocessing on unit term vectors:
    // center by the corpus mean vector and project out the top `ASSOC_ABTT_TOP_PCS`
    // principal components so dominant frequency/template axes do not distort cosines.
    let mut post_rows: Vec<Vec<f32>> = Vec::with_capacity(v_len);
    let mut nonzero_cnt = 0usize;
    let mut mean = vec![0.0f64; eff_dim];
    for i in 0..v_len {
        let mut row = dense[i * eff_dim..(i + 1) * eff_dim].to_vec();
        if l2_normalize_slice(&mut row) > 1e-12 {
            nonzero_cnt += 1;
            for c in 0..eff_dim {
                mean[c] += row[c] as f64;
            }
            post_rows.push(row);
        } else {
            post_rows.push(Vec::new());
        }
    }
    if ASSOC_ABTT_TOP_PCS > 0
        && matches!(cfg.method, AssocMethod::TruncatedSvd)
        && eff_dim >= ASSOC_ABTT_MIN_DIM
        && nonzero_cnt >= ASSOC_ABTT_MIN_VOCAB
        && eff_dim > ASSOC_ABTT_TOP_PCS
    {
        let inv_n = 1.0 / (nonzero_cnt as f64);
        for m in &mut mean {
            *m *= inv_n;
        }
        for row in &mut post_rows {
            if !row.is_empty() {
                for c in 0..eff_dim {
                    row[c] -= mean[c] as f32;
                }
            }
        }
        let mut cov = vec![0.0f64; eff_dim * eff_dim];
        for row in &post_rows {
            if row.is_empty() {
                continue;
            }
            for r in 0..eff_dim {
                let xr = row[r] as f64;
                let base = r * eff_dim;
                for c in r..eff_dim {
                    cov[base + c] += xr * (row[c] as f64);
                }
            }
        }
        for r in 0..eff_dim {
            for c in (r + 1)..eff_dim {
                cov[c * eff_dim + r] = cov[r * eff_dim + c];
            }
        }
        let (evals, evecs) = jacobi_symmetric_eigen(cov, eff_dim);
        let mut order: Vec<usize> = (0..eff_dim).collect();
        order.sort_unstable_by(|&a, &b| evals[b].total_cmp(&evals[a]).then_with(|| a.cmp(&b)));
        let top_d = ASSOC_ABTT_TOP_PCS.min(eff_dim - 1);
        let mut pcs: Vec<Vec<f32>> = Vec::with_capacity(top_d);
        for &ei in order.iter().take(top_d) {
            let mut pc = vec![0.0f32; eff_dim];
            for r in 0..eff_dim {
                pc[r] = evecs[r * eff_dim + ei] as f32;
            }
            if l2_normalize_slice(&mut pc) > 1e-12 {
                pcs.push(pc);
            }
        }
        for row in &mut post_rows {
            if row.is_empty() {
                continue;
            }
            for pc in &pcs {
                let mut dot = 0.0f32;
                for c in 0..eff_dim {
                    dot += row[c] * pc[c];
                }
                for c in 0..eff_dim {
                    row[c] -= dot * pc[c];
                }
            }
        }
    }

    let mut vecs_i8 = vec![0i8; v_len * eff_dim];
    let mut scales = vec![0.0f32; v_len];
    for (i, mut row) in post_rows.into_iter().enumerate() {
        if !row.is_empty() && l2_normalize_slice(&mut row) > 1e-12 {
            let sc = quantize_i8(&row, &mut vecs_i8[i * eff_dim..(i + 1) * eff_dim]);
            scales[i] = sc;
        }
    }

    // Compute global SIF first principal component over the corpus reservoir (exact length eff_dim).
    let pc1 = pc1_res.compute_global_pc1(&vecs_i8, &scales, eff_dim);

    AssocModel::from_parts(
        eff_dim,
        total_docs,
        pc1,
        keyfield_stats,
        vocab,
        vocab_df,
        vecs_i8,
        scales,
        df_prune_max_error,
    )
}

/// Build an [`AssocModel`] from an in-memory slice of [`Trace`] values (including global `pc1`
/// and corpus-derived keyfield statistics).
pub fn build_assoc_from_traces(
    traces: &[Trace],
    bp: &BoilerplateTable,
    cfg: AssocBuildConfig,
) -> AssocModel {
    let mut total_paths = 0u64;
    let mut path_seg_counter = BoundedCounter::new_u64(100_000);
    let mut cmd_df_counter = BoundedCounter::new_u32(50_000);
    let mut tool_df_counter = BoundedCounter::new_u32(50_000);
    for tr in traces {
        let obs = collect_doc_keyfield_stats(tr);
        total_paths = total_paths.saturating_add(obs.path_count as u64);
        for (seg, cnt) in obs.path_seg_counts {
            path_seg_counter.add(seg, cnt as u64);
        }
        for c in obs.cmds {
            cmd_df_counter.inc(c);
        }
        for t in obs.tools {
            tool_df_counter.inc(t);
        }
    }
    let keyfield_stats = finalize_keyfield_stats(
        traces.len() as u32,
        total_paths,
        path_seg_counter.as_map(),
        cmd_df_counter.as_map(),
        tool_df_counter.as_map(),
    );
    let doc_steps: Vec<Vec<Vec<String>>> = traces
        .iter()
        .map(|tr| extract_clean_steps_for_assoc(tr, bp))
        .collect();
    build_assoc_from_doc_steps_impl(&doc_steps, keyfield_stats, cfg, cfg!(feature = "parallel"))
}

/// Build an [`AssocModel`] by streaming a JSONL reader once with an existing [`BoilerplateTable`].
pub fn build_assoc_from_reader<R: Read>(
    reader: R,
    bp: &BoilerplateTable,
    cfg: AssocBuildConfig,
) -> Result<AssocModel> {
    let mut br = BufReader::with_capacity(2 << 20, reader);
    let mut line = String::new();
    let mut traces: Vec<Trace> = Vec::new();
    loop {
        line.clear();
        let n = br.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        traces.push(crate::ingest::parse_jsonl_trace_pub(trimmed)?);
    }
    Ok(build_assoc_from_traces(&traces, bp, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppmi_svd_and_ri_recover_paraphrase_neighbors_deterministically() {
        let mut docs: Vec<Vec<Vec<String>>> = Vec::new();
        for _ in 0..8 {
            docs.push(vec![
                vec!["memory", "spike", "during", "shard", "ingest", "buffer", "grok"]
                    .into_iter().map(String::from).collect(),
            ]);
            docs.push(vec![
                vec!["peak", "rss", "mib", "during", "shard", "ingest", "buffer", "grok"]
                    .into_iter().map(String::from).collect(),
            ]);
            docs.push(vec![
                vec!["oauth", "login", "pkce", "token", "refresh", "gateway"]
                    .into_iter().map(String::from).collect(),
            ]);
            docs.push(vec![
                vec!["jwt", "auth", "pkce", "token", "refresh", "gateway"]
                    .into_iter().map(String::from).collect(),
            ]);
        }

        for (method, dim) in [(AssocMethod::TruncatedSvd, 2), (AssocMethod::RandomIndexing, 32)] {
            let cfg = AssocBuildConfig {
                dim,
                max_vocab: 256,
                window: 6,
                min_df: 2,
                max_df_pct: 90,
                shift_k: 1.0,
                context_alpha: 0.75,
                doc_cooc_weight: 0.25,
                method,
                seed: 12345,
                max_df_map_entries: DEFAULT_DF_MAP_MAX_ENTRIES,
            };
            let m1 = build_assoc_from_doc_steps(&docs, cfg);
            let m2 = build_assoc_from_doc_steps(&docs, cfg);
            let b1 = m1.to_bytes().unwrap();
            let b2 = m2.to_bytes().unwrap();
            assert_eq!(b1, b2, "assoc model must be byte-identical for same seed");
            let dec = AssocModel::from_bytes(&b1).unwrap();
            assert_eq!(dec.vocab, m1.vocab);
            assert_eq!(dec.vecs_i8, m1.vecs_i8);
            assert_eq!(dec.pc1.len(), dec.dim);
            assert_eq!(dec.pc1, m1.pc1);

            // Validate pc1 length check rejects mismatched slices.
            assert!(dec.validate_pc1(&dec.pc1).is_ok());
            assert!(dec.validate_pc1(&vec![0.0f32; dec.dim + 1]).is_err());
            assert!(dec.embed_weighted([("memory", 1.0)].into_iter(), Some(&[0.0; 100])).is_err());

            let exp = dec.expand_query(&[("memory", 2.0), ("spike", 2.0)], 6, 0.1, 0.7);
            let names: Vec<&str> = exp.iter().map(|x| x.0.as_str()).collect();
            assert!(
                names.contains(&"rss") || names.contains(&"mib"),
                "method={method:?} expected rss/mib in expansion for memory+spike, got {names:?}"
            );
            assert!(
                !names.contains(&"oauth") && !names.contains(&"jwt"),
                "method={method:?} leaked unrelated auth terms into memory expansion: {names:?}"
            );
        }
    }

    #[test]
    fn assoc_parallel_and_serial_are_byte_identical() {
        let mut docs: Vec<Vec<Vec<String>>> = Vec::new();
        for i in 0..48 {
            let group = i % 4;
            let mut toks: Vec<String> = match group {
                0 => vec!["memory", "rss", "heap", "shard", "buffer", "stripe", "ingest"],
                1 => vec!["oauth", "jwt", "pkce", "token", "refresh", "cookie", "session"],
                2 => vec!["sqlite", "fts", "bm25", "posting", "varint", "delta", "index"],
                _ => vec!["worker", "cloudflare", "bucket", "range", "etag", "cipher", "seal"],
            }
            .into_iter()
            .map(String::from)
            .collect();
            toks.push(format!("shared_{}", i % 6));
            docs.push(vec![toks]);
        }

        for method in [AssocMethod::TruncatedSvd, AssocMethod::RandomIndexing] {
            let cfg = AssocBuildConfig {
                dim: 16,
                max_vocab: 256,
                window: 8,
                min_df: 2,
                max_df_pct: 90,
                shift_k: 1.0,
                context_alpha: 0.75,
                doc_cooc_weight: 0.35,
                method,
                seed: 0x1463_0005,
                max_df_map_entries: DEFAULT_DF_MAP_MAX_ENTRIES,
            };
            let m_par = build_assoc_from_doc_steps_impl(&docs, KeyfieldCorpusStats::default(), cfg, true);
            let m_ser = build_assoc_from_doc_steps_impl(&docs, KeyfieldCorpusStats::default(), cfg, false);
            assert_eq!(
                m_par.to_bytes().unwrap(),
                m_ser.to_bytes().unwrap(),
                "parallel and serial {method:?} assoc.bin must be byte-identical"
            );
        }
    }

    #[test]
    fn abtt_and_sublinear_svd_preserve_cluster_separation_and_isotropy() {
        let mut docs: Vec<Vec<Vec<String>>> = Vec::new();
        for i in 0..64 {
            let group = i % 4;
            let mut toks: Vec<String> = match group {
                0 => vec!["memory", "rss", "heap", "allocator", "slab", "oom", "gc"],
                1 => vec!["oauth", "jwt", "pkce", "token", "refresh", "cookie", "login"],
                2 => vec!["sqlite", "fts", "bm25", "posting", "varint", "delta", "wal"],
                _ => vec!["stripe", "invoice", "billing", "webhook", "payout", "refund", "plan"],
            }
            .into_iter()
            .map(String::from)
            .collect();
            // Inject shared corpus-wide template words that appear across clusters.
            toks.push("workspace".to_string());
            toks.push("status".to_string());
            toks.push(format!("tag_{}", i % 8));
            docs.push(vec![toks]);
        }
        let cfg = AssocBuildConfig {
            dim: 16,
            max_vocab: 256,
            window: 8,
            min_df: 2,
            max_df_pct: 95,
            shift_k: 1.0,
            context_alpha: 0.75,
            doc_cooc_weight: 0.35,
            method: AssocMethod::TruncatedSvd,
            seed: 0x1463_0021,
            max_df_map_entries: DEFAULT_DF_MAP_MAX_ENTRIES,
        };
        let model = build_assoc_from_doc_steps(&docs, cfg);
        let exp = model.expand_query(&[("memory", 1.5), ("rss", 1.5)], 5, 0.1, 0.7);
        let names: Vec<&str> = exp.iter().map(|x| x.0.as_str()).collect();
        assert!(
            names.iter().any(|&w| matches!(w, "heap" | "allocator" | "slab" | "oom" | "gc")),
            "expected memory-cluster neighbor under ABTT+p=0.25, got {names:?}"
        );
        assert!(
            !names.iter().any(|&w| matches!(w, "stripe" | "invoice" | "oauth" | "jwt")),
            "unrelated cluster leaked into memory expansion: {names:?}"
        );
        // Verify mean vector norm of postprocessed unit vectors is well-centered (< 0.35).
        let mut mean = vec![0.0f32; model.dim];
        let mut cnt = 0usize;
        for vid in 0..model.vocab.len() {
            let (v, sc) = model.term_vec_i8(vid);
            if sc > 0.0 {
                cnt += 1;
                for c in 0..model.dim {
                    mean[c] += (v[c] as f32) * sc;
                }
            }
        }
        let mean_norm = mean.iter().map(|&x| (x / cnt.max(1) as f32).powi(2)).sum::<f32>().sqrt();
        assert!(mean_norm < 0.35, "ABTT term vectors should be well-centered, mean_norm={mean_norm}");
    }

    #[test]
    fn bounded_df_map_respects_cap_and_error_bound() {
        let cap = 128usize;
        let mut bc = BoundedCounter::new_u32(cap);
        let mut exact: HashMap<String, u32> = HashMap::new();

        // Insert 20 heavy hitters (df=50 each) and 2,000 unique singletons.
        for h in 0..20 {
            for _ in 0..50 {
                let k = format!("heavy_{h:02}");
                bc.inc(k.clone());
                *exact.entry(k).or_insert(0) += 1;
            }
        }
        for s in 0..2000 {
            let k = format!("singleton_{s:05}");
            bc.inc(k.clone());
            *exact.entry(k).or_insert(0) += 1;
            assert!(bc.as_map().len() <= cap, "df map exceeded cap {cap}");
        }

        let max_err = bc.max_error();
        let total_insertions = 20 * 50 + 2000;
        assert!(
            (max_err as usize) <= total_insertions / (cap / 2),
            "max_error={max_err} exceeded theoretical bound"
        );
        let est = bc.into_map();
        for (k, &true_df) in &exact {
            let est_df = est.get(k).copied().unwrap_or(0);
            assert!(est_df <= true_df, "est_df={est_df} > true_df={true_df} for {k}");
            assert!(
                true_df - est_df <= max_err,
                "true_df-est_df={} > max_error={max_err} for {k}",
                true_df - est_df
            );
        }
        // Every heavy hitter (df=50) must survive with accurate estimate.
        for h in 0..20 {
            let k = format!("heavy_{h:02}");
            assert!(est.get(&k).copied().unwrap_or(0) > 0, "heavy hitter {k} dropped");
        }
    }
}

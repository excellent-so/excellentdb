// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::assoc::{decode_sem_vectors, AssocModel, ASSOC_FILE, SEM_VECS_FILE};
use crate::blob::{ArcBlob, Blob, BlobStats, LocalBlob, PrefixedBlob, ReadRange, ReadReq};
use crate::global::{GlobalIds, GlobalStore};
use crate::global_vec::{cold_search_global_vec_ivf, GlobalVecIndex, GLOBAL_VEC_IVF_FILE};
use crate::ingest::BoilerplateTable;
use crate::ivf::{
    choose_dense_nprobe, decode_dense_ivf_full, search_dense_ivf_clusters,
    select_dense_probe_clusters, DenseIvfCluster, DenseIvfIndex, DEFAULT_FASTSCAN_TOP_M,
};
use crate::passage::{
    compute_bigram_weights, compute_passage_term_weights_with_groups, decode_passage_index,
    extract_query_bigrams, extract_query_fps, rank_hierarchical_passages,
    resolve_passage_step_span_from_steps_with_bp, score_passage_votes_and_bigrams,
    LocalPassageCand, PassageCitation, PassageHit, PassageIndex, GROUP_FLAG_CARD, PASSAGES_FILE,
};
use crate::bloom::BloomFilter;
use crate::error::{Error, Result};
use crate::format::{
    decode_docs_idx, decode_meta, decode_routing, decode_tombstones, decode_trigrams,
    decode_vector_block, decode_vectors, decode_vectors_dir, decode_vectors_v12_header,
    decode_vectors_version, find_dict_block, find_vector_block, is_legacy_flat_vectors_v12,
    lookup_terms_in_block, ColdTermEntry, RoutingData, TombstoneSet, VectorsData, BLOOM_FILE,
    BOILERPLATE_FILE, DENSE_IVF_FILE, DICT_FILE, DOCS_FILE, DOCS_IDX_FILE, FORMAT_VERSION_V11,
    MANIFEST_FILE, META_FILE, POSTINGS_FILE, ROUTING_FILE, TOMBSTONES_FILE, TRIGRAMS_FILE,
    VEC_V12_DIR_ENTRY_LEN, VEC_V12_HEADER_LEN, VEC_V12_PREFIX_READ_BYTES, VECTORS_FILE,
};
use crate::query::{
    compile_query_word_masks, cosine_top_k, embed_query, embed_query_sparse_nz_meta,
    embed_sem_query, eval_vec_chunk_soa_nz_with_meta, eval_vec_t8_batch_nz,
    fuse_lexical_and_dense_hits, fuse_multi_query_hits, hybrid_fuse_adaptive_with_bigrams,
    query_needle_strength, query_oov_fraction, reconstruct_doc_prefixed, rrf_fuse_weighted,
    score_bm25_postings_with_avg_dl, score_passage_maxp_with_avg_dl, score_sem_vecs,
    DenseFusionOptions, Hit, Mode, MultiQueryOptions, NzBothEntry, NzEntry, Query, Store,
    StoreStats, VecCand, VecChunkBatch, VecT8Entry, BM25_K3, COARSE_TOP_M,
    HYBRID_NEEDLE_GATE_MIN, HYBRID_RRF_K, SEM_PREFILTER_TOP_K, SEM_PREFILTER_VECS_THRESHOLD,
    SEM_VEC_RRF_WEIGHT,
};
#[cfg(feature = "seal")]
use crate::seal::{SealedBlob, StoreKey};
use crate::text::{idf, tokenize, TRIGRAM_SLOTS, VEC_DIM};

/// Metadata for a single immutable shard inside a sharded trace store.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardEntry {
    pub name: String,
    pub docs: u32,
    pub total_weighted_dl: u64,
    pub avg_weighted_doc_len: f32,
    pub store_bytes: u64,
    pub input_bytes: u64,
    pub dict_blocks: usize,
    pub unique_terms: usize,
    pub bloom_bytes: u64,
}

/// Top-level `DIR/manifest.json` describing a sharded trace store.
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub format_version: u32,
    pub codec: String,
    pub shard_bytes_target: u64,
    pub total_docs: u32,
    pub total_weighted_dl: u64,
    pub avg_weighted_doc_len: f32,
    pub total_user_dl: u64,
    pub user_docs: u32,
    pub avg_user_doc_len: f32,
    pub total_key_dl: u64,
    pub key_docs: u32,
    pub avg_key_doc_len: f32,
    pub total_store_bytes: u64,
    pub total_input_bytes: u64,
    pub has_routing: bool,
    pub has_assoc: bool,
    pub has_passages: bool,
    pub shards: Vec<ShardEntry>,
}

impl Manifest {
    pub fn to_json_pretty(&self) -> Result<String> {
        let shards_val: Vec<serde_json::Value> = self
            .shards
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "docs": s.docs,
                    "total_weighted_dl": s.total_weighted_dl,
                    "avg_weighted_doc_len": s.avg_weighted_doc_len,
                    "store_bytes": s.store_bytes,
                    "input_bytes": s.input_bytes,
                    "dict_blocks": s.dict_blocks,
                    "unique_terms": s.unique_terms,
                    "bloom_bytes": s.bloom_bytes,
                })
            })
            .collect();
        let val = serde_json::json!({
            "format_version": self.format_version,
            "codec": self.codec,
            "shard_bytes_target": self.shard_bytes_target,
            "total_docs": self.total_docs,
            "total_weighted_dl": self.total_weighted_dl,
            "avg_weighted_doc_len": self.avg_weighted_doc_len,
            "total_user_dl": self.total_user_dl,
            "user_docs": self.user_docs,
            "avg_user_doc_len": self.avg_user_doc_len,
            "total_key_dl": self.total_key_dl,
            "key_docs": self.key_docs,
            "avg_key_doc_len": self.avg_key_doc_len,
            "total_store_bytes": self.total_store_bytes,
            "total_input_bytes": self.total_input_bytes,
            "has_routing": self.has_routing,
            "has_assoc": self.has_assoc,
            "has_passages": self.has_passages,
            "shards": shards_val,
        });
        Ok(serde_json::to_string_pretty(&val)?)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)?;
        let get_u64 = |obj: &serde_json::Value, key: &str| -> Result<u64> {
            obj.get(key)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| Error::Format(format!("manifest missing integer field `{key}`")))
        };
        let get_f32 = |obj: &serde_json::Value, key: &str| -> Result<f32> {
            obj.get(key)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| Error::Format(format!("manifest missing float field `{key}`")))
        };

        let format_version = get_u64(&v, "format_version")? as u32;
        if format_version != 1 {
            return Err(Error::Format(format!(
                "unsupported manifest format_version {format_version}"
            )));
        }
        let codec = v
            .get("codec")
            .and_then(|x| x.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let shard_bytes_target = get_u64(&v, "shard_bytes_target")?;
        let total_docs = get_u64(&v, "total_docs")? as u32;
        let total_weighted_dl = get_u64(&v, "total_weighted_dl")?;
        let avg_weighted_doc_len = get_f32(&v, "avg_weighted_doc_len")?;
        let total_user_dl = v.get("total_user_dl").and_then(|x| x.as_u64()).unwrap_or(0);
        let user_docs = v.get("user_docs").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let avg_user_doc_len = v
            .get("avg_user_doc_len")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(1.0);
        let total_key_dl = v.get("total_key_dl").and_then(|x| x.as_u64()).unwrap_or(0);
        let key_docs = v.get("key_docs").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let avg_key_doc_len = v
            .get("avg_key_doc_len")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32)
            .unwrap_or(1.0);
        let total_store_bytes = get_u64(&v, "total_store_bytes")?;
        let total_input_bytes = v
            .get("total_input_bytes")
            .and_then(|x| x.as_u64())
            .unwrap_or(0);
        let has_routing = v
            .get("has_routing")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let has_assoc = v
            .get("has_assoc")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let has_passages = v
            .get("has_passages")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let shards_arr = v
            .get("shards")
            .and_then(|x| x.as_array())
            .ok_or_else(|| Error::Format("manifest missing `shards` array".into()))?;

        let mut shards = Vec::with_capacity(shards_arr.len());
        for s in shards_arr {
            let name = s
                .get("name")
                .and_then(|x| x.as_str())
                .ok_or_else(|| Error::Format("manifest shard missing `name`".into()))?
                .to_owned();
            shards.push(ShardEntry {
                name,
                docs: get_u64(s, "docs")? as u32,
                total_weighted_dl: get_u64(s, "total_weighted_dl")?,
                avg_weighted_doc_len: get_f32(s, "avg_weighted_doc_len")?,
                store_bytes: get_u64(s, "store_bytes")?,
                input_bytes: s.get("input_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
                dict_blocks: s.get("dict_blocks").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                unique_terms: s.get("unique_terms").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                bloom_bytes: s.get("bloom_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
            });
        }
        Ok(Self {
            format_version,
            codec,
            shard_bytes_target,
            total_docs,
            total_weighted_dl,
            avg_weighted_doc_len,
            total_user_dl,
            user_docs,
            avg_user_doc_len,
            total_key_dl,
            key_docs,
            avg_key_doc_len,
            total_store_bytes,
            total_input_bytes,
            has_routing,
            has_assoc,
            has_passages,
            shards,
        })
    }
}

/// Summary statistics returned by [`MultiStore::stats`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStoreStats {
    pub is_sharded: bool,
    pub total_docs: u32,
    pub avg_weighted_doc_len: f32,
    pub total_bytes: u64,
    pub root_bytes: u64,
    pub shards: Vec<(String, StoreStats)>,
}

/// Per-query Bloom filter pruning diagnostics for a sharded store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BloomSkipDiag {
    pub total_shards: usize,
    pub bloom_skipped_shards: usize,
    pub total_term_probes: usize,
    pub bloom_skipped_probes: usize,
}

/// Unified handle over either a sharded trace store (`manifest.json` + `shard-XXXX/`)
/// or a plain single-segment store (`meta.bin`), backed by any [`Blob`] implementation
/// (`LocalBlob`, `SealedBlob<B>`, `HttpBlob`, etc.).
///
/// # Format 9 + Format 10 mixed stores
/// A sharded store containing both legacy format-9 shards (`has_user_field == false`, body-only
/// BM25) and format-10 shards (`has_user_field == true`, 2-field Robertson BM25F) is
/// **read-compatible** (every shard opens, retrieves, and searches without error, with exact
/// warm/cold parity), **but not rank-comparable** across v9 and v10 shards because the two
/// formats score different term-frequency models. Readers emit a warning to `stderr` when a
/// mixed-version store is detected; re-ingest v9 shards to format 10 for consistent cross-shard
/// ranking.
/// Default candidate trace budget for global-index-routed coarse-to-fine vector search.
/// Keeps Stage-2 chunk vector scoring strictly `O(1)` (`~96 * 8 = ~768` chunks) independent of
/// corpus size and shard count at 1.14M traces.
const GLOBAL_VEC_CAND_DOCS: usize = 96;
/// Hard per-query posting-block cap for Stage-1 global vector candidate routing (`128 * 128 = 16,384`
/// postings max), guaranteeing `< 1 ms` Stage-1 latency even at 1.14M traces.
const GLOBAL_VEC_MAX_BLOCKS: usize = 128;
/// Above this corpus size, never fall back from global-routed warm VEC to loading all shards'
/// `dict.bin` + `vec_bits_pn` bitplanes (~6.8 GB / ~145 ms cliff at 1.14M traces).
const GLOBAL_VEC_FALLBACK_BITPLANE_MAX_DOCS: u32 = 65_536;
/// Default maximum number of shard `vectors.bin` files fetched by a bounded cold vector query.
pub const DEFAULT_COLD_VEC_MAX_SHARDS: usize = 8;

/// Resolve the cold vector shard cap from `TSP_COLD_VEC_MAX_SHARDS` (clamped `1..=64`).
pub fn default_cold_vec_max_shards() -> usize {
    if let Ok(s) = std::env::var("TSP_COLD_VEC_MAX_SHARDS") {
        if let Ok(v) = s.trim().parse::<usize>() {
            return v.clamp(1, 64);
        }
    }
    DEFAULT_COLD_VEC_MAX_SHARDS
}

/// Returns `true` when cold vector search uses `TSPV` v12 block range reads.
/// Controlled by `TSP_COLD_VEC_BLOCKED=0|1` (defaults to `true`).
pub fn default_cold_vec_blocked() -> bool {
    if let Ok(s) = std::env::var("TSP_COLD_VEC_BLOCKED") {
        let t = s.trim();
        if t == "0" || t.eq_ignore_ascii_case("false") {
            return false;
        }
    }
    true
}

struct GlobalVecScratch {
    cand_gdocs: Vec<u32>,
    term_buf: Vec<u8>,
    terms: Vec<(u32, u32, u32, u32)>,
    vec_f32: Box<[f32; VEC_DIM]>,
    tri_contribs: Vec<(usize, f32)>,
    nz_both: Vec<NzBothEntry>,
    nz_lo: Vec<NzEntry>,
    nz_hi: Vec<NzEntry>,
    cand_locs: Vec<(usize, u32)>,
    chunks: VecChunkBatch,
    t8_entries: Vec<VecT8Entry>,
    cand_cis: Vec<u32>,
    cands: Vec<VecCand>,
    best_per_cand: Vec<f32>,
    scored: Vec<((usize, u32), f32)>,
}

impl GlobalVecScratch {
    fn new() -> Self {
        Self {
            cand_gdocs: Vec::with_capacity(GLOBAL_VEC_CAND_DOCS),
            term_buf: Vec::with_capacity(256),
            terms: Vec::with_capacity(32),
            vec_f32: Box::new([0.0f32; VEC_DIM]),
            tri_contribs: Vec::with_capacity(64),
            nz_both: Vec::with_capacity(32),
            nz_lo: Vec::with_capacity(128),
            nz_hi: Vec::with_capacity(128),
            cand_locs: Vec::with_capacity(GLOBAL_VEC_CAND_DOCS),
            chunks: VecChunkBatch::with_capacity(GLOBAL_VEC_CAND_DOCS * 8),
            t8_entries: Vec::with_capacity(128),
            cand_cis: Vec::new(),
            cands: Vec::with_capacity(GLOBAL_VEC_CAND_DOCS * 8),
            best_per_cand: Vec::with_capacity(GLOBAL_VEC_CAND_DOCS),
            scored: Vec::with_capacity(GLOBAL_VEC_CAND_DOCS),
        }
    }
}

thread_local! {
    static GLOBAL_VEC_SCRATCH: RefCell<GlobalVecScratch> =
        RefCell::new(GlobalVecScratch::new());
}

pub struct MultiStore<B: Blob = LocalBlob> {
    blob: Arc<B>,
    manifest: Option<Manifest>,
    shards: Vec<Store<PrefixedBlob<B>>>,
    shard_doc_bases: Vec<u32>,
    blooms: Vec<BloomFilter>,
    mixed_format_versions: bool,
    trigram_guard: Mutex<()>,
    global_trigram_idf: OnceLock<Vec<f32>>,
    assoc: OnceLock<Option<AssocModel>>,
    global: OnceLock<Option<GlobalStore<ArcBlob<B>>>>,
    global_vec: OnceLock<Option<GlobalVecIndex>>,
    raw_vecs_loaded: AtomicBool,
    boilerplate: OnceLock<Option<BoilerplateTable>>,
    dense_ivf: OnceLock<Option<DenseIvfIndex>>,
    root_tombstones_loaded: AtomicBool,
    has_root_tombstones: AtomicBool,
    root_tombstones: RwLock<Option<Arc<TombstoneSet>>>,
    tombstones_checked: AtomicBool,
    any_tombstones: AtomicBool,
}

impl MultiStore<LocalBlob> {
    /// Open either a sharded store directory (`manifest.json`) or a plain single-segment store.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_blob(LocalBlob::open(path))
    }
}

#[cfg(feature = "seal")]
impl MultiStore<SealedBlob<LocalBlob>> {
    /// Open a client-side encrypted (`TSB1`) local store directory (sharded or single-segment).
    pub fn open_sealed(path: impl AsRef<Path>, key: StoreKey) -> Result<Self> {
        Self::open_sealed_blob(LocalBlob::open(path), key)
    }
}

#[cfg(feature = "seal")]
impl<B: Blob> MultiStore<SealedBlob<B>> {
    /// Open a client-side encrypted (`TSB1`) store over any underlying [`Blob`] backend.
    pub fn open_sealed_blob(blob: B, key: StoreKey) -> Result<Self> {
        Self::open_blob(SealedBlob::new(blob, key))
    }
}

impl<B: Blob> MultiStore<B> {
    /// Open either a sharded store or a single-segment store backed by any [`Blob`].
    pub fn open_blob(blob: B) -> Result<Self> {
        let root = Arc::new(blob);
        let manifest_opt = match root.sharded_hint() {
            Some(false) => None,
            Some(true) => {
                let bytes = root.read_all(MANIFEST_FILE)?;
                Some(Manifest::from_json_bytes(&bytes)?)
            }
            None => match root.read_all(MANIFEST_FILE) {
                Ok(bytes) => Some(Manifest::from_json_bytes(&bytes)?),
                Err(Error::NotFound(_)) => None,
                Err(e) => return Err(e),
            },
        };

        let Some(manifest) = manifest_opt else {
            let single = Store::open_blob(PrefixedBlob::new(Arc::clone(&root), ""))?;
            return Ok(Self {
                blob: root,
                manifest: None,
                shards: vec![single],
                shard_doc_bases: vec![0],
                blooms: Vec::new(),
                mixed_format_versions: false,
                trigram_guard: Mutex::new(()),
                global_trigram_idf: OnceLock::new(),
                assoc: OnceLock::new(),
                global: OnceLock::new(),
                global_vec: OnceLock::new(),
                raw_vecs_loaded: AtomicBool::new(false),
                boilerplate: OnceLock::new(),
                dense_ivf: OnceLock::new(),
                root_tombstones_loaded: AtomicBool::new(true),
                has_root_tombstones: AtomicBool::new(false),
                root_tombstones: RwLock::new(None),
                tombstones_checked: AtomicBool::new(false),
                any_tombstones: AtomicBool::new(false),
            });
        };

        // Fetch all shards' meta.bin (and bloom.bin when recorded) in ONE parallel batch.
        let mut req_names: Vec<String> = Vec::with_capacity(manifest.shards.len() * 2);
        let mut has_bloom: Vec<bool> = Vec::with_capacity(manifest.shards.len());
        for entry in &manifest.shards {
            req_names.push(format!("{}/{}", entry.name, META_FILE));
            let b = entry.bloom_bytes > 0;
            has_bloom.push(b);
            if b {
                req_names.push(format!("{}/{}", entry.name, BLOOM_FILE));
            }
        }
        let reqs: Vec<ReadReq<'_>> = req_names
            .iter()
            .map(|n| ReadReq {
                name: n.as_str(),
                range: ReadRange::All,
            })
            .collect();
        let bufs = root.read_batch(&reqs)?;

        let mut shards = Vec::with_capacity(manifest.shards.len());
        let mut blooms = Vec::with_capacity(manifest.shards.len());
        let mut bi = 0usize;
        for (si, entry) in manifest.shards.iter().enumerate() {
            let meta = decode_meta(&bufs[bi])?;
            bi += 1;
            let pblob = PrefixedBlob::new(Arc::clone(&root), &entry.name);
            shards.push(Store::from_blob_and_meta(pblob, meta));
            if has_bloom[si] {
                blooms.push(BloomFilter::decode(&bufs[bi])?);
                bi += 1;
            } else {
                blooms.push(BloomFilter::optimal(0, 0, 0));
            }
        }

        let has_v9 = shards.iter().any(|s| !s.meta().has_user_field);
        let has_v10 = shards.iter().any(|s| s.meta().has_user_field);
        let mixed_format_versions = has_v9 && has_v10;
        if mixed_format_versions {
            warn_mixed_format_versions();
        }

        let mut shard_doc_bases = Vec::with_capacity(manifest.shards.len());
        let mut base = 0u32;
        for entry in &manifest.shards {
            shard_doc_bases.push(base);
            base = base.saturating_add(entry.docs);
        }
        Ok(Self {
            blob: root,
            manifest: Some(manifest),
            shards,
            shard_doc_bases,
            blooms,
            mixed_format_versions,
            trigram_guard: Mutex::new(()),
            global_trigram_idf: OnceLock::new(),
            assoc: OnceLock::new(),
            global: OnceLock::new(),
            global_vec: OnceLock::new(),
            raw_vecs_loaded: AtomicBool::new(false),
            boilerplate: OnceLock::new(),
            dense_ivf: OnceLock::new(),
            root_tombstones_loaded: AtomicBool::new(false),
            has_root_tombstones: AtomicBool::new(false),
            root_tombstones: RwLock::new(None),
            tombstones_checked: AtomicBool::new(false),
            any_tombstones: AtomicBool::new(false),
        })
    }

    fn ensure_root_tombstones(&self) -> Result<Option<Arc<TombstoneSet>>> {
        if self.manifest.is_none() {
            return Ok(None);
        }
        if self.root_tombstones_loaded.load(AtomicOrdering::Acquire) {
            if !self.has_root_tombstones.load(AtomicOrdering::Relaxed) {
                return Ok(None);
            }
            let g = self
                .root_tombstones
                .read()
                .unwrap_or_else(|e| e.into_inner());
            return Ok(g.clone());
        }
        let mut g = self
            .root_tombstones
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if self.root_tombstones_loaded.load(AtomicOrdering::Relaxed) {
            return Ok(g.clone());
        }
        let loaded = if !self.blob.prefer_sharded_probe() && self.blob.blob_len(TOMBSTONES_FILE)? > 0
        {
            let bytes = self.blob.read_all(TOMBSTONES_FILE)?;
            let raw = decode_tombstones(&bytes)?;
            if raw.is_empty() {
                None
            } else {
                Some(Arc::new(raw))
            }
        } else {
            None
        };
        self.has_root_tombstones
            .store(loaded.is_some(), AtomicOrdering::Relaxed);
        *g = loaded.clone();
        self.root_tombstones_loaded
            .store(true, AtomicOrdering::Release);
        Ok(loaded)
    }

    fn has_any_tombstones(&self) -> Result<bool> {
        if self.tombstones_checked.load(AtomicOrdering::Acquire) {
            return Ok(self.any_tombstones.load(AtomicOrdering::Relaxed));
        }
        let mut any = self.ensure_root_tombstones()?.is_some();
        if !any {
            for shard in &self.shards {
                if shard.ensure_tombstones()?.is_some() {
                    any = true;
                    break;
                }
            }
        }
        self.any_tombstones.store(any, AtomicOrdering::Relaxed);
        self.tombstones_checked.store(true, AtomicOrdering::Release);
        Ok(any)
    }

    /// Return a copy of the root-level tombstone set (or single-segment shard tombstone set).
    pub fn tombstones(&self) -> Result<Option<TombstoneSet>> {
        if self.manifest.is_none() {
            return self.shards[0].tombstones();
        }
        Ok(self.ensure_root_tombstones()?.map(|t| (*t).clone()))
    }

    /// Set the root-level tombstone set (or single-segment shard tombstone set) in memory.
    pub fn set_tombstones(&self, set: TombstoneSet) {
        if self.manifest.is_none() {
            let empty = set.is_empty();
            self.shards[0].set_tombstones(set);
            self.any_tombstones.store(!empty, AtomicOrdering::Relaxed);
            self.tombstones_checked.store(true, AtomicOrdering::Release);
            return;
        }
        let mut g = self
            .root_tombstones
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let has_root = !set.is_empty();
        *g = if has_root { Some(Arc::new(set)) } else { None };
        self.has_root_tombstones
            .store(has_root, AtomicOrdering::Relaxed);
        self.root_tombstones_loaded
            .store(true, AtomicOrdering::Release);
        drop(g);
        if has_root {
            self.any_tombstones.store(true, AtomicOrdering::Relaxed);
            self.tombstones_checked.store(true, AtomicOrdering::Release);
        } else {
            self.tombstones_checked
                .store(false, AtomicOrdering::Release);
        }
    }

    /// Return a copy of a specific shard's tombstone set, if present.
    pub fn shard_tombstones(&self, shard_idx: usize) -> Result<Option<TombstoneSet>> {
        let shard = self
            .shards
            .get(shard_idx)
            .ok_or_else(|| Error::InvalidInput(format!("shard index {shard_idx} out of range")))?;
        shard.tombstones()
    }

    /// Replace a specific shard's in-memory tombstone set immediately.
    pub fn set_shard_tombstones(&self, shard_idx: usize, set: TombstoneSet) -> Result<()> {
        let shard = self
            .shards
            .get(shard_idx)
            .ok_or_else(|| Error::InvalidInput(format!("shard index {shard_idx} out of range")))?;
        let non_empty = !set.is_empty();
        shard.set_tombstones(set);
        if non_empty {
            self.any_tombstones.store(true, AtomicOrdering::Relaxed);
            self.tombstones_checked.store(true, AtomicOrdering::Release);
        } else {
            self.tombstones_checked
                .store(false, AtomicOrdering::Release);
        }
        Ok(())
    }

    /// Reload root and per-shard `tombstones.bin` files from disk / blob storage.
    pub fn reload_tombstones(&self) -> Result<usize> {
        let mut any = false;
        if self.manifest.is_some() {
            let mut g = self
                .root_tombstones
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let loaded = if self.blob.blob_len(TOMBSTONES_FILE)? > 0 {
                let raw = decode_tombstones(&self.blob.read_all(TOMBSTONES_FILE)?)?;
                if raw.is_empty() {
                    None
                } else {
                    Some(Arc::new(raw))
                }
            } else {
                None
            };
            let has_root = loaded.is_some();
            self.has_root_tombstones
                .store(has_root, AtomicOrdering::Relaxed);
            *g = loaded;
            self.root_tombstones_loaded
                .store(true, AtomicOrdering::Release);
            any |= has_root;
        }
        for shard in &self.shards {
            if shard.reload_tombstones()? > 0 {
                any = true;
            }
        }
        self.any_tombstones.store(any, AtomicOrdering::Relaxed);
        self.tombstones_checked.store(true, AtomicOrdering::Release);
        self.tombstone_count()
    }

    /// Count of documents currently hidden by root or per-shard tombstones.
    pub fn tombstone_count(&self) -> Result<usize> {
        if !self.has_any_tombstones()? {
            return Ok(0);
        }
        if self.manifest.is_none() {
            return self.shards[0].tombstone_count();
        }
        let root_ts = self.ensure_root_tombstones()?;
        let mut count = 0usize;
        for (si, shard) in self.shards.iter().enumerate() {
            let base = self.shard_doc_bases[si];
            let shard_ts = shard.ensure_tombstones()?;
            if root_ts.is_none() {
                if let Some(st) = shard_ts {
                    count += st.matched_docs;
                }
                continue;
            }
            let rt = root_ts.as_ref().unwrap();
            let num_docs = shard.meta().num_docs;
            for local in 0..num_docs {
                let id = shard.doc_id_at(local);
                let hit_shard = shard_ts.as_ref().is_some_and(|st| st.contains_idx(local));
                let hit_root = rt.is_tombstoned(Some(base + local), id);
                if hit_shard || hit_root {
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    fn is_shard_doc_tombstoned(&self, si: usize, local_idx: u32, id: &str) -> Result<bool> {
        if !self.has_any_tombstones()? {
            return Ok(false);
        }
        if let Some(rt) = self.ensure_root_tombstones()? {
            let gdoc = self.shard_doc_bases.get(si).copied().unwrap_or(0) + local_idx;
            if rt.is_tombstoned(Some(gdoc), id) {
                return Ok(true);
            }
        }
        if let Some(shard) = self.shards.get(si) {
            if shard.is_doc_idx_tombstoned(local_idx)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_id_tombstoned(&self, id: &str) -> Result<bool> {
        if !self.has_any_tombstones()? {
            return Ok(false);
        }
        if let Some(rt) = self.ensure_root_tombstones()? {
            if rt.contains_id(id) {
                return Ok(true);
            }
            if !rt.doc_indices().is_empty() {
                for (si, shard) in self.shards.iter().enumerate() {
                    if shard.has_doc_id(id) {
                        if let Some(pos) = shard.meta().doc_ids.iter().position(|d| d == id) {
                            let gdoc = self.shard_doc_bases[si] + pos as u32;
                            if rt.contains_index(gdoc) {
                                return Ok(true);
                            }
                        }
                        break;
                    }
                }
            }
        }
        for shard in &self.shards {
            if shard.has_doc_id(id) {
                return shard.is_doc_id_tombstoned(id);
            }
        }
        Ok(false)
    }

    fn is_global_doc_tombstoned(&self, gdoc_idx: u32) -> Result<bool> {
        if !self.has_any_tombstones()? {
            return Ok(false);
        }
        let Some(id) = self.global_doc_id(gdoc_idx) else {
            return Ok(false);
        };
        if let Some(rt) = self.ensure_root_tombstones()? {
            if rt.is_tombstoned(Some(gdoc_idx), id) {
                return Ok(true);
            }
        }
        let si = self
            .shard_doc_bases
            .partition_point(|&b| b <= gdoc_idx)
            .saturating_sub(1);
        if let Some(local) = gdoc_idx.checked_sub(*self.shard_doc_bases.get(si).unwrap_or(&0)) {
            if let Some(shard) = self.shards.get(si) {
                return shard.is_doc_idx_tombstoned(local);
            }
        }
        Ok(false)
    }

    /// Lazily load `g/vec_ivf.bin` (compact Global `ExtRaBitQ3` IVF index) if present.
    pub fn ensure_global_vec(&self) -> Result<Option<&GlobalVecIndex>> {
        if let Some(gv) = self.global_vec.get() {
            return Ok(gv.as_ref());
        }
        let _g = self.trigram_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(gv) = self.global_vec.get() {
            return Ok(gv.as_ref());
        }
        let loaded = match self.blob.read_all(GLOBAL_VEC_IVF_FILE) {
            Ok(bytes) => Some(GlobalVecIndex::decode_full(&bytes)?),
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.global_vec.set(loaded);
        Ok(self.global_vec.get().and_then(|o| o.as_ref()))
    }

    fn ensure_global(&self) -> Result<Option<&GlobalStore<ArcBlob<B>>>> {
        if let Some(g) = self.global.get() {
            return Ok(g.as_ref());
        }
        let _g = self.trigram_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(g) = self.global.get() {
            return Ok(g.as_ref());
        }
        // Guard against downloading multi-GB `g/post.bin` into RAM on 1M+ remote stores:
        // use demand-paged `open_blob` when `total_docs > 65k` or `g/post.bin > 256 MiB`.
        const MAX_RESIDENT_GLOBAL_POST_BYTES: u64 = 256 * 1024 * 1024;
        let post_len = self
            .blob
            .blob_len(crate::global::GLOBAL_POST_FILE)
            .unwrap_or(0);
        let use_resident = self.total_docs_count() <= GLOBAL_VEC_FALLBACK_BITPLANE_MAX_DOCS as usize
            && post_len <= MAX_RESIDENT_GLOBAL_POST_BYTES;
        let ab = ArcBlob::new(Arc::clone(&self.blob));
        let opened = if use_resident {
            GlobalStore::open_blob_resident(ab)
        } else {
            GlobalStore::open_blob(ab)
        };
        let loaded = match opened {
            Ok(gs) => Some(gs),
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.global.set(loaded);
        Ok(self.global.get().and_then(|o| o.as_ref()))
    }

    fn ensure_assoc(&self) -> Result<Option<&AssocModel>> {
        if let Some(a) = self.assoc.get() {
            return Ok(a.as_ref());
        }
        let _g = self.trigram_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = self.assoc.get() {
            return Ok(a.as_ref());
        }
        let loaded = match self.blob.read_all(ASSOC_FILE) {
            Ok(bytes) => Some(AssocModel::from_bytes(&bytes)?),
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.assoc.set(loaded);
        Ok(self.assoc.get().and_then(|o| o.as_ref()))
    }

    /// Lazily load `dense_ivf.bin` if present at the store root (or single-segment store).
    pub fn ensure_dense_ivf(&self) -> Result<Option<&DenseIvfIndex>> {
        if self.manifest.is_none() {
            return self.shards[0].ensure_dense_ivf();
        }
        if let Some(d) = self.dense_ivf.get() {
            return Ok(d.as_ref());
        }
        let _g = self.trigram_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = self.dense_ivf.get() {
            return Ok(d.as_ref());
        }
        let loaded = match self.blob.read_all(DENSE_IVF_FILE) {
            Ok(bytes) => Some(decode_dense_ivf_full(&bytes)?),
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.dense_ivf.set(loaded);
        Ok(self.dense_ivf.get().and_then(|o| o.as_ref()))
    }

    fn global_doc_id(&self, gdoc_idx: u32) -> Option<&str> {
        if self.shards.is_empty() {
            return None;
        }
        let si = self
            .shard_doc_bases
            .partition_point(|&b| b <= gdoc_idx)
            .saturating_sub(1);
        let local = gdoc_idx.checked_sub(*self.shard_doc_bases.get(si)?)?;
        let shard = self.shards.get(si)?;
        shard.meta().doc_ids.get(local as usize).map(String::as_str)
    }

    fn total_docs_count(&self) -> usize {
        if let Some(ref m) = self.manifest {
            m.total_docs as usize
        } else {
            self.shards
                .first()
                .map(|s| s.meta().num_docs as usize)
                .unwrap_or(0)
        }
    }

    /// Warm quantized dense IVF search (`dense_ivf.bin`, `ExtRaBitQ3`) using a precomputed
    /// L2-normalized query vector across all shards.
    pub fn search_dense(&self, qvec: &[f32], k: usize) -> Result<Vec<Hit>> {
        self.search_dense_with_nprobe(qvec, k, None)
    }

    /// Warm quantized dense IVF search with an explicit `nprobe` override.
    pub fn search_dense_with_nprobe(
        &self,
        qvec: &[f32],
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<Vec<Hit>> {
        if self.shards.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_dense_with_nprobe(qvec, k, nprobe);
        }
        let total_docs = self.total_docs_count();
        if total_docs == 0 {
            return Ok(Vec::new());
        }
        let Some(idx) = self.ensure_dense_ivf()? else {
            return Ok(Vec::new());
        };
        let np = nprobe
            .unwrap_or_else(|| choose_dense_nprobe(idx.header.num_clusters as usize))
            .clamp(1, (idx.header.num_clusters as usize).max(1));
        let probes = select_dense_probe_clusters(&idx.header, qvec, np)?;
        let refs: Vec<(usize, f32, &DenseIvfCluster)> = probes
            .iter()
            .map(|&(ci, cq)| (ci, cq, &idx.clusters[ci]))
            .collect();
        let any_ts = self.has_any_tombstones()?;
        let fetch_k = if any_ts {
            let tomb_cnt = self.tombstone_count()?;
            (k + tomb_cnt).min(total_docs)
        } else {
            k
        };
        let top = search_dense_ivf_clusters(
            &idx.header,
            &idx.rotor,
            total_docs,
            &refs,
            qvec,
            fetch_k,
            DEFAULT_FASTSCAN_TOP_M,
        )?;
        let mut out = Vec::with_capacity(k.min(top.len()));
        for (di, score) in top {
            if any_ts && self.is_global_doc_tombstoned(di)? {
                continue;
            }
            if let Some(id) = self.global_doc_id(di) {
                out.push(Hit {
                    id: id.to_owned(),
                    score,
                });
                if out.len() >= k {
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Warm single-query search fused with root quantized dense IVF (`dense_ivf.bin`, `ExtRaBitQ3`).
    ///
    /// Runs lexical/hybrid search and `ExtRaBitQ3` dense IVF in parallel when `parallel` is enabled.
    /// Falls back cleanly to `self.search(query)` when `dense_ivf.bin` is absent or when
    /// `dense_opts.needle_gate` triggers on a strong structural needle query.
    pub fn search_hybrid_with_dense(
        &self,
        query: &Query,
        qvec: &[f32],
        dense_opts: &DenseFusionOptions,
    ) -> Result<Vec<Hit>> {
        if self.shards.is_empty() || query.k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_hybrid_with_dense(query, qvec, dense_opts);
        }
        if (dense_opts.needle_gate
            && query_needle_strength(&query.text, 0.0) >= HYBRID_NEEDLE_GATE_MIN)
            || self.ensure_dense_ivf()?.is_none()
        {
            return self.search(query);
        }
        let cand_k = dense_opts.effective_cand_k(query.k);
        let lex_q = Query::new(query.text.clone(), query.mode, cand_k);
        #[cfg(feature = "parallel")]
        let (lex_hits, dense_hits) = {
            let _ = self.ensure_assoc()?;
            let _ = self.ensure_global()?;
            for s in &self.shards {
                s.ensure_kw_loaded()?;
                if matches!(query.mode, Mode::Vector | Mode::Hybrid) {
                    s.ensure_vec_loaded()?;
                    let _ = s.ensure_sem_vecs()?;
                    let _ = s.ensure_passages()?;
                }
            }
            if matches!(query.mode, Mode::Vector | Mode::Hybrid) {
                let _ = self.ensure_global_trigram_idf()?;
            }
            let (lr, dr) = rayon::join(
                || self.search(&lex_q),
                || self.search_dense_with_nprobe(qvec, cand_k, dense_opts.nprobe),
            );
            (lr?, dr?)
        };
        #[cfg(not(feature = "parallel"))]
        let (lex_hits, dense_hits) = (
            self.search(&lex_q)?,
            self.search_dense_with_nprobe(qvec, cand_k, dense_opts.nprobe)?,
        );
        Ok(fuse_lexical_and_dense_hits(
            &lex_hits,
            &dense_hits,
            dense_opts,
            query.k,
        ))
    }

    /// Warm batched multi-query search fused with root quantized dense IVF (`dense_ivf.bin`, `ExtRaBitQ3`).
    ///
    /// Runs batched multi-query lexical/hybrid search and `ExtRaBitQ3` dense IVF in parallel when
    /// `parallel` is enabled. Falls back cleanly to `self.search_multi_query` when `qvec` is `None`,
    /// `dense_ivf.bin` is absent, or `dense_opts.needle_gate` triggers.
    pub fn search_multi_query_with_dense(
        &self,
        queries: &[&str],
        opts: &MultiQueryOptions,
        qvec: Option<&[f32]>,
        dense_opts: &DenseFusionOptions,
    ) -> Result<Vec<Hit>> {
        if self.shards.is_empty() || queries.is_empty() || opts.k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_multi_query_with_dense(queries, opts, qvec, dense_opts);
        }
        let Some(qv) = qvec else {
            return self.search_multi_query(queries, opts);
        };
        if (dense_opts.needle_gate
            && query_needle_strength(queries[0], 0.0) >= HYBRID_NEEDLE_GATE_MIN)
            || self.ensure_dense_ivf()?.is_none()
        {
            return self.search_multi_query(queries, opts);
        }
        let cand_k = dense_opts.effective_cand_k(opts.k);
        let mut lex_opts = opts.clone();
        lex_opts.k = cand_k;
        #[cfg(feature = "parallel")]
        let (lex_hits, dense_hits) = {
            let _ = self.ensure_assoc()?;
            let _ = self.ensure_global()?;
            for s in &self.shards {
                s.ensure_kw_loaded()?;
                if matches!(opts.mode, Mode::Vector | Mode::Hybrid) {
                    s.ensure_vec_loaded()?;
                    let _ = s.ensure_sem_vecs()?;
                    let _ = s.ensure_passages()?;
                }
            }
            if matches!(opts.mode, Mode::Vector | Mode::Hybrid) {
                let _ = self.ensure_global_trigram_idf()?;
            }
            let (lr, dr) = rayon::join(
                || self.search_multi_query(queries, &lex_opts),
                || self.search_dense_with_nprobe(qv, cand_k, dense_opts.nprobe),
            );
            (lr?, dr?)
        };
        #[cfg(not(feature = "parallel"))]
        let (lex_hits, dense_hits) = (
            self.search_multi_query(queries, &lex_opts)?,
            self.search_dense_with_nprobe(qv, cand_k, dense_opts.nprobe)?,
        );
        Ok(fuse_lexical_and_dense_hits(
            &lex_hits,
            &dense_hits,
            dense_opts,
            opts.k,
        ))
    }

    fn ensure_boilerplate(&self) -> Result<Option<&BoilerplateTable>> {
        if let Some(b) = self.boilerplate.get() {
            return Ok(b.as_ref());
        }
        let _g = self.trigram_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = self.boilerplate.get() {
            return Ok(b.as_ref());
        }
        let loaded = match self.blob.read_all(BOILERPLATE_FILE) {
            Ok(bytes) => Some(BoilerplateTable::from_bytes(&bytes)?),
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.boilerplate.set(loaded);
        Ok(self.boilerplate.get().and_then(|o| o.as_ref()))
    }

    /// Returns `true` when a sharded store mixes format-9 (body-only BM25) and format-10
    /// (2-field BM25F) shards. Mixed stores are read-compatible but not rank-comparable.
    pub fn has_mixed_format_versions(&self) -> bool {
        self.mixed_format_versions
    }

    /// Access the underlying root [`Blob`] handle.
    pub fn blob(&self) -> &B {
        &self.blob
    }

    pub fn is_sharded(&self) -> bool {
        self.manifest.is_some()
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn manifest(&self) -> Option<&Manifest> {
        self.manifest.as_ref()
    }

    pub fn total_docs(&self) -> u32 {
        match &self.manifest {
            Some(m) => m.total_docs,
            None => self.shards.first().map(|s| s.meta().num_docs).unwrap_or(0),
        }
    }

    /// Return the repository recorded for `id`, if `repos.bin` is present in its shard.
    pub fn doc_repo(&self, id: &str) -> Result<Option<String>> {
        if self.shards.is_empty() {
            return Ok(None);
        }
        if self.manifest.is_none() {
            return Ok(self.shards[0].doc_repo_by_id(id)?.map(str::to_owned));
        }
        for shard in &self.shards {
            if let Some(r) = shard.doc_repo_by_id(id)? {
                return Ok(Some(r.to_owned()));
            }
        }
        Ok(None)
    }

    /// Sum `(raw_bytes, compressed_bytes)` across all shards' `docs.idx` chunk blocks.
    pub fn raw_doc_bytes(&self) -> Result<(u64, u64)> {
        let mut raw = 0u64;
        let mut comp = 0u64;
        for shard in &self.shards {
            let (r, c) = shard.raw_doc_bytes()?;
            raw = raw.saturating_add(r);
            comp = comp.saturating_add(c);
        }
        Ok((raw, comp))
    }

    /// Iterate every live (non-tombstoned) document across all shards, optionally filtered by repo.
    pub fn for_each_live_doc<F>(&self, repo_filter: Option<&str>, mut f: F) -> Result<()>
    where
        F: FnMut(&str, Option<&str>, Vec<String>) -> Result<()>,
    {
        let filter = repo_filter.map(str::trim).filter(|s| !s.is_empty());
        for (si, shard) in self.shards.iter().enumerate() {
            if let Some(rf) = filter {
                if !shard.has_repo_match(rf)? {
                    continue;
                }
            }
            let n = shard.meta().num_docs;
            for local in 0..n {
                let id = shard.doc_id_at(local);
                if self.is_shard_doc_tombstoned(si, local, id)? {
                    continue;
                }
                let repo = shard.doc_repo(local)?;
                if let Some(rf) = filter {
                    let Some(r) = repo else {
                        continue;
                    };
                    if !crate::format::matches_repo_filter(r, rf) {
                        continue;
                    }
                }
                let steps = shard.raw_get_steps_by_idx(local as usize)?;
                f(id, repo, steps)?;
            }
        }
        Ok(())
    }

    /// Inspect how many shards and `(shard, term)` probes are skipped by per-shard Bloom filters.
    pub fn diagnose_bloom(&self, q: &str) -> BloomSkipDiag {
        let mut terms: Vec<String> = Vec::new();
        tokenize(q, |tok| terms.push(tok.to_owned()));
        terms.sort_unstable();
        terms.dedup();

        let total_shards = self.shards.len();
        let mut bloom_skipped_shards = 0usize;
        let mut total_term_probes = 0usize;
        let mut bloom_skipped_probes = 0usize;

        for si in 0..total_shards {
            let bf = self.blooms.get(si);
            let mut any_hit = false;
            for t in &terms {
                total_term_probes += 1;
                let pass = bf.map(|b| b.may_contain(t.as_bytes())).unwrap_or(true);
                if pass {
                    any_hit = true;
                } else {
                    bloom_skipped_probes += 1;
                }
            }
            if !terms.is_empty() && !any_hit {
                bloom_skipped_shards += 1;
            }
        }
        BloomSkipDiag {
            total_shards,
            bloom_skipped_shards,
            total_term_probes,
            bloom_skipped_probes,
        }
    }

    fn ensure_global_trigram_idf(&self) -> Result<&[f32]> {
        if let Some(v) = self.global_trigram_idf.get() {
            return Ok(v.as_slice());
        }
        let _g = self.trigram_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = self.global_trigram_idf.get() {
            return Ok(v.as_slice());
        }
        let idfs = match self.blob.read_all(TRIGRAMS_FILE) {
            Ok(bytes) => decode_trigrams(&bytes)?,
            Err(Error::NotFound(_)) if !self.shards.is_empty() => {
                // Fallback: average per-shard trigram IDFs if trigrams.bin is absent.
                let mut acc = vec![0.0f32; TRIGRAM_SLOTS];
                for s in &self.shards {
                    let st = s.trigram_idf()?;
                    for (a, &b) in acc.iter_mut().zip(st.iter()) {
                        *a += b;
                    }
                }
                let inv = 1.0 / self.shards.len() as f32;
                for a in &mut acc {
                    *a *= inv;
                }
                acc
            }
            Err(Error::NotFound(_)) => vec![0.0f32; TRIGRAM_SLOTS],
            Err(e) => return Err(e),
        };
        let _ = self.global_trigram_idf.set(idfs);
        Ok(self
            .global_trigram_idf
            .get()
            .expect("trigrams initialized")
            .as_slice())
    }

    /// Execute a warm batched multi-query search across all shards, sharing posting, passage,
    /// hash-vector, and semantic-vector scans across sub-queries.
    pub fn search_multi_query(
        &self,
        queries: &[&str],
        opts: &MultiQueryOptions,
    ) -> Result<Vec<Hit>> {
        if self.shards.is_empty() || queries.is_empty() || opts.k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_multi_query(queries, opts);
        }
        if self.has_any_tombstones()? {
            let total = self.total_docs() as usize;
            let tomb_cnt = self.tombstone_count()?;
            if tomb_cnt >= total {
                return Ok(Vec::new());
            }
            let extra = tomb_cnt.min(total);
            let mut widened = opts.clone();
            widened.k = (opts.k + extra).min(total);
            widened.sub_k = (opts.effective_sub_k() + extra).min(total);
            let raw = self.search_multi_query_unfiltered(queries, &widened)?;
            let mut out = Vec::with_capacity(opts.k.min(raw.len()));
            for h in raw {
                if !self.is_id_tombstoned(&h.id)? {
                    out.push(h);
                    if out.len() >= opts.k {
                        break;
                    }
                }
            }
            return Ok(out);
        }
        self.search_multi_query_unfiltered(queries, opts)
    }

    fn search_multi_query_unfiltered(
        &self,
        queries: &[&str],
        opts: &MultiQueryOptions,
    ) -> Result<Vec<Hit>> {
        if queries.len() == 1
            || (opts.needle_gate && query_needle_strength(queries[0], 0.0) >= HYBRID_NEEDLE_GATE_MIN)
        {
            return self.search(&Query::new(queries[0], opts.mode, opts.k));
        }
        let n_q = queries.len();
        let sub_k = opts.effective_sub_k();
        match opts.mode {
            Mode::Keyword => {
                let sub_hits = self.search_kw_multi(queries, sub_k)?;
                Ok(fuse_multi_query_hits(
                    &sub_hits,
                    &opts.weights,
                    opts.fusion,
                    opts.rrf_k,
                    opts.k,
                ))
            }
            Mode::Vector => {
                let has_sem = self.ensure_assoc()?.is_some();
                let cand_k = if has_sem { sub_k.max(60) } else { sub_k };
                #[cfg(feature = "parallel")]
                let (hash_all, sem_all) = if has_sem {
                    // Pre-warm shard lazy caches before rayon::join to prevent load_guard deadlock.
                    for s in &self.shards {
                        s.ensure_vec_loaded()?;
                        let _ = s.ensure_sem_vecs()?;
                    }
                    let _ = self.ensure_global_trigram_idf()?;
                    let (hr, sr) = rayon::join(
                        || self.search_hash_vec_multi(queries, cand_k),
                        || self.search_sem_vec_multi(queries, cand_k),
                    );
                    (hr?, sr?)
                } else {
                    (self.search_hash_vec_multi(queries, cand_k)?, vec![Vec::new(); n_q])
                };
                #[cfg(not(feature = "parallel"))]
                let (hash_all, sem_all) = {
                    let h = self.search_hash_vec_multi(queries, cand_k)?;
                    let s = if has_sem {
                        self.search_sem_vec_multi(queries, cand_k)?
                    } else {
                        vec![Vec::new(); n_q]
                    };
                    (h, s)
                };
                let mut sub_hits: Vec<Vec<Hit>> = Vec::with_capacity(n_q);
                for qi in 0..n_q {
                    if sem_all[qi].is_empty() {
                        let mut h = hash_all[qi].clone();
                        h.truncate(sub_k);
                        sub_hits.push(h);
                    } else if hash_all[qi].is_empty() {
                        let mut s = sem_all[qi].clone();
                        s.truncate(sub_k);
                        sub_hits.push(s);
                    } else {
                        sub_hits.push(rrf_fuse_weighted(
                            &hash_all[qi],
                            1.0 - SEM_VEC_RRF_WEIGHT,
                            &sem_all[qi],
                            SEM_VEC_RRF_WEIGHT,
                            HYBRID_RRF_K,
                            sub_k,
                        ));
                    }
                }
                Ok(fuse_multi_query_hits(
                    &sub_hits,
                    &opts.weights,
                    opts.fusion,
                    opts.rrf_k,
                    opts.k,
                ))
            }
            Mode::Hybrid => {
                let cand_k = sub_k.max(opts.k * 10).max(500);
                let total_sem_vecs = self.total_sem_vecs()?;
                let use_prefilter = total_sem_vecs > SEM_PREFILTER_VECS_THRESHOLD;
                let fetch_k = if use_prefilter {
                    cand_k.max(SEM_PREFILTER_TOP_K)
                } else {
                    cand_k
                };
                let has_passages = self.has_passage_indexes()?;
                #[cfg(feature = "parallel")]
                if has_passages {
                    // Pre-warm all lazy OnceLock caches before rayon::join so Store::load_guard
                    // is never acquired inside nested Rayon work-stealing tasks.
                    let _ = self.ensure_assoc()?;
                    let _ = self.ensure_global()?;
                    for s in &self.shards {
                        s.ensure_kw_loaded()?;
                        s.ensure_vec_loaded()?;
                        let _ = s.ensure_sem_vecs()?;
                    }
                    let _ = self.ensure_global_trigram_idf()?;
                }
                #[cfg(feature = "parallel")]
                let (mut kw_all, mut pass_all, mut bg_all, mut hash_all, sem_all) = if has_passages
                    && !use_prefilter
                {
                    let ((kw_res, pb_res), (hash_res, sem_res)) = rayon::join(
                        || {
                            rayon::join(
                                || self.search_kw_multi(queries, fetch_k),
                                || self.search_passage_votes_and_bigrams_multi(queries, fetch_k, cand_k),
                            )
                        },
                        || {
                            rayon::join(
                                || self.search_hash_vec_multi(queries, fetch_k),
                                || self.search_sem_vec_multi(queries, cand_k),
                            )
                        },
                    );
                    let kh = kw_res?;
                    let pb = pb_res?;
                    let mut ph = Vec::with_capacity(n_q);
                    let mut bh = Vec::with_capacity(n_q);
                    for (p, b) in pb {
                        ph.push(p);
                        bh.push(b);
                    }
                    (kh, ph, bh, hash_res?, sem_res?)
                } else if has_passages {
                    let ((kw_res, pb_res), hash_res) = rayon::join(
                        || {
                            rayon::join(
                                || self.search_kw_multi(queries, fetch_k),
                                || self.search_passage_votes_and_bigrams_multi(queries, fetch_k, cand_k),
                            )
                        },
                        || self.search_hash_vec_multi(queries, fetch_k),
                    );
                    let kh = kw_res?;
                    let pb = pb_res?;
                    let mut ph = Vec::with_capacity(n_q);
                    let mut bh = Vec::with_capacity(n_q);
                    for (p, b) in pb {
                        ph.push(p);
                        bh.push(b);
                    }
                    let ha = hash_res?;
                    let sub_cands: Vec<Vec<&str>> = (0..n_q)
                        .map(|qi| {
                            let mut c = Vec::with_capacity(kh[qi].len() + ph[qi].len() + ha[qi].len());
                            for h in &kh[qi] { c.push(h.id.as_str()); }
                            for h in &ph[qi] { c.push(h.id.as_str()); }
                            for h in &ha[qi] { c.push(h.id.as_str()); }
                            c
                        })
                        .collect();
                    let sa = self.search_sem_vec_candidates_multi(queries, &sub_cands, cand_k)?;
                    (kh, ph, bh, ha, sa)
                } else {
                    let mut kh = Vec::with_capacity(n_q);
                    let mut ph = Vec::with_capacity(n_q);
                    for &q in queries {
                        let (k_h, p_h) = self.search_kw_and_pass(q, fetch_k, fetch_k)?;
                        kh.push(k_h);
                        ph.push(p_h);
                    }
                    let ha = self.search_hash_vec_multi(queries, fetch_k)?;
                    let sa = if use_prefilter {
                        let sub_cands: Vec<Vec<&str>> = (0..n_q)
                            .map(|qi| {
                                let mut c = Vec::with_capacity(kh[qi].len() + ph[qi].len() + ha[qi].len());
                                for h in &kh[qi] { c.push(h.id.as_str()); }
                                for h in &ph[qi] { c.push(h.id.as_str()); }
                                for h in &ha[qi] { c.push(h.id.as_str()); }
                                c
                            })
                            .collect();
                        self.search_sem_vec_candidates_multi(queries, &sub_cands, cand_k)?
                    } else {
                        self.search_sem_vec_multi(queries, cand_k)?
                    };
                    (kh, ph, vec![Vec::new(); n_q], ha, sa)
                };
                #[cfg(not(feature = "parallel"))]
                let (mut kw_all, mut pass_all, mut bg_all, mut hash_all, sem_all) = {
                    let (kh, ph, bh) = if has_passages {
                        let kh = self.search_kw_multi(queries, fetch_k)?;
                        let pb = self.search_passage_votes_and_bigrams_multi(queries, fetch_k, cand_k)?;
                        let mut ph = Vec::with_capacity(n_q);
                        let mut bh = Vec::with_capacity(n_q);
                        for (p, b) in pb {
                            ph.push(p);
                            bh.push(b);
                        }
                        (kh, ph, bh)
                    } else {
                        let mut kh = Vec::with_capacity(n_q);
                        let mut ph = Vec::with_capacity(n_q);
                        for &q in queries {
                            let (k_h, p_h) = self.search_kw_and_pass(q, fetch_k, fetch_k)?;
                            kh.push(k_h);
                            ph.push(p_h);
                        }
                        (kh, ph, vec![Vec::new(); n_q])
                    };
                    let ha = self.search_hash_vec_multi(queries, fetch_k)?;
                    let sa = if use_prefilter {
                        let sub_cands: Vec<Vec<&str>> = (0..n_q)
                            .map(|qi| {
                                let mut c = Vec::with_capacity(kh[qi].len() + ph[qi].len() + ha[qi].len());
                                for h in &kh[qi] { c.push(h.id.as_str()); }
                                for h in &ph[qi] { c.push(h.id.as_str()); }
                                for h in &ha[qi] { c.push(h.id.as_str()); }
                                c
                            })
                            .collect();
                        self.search_sem_vec_candidates_multi(queries, &sub_cands, cand_k)?
                    } else {
                        self.search_sem_vec_multi(queries, cand_k)?
                    };
                    (kh, ph, bh, ha, sa)
                };
                let assoc = self.ensure_assoc()?;
                let mut sub_hits: Vec<Vec<Hit>> = Vec::with_capacity(n_q);
                for qi in 0..n_q {
                    kw_all[qi].truncate(cand_k);
                    pass_all[qi].truncate(cand_k);
                    bg_all[qi].truncate(cand_k);
                    hash_all[qi].truncate(cand_k);
                    let oov_frac = assoc
                        .map(|a| query_oov_fraction(queries[qi], a))
                        .unwrap_or(0.0);
                    sub_hits.push(hybrid_fuse_adaptive_with_bigrams(
                        queries[qi],
                        oov_frac,
                        &kw_all[qi],
                        &pass_all[qi],
                        &bg_all[qi],
                        &hash_all[qi],
                        &sem_all[qi],
                        sub_k,
                    ));
                }
                Ok(fuse_multi_query_hits(
                    &sub_hits,
                    &opts.weights,
                    opts.fusion,
                    opts.rrf_k,
                    opts.k,
                ))
            }
        }
    }

    fn search_kw_multi(&self, queries: &[&str], kw_k: usize) -> Result<Vec<Vec<Hit>>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let n_q = queries.len();
        if manifest.total_docs == 0 || n_q == 0 || kw_k == 0 {
            return Ok(vec![Vec::new(); n_q]);
        }

        // Tokenize all sub-queries and deduplicate terms for a single DF lookup per (shard, term).
        let mut per_q_qtf: Vec<BTreeMap<String, u32>> = Vec::with_capacity(n_q);
        let mut all_terms: BTreeMap<String, ()> = BTreeMap::new();
        for &q in queries {
            let mut m: BTreeMap<String, u32> = BTreeMap::new();
            tokenize(q, |tok| {
                *m.entry(tok.to_owned()).or_insert(0) += 1;
            });
            for t in m.keys() {
                all_terms.entry(t.clone()).or_insert(());
            }
            per_q_qtf.push(m);
        }
        if all_terms.is_empty() {
            return Ok(vec![Vec::new(); n_q]);
        }
        let u_terms: Vec<&str> = all_terms.keys().map(|s| s.as_str()).collect();

        let mut active_shards: Vec<(usize, Vec<usize>)> = Vec::with_capacity(self.shards.len());
        for si in 0..self.shards.len() {
            let bf = self.blooms.get(si);
            let mut tidxs = Vec::with_capacity(u_terms.len());
            for (ti, &t) in u_terms.iter().enumerate() {
                if bf.map(|b| b.may_contain(t.as_bytes())).unwrap_or(true) {
                    tidxs.push(ti);
                }
            }
            if !tidxs.is_empty() {
                active_shards.push((si, tidxs));
            }
        }
        if active_shards.is_empty() {
            return Ok(vec![Vec::new(); n_q]);
        }

        if active_shards.iter().any(|(si, _)| !self.shards[*si].is_kw_loaded()) {
            #[cfg(feature = "parallel")]
            {
                let load_res: Vec<Result<()>> = active_shards
                    .par_iter()
                    .map(|(si, _)| self.shards[*si].ensure_kw_loaded())
                    .collect();
                for r in load_res {
                    r?;
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                for (si, _) in &active_shards {
                    self.shards[*si].ensure_kw_loaded()?;
                }
            }
        }

        let mut global_dfs = vec![0u32; u_terms.len()];
        for (si, tidxs) in &active_shards {
            let shard = &self.shards[*si];
            for &ti in tidxs {
                global_dfs[ti] = global_dfs[ti].saturating_add(shard.term_df(u_terms[ti])?);
            }
        }
        let df_map: HashMap<&str, u32> = u_terms
            .iter()
            .zip(global_dfs.iter())
            .map(|(&t, &df)| (t, df))
            .collect();

        // Build per-sub-query skip_common EXACTLY matching single-query search_kw_and_pass.
        let max_common_df = ((manifest.total_docs as u64) * 85 / 100) as u32;
        let mut term_subs: BTreeMap<&str, Vec<(usize, f32)>> = BTreeMap::new();
        for (qi, qtf_map) in per_q_qtf.iter().enumerate() {
            let mut raw: Vec<(&str, u32, f32)> = Vec::with_capacity(qtf_map.len());
            let mut non_common = 0usize;
            for (term, &qtf) in qtf_map {
                let df = df_map.get(term.as_str()).copied().unwrap_or(0);
                if df == 0 {
                    continue;
                }
                if df <= max_common_df {
                    non_common += 1;
                }
                let qtf_f = qtf as f32;
                let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
                let w = idf(manifest.total_docs, df) * qw;
                raw.push((term.as_str(), df, w));
            }
            let skip_common = non_common >= 2;
            for (t, df, w) in raw {
                if !skip_common || df <= max_common_df {
                    term_subs.entry(t).or_default().push((qi, w));
                }
            }
        }
        if term_subs.is_empty() {
            return Ok(vec![Vec::new(); n_q]);
        }

        let unique_terms: Vec<(&str, Vec<(usize, f32)>)> = term_subs.into_iter().collect();
        let global_avg_dl = manifest.avg_weighted_doc_len;
        let global_avg_user_dl = if manifest.total_user_dl > 0 && manifest.user_docs > 0 {
            manifest.avg_user_doc_len
        } else {
            0.0
        };
        let global_avg_key_dl = if manifest.total_key_dl > 0 && manifest.key_docs > 0 {
            manifest.avg_key_doc_len
        } else {
            0.0
        };
        let shard_indices: Vec<usize> = active_shards.iter().map(|&(si, _)| si).collect();

        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<Vec<Vec<Hit>>>> = shard_indices
            .par_iter()
            .map(|&si| {
                self.shards[si].search_kw_multi_with_weights(
                    n_q,
                    &unique_terms,
                    global_avg_dl,
                    global_avg_user_dl,
                    global_avg_key_dl,
                    kw_k,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<Vec<Vec<Hit>>>> = shard_indices
            .iter()
            .map(|&si| {
                self.shards[si].search_kw_multi_with_weights(
                    n_q,
                    &unique_terms,
                    global_avg_dl,
                    global_avg_user_dl,
                    global_avg_key_dl,
                    kw_k,
                )
            })
            .collect();

        let mut merged: Vec<Vec<Hit>> = (0..n_q)
            .map(|_| Vec::with_capacity(shard_indices.len() * kw_k))
            .collect();
        for res in per_shard {
            let shard_lists = res?;
            for (qi, hits) in shard_lists.into_iter().enumerate() {
                merged[qi].extend(hits);
            }
        }
        let mut out = Vec::with_capacity(n_q);
        for m in merged {
            out.push(merge_top_k_hits(m, kw_k)?);
        }
        Ok(out)
    }

    fn search_passage_votes_and_bigrams_multi(
        &self,
        queries: &[&str],
        k: usize,
        bg_k: usize,
    ) -> Result<Vec<(Vec<Hit>, Vec<Hit>)>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let n_q = queries.len();
        if manifest.total_docs == 0 || n_q == 0 || (k == 0 && bg_k == 0) {
            return Ok(vec![(Vec::new(), Vec::new()); n_q]);
        }

        let per_q_fps: Vec<Vec<u64>> = queries.iter().map(|&q| extract_query_fps(q)).collect();
        let mut fp_df_cache: HashMap<u64, (u32, u32, bool)> = HashMap::new();
        for fps in &per_q_fps {
            for &fp in fps {
                fp_df_cache.entry(fp).or_insert((0, 0, false));
            }
        }
        if fp_df_cache.is_empty() {
            return Ok(vec![(Vec::new(), Vec::new()); n_q]);
        }

        let mut sum_gl: f64 = 0.0;
        let mut sum_groups: u64 = 0;
        let mut sum_docs: u64 = 0;
        let mut bg_buckets: u32 = 0;
        for shard in &self.shards {
            if let Some(pidx) = shard.ensure_passages()? {
                sum_gl += (pidx.avg_group_len as f64) * (pidx.num_groups as f64);
                sum_groups += pidx.num_groups as u64;
                sum_docs += pidx.num_docs as u64;
                if bg_buckets == 0 && pidx.has_bigrams() {
                    bg_buckets = pidx.bg_buckets;
                }
                for (&fp, entry) in fp_df_cache.iter_mut() {
                    let (d, g, om) = pidx.term_doc_and_group_df(fp);
                    entry.0 = entry.0.saturating_add(d);
                    entry.1 = entry.1.saturating_add(g);
                    if om {
                        entry.2 = true;
                    }
                }
            }
        }
        if sum_groups == 0 {
            return Ok(vec![(Vec::new(), Vec::new()); n_q]);
        }

        let global_avg_gl = (sum_gl / sum_groups as f64) as f32;
        let global_avg_dg = (sum_groups as f64 / sum_docs.max(1) as f64) as f32;

        let mut sub_tw: Vec<Vec<(u64, f32)>> = Vec::with_capacity(n_q);
        let mut per_q_bgs: Vec<Vec<(u8, u8, u32)>> = Vec::with_capacity(n_q);
        let mut bg_df_cache: HashMap<u32, u32> = HashMap::new();
        for (qi, q_fps) in per_q_fps.iter().enumerate() {
            if q_fps.is_empty() {
                sub_tw.push(Vec::new());
                per_q_bgs.push(Vec::new());
                continue;
            }
            let mut dfs = Vec::with_capacity(q_fps.len());
            let mut gdfs = Vec::with_capacity(q_fps.len());
            let mut omitted = Vec::with_capacity(q_fps.len());
            for &fp in q_fps {
                let &(d, g, om) = &fp_df_cache[&fp];
                dfs.push(d);
                gdfs.push(g);
                omitted.push(om);
            }
            let tw = compute_passage_term_weights_with_groups(
                q_fps,
                &dfs,
                &gdfs,
                &omitted,
                manifest.total_docs,
                sum_groups,
            );
            let q_bgs = if !tw.is_empty() && bg_k > 0 && bg_buckets > 0 {
                let v = extract_query_bigrams(queries[qi], &tw, bg_buckets);
                for &(_, _, bk) in &v {
                    bg_df_cache.entry(bk).or_insert(0);
                }
                v
            } else {
                Vec::new()
            };
            sub_tw.push(tw);
            per_q_bgs.push(q_bgs);
        }

        if !bg_df_cache.is_empty() {
            for shard in &self.shards {
                if let Some(pidx) = shard.ensure_passages()? {
                    if pidx.bg_buckets == bg_buckets {
                        for (&bk, df_slot) in bg_df_cache.iter_mut() {
                            *df_slot = df_slot.saturating_add(pidx.bg_bucket_df(bk));
                        }
                    }
                }
            }
        }

        let sub_bw: Vec<Vec<(u8, u8, u32, f32)>> = per_q_bgs
            .iter()
            .map(|q_bgs| {
                if q_bgs.is_empty() {
                    Vec::new()
                } else {
                    let bg_dfs: Vec<u32> = q_bgs.iter().map(|&(_, _, bk)| bg_df_cache[&bk]).collect();
                    compute_bigram_weights(q_bgs, &bg_dfs, manifest.total_docs)
                }
            })
            .collect();

        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<Vec<(Vec<Hit>, Vec<Hit>)>>> = self
            .shards
            .par_iter()
            .map(|s| {
                s.search_passage_votes_and_bigrams_multi_with_weights(
                    &sub_tw,
                    &sub_bw,
                    global_avg_gl,
                    global_avg_dg,
                    k,
                    bg_k,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<Vec<(Vec<Hit>, Vec<Hit>)>>> = self
            .shards
            .iter()
            .map(|s| {
                s.search_passage_votes_and_bigrams_multi_with_weights(
                    &sub_tw,
                    &sub_bw,
                    global_avg_gl,
                    global_avg_dg,
                    k,
                    bg_k,
                )
            })
            .collect();

        let mut merged_pv: Vec<Vec<Hit>> = (0..n_q)
            .map(|_| Vec::with_capacity(self.shards.len() * k))
            .collect();
        let mut merged_bg: Vec<Vec<Hit>> = (0..n_q)
            .map(|_| Vec::with_capacity(self.shards.len() * bg_k))
            .collect();
        for res in per_shard {
            let shard_lists = res?;
            for (qi, (pv, bg)) in shard_lists.into_iter().enumerate() {
                merged_pv[qi].extend(pv);
                merged_bg[qi].extend(bg);
            }
        }
        let mut out = Vec::with_capacity(n_q);
        for (mp, mb) in merged_pv.into_iter().zip(merged_bg.into_iter()) {
            let pv = merge_top_k_hits(mp, k)?;
            let bg = if bg_k > 0 {
                merge_top_k_hits(mb, bg_k)?
            } else {
                Vec::new()
            };
            out.push((pv, bg));
        }
        Ok(out)
    }

    fn search_sem_vec_candidates_multi(
        &self,
        queries: &[&str],
        sub_cand_ids: &[Vec<&str>],
        k: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let n_q = queries.len();
        let Some(assoc) = self.ensure_assoc()? else {
            return Ok(vec![Vec::new(); n_q]);
        };
        let global_qs: Option<Vec<Option<(Vec<i8>, f32)>>> = if assoc.has_nonzero_pc1() {
            let mut v = Vec::with_capacity(n_q);
            for &q in queries {
                v.push(embed_sem_query(q, assoc, &assoc.pc1, manifest.total_docs)?);
            }
            Some(v)
        } else {
            None
        };
        let score_shard = |shard: &Store<PrefixedBlob<B>>| -> Result<Vec<Vec<Hit>>> {
            let Some(sv) = shard.ensure_sem_vecs()? else {
                return Ok(vec![Vec::new(); n_q]);
            };
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            if let Some(ref gqs) = global_qs {
                shard.search_sem_vec_candidates_multi_with_qs(sub_cand_ids, gqs, k)
            } else if assoc.has_nonzero_pc1() {
                Ok(vec![Vec::new(); n_q])
            } else {
                let mut qs = Vec::with_capacity(n_q);
                for &q in queries {
                    qs.push(embed_sem_query(q, assoc, &sv.pc1, manifest.total_docs)?);
                }
                shard.search_sem_vec_candidates_multi_with_qs(sub_cand_ids, &qs, k)
            }
        };
        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<Vec<Vec<Hit>>>> = self.shards.par_iter().map(score_shard).collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<Vec<Vec<Hit>>>> = self.shards.iter().map(score_shard).collect();
        let mut merged: Vec<Vec<Hit>> = (0..n_q)
            .map(|_| Vec::with_capacity(self.shards.len() * k))
            .collect();
        for res in per_shard {
            for (qi, hits) in res?.into_iter().enumerate() {
                merged[qi].extend(hits);
            }
        }
        let mut out = Vec::with_capacity(n_q);
        for m in merged {
            out.push(merge_top_k_hits(m, k)?);
        }
        Ok(out)
    }

    fn search_sem_vec_multi(&self, queries: &[&str], k: usize) -> Result<Vec<Vec<Hit>>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let n_q = queries.len();
        let Some(assoc) = self.ensure_assoc()? else {
            return Ok(vec![Vec::new(); n_q]);
        };
        let mut any_sem = false;
        for shard in &self.shards {
            if shard.ensure_sem_vecs()?.is_some() {
                any_sem = true;
            }
        }
        if !any_sem {
            return Ok(vec![Vec::new(); n_q]);
        }
        let global_qs: Option<Vec<Option<(Vec<i8>, f32)>>> = if assoc.has_nonzero_pc1() {
            let mut v = Vec::with_capacity(n_q);
            for &q in queries {
                v.push(embed_sem_query(q, assoc, &assoc.pc1, manifest.total_docs)?);
            }
            Some(v)
        } else {
            None
        };
        let score_shard = |shard: &Store<PrefixedBlob<B>>| -> Result<Vec<Vec<Hit>>> {
            let Some(sv) = shard.ensure_sem_vecs()? else {
                return Ok(vec![Vec::new(); n_q]);
            };
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            if let Some(ref gqs) = global_qs {
                shard.search_sem_vec_multi_with_qs(gqs, k)
            } else if assoc.has_nonzero_pc1() {
                Ok(vec![Vec::new(); n_q])
            } else {
                let mut qs = Vec::with_capacity(n_q);
                for &q in queries {
                    qs.push(embed_sem_query(q, assoc, &sv.pc1, manifest.total_docs)?);
                }
                shard.search_sem_vec_multi_with_qs(&qs, k)
            }
        };
        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<Vec<Vec<Hit>>>> = self.shards.par_iter().map(score_shard).collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<Vec<Vec<Hit>>>> = self.shards.iter().map(score_shard).collect();
        let mut merged: Vec<Vec<Hit>> = (0..n_q)
            .map(|_| Vec::with_capacity(self.shards.len() * k))
            .collect();
        for res in per_shard {
            for (qi, hits) in res?.into_iter().enumerate() {
                merged[qi].extend(hits);
            }
        }
        let mut out = Vec::with_capacity(n_q);
        for m in merged {
            out.push(merge_top_k_hits(m, k)?);
        }
        Ok(out)
    }

    fn search_hash_vec_multi(&self, queries: &[&str], k: usize) -> Result<Vec<Vec<Hit>>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let n_q = queries.len();
        if manifest.total_docs == 0 || n_q == 0 || k == 0 {
            return Ok(vec![Vec::new(); n_q]);
        }
        // Fastest 1.14M-scalable path: if compact `g/vec_ivf.bin` (ExtRaBitQ3 IVF) exists,
        // score all sub-queries directly without ever loading `g/post.bin` or shard `vectors.bin`.
        if let Some(gv) = self.ensure_global_vec()? {
            if gv.header.is_hash_vec() && gv.header.total_docs == manifest.total_docs {
                let mut out = Vec::with_capacity(n_q);
                for &q in queries {
                    let ranked = gv.search_text(q, k, None)?;
                    out.push(
                        ranked
                            .into_iter()
                            .filter_map(|(gid, score)| {
                                self.global_doc_id(gid).map(|id| Hit {
                                    id: id.to_owned(),
                                    score,
                                })
                            })
                            .collect(),
                    );
                }
                return Ok(out);
            }
        }
        // If global index (`g/`) is present, reuse the O(1)-bounded global routed path per sub-query.
        if let Some(gstore) = self.ensure_global()? {
            if gstore.ids().total_docs == manifest.total_docs
                && gstore.ids().shard_names.len() == self.shards.len()
            {
                let mut out = Vec::with_capacity(n_q);
                let mut all_routed = true;
                for &q in queries {
                    if let Some(hits) = self.search_hash_vec_global_routed(gstore, manifest, q, k)? {
                        out.push(hits);
                    } else {
                        all_routed = false;
                        break;
                    }
                }
                if all_routed {
                    return Ok(out);
                }
            }
        }

        if self.shards.iter().any(|s| !s.is_vec_loaded()) {
            #[cfg(feature = "parallel")]
            {
                let load_res: Vec<Result<()>> = self
                    .shards
                    .par_iter()
                    .map(|s| s.ensure_vec_loaded())
                    .collect();
                for r in load_res {
                    r?;
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                for s in &self.shards {
                    s.ensure_vec_loaded()?;
                }
            }
        }

        let global_trigram_idf = self.ensure_global_trigram_idf()?;
        let mut df_cache: HashMap<String, u32> = HashMap::new();
        let qvecs: Vec<Option<[i8; VEC_DIM]>> = queries
            .iter()
            .map(|&q| {
                embed_query(q, manifest.total_docs, global_trigram_idf, |term| {
                    if let Some(&cached) = df_cache.get(term) {
                        return cached;
                    }
                    let mut sum = 0u32;
                    for (si, shard) in self.shards.iter().enumerate() {
                        if let Some(bf) = self.blooms.get(si) {
                            if !bf.may_contain(term.as_bytes()) {
                                continue;
                            }
                        }
                        if let Ok(df) = shard.term_df(term) {
                            sum = sum.saturating_add(df);
                        }
                    }
                    df_cache.insert(term.to_owned(), sum);
                    sum
                })
            })
            .collect();

        let q_words_list: Vec<Vec<_>> = qvecs
            .iter()
            .map(|opt| match opt {
                Some(qv) => compile_query_word_masks(qv),
                None => Vec::new(),
            })
            .collect();
        let top_m = COARSE_TOP_M.max(k * 16).min(2048);

        // Single parallel tile scan across shards evaluating all active sub-queries per tile.
        #[cfg(feature = "parallel")]
        let shard_coarse_res: Vec<Result<Vec<Vec<(u32, i32)>>>> = self
            .shards
            .par_iter()
            .map(|s| s.coarse_vec_candidates_multi(&q_words_list, top_m))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let shard_coarse_res: Vec<Result<Vec<Vec<(u32, i32)>>>> = self
            .shards
            .iter()
            .map(|s| s.coarse_vec_candidates_multi(&q_words_list, top_m))
            .collect();

        let mut global_coarse_all: Vec<Vec<(usize, u32, i32)>> = (0..n_q)
            .map(|_| Vec::with_capacity(self.shards.len() * top_m))
            .collect();
        for (si, res) in shard_coarse_res.into_iter().enumerate() {
            for (qi, list) in res?.into_iter().enumerate() {
                for (vi, cs) in list {
                    global_coarse_all[qi].push((si, vi, cs));
                }
            }
        }

        let cmp_c = |a: &(usize, u32, i32), b: &(usize, u32, i32)| -> Ordering {
            b.2.cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        };
        let cmp = |a: &((usize, u32), f32), b: &((usize, u32), f32)| -> Ordering {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0 .0.cmp(&b.0 .0))
                .then_with(|| a.0 .1.cmp(&b.0 .1))
        };

        let rescore_one = |(qi, mut global_coarse): (usize, Vec<(usize, u32, i32)>)| -> Result<Vec<Hit>> {
            let Some(ref qvec) = qvecs[qi] else {
                return Ok(Vec::new());
            };
            if global_coarse.is_empty() {
                #[cfg(feature = "parallel")]
                let fallback_res: Vec<Result<Vec<Hit>>> = self
                    .shards
                    .par_iter()
                    .map(|s| s.cosine_top_k_with_qvec(qvec, k))
                    .collect();
                #[cfg(not(feature = "parallel"))]
                let fallback_res: Vec<Result<Vec<Hit>>> = self
                    .shards
                    .iter()
                    .map(|s| s.cosine_top_k_with_qvec(qvec, k))
                    .collect();
                let mut merged = Vec::with_capacity(self.shards.len() * k);
                for r in fallback_res {
                    merged.extend(r?);
                }
                return merge_top_k_hits(merged, k);
            }
            if global_coarse.len() > top_m {
                global_coarse.select_nth_unstable_by(top_m, cmp_c);
                global_coarse.truncate(top_m);
            }
            let mut q_lo = [0i8; VEC_DIM / 2];
            let mut q_hi = [0i8; VEC_DIM / 2];
            for i in 0..(VEC_DIM / 2) {
                q_lo[i] = qvec[2 * i];
                q_hi[i] = qvec[2 * i + 1];
            }
            let global_max_coarse = global_coarse
                .iter()
                .map(|x| x.2)
                .max()
                .unwrap_or(1)
                .max(1) as f32;
            let mut doc_best: HashMap<(usize, u32), f32> = HashMap::with_capacity(top_m);
            for &(si, vi, cs) in &global_coarse {
                let (doc_idx, cos) = self.shards[si].rescore_vec_chunk(vi, &q_lo, &q_hi)?;
                let blended = cos + 0.30 * (cs as f32 / global_max_coarse);
                doc_best
                    .entry((si, doc_idx))
                    .and_modify(|cur| {
                        if blended > *cur {
                            *cur = blended;
                        }
                    })
                    .or_insert(blended);
            }
            let mut scored: Vec<((usize, u32), f32)> = doc_best.into_iter().collect();
            if scored.len() > k {
                scored.select_nth_unstable_by(k, cmp);
                scored.truncate(k);
            }
            scored.sort_unstable_by(cmp);
            Ok(scored
                .into_iter()
                .map(|((si, di), score)| Hit {
                    id: self.shards[si].doc_id_at(di).to_owned(),
                    score,
                })
                .collect())
        };
        #[cfg(feature = "parallel")]
        let out_res: Vec<Result<Vec<Hit>>> = global_coarse_all
            .into_par_iter()
            .enumerate()
            .map(rescore_one)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out_res: Vec<Result<Vec<Hit>>> = global_coarse_all
            .into_iter()
            .enumerate()
            .map(rescore_one)
            .collect();
        let mut out = Vec::with_capacity(n_q);
        for r in out_res {
            out.push(r?);
        }
        Ok(out)
    }

    /// Execute a warm search across all shards (in parallel when the `parallel` feature is enabled).
    pub fn search(&self, query: &Query) -> Result<Vec<Hit>> {
        if self.shards.is_empty() || query.k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search(query);
        }
        if self.has_any_tombstones()? {
            return self.search_with_tombstones(query);
        }
        self.search_unfiltered(query)
    }

    /// Execute a warm search across all shards filtered by exact or prefix `repo_filter`.
    /// Skips shards with no matching repositories and honors all tombstones; zero overhead when unused.
    pub fn search_with_repo(&self, query: &Query, repo_filter: &str) -> Result<Vec<Hit>> {
        let filter = repo_filter.trim();
        if filter.is_empty() {
            return self.search(query);
        }
        if self.shards.is_empty() || query.k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_with_repo(query, filter);
        }
        // Quick shard-level check: if no shard has a matching repo, return immediately.
        let mut any_shard = false;
        for shard in &self.shards {
            if shard.has_repo_match(filter)? {
                any_shard = true;
                break;
            }
        }
        if !any_shard {
            return Ok(Vec::new());
        }
        let total = self.total_docs() as usize;
        if total == 0 {
            return Ok(Vec::new());
        }
        let mut want = (query.k.saturating_mul(16)).max(64).min(total);
        loop {
            let mut hits = self.search_unfiltered(&Query::new(&query.text, query.mode, want))?;
            let raw_len = hits.len();
            let mut kept = Vec::with_capacity(hits.len().min(query.k));
            for h in hits.drain(..) {
                if self.is_id_tombstoned(&h.id)? {
                    continue;
                }
                if self
                    .doc_repo(&h.id)?
                    .as_deref()
                    .is_some_and(|r| crate::format::matches_repo_filter(r, filter))
                {
                    kept.push(h);
                    if kept.len() >= query.k {
                        return Ok(kept);
                    }
                }
            }
            if want >= total || (query.mode != Mode::Hybrid && raw_len < want) {
                return Ok(kept);
            }
            want = want.saturating_mul(4).min(total);
        }
    }

    fn retain_live_hits(&self, hits: &mut Vec<Hit>) -> Result<()> {
        let mut live = Vec::with_capacity(hits.len());
        for h in hits.drain(..) {
            if !self.is_id_tombstoned(&h.id)? {
                live.push(h);
            }
        }
        *hits = live;
        Ok(())
    }

    fn search_with_tombstones(&self, query: &Query) -> Result<Vec<Hit>> {
        let total = self.total_docs() as usize;
        let tomb_cnt = self.tombstone_count()?;
        if total == 0 || tomb_cnt >= total {
            return Ok(Vec::new());
        }
        match query.mode {
            Mode::Keyword | Mode::Vector => {
                let mut want = (query.k + tomb_cnt.min(query.k.max(16) * 4)).min(total);
                loop {
                    let mut hits = match query.mode {
                        Mode::Keyword => self.search_kw(&query.text, want)?,
                        Mode::Vector => self.search_vec(&query.text, want)?,
                        Mode::Hybrid => unreachable!(),
                    };
                    self.retain_live_hits(&mut hits)?;
                    if hits.len() >= query.k || want >= total {
                        hits.truncate(query.k);
                        return Ok(hits);
                    }
                    want = want.saturating_mul(4).min(total);
                }
            }
            Mode::Hybrid => {
                let extra = tomb_cnt.min(500);
                let cand_k = ((query.k + extra) * 10).max(500).min(total.max(500));
                let total_sem_vecs = self.total_sem_vecs()?;
                let use_prefilter = total_sem_vecs > SEM_PREFILTER_VECS_THRESHOLD;
                let fetch_k = if use_prefilter {
                    cand_k.max(SEM_PREFILTER_TOP_K)
                } else {
                    cand_k
                };
                let (mut kw_hits, mut pass_hits, mut bg_hits) = if self.has_passage_indexes()? {
                    let kh = self.search_kw(&query.text, fetch_k)?;
                    let (ph, bh) =
                        self.search_passage_votes_and_bigrams(&query.text, fetch_k, cand_k)?;
                    (kh, ph, bh)
                } else {
                    let (kh, ph) = self.search_kw_and_pass(&query.text, fetch_k, fetch_k)?;
                    (kh, ph, Vec::new())
                };
                let mut hash_hits = self.search_hash_vec(&query.text, fetch_k)?;
                self.retain_live_hits(&mut kw_hits)?;
                self.retain_live_hits(&mut pass_hits)?;
                self.retain_live_hits(&mut bg_hits)?;
                self.retain_live_hits(&mut hash_hits)?;
                let mut sem_hits = if use_prefilter {
                    let mut cand_ids: Vec<&str> =
                        Vec::with_capacity(kw_hits.len() + pass_hits.len() + hash_hits.len());
                    for h in &kw_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    for h in &pass_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    for h in &hash_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    self.search_sem_vec_candidates(&query.text, &cand_ids, cand_k)?
                } else {
                    self.search_sem_vec(&query.text, cand_k)?
                };
                self.retain_live_hits(&mut sem_hits)?;
                let base_cand_k = (query.k * 10).max(500);
                kw_hits.truncate(base_cand_k);
                pass_hits.truncate(base_cand_k);
                bg_hits.truncate(base_cand_k);
                hash_hits.truncate(base_cand_k);
                sem_hits.truncate(base_cand_k);
                let oov_frac = self
                    .ensure_assoc()?
                    .map(|a| query_oov_fraction(&query.text, a))
                    .unwrap_or(0.0);
                let mut fused = hybrid_fuse_adaptive_with_bigrams(
                    &query.text,
                    oov_frac,
                    &kw_hits,
                    &pass_hits,
                    &bg_hits,
                    &hash_hits,
                    &sem_hits,
                    query.k,
                );
                self.retain_live_hits(&mut fused)?;
                Ok(fused)
            }
        }
    }

    fn search_unfiltered(&self, query: &Query) -> Result<Vec<Hit>> {
        match query.mode {
            Mode::Keyword => self.search_kw(&query.text, query.k),
            Mode::Vector => self.search_vec(&query.text, query.k),
            Mode::Hybrid => {
                let cand_k = (query.k * 10).max(500);
                let total_sem_vecs = self.total_sem_vecs()?;
                let use_prefilter = total_sem_vecs > SEM_PREFILTER_VECS_THRESHOLD;
                let fetch_k = if use_prefilter {
                    cand_k.max(SEM_PREFILTER_TOP_K)
                } else {
                    cand_k
                };
                let (mut kw_hits, mut pass_hits, mut bg_hits) = if self.has_passage_indexes()? {
                    let kh = self.search_kw(&query.text, fetch_k)?;
                    let (ph, bh) = self.search_passage_votes_and_bigrams(&query.text, fetch_k, cand_k)?;
                    (kh, ph, bh)
                } else {
                    let (kh, ph) = self.search_kw_and_pass(&query.text, fetch_k, fetch_k)?;
                    (kh, ph, Vec::new())
                };
                let mut hash_hits = self.search_hash_vec(&query.text, fetch_k)?;
                let sem_hits = if use_prefilter {
                    let mut cand_ids: Vec<&str> =
                        Vec::with_capacity(kw_hits.len() + pass_hits.len() + hash_hits.len());
                    for h in &kw_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    for h in &pass_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    for h in &hash_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    self.search_sem_vec_candidates(&query.text, &cand_ids, cand_k)?
                } else {
                    self.search_sem_vec(&query.text, cand_k)?
                };
                kw_hits.truncate(cand_k);
                pass_hits.truncate(cand_k);
                bg_hits.truncate(cand_k);
                hash_hits.truncate(cand_k);
                let oov_frac = self
                    .ensure_assoc()?
                    .map(|a| query_oov_fraction(&query.text, a))
                    .unwrap_or(0.0);
                Ok(hybrid_fuse_adaptive_with_bigrams(
                    &query.text,
                    oov_frac,
                    &kw_hits,
                    &pass_hits,
                    &bg_hits,
                    &hash_hits,
                    &sem_hits,
                    query.k,
                ))
            }
        }
    }

    fn has_passage_indexes(&self) -> Result<bool> {
        if self.shards.iter().any(|s| !s.is_passages_loaded()) {
            #[cfg(feature = "parallel")]
            {
                let res: Vec<Result<()>> = self
                    .shards
                    .par_iter()
                    .map(|s| {
                        let _ = s.ensure_passages()?;
                        Ok(())
                    })
                    .collect();
                for r in res {
                    r?;
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                for s in &self.shards {
                    let _ = s.ensure_passages()?;
                }
            }
        }
        for s in &self.shards {
            if s.ensure_passages()?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn search_passage_votes_and_bigrams(&self, q: &str, k: usize, bg_k: usize) -> Result<(Vec<Hit>, Vec<Hit>)> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 || (k == 0 && bg_k == 0) {
            return Ok((Vec::new(), Vec::new()));
        }
        let q_fps = extract_query_fps(q);
        if q_fps.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut global_dfs = vec![0u32; q_fps.len()];
        let mut global_gdfs = vec![0u32; q_fps.len()];
        let mut any_omitted = vec![false; q_fps.len()];
        let mut sum_gl: f64 = 0.0;
        let mut sum_groups: u64 = 0;
        let mut sum_docs: u64 = 0;
        let mut bg_buckets: u32 = 0;
        for shard in &self.shards {
            if let Some(pidx) = shard.ensure_passages()? {
                sum_gl += (pidx.avg_group_len as f64) * (pidx.num_groups as f64);
                sum_groups += pidx.num_groups as u64;
                sum_docs += pidx.num_docs as u64;
                if bg_buckets == 0 && pidx.has_bigrams() {
                    bg_buckets = pidx.bg_buckets;
                }
                for (ti, &fp) in q_fps.iter().enumerate() {
                    let (d, g, om) = pidx.term_doc_and_group_df(fp);
                    global_dfs[ti] = global_dfs[ti].saturating_add(d);
                    global_gdfs[ti] = global_gdfs[ti].saturating_add(g);
                    if om {
                        any_omitted[ti] = true;
                    }
                }
            }
        }
        if sum_groups == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let global_avg_gl = (sum_gl / sum_groups as f64) as f32;
        let global_avg_dg = (sum_groups as f64 / sum_docs.max(1) as f64) as f32;
        let term_weights = compute_passage_term_weights_with_groups(
            &q_fps,
            &global_dfs,
            &global_gdfs,
            &any_omitted,
            manifest.total_docs,
            sum_groups,
        );
        if term_weights.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let bg_weights = if bg_k > 0 && bg_buckets > 0 {
            let q_bgs = extract_query_bigrams(q, &term_weights, bg_buckets);
            let mut global_bg_dfs = vec![0u32; q_bgs.len()];
            for shard in &self.shards {
                if let Some(pidx) = shard.ensure_passages()? {
                    if pidx.bg_buckets == bg_buckets {
                        for (bi, &(_, _, bk)) in q_bgs.iter().enumerate() {
                            global_bg_dfs[bi] = global_bg_dfs[bi].saturating_add(pidx.bg_bucket_df(bk));
                        }
                    }
                }
            }
            compute_bigram_weights(&q_bgs, &global_bg_dfs, manifest.total_docs)
        } else {
            Vec::new()
        };
        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<(Vec<Hit>, Vec<Hit>)>> = self
            .shards
            .par_iter()
            .map(|s| {
                s.search_passage_votes_and_bigrams_with_weights(
                    &term_weights,
                    &bg_weights,
                    global_avg_gl,
                    global_avg_dg,
                    k,
                    bg_k,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<(Vec<Hit>, Vec<Hit>)>> = self
            .shards
            .iter()
            .map(|s| {
                s.search_passage_votes_and_bigrams_with_weights(
                    &term_weights,
                    &bg_weights,
                    global_avg_gl,
                    global_avg_dg,
                    k,
                    bg_k,
                )
            })
            .collect();
        let mut merged_pv = Vec::with_capacity(self.shards.len() * k);
        let mut merged_bg = Vec::with_capacity(self.shards.len() * bg_k);
        for r in per_shard {
            let (pv, bg) = r?;
            merged_pv.extend(pv);
            merged_bg.extend(bg);
        }
        let out_pv = merge_top_k_hits(merged_pv, k)?;
        let out_bg = if bg_k > 0 {
            merge_top_k_hits(merged_bg, bg_k)?
        } else {
            Vec::new()
        };
        Ok((out_pv, out_bg))
    }

    fn global_avg_passage_dl(&self) -> f32 {
        let mut sum_plen: f64 = 0.0;
        let mut sum_pcnt: usize = 0;
        for s in &self.shards {
            let m = s.meta();
            if m.has_passage_field && !m.passage_lens_q.is_empty() {
                sum_plen += (m.avg_passage_dl as f64) * (m.passage_lens_q.len() as f64);
                sum_pcnt += m.passage_lens_q.len();
            }
        }
        if sum_pcnt > 0 {
            (sum_plen / sum_pcnt as f64) as f32
        } else {
            256.0
        }
    }

    fn search_kw(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let (kw, _) = self.search_kw_and_pass(q, k, 0)?;
        Ok(kw)
    }

    fn search_kw_and_pass(&self, q: &str, kw_k: usize, pass_k: usize) -> Result<(Vec<Hit>, Vec<Hit>)> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 || (kw_k == 0 && pass_k == 0) {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
        tokenize(q, |tok| {
            *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
        });
        if qtf_map.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let qterms: Vec<(&str, u32)> = qtf_map.iter().map(|(s, &c)| (s.as_str(), c)).collect();

        // Determine per-shard candidate terms after Bloom check; skip entire shard if none pass.
        let mut active_shards: Vec<(usize, Vec<usize>)> = Vec::with_capacity(self.shards.len());
        for si in 0..self.shards.len() {
            let bf = self.blooms.get(si);
            let mut term_indices = Vec::with_capacity(qterms.len());
            for (ti, &(t, _)) in qterms.iter().enumerate() {
                if bf.map(|b| b.may_contain(t.as_bytes())).unwrap_or(true) {
                    term_indices.push(ti);
                }
            }
            if !term_indices.is_empty() {
                active_shards.push((si, term_indices));
            }
        }
        if active_shards.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        // Ensure warm keyword indexes are loaded on active shards (fast path avoids Rayon barrier once warm).
        if active_shards.iter().any(|(si, _)| !self.shards[*si].is_kw_loaded()) {
            #[cfg(feature = "parallel")]
            {
                let load_res: Vec<Result<()>> = active_shards
                    .par_iter()
                    .map(|(si, _)| self.shards[*si].ensure_kw_loaded())
                    .collect();
                for r in load_res {
                    r?;
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                for (si, _) in &active_shards {
                    self.shards[*si].ensure_kw_loaded()?;
                }
            }
        }

        // Compute exact global DF by summing per-shard DF across all active shards.
        let mut global_dfs = vec![0u32; qterms.len()];
        for (si, term_indices) in &active_shards {
            let shard = &self.shards[*si];
            for &ti in term_indices {
                global_dfs[ti] = global_dfs[ti].saturating_add(shard.term_df(qterms[ti].0)?);
            }
        }

        let max_common_df = ((manifest.total_docs as u64) * 85 / 100) as u32;
        let non_common_count = global_dfs
            .iter()
            .filter(|&&df| df > 0 && df <= max_common_df)
            .count();
        let skip_common = non_common_count >= 2;

        let mut term_weights_owned: BTreeMap<String, f32> = BTreeMap::new();
        for (ti, &(term, qtf)) in qterms.iter().enumerate() {
            let df = global_dfs[ti];
            if df == 0 || (skip_common && df > max_common_df) {
                continue;
            }
            let qtf_f = qtf as f32;
            let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
            let w_idf = idf(manifest.total_docs, df) * qw;
            term_weights_owned.insert(term.to_owned(), w_idf);
        }
        if term_weights_owned.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let term_weights: Vec<(&str, f32)> = term_weights_owned
            .iter()
            .map(|(t, &w)| (t.as_str(), w))
            .collect();

        let global_avg_dl = manifest.avg_weighted_doc_len;
        let global_avg_user_dl = if manifest.total_user_dl > 0 && manifest.user_docs > 0 {
            manifest.avg_user_doc_len
        } else {
            0.0
        };
        let global_avg_key_dl = if manifest.total_key_dl > 0 && manifest.key_docs > 0 {
            manifest.avg_key_doc_len
        } else {
            0.0
        };

        let global_avg_passage_dl = self.global_avg_passage_dl();
        let shard_indices: Vec<usize> = active_shards.iter().map(|&(si, _)| si).collect();

        #[cfg(feature = "parallel")]
        let per_shard_hits: Vec<Result<(Vec<Hit>, Vec<Hit>)>> = shard_indices
            .par_iter()
            .map(|&si| {
                self.shards[si].search_kw_and_pass_with_weights(
                    &term_weights,
                    global_avg_dl,
                    global_avg_user_dl,
                    global_avg_key_dl,
                    global_avg_passage_dl,
                    kw_k,
                    pass_k,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard_hits: Vec<Result<(Vec<Hit>, Vec<Hit>)>> = shard_indices
            .iter()
            .map(|&si| {
                self.shards[si].search_kw_and_pass_with_weights(
                    &term_weights,
                    global_avg_dl,
                    global_avg_user_dl,
                    global_avg_key_dl,
                    global_avg_passage_dl,
                    kw_k,
                    pass_k,
                )
            })
            .collect();

        let mut merged_kw: Vec<Hit> = Vec::with_capacity(shard_indices.len() * kw_k);
        let mut merged_pass: Vec<Hit> = Vec::with_capacity(shard_indices.len() * pass_k);
        for res in per_shard_hits {
            let (kh, ph) = res?;
            merged_kw.extend(kh);
            merged_pass.extend(ph);
        }
        Ok((
            merge_top_k_hits(merged_kw, kw_k)?,
            merge_top_k_hits(merged_pass, pass_k)?,
        ))
    }

    fn total_sem_vecs(&self) -> Result<usize> {
        if self.ensure_assoc()?.is_none() {
            return Ok(0);
        }
        let mut tot = 0usize;
        for shard in &self.shards {
            if let Some(sv) = shard.ensure_sem_vecs()? {
                tot = tot.saturating_add(sv.num_vecs as usize);
            }
        }
        Ok(tot)
    }

    fn search_sem_vec_candidates(
        &self,
        q: &str,
        cand_ids: &[&str],
        k: usize,
    ) -> Result<Vec<Hit>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let Some(assoc) = self.ensure_assoc()? else {
            return Ok(Vec::new());
        };
        if cand_ids.is_empty() {
            return Ok(Vec::new());
        }
        let global_q = if assoc.has_nonzero_pc1() {
            embed_sem_query(q, assoc, &assoc.pc1, manifest.total_docs)?
        } else {
            None
        };
        let score_shard = |shard: &Store<PrefixedBlob<B>>| -> Result<Vec<Hit>> {
            let Some(sv) = shard.ensure_sem_vecs()? else {
                return Ok(Vec::new());
            };
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            if let Some((ref q_i8, q_sc)) = global_q {
                shard.search_sem_vec_candidates_with_q(cand_ids, q_i8, q_sc, k)
            } else if assoc.has_nonzero_pc1() {
                Ok(Vec::new())
            } else {
                let Some((q_i8, q_sc)) = embed_sem_query(q, assoc, &sv.pc1, manifest.total_docs)?
                else {
                    return Ok(Vec::new());
                };
                shard.search_sem_vec_candidates_with_q(cand_ids, &q_i8, q_sc, k)
            }
        };
        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<Vec<Hit>>> = self.shards.par_iter().map(score_shard).collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<Vec<Hit>>> = self.shards.iter().map(score_shard).collect();
        let mut merged = Vec::with_capacity(self.shards.len() * k);
        for r in per_shard {
            merged.extend(r?);
        }
        merge_top_k_hits(merged, k)
    }

    fn search_sem_vec(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        let Some(assoc) = self.ensure_assoc()? else {
            return Ok(Vec::new());
        };
        let mut any_sem = false;
        for shard in &self.shards {
            if shard.ensure_sem_vecs()?.is_some() {
                any_sem = true;
            }
        }
        if !any_sem {
            return Ok(Vec::new());
        }
        let global_q = if assoc.has_nonzero_pc1() {
            embed_sem_query(q, assoc, &assoc.pc1, manifest.total_docs)?
        } else {
            None
        };
        let score_shard = |shard: &Store<PrefixedBlob<B>>| -> Result<Vec<Hit>> {
            let Some(sv) = shard.ensure_sem_vecs()? else {
                return Ok(Vec::new());
            };
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            if let Some((ref q_i8, q_sc)) = global_q {
                shard.search_sem_vec_with_q(q_i8, q_sc, k)
            } else if assoc.has_nonzero_pc1() {
                Ok(Vec::new())
            } else {
                let Some((q_i8, q_sc)) = embed_sem_query(q, assoc, &sv.pc1, manifest.total_docs)?
                else {
                    return Ok(Vec::new());
                };
                shard.search_sem_vec_with_q(&q_i8, q_sc, k)
            }
        };
        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<Vec<Hit>>> = self.shards.par_iter().map(score_shard).collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<Vec<Hit>>> = self.shards.iter().map(score_shard).collect();
        let mut merged = Vec::with_capacity(self.shards.len() * k);
        for r in per_shard {
            merged.extend(r?);
        }
        merge_top_k_hits(merged, k)
    }

    fn search_vec(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let has_sem = self.ensure_assoc()?.is_some();
        let cand_k = if has_sem { k.max(60) } else { k };
        let hash_hits = self.search_hash_vec(q, cand_k)?;
        let sem_hits = if has_sem {
            self.search_sem_vec(q, cand_k)?
        } else {
            Vec::new()
        };
        if sem_hits.is_empty() {
            let mut h = hash_hits;
            h.truncate(k);
            return Ok(h);
        }
        if hash_hits.is_empty() {
            let mut s = sem_hits;
            s.truncate(k);
            return Ok(s);
        }
        Ok(rrf_fuse_weighted(
            &hash_hits,
            1.0 - SEM_VEC_RRF_WEIGHT,
            &sem_hits,
            SEM_VEC_RRF_WEIGHT,
            HYBRID_RRF_K,
            k,
        ))
    }

    fn search_hash_vec_global_routed(
        &self,
        gstore: &GlobalStore<ArcBlob<B>>,
        manifest: &Manifest,
        q: &str,
        k: usize,
    ) -> Result<Option<Vec<Hit>>> {
        // Safety guard for 1M+ stores lacking `g/vec_ivf.bin`: NEVER download multi-GB
        // `g/post.bin` + all shards' `vectors.bin` (~13.1 GB) into RAM! Route through bounded
        // demand-paged `cold_search_global_vec_with_ids` instead.
        const MAX_RESIDENT_GLOBAL_POST_BYTES: u64 = 256 * 1024 * 1024;
        let post_len = self
            .blob
            .blob_len(crate::global::GLOBAL_POST_FILE)
            .unwrap_or(0);
        if manifest.total_docs > GLOBAL_VEC_FALLBACK_BITPLANE_MAX_DOCS
            || post_len > MAX_RESIDENT_GLOBAL_POST_BYTES
        {
            let global_trigram_idf = self.ensure_global_trigram_idf()?;
            let hits = cold_search_global_vec_with_ids(
                self.blob.as_ref(),
                gstore.ids(),
                global_trigram_idf,
                q,
                k,
                default_cold_vec_max_shards(),
            )?;
            return Ok(Some(hits));
        }

        // Warm-load global index + raw per-shard 4-bit vectors only (no per-shard dict.bin
        // and no 40 MB / 4.5 GB bits_pn bitplane matrix).
        gstore.ensure_warm_loaded()?;
        if !self.raw_vecs_loaded.load(AtomicOrdering::Acquire) {
            if self.shards.iter().any(|s| !s.is_raw_vec_loaded()) {
                #[cfg(feature = "parallel")]
                {
                    let load_res: Vec<Result<()>> = self
                        .shards
                        .par_iter()
                        .map(|s| s.ensure_raw_vec_loaded())
                        .collect();
                    for r in load_res {
                        r?;
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    for s in &self.shards {
                        s.ensure_raw_vec_loaded()?;
                    }
                }
            }
            self.raw_vecs_loaded.store(true, AtomicOrdering::Release);
        }

        let global_trigram_idf = self.ensure_global_trigram_idf()?;
        let cand_k = k.max(GLOBAL_VEC_CAND_DOCS);

        GLOBAL_VEC_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let GlobalVecScratch {
                cand_gdocs,
                term_buf,
                terms,
                vec_f32,
                tri_contribs,
                nz_both,
                nz_lo,
                nz_hi,
                cand_locs,
                chunks,
                t8_entries,
                cand_cis,
                cands,
                best_per_cand,
                scored,
            } = &mut *sc;

            gstore.search_kw_doc_ids_and_terms_bounded(
                q,
                cand_k,
                GLOBAL_VEC_MAX_BLOCKS,
                cand_gdocs,
                term_buf,
                terms,
            )?;
            if terms.is_empty() {
                return Ok(Some(Vec::new()));
            }
            if cand_gdocs.is_empty() {
                return if manifest.total_docs > GLOBAL_VEC_FALLBACK_BITPLANE_MAX_DOCS {
                    Ok(Some(Vec::new()))
                } else {
                    Ok(None)
                };
            }

            let Some(q_meta) = embed_query_sparse_nz_meta(
                term_buf,
                terms,
                manifest.total_docs,
                global_trigram_idf,
                vec_f32,
                tri_contribs,
                nz_both,
                nz_lo,
                nz_hi,
            ) else {
                return Ok(Some(Vec::new()));
            };
            if nz_both.is_empty() && nz_lo.is_empty() && nz_hi.is_empty() {
                return Ok(Some(Vec::new()));
            }

            // Sort candidates ascending by global doc ID so shards are visited monotonically
            // and `vectors_i4` is read strictly forward in memory (high L2/TLB hit rate at 1.14M).
            cand_gdocs.sort_unstable();
            cand_locs.clear();
            t8_entries.clear();
            chunks.clear();
            cands.clear();

            let n_shards = self.shard_doc_bases.len();
            let mut idx = 0usize;
            let mut si = 0usize;
            let mut all_t8 = true;
            while idx < cand_gdocs.len() {
                let first_gdoc = cand_gdocs[idx];
                while si + 1 < n_shards && self.shard_doc_bases[si + 1] <= first_gdoc {
                    si += 1;
                }
                let base = self.shard_doc_bases[si];
                let next_base = if si + 1 < n_shards {
                    self.shard_doc_bases[si + 1]
                } else {
                    u32::MAX
                };
                let start_idx = idx;
                let cand_idx_base = cand_locs.len() as u16;
                while idx < cand_gdocs.len() && cand_gdocs[idx] < next_base {
                    let local_di = cand_gdocs[idx].saturating_sub(base);
                    cand_locs.push((si, local_di));
                    idx += 1;
                }
                if all_t8 {
                    match self.shards[si].collect_doc_vec_t8(
                        &cand_gdocs[start_idx..idx],
                        base,
                        cand_idx_base,
                        t8_entries,
                    ) {
                        Ok(true) => {}
                        Ok(false) => {
                            all_t8 = false;
                            t8_entries.clear();
                            break;
                        }
                        Err(e) => {
                            t8_entries.clear();
                            return Err(e);
                        }
                    }
                }
            }
            let (all_monotonic, max_cs, n_chunks_total) = if all_t8 {
                let mcs = unsafe {
                    eval_vec_t8_batch_nz(t8_entries, q_meta, nz_both, nz_lo, nz_hi, cands)
                };
                let nct = t8_entries.iter().map(|e| e.count as usize).sum();
                t8_entries.clear();
                (true, mcs, nct)
            } else {
                cand_locs.clear();
                let mut f_idx = 0usize;
                let mut f_si = 0usize;
                let mut all_mono = true;
                while f_idx < cand_gdocs.len() {
                    let first_gdoc = cand_gdocs[f_idx];
                    while f_si + 1 < n_shards && self.shard_doc_bases[f_si + 1] <= first_gdoc {
                        f_si += 1;
                    }
                    let base = self.shard_doc_bases[f_si];
                    let next_base = if f_si + 1 < n_shards {
                        self.shard_doc_bases[f_si + 1]
                    } else {
                        u32::MAX
                    };
                    let start_idx = f_idx;
                    let cand_idx_base = cand_locs.len() as u16;
                    while f_idx < cand_gdocs.len() && cand_gdocs[f_idx] < next_base {
                        let local_di = cand_gdocs[f_idx].saturating_sub(base);
                        cand_locs.push((f_si, local_di));
                        f_idx += 1;
                    }
                    match self.shards[f_si].collect_doc_vec_chunks(
                        &cand_gdocs[start_idx..f_idx],
                        base,
                        cand_idx_base,
                        chunks,
                    ) {
                        Ok(mono) => all_mono &= mono,
                        Err(e) => {
                            chunks.clear();
                            return Err(e);
                        }
                    }
                }
                if !all_mono {
                    cand_cis.clear();
                }
                let mcs = unsafe {
                    eval_vec_chunk_soa_nz_with_meta(
                        chunks,
                        all_mono,
                        q_meta,
                        nz_both,
                        nz_lo,
                        nz_hi,
                        cands,
                        if all_mono { None } else { Some(cand_cis) },
                    )
                };
                let nct = chunks.len();
                chunks.clear();
                (all_mono, mcs, nct)
            };
            if cands.is_empty() {
                return if manifest.total_docs > GLOBAL_VEC_FALLBACK_BITPLANE_MAX_DOCS {
                    Ok(Some(Vec::new()))
                } else {
                    Ok(None)
                };
            }

            let top_m = COARSE_TOP_M.max(k * 16);
            let inv_max_coarse = 0.30 / (max_cs.max(1) as f32);
            scored.clear();

            if all_monotonic && cands.len() <= top_m {
                // Single register-only pass: `cands` is strictly non-decreasing in `cand_idx`,
                // eliminating `best_per_cand` clear/resize/scatter/rescan completely.
                let mut cur_ci = cands[0].cand_idx;
                let mut cur_best = f32::NEG_INFINITY;
                for c in cands.iter() {
                    let ci = c.cand_idx;
                    if ci != cur_ci {
                        // SAFETY: `cur_ci < cand_locs.len()`.
                        scored.push((unsafe { *cand_locs.get_unchecked(cur_ci as usize) }, cur_best));
                        cur_ci = ci;
                        cur_best = f32::NEG_INFINITY;
                    }
                    let blended = c.cos + (c.cs as f32) * inv_max_coarse;
                    if blended > cur_best {
                        cur_best = blended;
                    }
                }
                scored.push((unsafe { *cand_locs.get_unchecked(cur_ci as usize) }, cur_best));
            } else if all_monotonic && max_cs < 128 && cands.len() < (u16::MAX as usize) {
                // O(n) exact counting-bucket `top_m` selection fused directly into monotonic
                // register-only `scored` emission (zero `best_per_cand` memory traffic).
                let mut hist = [0u16; 128];
                let h_lim = (max_cs as usize).min(127);
                for c in cands.iter() {
                    // SAFETY: `0 < c.cs <= max_cs <= 127`.
                    unsafe {
                        *hist.get_unchecked_mut(c.cs as usize) += 1;
                    }
                }
                let mut acc = 0usize;
                let mut cut_cs = 0i32;
                let mut rem = 0usize;
                for s in (1..=h_lim).rev() {
                    let cnt = hist[s] as usize;
                    if acc + cnt >= top_m {
                        cut_cs = s as i32;
                        rem = top_m - acc;
                        break;
                    }
                    acc += cnt;
                }
                let mut cur_ci = cands[0].cand_idx;
                let mut cur_best = f32::NEG_INFINITY;
                for c in cands.iter() {
                    let ci = c.cand_idx;
                    if ci != cur_ci {
                        if cur_best > f32::NEG_INFINITY {
                            // SAFETY: `cur_ci < cand_locs.len()`.
                            scored.push((
                                unsafe { *cand_locs.get_unchecked(cur_ci as usize) },
                                cur_best,
                            ));
                        }
                        cur_ci = ci;
                        cur_best = f32::NEG_INFINITY;
                    }
                    let cs = c.cs as i32;
                    let is_eq = (cs == cut_cs) as usize;
                    let take_eq = is_eq & ((rem > 0) as usize);
                    rem -= take_eq;
                    let keep = (cs > cut_cs) | (take_eq != 0);
                    let blended = c.cos + (cs as f32) * inv_max_coarse;
                    let cand_val = if keep { blended } else { f32::NEG_INFINITY };
                    if cand_val > cur_best {
                        cur_best = cand_val;
                    }
                }
                if cur_best > f32::NEG_INFINITY {
                    scored.push((
                        unsafe { *cand_locs.get_unchecked(cur_ci as usize) },
                        cur_best,
                    ));
                }
            } else {
                best_per_cand.clear();
                best_per_cand.resize(cand_locs.len(), f32::NEG_INFINITY);
                if cands.len() <= top_m {
                    for c in cands.iter() {
                        let blended = c.cos + (c.cs as f32) * inv_max_coarse;
                        let slot = unsafe { best_per_cand.get_unchecked_mut(c.cand_idx as usize) };
                        if blended > *slot {
                            *slot = blended;
                        }
                    }
                } else if all_monotonic {
                    let mut order: Vec<(u64, usize)> = cands
                        .iter()
                        .enumerate()
                        .map(|(i, c)| ((((c.cs as u32) as u64) << 32) | ((!(i as u32)) as u64), i))
                        .collect();
                    order.select_nth_unstable_by(top_m, |a, b| b.0.cmp(&a.0));
                    for &(_, idx_c) in &order[..top_m] {
                        let c = cands[idx_c];
                        let blended = c.cos + (c.cs as f32) * inv_max_coarse;
                        let slot = &mut best_per_cand[c.cand_idx as usize];
                        if blended > *slot {
                            *slot = blended;
                        }
                    }
                } else {
                    // Cold path for legacy shards with non-monotonic `vec_doc_ids`:
                    // reconstruct exact `(shard_idx, vi)` tie-break IDs.
                    let mut tie_ids: Vec<(u32, u32)> = Vec::with_capacity(n_chunks_total);
                    let mut ti = 0usize;
                    let mut tsi = 0usize;
                    while ti < cand_gdocs.len() {
                        let first_gdoc = cand_gdocs[ti];
                        while tsi + 1 < n_shards && self.shard_doc_bases[tsi + 1] <= first_gdoc {
                            tsi += 1;
                        }
                        let base = self.shard_doc_bases[tsi];
                        let next_base = if tsi + 1 < n_shards {
                            self.shard_doc_bases[tsi + 1]
                        } else {
                            u32::MAX
                        };
                        let s_ti = ti;
                        while ti < cand_gdocs.len() && cand_gdocs[ti] < next_base {
                            ti += 1;
                        }
                        self.shards[tsi].collect_doc_vec_tie_ids(
                            tsi as u32,
                            &cand_gdocs[s_ti..ti],
                            base,
                            &mut tie_ids,
                        )?;
                    }
                    let mut order: Vec<(i16, (u32, u32), usize)> = cands
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (c.cs, tie_ids[cand_cis[i] as usize], i))
                        .collect();
                    order.select_nth_unstable_by(top_m, |a, b| {
                        b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    for &(_, _, idx_c) in &order[..top_m] {
                        let c = cands[idx_c];
                        let blended = c.cos + (c.cs as f32) * inv_max_coarse;
                        let slot = &mut best_per_cand[c.cand_idx as usize];
                        if blended > *slot {
                            *slot = blended;
                        }
                    }
                }
                for (ci, &score) in best_per_cand.iter().enumerate() {
                    if score > f32::NEG_INFINITY {
                        scored.push((cand_locs[ci], score));
                    }
                }
            }
            let cmp = |a: &((usize, u32), f32), b: &((usize, u32), f32)| -> Ordering {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.0 .0.cmp(&b.0 .0))
                    .then_with(|| a.0 .1.cmp(&b.0 .1))
            };
            if scored.len() > k {
                scored.select_nth_unstable_by(k, cmp);
                scored.truncate(k);
            }
            scored.sort_unstable_by(cmp);

            Ok(Some(
                scored
                    .iter()
                    .map(|&((si, di), score)| Hit {
                        id: self.shards[si].doc_id_at(di).to_owned(),
                        score,
                    })
                    .collect(),
            ))
        })
    }

    fn search_hash_vec(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 || k == 0 {
            return Ok(Vec::new());
        }

        // Fastest 1.14M-scalable path: compact Global `ExtRaBitQ3` IVF (`g/vec_ivf.bin`),
        // loading ~113 MB once (never touches `g/post.bin` or per-shard `vectors.bin`).
        if let Some(gv) = self.ensure_global_vec()? {
            if gv.header.is_hash_vec() && gv.header.total_docs == manifest.total_docs {
                let ranked = gv.search_text(q, k, None)?;
                return Ok(ranked
                    .into_iter()
                    .filter_map(|(gid, score)| {
                        self.global_doc_id(gid).map(|id| Hit {
                            id: id.to_owned(),
                            score,
                        })
                    })
                    .collect());
            }
        }

        // Fast 1.14M-scalable coarse-to-fine path when the global index (`g/`) is present:
        // O(1)-bounded Stage-1 candidate routing + O(cand_docs) exact 4-bit chunk rescore.
        // Falls back seamlessly to per-shard bitplane scan if `g/` is absent or query is pure OOV.
        if let Some(gstore) = self.ensure_global()? {
            if gstore.ids().total_docs == manifest.total_docs
                && gstore.ids().shard_names.len() == self.shards.len()
            {
                if let Some(hits) = self.search_hash_vec_global_routed(gstore, manifest, q, k)? {
                    return Ok(hits);
                }
            }
        }

        // Warm-load vectors + dicts on all shards in parallel (fast path avoids Rayon barrier once warm).
        if self.shards.iter().any(|s| !s.is_vec_loaded()) {
            #[cfg(feature = "parallel")]
            {
                let load_res: Vec<Result<()>> = self
                    .shards
                    .par_iter()
                    .map(|s| s.ensure_vec_loaded())
                    .collect();
                for r in load_res {
                    r?;
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                for s in &self.shards {
                    s.ensure_vec_loaded()?;
                }
            }
        }

        let global_trigram_idf = self.ensure_global_trigram_idf()?;

        // Build exact global query vector using summed per-shard DF and exact global trigram IDF.
        let Some(qvec) = embed_query(q, manifest.total_docs, global_trigram_idf, |term| {
            let mut sum = 0u32;
            for (si, shard) in self.shards.iter().enumerate() {
                if let Some(bf) = self.blooms.get(si) {
                    if !bf.may_contain(term.as_bytes()) {
                        continue;
                    }
                }
                if let Ok(df) = shard.term_df(term) {
                    sum = sum.saturating_add(df);
                }
            }
            sum
        }) else {
            return Ok(Vec::new());
        };

        let q_words = compile_query_word_masks(&qvec);
        if q_words.is_empty() {
            return Ok(Vec::new());
        }
        let top_m = COARSE_TOP_M.max(k * 16).min(2048);

        // Stage 1: parallel tiled bitplane coarse screen across all shards.
        #[cfg(feature = "parallel")]
        let shard_coarse_res: Vec<Result<Vec<(u32, i32)>>> = self
            .shards
            .par_iter()
            .map(|s| s.coarse_vec_candidates(&q_words, top_m))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let shard_coarse_res: Vec<Result<Vec<(u32, i32)>>> = self
            .shards
            .iter()
            .map(|s| s.coarse_vec_candidates(&q_words, top_m))
            .collect();

        let mut global_coarse: Vec<(usize, u32, i32)> =
            Vec::with_capacity(self.shards.len() * top_m);
        for (si, res) in shard_coarse_res.into_iter().enumerate() {
            for (vi, cs) in res? {
                global_coarse.push((si, vi, cs));
            }
        }

        if global_coarse.is_empty() {
            // Exact cosine fallback across all shards.
            #[cfg(feature = "parallel")]
            let fallback_res: Vec<Result<Vec<Hit>>> = self
                .shards
                .par_iter()
                .map(|s| s.cosine_top_k_with_qvec(&qvec, k))
                .collect();
            #[cfg(not(feature = "parallel"))]
            let fallback_res: Vec<Result<Vec<Hit>>> = self
                .shards
                .iter()
                .map(|s| s.cosine_top_k_with_qvec(&qvec, k))
                .collect();
            let mut merged = Vec::with_capacity(self.shards.len() * k);
            for r in fallback_res {
                merged.extend(r?);
            }
            return merge_top_k_hits(merged, k);
        }

        let cmp_c = |a: &(usize, u32, i32), b: &(usize, u32, i32)| -> Ordering {
            b.2.cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        };
        if global_coarse.len() > top_m {
            global_coarse.select_nth_unstable_by(top_m, cmp_c);
            global_coarse.truncate(top_m);
        }

        // Stage 2: exact 4-bit cosine rescore on global top_m chunks with global max_coarse.
        let mut q_lo = [0i8; VEC_DIM / 2];
        let mut q_hi = [0i8; VEC_DIM / 2];
        for i in 0..(VEC_DIM / 2) {
            q_lo[i] = qvec[2 * i];
            q_hi[i] = qvec[2 * i + 1];
        }
        let global_max_coarse = global_coarse
            .iter()
            .map(|x| x.2)
            .max()
            .unwrap_or(1)
            .max(1) as f32;

        let mut doc_best: HashMap<(usize, u32), f32> = HashMap::with_capacity(top_m);
        for &(si, vi, cs) in &global_coarse {
            let (doc_idx, cos) = self.shards[si].rescore_vec_chunk(vi, &q_lo, &q_hi)?;
            let blended = cos + 0.30 * (cs as f32 / global_max_coarse);
            doc_best
                .entry((si, doc_idx))
                .and_modify(|cur| {
                    if blended > *cur {
                        *cur = blended;
                    }
                })
                .or_insert(blended);
        }

        let mut scored: Vec<((usize, u32), f32)> = doc_best.into_iter().collect();
        let cmp = |a: &((usize, u32), f32), b: &((usize, u32), f32)| -> Ordering {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0 .0.cmp(&b.0 .0))
                .then_with(|| a.0 .1.cmp(&b.0 .1))
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);

        Ok(scored
            .into_iter()
            .map(|((si, di), score)| Hit {
                id: self.shards[si].doc_id_at(di).to_owned(),
                score,
            })
            .collect())
    }

    /// Losslessly retrieve the full text of a trace by document ID across all shards.
    pub fn get(&self, id: &str) -> Result<Option<String>> {
        if self.is_id_tombstoned(id)? {
            return Ok(None);
        }
        for shard in &self.shards {
            if shard.has_doc_id(id) {
                return shard.get(id);
            }
        }
        Ok(None)
    }

    /// Losslessly retrieve the original individual step texts of a trace by document ID across all shards.
    pub fn get_steps(&self, id: &str) -> Result<Option<Vec<String>>> {
        if self.is_id_tombstoned(id)? {
            return Ok(None);
        }
        for shard in &self.shards {
            if shard.has_doc_id(id) {
                return shard.get_steps(id);
            }
        }
        Ok(None)
    }

    /// Read-only hierarchical passage retrieval over unmodified `Mode::Hybrid` session hits.
    /// Does not modify session ranking, store layout, or cold read round trips.
    pub fn search_passages(&self, q: &str, k: usize) -> Result<Vec<PassageHit>> {
        if self.shards.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_passages(q, k);
        }
        if !self.has_passage_indexes()? {
            return Ok(Vec::new());
        }
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 {
            return Ok(Vec::new());
        }
        let fused = self.search(&Query::new(q, Mode::Hybrid, k.max(100)))?;
        self.search_passages_for_hits(q, &fused, k)
    }

    /// Read-only hierarchical passage localization over a caller-supplied ranked session list
    /// (e.g., from `search_multi_query` or `search_multi_query_with_dense`).
    pub fn search_passages_for_hits(
        &self,
        q: &str,
        fused: &[Hit],
        k: usize,
    ) -> Result<Vec<PassageHit>> {
        if self.shards.is_empty() || k == 0 || fused.is_empty() {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search_passages_for_hits(q, fused, k);
        }
        if !self.has_passage_indexes()? {
            return Ok(Vec::new());
        }
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 {
            return Ok(Vec::new());
        }
        let q_fps = extract_query_fps(q);
        if q_fps.is_empty() {
            return Ok(Vec::new());
        }
        let mut global_dfs = vec![0u32; q_fps.len()];
        let mut global_gdfs = vec![0u32; q_fps.len()];
        let mut any_omitted = vec![false; q_fps.len()];
        let mut sum_gl: f64 = 0.0;
        let mut sum_groups: u64 = 0;
        for shard in &self.shards {
            if let Some(pidx) = shard.ensure_passages()? {
                sum_gl += (pidx.avg_group_len as f64) * (pidx.num_groups as f64);
                sum_groups += pidx.num_groups as u64;
                for (ti, &fp) in q_fps.iter().enumerate() {
                    let (d, g, om) = pidx.term_doc_and_group_df(fp);
                    global_dfs[ti] = global_dfs[ti].saturating_add(d);
                    global_gdfs[ti] = global_gdfs[ti].saturating_add(g);
                    if om {
                        any_omitted[ti] = true;
                    }
                }
            }
        }
        if sum_groups == 0 {
            return Ok(Vec::new());
        }
        let global_avg_gl = (sum_gl / sum_groups as f64) as f32;
        let term_weights = compute_passage_term_weights_with_groups(
            &q_fps,
            &global_dfs,
            &global_gdfs,
            &any_omitted,
            manifest.total_docs,
            sum_groups,
        );
        if term_weights.is_empty() {
            return Ok(Vec::new());
        }
        let q_sem_owned = if let Some(assoc) = self.ensure_assoc()? {
            if assoc.has_nonzero_pc1() {
                embed_sem_query(q, assoc, &assoc.pc1, manifest.total_docs)?
            } else {
                None
            }
        } else {
            None
        };
        let q_sem_ref = q_sem_owned.as_ref().map(|(v, sc)| (v.as_slice(), *sc));
        let ids: Vec<&str> = fused.iter().take(100).map(|h| h.id.as_str()).collect();
        #[cfg(feature = "parallel")]
        let per_shard: Vec<Result<HashMap<String, Vec<LocalPassageCand>>>> = self
            .shards
            .par_iter()
            .map(|s| s.localize_passages_for_ids(&ids, &term_weights, global_avg_gl, q_sem_ref))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard: Vec<Result<HashMap<String, Vec<LocalPassageCand>>>> = self
            .shards
            .iter()
            .map(|s| s.localize_passages_for_ids(&ids, &term_weights, global_avg_gl, q_sem_ref))
            .collect();
        let mut doc_cands: HashMap<String, Vec<LocalPassageCand>> = HashMap::with_capacity(ids.len());
        for r in per_shard {
            doc_cands.extend(r?);
        }
        Ok(rank_hierarchical_passages(fused, &doc_cands, k))
    }

    /// Resolve a [`PassageHit`] into verbatim stored step texts with inclusive step offsets.
    pub fn resolve_passage_citation(&self, hit: &PassageHit) -> Result<Option<PassageCitation>> {
        for shard in &self.shards {
            if shard.has_doc_id(&hit.doc_id) {
                let Some(all_steps) = shard.get_steps(&hit.doc_id)? else {
                    return Ok(None);
                };
                let Some(gmeta) = shard.doc_group_meta(&hit.doc_id)? else {
                    return Ok(None);
                };
                let real_len = gmeta
                    .iter()
                    .take_while(|&&m| (m & 0x03) != GROUP_FLAG_CARD)
                    .count();
                let real_gmeta = &gmeta[..real_len];
                let bp = self.ensure_boilerplate()?;
                let Some((step_start, step_end)) = resolve_passage_step_span_from_steps_with_bp(
                    &all_steps,
                    real_gmeta,
                    bp,
                    hit.start_group,
                    hit.end_group,
                ) else {
                    return Ok(None);
                };
                let lo = (step_start as usize).min(all_steps.len().saturating_sub(1));
                let hi = (step_end as usize).max(lo).min(all_steps.len().saturating_sub(1));
                let steps = if all_steps.is_empty() {
                    Vec::new()
                } else {
                    all_steps[lo..=hi].to_vec()
                };
                return Ok(Some(PassageCitation {
                    doc_id: hit.doc_id.clone(),
                    start_group: hit.start_group,
                    end_group: hit.end_group,
                    step_start: lo as u32,
                    step_end: hi as u32,
                    num_steps: all_steps.len() as u32,
                    steps,
                }));
            }
        }
        Ok(None)
    }

    /// Return aggregate and per-shard metadata and size breakdown.
    pub fn stats(&self) -> Result<MultiStoreStats> {
        let mut shard_stats = Vec::with_capacity(self.shards.len());
        let mut shards_bytes = 0u64;
        if let Some(ref m) = self.manifest {
            for (entry, shard) in m.shards.iter().zip(self.shards.iter()) {
                let mut st = shard.stats()?;
                let bloom_sz = shard.blob().blob_len(BLOOM_FILE)?;
                if bloom_sz > 0 {
                    st.total_bytes += bloom_sz;
                    st.files.push((BLOOM_FILE.to_owned(), bloom_sz));
                }
                shards_bytes += st.total_bytes;
                shard_stats.push((entry.name.clone(), st));
            }
            let root_bytes = self.blob.blob_len(MANIFEST_FILE)?
                + self.blob.blob_len(ROUTING_FILE)?
                + self.blob.blob_len(TRIGRAMS_FILE)?
                + self.blob.blob_len(BOILERPLATE_FILE)?
                + self.blob.blob_len(ASSOC_FILE)?
                + self.blob.blob_len(TOMBSTONES_FILE)?;
            Ok(MultiStoreStats {
                is_sharded: true,
                total_docs: m.total_docs,
                avg_weighted_doc_len: m.avg_weighted_doc_len,
                total_bytes: shards_bytes + root_bytes,
                root_bytes,
                shards: shard_stats,
            })
        } else {
            let st = self.shards[0].stats()?;
            let docs = st.docs;
            let avg_dl = st.avg_weighted_doc_len;
            let total_bytes = st.total_bytes;
            shard_stats.push((".".to_owned(), st));
            Ok(MultiStoreStats {
                is_sharded: false,
                total_docs: docs,
                avg_weighted_doc_len: avg_dl,
                total_bytes,
                root_bytes: 0,
                shards: shard_stats,
            })
        }
    }
}

fn warn_mixed_format_versions() {
    eprintln!(
        "excellentdb warning: mixed format-9 and format-10 shards detected; store is read-compatible, \
         but v9 (body-only BM25) and v10 (2-field BM25F) keyword scores are not rank-comparable \
         across shards. Re-ingest v9 shards to format 10 for consistent cross-shard ranking."
    );
}

fn merge_top_k_hits(mut hits: Vec<Hit>, k: usize) -> Result<Vec<Hit>> {
    if hits.is_empty() || k == 0 {
        return Ok(Vec::new());
    }
    let cmp = |a: &Hit, b: &Hit| -> Ordering {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.id.cmp(&b.id))
    };
    if hits.len() > k {
        hits.select_nth_unstable_by(k, cmp);
        hits.truncate(k);
    }
    hits.sort_unstable_by(cmp);
    Ok(hits)
}

/// Run an uncached cold query on a sharded store directory through any [`Blob`].
///
/// Cold keyword queries issue per-shard reads in parallel batches:
/// - Round 1: `manifest.json` + `routing.bin` (dict anchors + per-shard Bloom filters)
/// - Round 2: only Bloom-passing `(shard, dict_block)` ranges from `shard-XXXX/dict.bin`
/// - Round 3: only matched shards' `shard-XXXX/meta.bin` + external `shard-XXXX/postings.bin` ranges
pub(crate) fn cold_search_sharded<B: Blob>(blob: &B, query: &Query) -> Result<Vec<Hit>> {
    let run_once = |k: usize| -> Result<Vec<Hit>> {
        match query.mode {
            Mode::Keyword => cold_query_kw_sharded(blob, &query.text, k),
            Mode::Vector => cold_query_vec_sharded(blob, &query.text, k),
            Mode::Hybrid => cold_query_hybrid_sharded(blob, &query.text, k),
        }
    };
    let mut hits = run_once(query.k)?;
    // Probe tombstones.bin AFTER the query so SealedBlob's seal.json stays piggybacked in Round 1.
    if !blob.prefer_sharded_probe() && blob.blob_len(TOMBSTONES_FILE)? > 0 {
        let ts = decode_tombstones(&blob.read_all(TOMBSTONES_FILE)?)?;
        if !ts.is_empty() {
            let filter_hits = |list: &mut Vec<Hit>| -> Result<()> {
                if !ts.doc_indices().is_empty() {
                    let manifest = Manifest::from_json_bytes(&blob.read_all(MANIFEST_FILE)?)?;
                    let mut global_idx_by_id: HashMap<String, u32> = HashMap::new();
                    let mut base = 0u32;
                    for s in &manifest.shards {
                        let meta =
                            decode_meta(&blob.read_all(&format!("{}/{}", s.name, META_FILE))?)?;
                        for (local, id) in meta.doc_ids.into_iter().enumerate() {
                            global_idx_by_id.insert(id, base + local as u32);
                        }
                        base = base.saturating_add(s.docs);
                    }
                    list.retain(|h| !ts.is_tombstoned(global_idx_by_id.get(&h.id).copied(), &h.id));
                } else {
                    list.retain(|h| !ts.contains_id(&h.id));
                }
                Ok(())
            };
            let before = hits.len();
            filter_hits(&mut hits)?;
            if hits.len() < query.k && before == query.k {
                hits = run_once(query.k.saturating_add(ts.len()))?;
                filter_hits(&mut hits)?;
            }
            hits.truncate(query.k);
        }
    }
    Ok(hits)
}

/// 3-round cold hybrid search on a sharded store with zero duplicate blob fetches:
/// - Round 1: `manifest.json` + `routing.bin` + `trigrams.bin`
/// - Round 2: Bloom-filtered `dict.bin` blocks + all shards' `meta.bin` + `vectors.bin`
/// - Round 3: surviving external `postings.bin` slices (only if needed)
fn cold_query_hybrid_sharded<B: Blob>(blob: &B, q: &str, k: usize) -> Result<Vec<Hit>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    let cand_k = (k * 10).max(500);
    let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });
    if qtf_map.is_empty() {
        return Ok(Vec::new());
    }

    // Round 1: manifest.json + routing.bin + trigrams.bin.
    let r1 = blob.read_batch(&[
        ReadReq {
            name: MANIFEST_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: ROUTING_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: TRIGRAMS_FILE,
            range: ReadRange::All,
        },
    ])?;
    let manifest = Manifest::from_json_bytes(&r1[0])?;
    if manifest.shards.is_empty() || manifest.total_docs == 0 {
        return Ok(Vec::new());
    }
    let routing = decode_routing(&r1[1])?;
    if routing.dict_blocks.len() != manifest.shards.len() {
        return Err(Error::Format("routing.bin shard count mismatch".into()));
    }
    let global_trigram_idf = decode_trigrams(&r1[2])?;
    let num_shards = manifest.shards.len();
    let qrefs: Vec<&str> = qtf_map.keys().map(|s| s.as_str()).collect();

    // Round 2: all shards' meta.bin + vectors.bin + Bloom-filtered dict blocks.
    let meta_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, META_FILE))
        .collect();
    let vec_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, VECTORS_FILE))
        .collect();
    let sem_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, SEM_VECS_FILE))
        .collect();
    let pass_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, PASSAGES_FILE))
        .collect();
    let dict_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, DICT_FILE))
        .collect();

    let mut by_shard_block: BTreeMap<(usize, usize), Vec<&str>> = BTreeMap::new();
    for si in 0..num_shards {
        let bf = routing.blooms.get(si);
        let dblocks = &routing.dict_blocks[si];
        for &t in &qrefs {
            if let Some(b) = bf {
                if !b.may_contain(t.as_bytes()) {
                    continue;
                }
            }
            if let Some(bi) = find_dict_block(dblocks, t) {
                by_shard_block.entry((si, bi)).or_default().push(t);
            }
        }
    }

    let has_assoc = manifest.has_assoc;
    let has_passages = manifest.has_passages;
    let mut r2_reqs: Vec<ReadReq<'_>> = Vec::with_capacity(
        num_shards * (2 + usize::from(has_assoc) + usize::from(has_passages))
            + by_shard_block.len()
            + 1,
    );
    for si in 0..num_shards {
        r2_reqs.push(ReadReq {
            name: meta_names[si].as_str(),
            range: ReadRange::All,
        });
        r2_reqs.push(ReadReq {
            name: vec_names[si].as_str(),
            range: ReadRange::All,
        });
    }
    let sem_base = r2_reqs.len();
    let assoc_idx = if has_assoc {
        for si in 0..num_shards {
            r2_reqs.push(ReadReq {
                name: sem_names[si].as_str(),
                range: ReadRange::All,
            });
        }
        let idx = r2_reqs.len();
        r2_reqs.push(ReadReq {
            name: ASSOC_FILE,
            range: ReadRange::All,
        });
        Some(idx)
    } else {
        None
    };
    let pass_base = if has_passages {
        let base = r2_reqs.len();
        for si in 0..num_shards {
            r2_reqs.push(ReadReq {
                name: pass_names[si].as_str(),
                range: ReadRange::All,
            });
        }
        Some(base)
    } else {
        None
    };
    let dict_keys: Vec<(usize, usize)> = by_shard_block.keys().copied().collect();
    let dict_base = r2_reqs.len();
    for &(si, bi) in &dict_keys {
        let blk = &routing.dict_blocks[si][bi];
        r2_reqs.push(ReadReq {
            name: dict_names[si].as_str(),
            range: ReadRange::Slice {
                offset: blk.offset,
                len: blk.len as usize,
            },
        });
    }
    let r2_bufs = blob.read_batch(&r2_reqs)?;

    let mut per_shard_found: Vec<HashMap<&str, ColdTermEntry>> =
        (0..num_shards).map(|_| HashMap::new()).collect();
    for (idx, (si, bi)) in dict_keys.into_iter().enumerate() {
        lookup_terms_in_block(
            &r2_bufs[dict_base + idx],
            &by_shard_block[&(si, bi)],
            &mut per_shard_found[si],
        )?;
    }

    let mut metas = Vec::with_capacity(num_shards);
    for si in 0..num_shards {
        metas.push(decode_meta(&r2_bufs[2 * si])?);
    }
    if metas.iter().any(|m| !m.has_user_field) && metas.iter().any(|m| m.has_user_field) {
        warn_mixed_format_versions();
    }

    // Score hash vector and learned semantic vector legs using Round 2 data.
    let hash_hits = if let Some(qvec) = embed_query(q, manifest.total_docs, &global_trigram_idf, |term| {
        let mut sum = 0u32;
        for f in &per_shard_found {
            if let Some(e) = f.get(term) {
                sum = sum.saturating_add(e.df);
            }
        }
        sum
    }) {
        let mut merged = Vec::with_capacity(num_shards * cand_k);
        for si in 0..num_shards {
            let vecs = decode_vectors(&r2_bufs[2 * si + 1])?;
            if vecs.dim as usize != VEC_DIM {
                return Err(Error::Format("vectors.bin dimensions mismatch".into()));
            }
            merged.extend(cosine_top_k(&metas[si], &vecs, &qvec, cand_k));
        }
        merge_top_k_hits(merged, cand_k)?
    } else {
        Vec::new()
    };

    let (sem_hits, oov_frac) = if let Some(aidx) = assoc_idx {
        let assoc = AssocModel::from_bytes(&r2_bufs[aidx])?;
        let oov = query_oov_fraction(q, &assoc);
        let global_q = if assoc.has_nonzero_pc1() {
            embed_sem_query(q, &assoc, &assoc.pc1, manifest.total_docs)?
        } else {
            None
        };
        let mut merged = Vec::with_capacity(num_shards * cand_k);
        for si in 0..num_shards {
            let sv = decode_sem_vectors(&r2_bufs[sem_base + si])?;
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            if let Some((ref q_i8, q_sc)) = global_q {
                merged.extend(score_sem_vecs(&metas[si], &sv, q_i8, q_sc, cand_k));
            } else if !assoc.has_nonzero_pc1() {
                if let Some((q_i8, q_sc)) =
                    embed_sem_query(q, &assoc, &sv.pc1, manifest.total_docs)?
                {
                    merged.extend(score_sem_vecs(&metas[si], &sv, &q_i8, q_sc, cand_k));
                }
            }
        }
        (merge_top_k_hits(merged, cand_k)?, oov)
    } else {
        (Vec::new(), 0.0)
    };

    // Score keyword leg: compute exact global DF and 85% pruning, then Round 3 external postings.
    let mut global_df: HashMap<&str, u32> = HashMap::with_capacity(qrefs.len());
    for &t in &qrefs {
        let mut sum = 0u32;
        for f in &per_shard_found {
            if let Some(e) = f.get(t) {
                sum = sum.saturating_add(e.df);
            }
        }
        if sum > 0 {
            global_df.insert(t, sum);
        }
    }

    let max_common_df = ((manifest.total_docs as u64) * 85 / 100) as u32;
    let non_common_count = global_df
        .values()
        .filter(|&&df| df <= max_common_df)
        .count();
    let skip_common = non_common_count >= 2;

    let mut global_weights: BTreeMap<&str, f32> = BTreeMap::new();
    for (&t, &qtf) in qrefs.iter().zip(qtf_map.values()) {
        if let Some(&gdf) = global_df.get(t) {
            if skip_common && gdf > max_common_df {
                continue;
            }
            let qtf_f = qtf as f32;
            let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
            global_weights.insert(t, idf(manifest.total_docs, gdf) * qw);
        }
    }

    let pv_hits_opt: Option<(Vec<Hit>, Vec<Hit>)> = if let Some(pbase) = pass_base {
        let q_fps = extract_query_fps(q);
        let mut pidxs: Vec<PassageIndex> = Vec::with_capacity(num_shards);
        for si in 0..num_shards {
            pidxs.push(decode_passage_index(&r2_bufs[pbase + si])?);
        }
        if q_fps.is_empty() {
            Some((Vec::new(), Vec::new()))
        } else {
            let mut global_dfs = vec![0u32; q_fps.len()];
            let mut global_gdfs = vec![0u32; q_fps.len()];
            let mut any_omitted = vec![false; q_fps.len()];
            let mut sum_gl: f64 = 0.0;
            let mut sum_groups: u64 = 0;
            let mut sum_docs: u64 = 0;
            for pidx in &pidxs {
                sum_gl += (pidx.avg_group_len as f64) * (pidx.num_groups as f64);
                sum_groups += pidx.num_groups as u64;
                sum_docs += pidx.num_docs as u64;
                for (ti, &fp) in q_fps.iter().enumerate() {
                    let (d, g, om) = pidx.term_doc_and_group_df(fp);
                    global_dfs[ti] = global_dfs[ti].saturating_add(d);
                    global_gdfs[ti] = global_gdfs[ti].saturating_add(g);
                    if om {
                        any_omitted[ti] = true;
                    }
                }
            }
            if sum_groups == 0 {
                Some((Vec::new(), Vec::new()))
            } else {
                let global_avg_gl = (sum_gl / sum_groups as f64) as f32;
                let global_avg_dg = (sum_groups as f64 / sum_docs.max(1) as f64) as f32;
                let term_weights = compute_passage_term_weights_with_groups(
                    &q_fps,
                    &global_dfs,
                    &global_gdfs,
                    &any_omitted,
                    manifest.total_docs,
                    sum_groups,
                );
                if term_weights.is_empty() {
                    Some((Vec::new(), Vec::new()))
                } else {
                    let bg_buckets = pidxs.iter().find(|p| p.has_bigrams()).map(|p| p.bg_buckets).unwrap_or(0);
                    let bg_weights = if bg_buckets > 0 {
                        let q_bgs = extract_query_bigrams(q, &term_weights, bg_buckets);
                        let mut global_bg_dfs = vec![0u32; q_bgs.len()];
                        for p in &pidxs {
                            if p.bg_buckets == bg_buckets {
                                for (bi, &(_, _, bk)) in q_bgs.iter().enumerate() {
                                    global_bg_dfs[bi] = global_bg_dfs[bi].saturating_add(p.bg_bucket_df(bk));
                                }
                            }
                        }
                        compute_bigram_weights(&q_bgs, &global_bg_dfs, manifest.total_docs)
                    } else {
                        Vec::new()
                    };
                    let mut merged_pv = Vec::with_capacity(num_shards * cand_k);
                    let mut merged_bg = Vec::with_capacity(num_shards * cand_k);
                    for si in 0..num_shards {
                        let (pv, bg) = score_passage_votes_and_bigrams(
                            &metas[si],
                            &pidxs[si],
                            &term_weights,
                            &bg_weights,
                            global_avg_gl,
                            global_avg_dg,
                            cand_k,
                            cand_k,
                        );
                        merged_pv.extend(pv);
                        merged_bg.extend(bg);
                    }
                    Some((
                        merge_top_k_hits(merged_pv, cand_k)?,
                        merge_top_k_hits(merged_bg, cand_k)?,
                    ))
                }
            }
        }
    } else {
        None
    };

    let (kw_hits, legacy_pass_hits) = if global_weights.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let post_blob_names: Vec<String> = manifest
            .shards
            .iter()
            .map(|s| format!("{}/{}", s.name, POSTINGS_FILE))
            .collect();
        enum ColdTermSrc<'a> {
            Inline(&'a [u8]),
            Ext(usize),
        }
        struct HybridShardPlan<'a> {
            si: usize,
            entries: Vec<(f32, u32, ColdTermSrc<'a>)>,
        }
        let mut r3_reqs: Vec<ReadReq<'_>> = Vec::new();
        let mut plans: Vec<HybridShardPlan<'_>> = Vec::new();
        for si in 0..num_shards {
            let mut entries = Vec::new();
            for (&t, &w_idf) in &global_weights {
                if let Some(entry) = per_shard_found[si].get(t) {
                    if let Some(ref ibytes) = entry.inline {
                        entries.push((w_idf, entry.df, ColdTermSrc::Inline(ibytes.as_slice())));
                    } else {
                        let req_idx = r3_reqs.len();
                        r3_reqs.push(ReadReq {
                            name: post_blob_names[si].as_str(),
                            range: ReadRange::Slice {
                                offset: entry.post_offset,
                                len: entry.post_len as usize,
                            },
                        });
                        entries.push((w_idf, entry.df, ColdTermSrc::Ext(req_idx)));
                    }
                }
            }
            if !entries.is_empty() {
                plans.push(HybridShardPlan { si, entries });
            }
        }
        let r3_bufs = if r3_reqs.is_empty() {
            Vec::new()
        } else {
            blob.read_batch(&r3_reqs)?
        };
        let global_avg_dl = manifest.avg_weighted_doc_len;
        let global_avg_user_dl = if manifest.total_user_dl > 0 && manifest.user_docs > 0 {
            manifest.avg_user_doc_len
        } else {
            0.0
        };
        let global_avg_key_dl = if manifest.total_key_dl > 0 && manifest.key_docs > 0 {
            manifest.avg_key_doc_len
        } else {
            0.0
        };
        let mut sum_plen: f64 = 0.0;
        let mut sum_pcnt: usize = 0;
        for m in &metas {
            if m.has_passage_field && !m.passage_lens_q.is_empty() {
                sum_plen += (m.avg_passage_dl as f64) * (m.passage_lens_q.len() as f64);
                sum_pcnt += m.passage_lens_q.len();
            }
        }
        let global_avg_passage_dl = if sum_pcnt > 0 {
            (sum_plen / sum_pcnt as f64) as f32
        } else {
            256.0
        };
        let mut merged_kw = Vec::with_capacity(plans.len() * cand_k);
        let mut merged_pass = Vec::with_capacity(plans.len() * cand_k);
        for plan in plans {
            let mut term_postings: Vec<(f32, u32, &[u8])> =
                Vec::with_capacity(plan.entries.len());
            for (w_idf, df, src) in plan.entries {
                let slice = match src {
                    ColdTermSrc::Inline(b) => b,
                    ColdTermSrc::Ext(req_idx) => r3_bufs[req_idx].as_slice(),
                };
                term_postings.push((w_idf, df, slice));
            }
            merged_kw.extend(score_bm25_postings_with_avg_dl(
                &metas[plan.si],
                global_avg_dl,
                global_avg_user_dl,
                global_avg_key_dl,
                &term_postings,
                cand_k,
            ));
            if pv_hits_opt.is_none() && metas[plan.si].has_passage_field {
                merged_pass.extend(score_passage_maxp_with_avg_dl(
                    &metas[plan.si],
                    global_avg_passage_dl,
                    &term_postings,
                    cand_k,
                ));
            }
        }
        (
            merge_top_k_hits(merged_kw, cand_k)?,
            merge_top_k_hits(merged_pass, cand_k)?,
        )
    };
    let (pass_hits, bg_hits) = match pv_hits_opt {
        Some((ph, bh)) => (ph, bh),
        None => (legacy_pass_hits, Vec::new()),
    };

    Ok(hybrid_fuse_adaptive_with_bigrams(
        q, oov_frac, &kw_hits, &pass_hits, &bg_hits, &hash_hits, &sem_hits, k,
    ))
}

fn cold_query_kw_sharded<B: Blob>(blob: &B, q: &str, k: usize) -> Result<Vec<Hit>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });
    if qtf_map.is_empty() {
        return Ok(Vec::new());
    }

    // Round 1: read manifest.json + routing.bin in one batch (2 GETs, 1 round).
    let r1 = blob.read_batch(&[
        ReadReq {
            name: MANIFEST_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: ROUTING_FILE,
            range: ReadRange::All,
        },
    ])?;
    let manifest = Manifest::from_json_bytes(&r1[0])?;
    if manifest.shards.is_empty() || manifest.total_docs == 0 {
        return Ok(Vec::new());
    }
    let routing: RoutingData = decode_routing(&r1[1])?;
    if routing.dict_blocks.len() != manifest.shards.len() {
        return Err(Error::Format("routing.bin shard count mismatch".into()));
    }

    let qrefs: Vec<&str> = qtf_map.keys().map(|s| s.as_str()).collect();
    let num_shards = manifest.shards.len();

    // Pre-prune known near-universal terms (global df > 85%) BEFORE Round 2 dict GETs
    // whenever >= 2 non-universal query terms pass Bloom on at least one shard.
    let is_near_universal = |term: &str| -> bool {
        routing
            .near_universal
            .binary_search_by(|s| s.as_bytes().cmp(term.as_bytes()))
            .is_ok()
    };
    let non_universal_candidates = qrefs
        .iter()
        .filter(|&&t| {
            !is_near_universal(t)
                && (0..num_shards).any(|si| {
                    routing
                        .blooms
                        .get(si)
                        .map(|b| b.may_contain(t.as_bytes()))
                        .unwrap_or(true)
                })
        })
        .count();
    let pre_skip_universal = non_universal_candidates >= 2;

    // Use per-shard Bloom filters to skip absent (shard, term) lookups and entire absent shards.
    let mut by_shard_block: BTreeMap<(usize, usize), Vec<&str>> = BTreeMap::new();
    for si in 0..num_shards {
        let bf = routing.blooms.get(si);
        let dblocks = &routing.dict_blocks[si];
        for &term in &qrefs {
            if pre_skip_universal && is_near_universal(term) {
                continue;
            }
            if let Some(b) = bf {
                if !b.may_contain(term.as_bytes()) {
                    continue;
                }
            }
            if let Some(blk_idx) = find_dict_block(dblocks, term) {
                by_shard_block.entry((si, blk_idx)).or_default().push(term);
            }
        }
    }
    if by_shard_block.is_empty() {
        return Ok(Vec::new());
    }

    // Round 2: batch-read all needed dict blocks across all surviving shards in parallel.
    let dict_blob_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, DICT_FILE))
        .collect();
    let keys: Vec<(usize, usize)> = by_shard_block.keys().copied().collect();
    let dict_reqs: Vec<ReadReq<'_>> = keys
        .iter()
        .map(|&(si, bi)| {
            let blk = &routing.dict_blocks[si][bi];
            ReadReq {
                name: dict_blob_names[si].as_str(),
                range: ReadRange::Slice {
                    offset: blk.offset,
                    len: blk.len as usize,
                },
            }
        })
        .collect();
    let dict_bufs = blob.read_batch(&dict_reqs)?;

    let mut per_shard_found: Vec<HashMap<&str, ColdTermEntry>> =
        (0..num_shards).map(|_| HashMap::new()).collect();
    for ((si, bi), buf) in keys.into_iter().zip(dict_bufs.iter()) {
        let terms_in_blk = &by_shard_block[&(si, bi)];
        lookup_terms_in_block(buf, terms_in_blk, &mut per_shard_found[si])?;
    }

    // Sum exact global DF across all shards and apply 85% near-universal pruning before Round 3.
    let mut global_df: HashMap<&str, u32> = HashMap::with_capacity(qrefs.len());
    for &t in &qrefs {
        let mut sum = 0u32;
        for f in &per_shard_found {
            if let Some(e) = f.get(t) {
                sum = sum.saturating_add(e.df);
            }
        }
        if sum > 0 {
            global_df.insert(t, sum);
        }
    }
    if global_df.is_empty() {
        return Ok(Vec::new());
    }

    let max_common_df = ((manifest.total_docs as u64) * 85 / 100) as u32;
    let non_common_count = global_df
        .values()
        .filter(|&&df| df <= max_common_df)
        .count();
    let skip_common = non_common_count >= 2;

    let mut global_weights: BTreeMap<&str, f32> = BTreeMap::new();
    for (&t, &qtf) in qrefs.iter().zip(qtf_map.values()) {
        if let Some(&gdf) = global_df.get(t) {
            if skip_common && gdf > max_common_df {
                continue;
            }
            let qtf_f = qtf as f32;
            let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
            global_weights.insert(t, idf(manifest.total_docs, gdf) * qw);
        }
    }
    if global_weights.is_empty() {
        return Ok(Vec::new());
    }

    // Identify shards with >=1 surviving matched term and build ONE Round 3 batch:
    // meta.bin + external postings.bin slices for every matched shard, preserving exact
    // alphabetical term order so cold and warm float summation are bit-identical.
    enum ColdTermSrc<'a> {
        Inline(&'a [u8]),
        Ext(usize),
    }
    struct MatchedShardPlan<'a> {
        si: usize,
        meta_req_idx: usize,
        entries: Vec<(f32, u32, ColdTermSrc<'a>)>,
    }

    let meta_blob_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, META_FILE))
        .collect();
    let post_blob_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, POSTINGS_FILE))
        .collect();

    let mut r3_reqs: Vec<ReadReq<'_>> = Vec::new();
    let mut plans: Vec<MatchedShardPlan<'_>> = Vec::new();

    for si in 0..num_shards {
        enum RawEntry<'a> {
            Inline(f32, u32, &'a [u8]),
            Ext(f32, u32, u64, u32),
        }
        let mut raw_entries: Vec<RawEntry<'_>> = Vec::new();
        for (&t, &w_idf) in &global_weights {
            if let Some(entry) = per_shard_found[si].get(t) {
                if let Some(ref ibytes) = entry.inline {
                    raw_entries.push(RawEntry::Inline(w_idf, entry.df, ibytes.as_slice()));
                } else {
                    raw_entries.push(RawEntry::Ext(
                        w_idf,
                        entry.df,
                        entry.post_offset,
                        entry.post_len,
                    ));
                }
            }
        }
        if raw_entries.is_empty() {
            continue;
        }
        let meta_req_idx = r3_reqs.len();
        r3_reqs.push(ReadReq {
            name: meta_blob_names[si].as_str(),
            range: ReadRange::All,
        });
        let mut entries = Vec::with_capacity(raw_entries.len());
        for re in raw_entries {
            match re {
                RawEntry::Inline(w_idf, df, b) => {
                    entries.push((w_idf, df, ColdTermSrc::Inline(b)));
                }
                RawEntry::Ext(w_idf, df, off, len) => {
                    let req_idx = r3_reqs.len();
                    r3_reqs.push(ReadReq {
                        name: post_blob_names[si].as_str(),
                        range: ReadRange::Slice {
                            offset: off,
                            len: len as usize,
                        },
                    });
                    entries.push((w_idf, df, ColdTermSrc::Ext(req_idx)));
                }
            }
        }
        plans.push(MatchedShardPlan {
            si,
            meta_req_idx,
            entries,
        });
    }

    if plans.is_empty() {
        return Ok(Vec::new());
    }

    // Round 3: fetch meta.bin + external postings in one parallel batch across all matched shards.
    let r3_bufs = blob.read_batch(&r3_reqs)?;

    let global_avg_dl = manifest.avg_weighted_doc_len;
    let global_avg_user_dl = if manifest.total_user_dl > 0 && manifest.user_docs > 0 {
        manifest.avg_user_doc_len
    } else {
        0.0
    };
    let global_avg_key_dl = if manifest.total_key_dl > 0 && manifest.key_docs > 0 {
        manifest.avg_key_doc_len
    } else {
        0.0
    };
    let mut merged: Vec<Hit> = Vec::with_capacity(plans.len() * k);
    let mut saw_v9 = false;
    let mut saw_v10 = manifest.total_user_dl > 0 && manifest.user_docs > 0;
    for plan in plans {
        let _ = plan.si;
        let meta = decode_meta(&r3_bufs[plan.meta_req_idx])?;
        if meta.has_user_field {
            saw_v10 = true;
        } else {
            saw_v9 = true;
        }
        let mut term_postings: Vec<(f32, u32, &[u8])> = Vec::with_capacity(plan.entries.len());
        for (w_idf, df, src) in plan.entries {
            let slice = match src {
                ColdTermSrc::Inline(b) => b,
                ColdTermSrc::Ext(req_idx) => r3_bufs[req_idx].as_slice(),
            };
            term_postings.push((w_idf, df, slice));
        }
        merged.extend(score_bm25_postings_with_avg_dl(
            &meta,
            global_avg_dl,
            global_avg_user_dl,
            global_avg_key_dl,
            &term_postings,
            k,
        ));
    }
    if saw_v9 && saw_v10 {
        warn_mixed_format_versions();
    }

    merge_top_k_hits(merged, k)
}

fn cold_query_vec_sharded<B: Blob>(blob: &B, q: &str, k: usize) -> Result<Vec<Hit>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    let mut qterms: Vec<String> = Vec::new();
    tokenize(q, |tok| qterms.push(tok.to_owned()));
    qterms.sort_unstable();
    qterms.dedup();
    if qterms.is_empty() {
        return Ok(Vec::new());
    }

    // Round 1: read manifest.json + routing.bin + trigrams.bin.
    let r1 = blob.read_batch(&[
        ReadReq {
            name: MANIFEST_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: ROUTING_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: TRIGRAMS_FILE,
            range: ReadRange::All,
        },
    ])?;
    let manifest = Manifest::from_json_bytes(&r1[0])?;
    if manifest.shards.is_empty() || manifest.total_docs == 0 {
        return Ok(Vec::new());
    }
    let routing = decode_routing(&r1[1])?;
    let global_trigram_idf = decode_trigrams(&r1[2])?;
    let num_shards = manifest.shards.len();
    let qrefs: Vec<&str> = qterms.iter().map(|s| s.as_str()).collect();

    // Bound fan-out when `num_shards > max_shards` (e.g. 142 shards at 1.14M traces):
    // rank shards by Bloom-filter term hits and fetch at most `max_shards` shards in Round 2.
    // Stores with `num_shards <= max_shards` stay 100% bit-exact unchanged.
    let max_shards = default_cold_vec_max_shards();
    let selected_shards: Vec<usize> = if num_shards <= max_shards {
        (0..num_shards).collect()
    } else {
        let mut scored: Vec<(usize, usize)> = Vec::with_capacity(num_shards);
        for si in 0..num_shards {
            let bf = routing.blooms.get(si);
            let hit_cnt = if let Some(b) = bf {
                qrefs.iter().filter(|t| b.may_contain(t.as_bytes())).count()
            } else {
                1
            };
            if hit_cnt > 0 {
                scored.push((hit_cnt, si));
            }
        }
        if scored.is_empty() {
            return Ok(Vec::new());
        }
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.truncate(max_shards);
        scored.into_iter().map(|(_, si)| si).collect()
    };
    let ns_sel = selected_shards.len();

    // Round 2: read selected shards' meta.bin + vectors.bin + Bloom-filtered dict blocks in one batch.
    let meta_names: Vec<String> = selected_shards
        .iter()
        .map(|&si| format!("{}/{}", manifest.shards[si].name, META_FILE))
        .collect();
    let vec_names: Vec<String> = selected_shards
        .iter()
        .map(|&si| format!("{}/{}", manifest.shards[si].name, VECTORS_FILE))
        .collect();
    let sem_names: Vec<String> = selected_shards
        .iter()
        .map(|&si| format!("{}/{}", manifest.shards[si].name, SEM_VECS_FILE))
        .collect();
    let dict_names: Vec<String> = selected_shards
        .iter()
        .map(|&si| format!("{}/{}", manifest.shards[si].name, DICT_FILE))
        .collect();

    let mut by_shard_block: BTreeMap<(usize, usize), Vec<&str>> = BTreeMap::new();
    for (pos, &si) in selected_shards.iter().enumerate() {
        let bf = routing.blooms.get(si);
        let dblocks = &routing.dict_blocks[si];
        for &t in &qrefs {
            if let Some(b) = bf {
                if !b.may_contain(t.as_bytes()) {
                    continue;
                }
            }
            if let Some(bi) = find_dict_block(dblocks, t) {
                by_shard_block.entry((pos, bi)).or_default().push(t);
            }
        }
    }

    let has_assoc = manifest.has_assoc;
    let cand_k = if has_assoc { k.max(60) } else { k };
    let mut r2_reqs: Vec<ReadReq<'_>> = Vec::with_capacity(
        ns_sel * (if has_assoc { 3 } else { 2 }) + by_shard_block.len() + 1,
    );
    for pos in 0..ns_sel {
        r2_reqs.push(ReadReq {
            name: meta_names[pos].as_str(),
            range: ReadRange::All,
        });
        r2_reqs.push(ReadReq {
            name: vec_names[pos].as_str(),
            range: ReadRange::All,
        });
    }
    let sem_base = r2_reqs.len();
    let assoc_idx = if has_assoc {
        for pos in 0..ns_sel {
            r2_reqs.push(ReadReq {
                name: sem_names[pos].as_str(),
                range: ReadRange::All,
            });
        }
        let idx = r2_reqs.len();
        r2_reqs.push(ReadReq {
            name: ASSOC_FILE,
            range: ReadRange::All,
        });
        Some(idx)
    } else {
        None
    };
    let dict_keys: Vec<(usize, usize)> = by_shard_block.keys().copied().collect();
    let dict_base = r2_reqs.len();
    for &(pos, bi) in &dict_keys {
        let si = selected_shards[pos];
        let blk = &routing.dict_blocks[si][bi];
        r2_reqs.push(ReadReq {
            name: dict_names[pos].as_str(),
            range: ReadRange::Slice {
                offset: blk.offset,
                len: blk.len as usize,
            },
        });
    }
    let r2_bufs = blob.read_batch(&r2_reqs)?;

    let mut per_shard_found: Vec<HashMap<&str, ColdTermEntry>> =
        (0..ns_sel).map(|_| HashMap::new()).collect();
    for (idx, (pos, bi)) in dict_keys.into_iter().enumerate() {
        lookup_terms_in_block(
            &r2_bufs[dict_base + idx],
            &by_shard_block[&(pos, bi)],
            &mut per_shard_found[pos],
        )?;
    }

    let mut metas = Vec::with_capacity(ns_sel);
    for pos in 0..ns_sel {
        metas.push(decode_meta(&r2_bufs[2 * pos])?);
    }

    let hash_hits = if let Some(qvec) = embed_query(q, manifest.total_docs, &global_trigram_idf, |term| {
        let mut sum = 0u32;
        for f in &per_shard_found {
            if let Some(e) = f.get(term) {
                sum = sum.saturating_add(e.df);
            }
        }
        sum
    }) {
        let mut merged: Vec<Hit> = Vec::with_capacity(ns_sel * cand_k);
        for pos in 0..ns_sel {
            let vecs = decode_vectors(&r2_bufs[2 * pos + 1])?;
            if vecs.dim as usize != VEC_DIM {
                return Err(Error::Format("vectors.bin dimensions mismatch".into()));
            }
            merged.extend(cosine_top_k(&metas[pos], &vecs, &qvec, cand_k));
        }
        merge_top_k_hits(merged, cand_k)?
    } else {
        Vec::new()
    };

    let sem_hits = if let Some(aidx) = assoc_idx {
        let assoc = AssocModel::from_bytes(&r2_bufs[aidx])?;
        let global_q = if assoc.has_nonzero_pc1() {
            embed_sem_query(q, &assoc, &assoc.pc1, manifest.total_docs)?
        } else {
            None
        };
        let mut merged: Vec<Hit> = Vec::with_capacity(ns_sel * cand_k);
        for si in 0..ns_sel {
            let sv = decode_sem_vectors(&r2_bufs[sem_base + si])?;
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            if let Some((ref q_i8, q_sc)) = global_q {
                merged.extend(score_sem_vecs(&metas[si], &sv, q_i8, q_sc, cand_k));
            } else if !assoc.has_nonzero_pc1() {
                if let Some((q_i8, q_sc)) =
                    embed_sem_query(q, &assoc, &sv.pc1, manifest.total_docs)?
                {
                    merged.extend(score_sem_vecs(&metas[si], &sv, &q_i8, q_sc, cand_k));
                }
            }
        }
        merge_top_k_hits(merged, cand_k)?
    } else {
        Vec::new()
    };

    if sem_hits.is_empty() {
        let mut h = hash_hits;
        h.truncate(k);
        return Ok(h);
    }
    if hash_hits.is_empty() {
        let mut s = sem_hits;
        s.truncate(k);
        return Ok(s);
    }
    Ok(rrf_fuse_weighted(
        &hash_hits,
        1.0 - SEM_VEC_RRF_WEIGHT,
        &sem_hits,
        SEM_VEC_RRF_WEIGHT,
        HYBRID_RRF_K,
        k,
    ))
}

pub(crate) fn cold_get_sharded<B: Blob>(blob: &B, id: &str) -> Result<Option<String>> {
    let manifest_bytes = blob.read_all(MANIFEST_FILE)?;
    let manifest = Manifest::from_json_bytes(&manifest_bytes)?;
    if manifest.shards.is_empty() {
        return Ok(None);
    }

    let meta_names: Vec<String> = manifest
        .shards
        .iter()
        .map(|s| format!("{}/{}", s.name, META_FILE))
        .collect();
    let reqs: Vec<ReadReq<'_>> = meta_names
        .iter()
        .map(|name| ReadReq {
            name: name.as_str(),
            range: ReadRange::All,
        })
        .collect();
    let meta_bufs = blob.read_batch(&reqs)?;

    let mut hit: Option<(usize, usize)> = None;
    for (si, buf) in meta_bufs.iter().enumerate() {
        let meta = decode_meta(buf)?;
        if let Some(doc_idx) = meta.doc_ids.iter().position(|d| d == id) {
            hit = Some((si, doc_idx));
            break;
        }
    }
    let Some((si, doc_idx)) = hit else {
        return Ok(None);
    };

    if !blob.prefer_sharded_probe() {
        if blob.blob_len(TOMBSTONES_FILE)? > 0 {
            let ts = decode_tombstones(&blob.read_all(TOMBSTONES_FILE)?)?;
            let gdoc: u32 = manifest.shards[..si]
                .iter()
                .map(|s| s.docs)
                .sum::<u32>()
                + doc_idx as u32;
            if ts.is_tombstoned(Some(gdoc), id) {
                return Ok(None);
            }
        }
        let shard_ts_name = format!("{}/{}", manifest.shards[si].name, TOMBSTONES_FILE);
        if blob.blob_len(&shard_ts_name)? > 0 {
            let ts = decode_tombstones(&blob.read_all(&shard_ts_name)?)?;
            if ts.is_tombstoned(Some(doc_idx as u32), id) {
                return Ok(None);
            }
        }
    }

    let docs_idx_name = format!("{}/{}", manifest.shards[si].name, DOCS_IDX_FILE);
    let docs_bin_name = format!("{}/{}", manifest.shards[si].name, DOCS_FILE);
    let docs_idx_bytes = blob.read_all(&docs_idx_name)?;
    let docs_idx = decode_docs_idx(&docs_idx_bytes)?;
    reconstruct_doc_prefixed(blob, &docs_bin_name, &docs_idx, doc_idx).map(Some)
}

/// Bounded global-index-routed cold vector search with pre-loaded [`GlobalIds`] and
/// global `trigrams.bin` IDF slice.
///
/// Uses `cold_search_global_with_ids_and_term_dfs` (`<= 2` rounds on `g/`) to select at most
/// `max(k, GLOBAL_VEC_CAND_DOCS)` candidate traces and exact global term DFs, then fetches
/// `vectors.bin` for at most `max_shards` highest-scoring shards in ONE batched round trip
/// (`0` `routing.bin`, `0` `meta.bin`, `0` `dict.bin`, `0` `vectors.bin` on OOV).
pub fn cold_search_global_vec_with_ids<B: Blob>(
    blob: &B,
    ids: &GlobalIds,
    trigram_idf: &[f32],
    q: &str,
    k: usize,
    max_shards: usize,
) -> Result<Vec<Hit>> {
    if k == 0 || ids.total_docs == 0 {
        return Ok(Vec::new());
    }
    let cand_k = k.max(GLOBAL_VEC_CAND_DOCS);
    let (ghits, _diag, term_dfs) = crate::global::cold_search_global_with_ids_and_term_dfs(
        blob,
        ids,
        q,
        cand_k,
        crate::global::default_cold_post_budget_bytes(),
    )?;
    if ghits.is_empty() {
        return Ok(Vec::new());
    }

    // Build sorted deduplicated `(off, len, tf, df)` matching `embed_query`'s BTreeMap order.
    let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });
    if qtf_map.is_empty() {
        return Ok(Vec::new());
    }
    let mut term_buf: Vec<u8> = Vec::with_capacity(q.len());
    let mut terms: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(qtf_map.len());
    for (tok, tf) in qtf_map {
        let df = term_dfs.get(&tok).copied().unwrap_or(0);
        let off = term_buf.len() as u32;
        let len = tok.len() as u32;
        term_buf.extend_from_slice(tok.as_bytes());
        terms.push((off, len, tf, df));
    }

    let mut vec_f32 = Box::new([0.0f32; VEC_DIM]);
    let mut tri_contribs: Vec<(usize, f32)> = Vec::with_capacity(64);
    let mut nz_both: Vec<NzBothEntry> = Vec::with_capacity(32);
    let mut nz_lo: Vec<NzEntry> = Vec::with_capacity(128);
    let mut nz_hi: Vec<NzEntry> = Vec::with_capacity(128);
    let Some(q_meta) = embed_query_sparse_nz_meta(
        &term_buf,
        &terms,
        ids.total_docs,
        trigram_idf,
        &mut vec_f32,
        &mut tri_contribs,
        &mut nz_both,
        &mut nz_lo,
        &mut nz_hi,
    ) else {
        return Ok(Vec::new());
    };
    if nz_both.is_empty() && nz_lo.is_empty() && nz_hi.is_empty() {
        return Ok(Vec::new());
    }

    // Group candidate hits by shard in first-appearance (highest BM25 score) order,
    // capping at `max_shards` distinct shards.
    let cap_shards = max_shards.max(1);
    let mut shard_order: Vec<String> = Vec::with_capacity(cap_shards);
    let mut shard_idx_map: HashMap<String, usize> = HashMap::with_capacity(cap_shards);
    let mut shard_cands: Vec<Vec<(u32, String)>> = Vec::with_capacity(cap_shards);
    for h in ghits {
        if let Some(&pos) = shard_idx_map.get(&h.shard_name) {
            shard_cands[pos].push((h.local_doc_id, h.id));
        } else if shard_order.len() < cap_shards {
            let pos = shard_order.len();
            shard_idx_map.insert(h.shard_name.clone(), pos);
            shard_order.push(h.shard_name);
            shard_cands.push(vec![(h.local_doc_id, h.id)]);
        }
    }
    if shard_order.is_empty() {
        return Ok(Vec::new());
    }

    let vec_names: Vec<String> = shard_order
        .iter()
        .map(|s| format!("{s}/{VECTORS_FILE}"))
        .collect();
    for cands_s in &mut shard_cands {
        cands_s.sort_unstable_by_key(|(ldid, _)| *ldid);
        cands_s.dedup_by_key(|(ldid, _)| *ldid);
    }

    let stride = VEC_DIM / 2;
    let ns_sel = vec_names.len();
    let mut decoded_legacy: Vec<Option<VectorsData>> = (0..ns_sel).map(|_| None).collect();
    let mut decoded_v12: Vec<Vec<(Vec<u32>, Vec<f32>, Vec<u8>)>> =
        (0..ns_sel).map(|_| Vec::new()).collect();

    if !default_cold_vec_blocked() {
        let vec_reqs: Vec<ReadReq<'_>> = vec_names
            .iter()
            .map(|name| ReadReq {
                name: name.as_str(),
                range: ReadRange::All,
            })
            .collect();
        let vec_bufs = blob.read_batch(&vec_reqs)?;
        #[cfg(feature = "parallel")]
        let raw_vecs: Vec<VectorsData> = if vec_bufs.len() >= 2 {
            vec_bufs
                .par_iter()
                .map(|buf| decode_vectors(buf))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec_bufs
                .iter()
                .map(|buf| decode_vectors(buf))
                .collect::<Result<Vec<_>>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let raw_vecs: Vec<VectorsData> = vec_bufs
            .iter()
            .map(|buf| decode_vectors(buf))
            .collect::<Result<Vec<_>>>()?;
        for (pos, vecs) in raw_vecs.into_iter().enumerate() {
            if vecs.dim as usize != VEC_DIM {
                return Err(Error::Format("vectors.bin dimensions mismatch".into()));
            }
            decoded_legacy[pos] = Some(vecs);
        }
    } else {
        // Step A: fetch immutable upfront header+directory prefix per shard (cached by
        // GlobalCacheBlob for +0 steady-state remote rounds).
        let prefix_reqs: Vec<ReadReq<'_>> = vec_names
            .iter()
            .map(|name| ReadReq {
                name: name.as_str(),
                range: ReadRange::Clamped {
                    offset: 0,
                    max_len: VEC_V12_PREFIX_READ_BYTES,
                },
            })
            .collect();
        let mut prefixes = blob.read_batch(&prefix_reqs)?;

        // Step B: dispatch by version; fetch oversized directory tails (shards > ~21.7k docs)
        // in one batch if needed.
        let mut is_v12 = vec![false; ns_sel];
        let mut legacy_inline = vec![false; ns_sel];
        let mut extra_dir_pos: Vec<usize> = Vec::new();
        let mut extra_dir_reqs: Vec<ReadReq<'_>> = Vec::new();

        for pos in 0..ns_sel {
            let ver = decode_vectors_version(&prefixes[pos])?;
            if ver <= FORMAT_VERSION_V11 || is_legacy_flat_vectors_v12(&prefixes[pos]) {
                if prefixes[pos].len() < VEC_V12_PREFIX_READ_BYTES {
                    legacy_inline[pos] = true;
                }
            } else {
                is_v12[pos] = true;
                let hdr = decode_vectors_v12_header(&prefixes[pos])?;
                if hdr.dim as usize != VEC_DIM {
                    return Err(Error::Format("vectors.bin dimensions mismatch".into()));
                }
                let dir_end = VEC_V12_HEADER_LEN
                    .checked_add(
                        (hdr.num_blocks as usize)
                            .checked_mul(VEC_V12_DIR_ENTRY_LEN)
                            .ok_or_else(|| Error::Format("v12 dir size overflow".into()))?,
                    )
                    .ok_or_else(|| Error::Format("v12 dir end overflow".into()))?;
                if dir_end > prefixes[pos].len() {
                    let off = prefixes[pos].len() as u64;
                    let len = dir_end - prefixes[pos].len();
                    extra_dir_pos.push(pos);
                    extra_dir_reqs.push(ReadReq {
                        name: vec_names[pos].as_str(),
                        range: ReadRange::Slice { offset: off, len },
                    });
                }
            }
        }
        if !extra_dir_reqs.is_empty() {
            let tails = blob.read_batch(&extra_dir_reqs)?;
            for (pos, tail) in extra_dir_pos.into_iter().zip(tails.into_iter()) {
                prefixes[pos].extend_from_slice(&tail);
            }
        }

        // Step C: plan ONE batched read for all needed v12 blocks (not already inside prefix)
        // and any legacy v9..=v11 shards larger than the prefix read.
        enum R2Item {
            Legacy { pos: usize },
            V12Block {
                pos: usize,
                meta: crate::format::VecBlockMeta,
            },
        }
        let mut r2_reqs: Vec<ReadReq<'_>> = Vec::new();
        let mut r2_items: Vec<R2Item> = Vec::new();
        let mut in_prefix_blocks: Vec<(usize, crate::format::VecBlockMeta)> = Vec::new();
        let mut unique_bi_buf: Vec<usize> = Vec::new();

        for pos in 0..ns_sel {
            if !is_v12[pos] {
                if legacy_inline[pos] {
                    let vecs = decode_vectors(&prefixes[pos])?;
                    if vecs.dim as usize != VEC_DIM {
                        return Err(Error::Format("vectors.bin dimensions mismatch".into()));
                    }
                    decoded_legacy[pos] = Some(vecs);
                } else {
                    r2_reqs.push(ReadReq {
                        name: vec_names[pos].as_str(),
                        range: ReadRange::All,
                    });
                    r2_items.push(R2Item::Legacy { pos });
                }
                continue;
            }
            let (hdr, dir) = decode_vectors_dir(&prefixes[pos])?;
            if hdr.dim as usize != VEC_DIM {
                return Err(Error::Format("vectors.bin dimensions mismatch".into()));
            }
            unique_bi_buf.clear();
            for &(ldid, _) in &shard_cands[pos] {
                if let Some(bi) = find_vector_block(&hdr, &dir, ldid) {
                    unique_bi_buf.push(bi);
                }
            }
            unique_bi_buf.sort_unstable();
            unique_bi_buf.dedup();
            let pref_len = prefixes[pos].len() as u64;
            for &bi in &unique_bi_buf {
                let meta = dir[bi];
                let end = meta
                    .offset
                    .checked_add(meta.comp_len as u64)
                    .ok_or_else(|| Error::Format("v12 block end overflow".into()))?;
                if end <= pref_len {
                    in_prefix_blocks.push((pos, meta));
                } else {
                    r2_reqs.push(ReadReq {
                        name: vec_names[pos].as_str(),
                        range: ReadRange::Slice {
                            offset: meta.offset,
                            len: meta.comp_len as usize,
                        },
                    });
                    r2_items.push(R2Item::V12Block { pos, meta });
                }
            }
        }

        // Decode any v12 blocks already covered by the prefix buffer.
        for (pos, meta) in in_prefix_blocks {
            let off = meta.offset as usize;
            let end = off + meta.comp_len as usize;
            let blk = decode_vector_block(&prefixes[pos][off..end], &meta, VEC_DIM as u32)?;
            decoded_v12[pos].push(blk);
        }

        if !r2_reqs.is_empty() {
            let r2_bufs = blob.read_batch(&r2_reqs)?;
            for (item, buf) in r2_items.into_iter().zip(r2_bufs.into_iter()) {
                match item {
                    R2Item::Legacy { pos } => {
                        let vecs = decode_vectors(&buf)?;
                        if vecs.dim as usize != VEC_DIM {
                            return Err(Error::Format("vectors.bin dimensions mismatch".into()));
                        }
                        decoded_legacy[pos] = Some(vecs);
                    }
                    R2Item::V12Block { pos, meta } => {
                        let blk = decode_vector_block(&buf, &meta, VEC_DIM as u32)?;
                        decoded_v12[pos].push(blk);
                    }
                }
            }
        }
        // Keep v12 blocks ordered by first doc ID so chunk order is deterministic and matches v11.
        for blks in &mut decoded_v12 {
            blks.sort_by_key(|b| b.0.first().copied().unwrap_or(0));
        }
    }

    let mut cand_ids: Vec<String> = Vec::new();
    let mut chunks = VecChunkBatch::with_capacity(cand_k * 8);
    let mut tmp_pairs: Vec<(u16, usize)> = Vec::new();
    let mut tmp_v12_pairs: Vec<(u16, usize, usize)> = Vec::new();
    for pos in 0..ns_sel {
        let doc_list = &shard_cands[pos];
        if doc_list.is_empty() {
            continue;
        }
        let mut doc_to_ci: HashMap<u32, u16> = HashMap::with_capacity(doc_list.len());
        for (ldid, uuid) in doc_list {
            let ci = cand_ids.len() as u16;
            doc_to_ci.insert(*ldid, ci);
            cand_ids.push(uuid.clone());
        }
        if let Some(ref vecs) = decoded_legacy[pos] {
            let max_vi = (vecs.vectors_i4.len() / stride).min(vecs.scales.len());
            tmp_pairs.clear();
            let mut last_doc = u32::MAX;
            let mut last_ci: Option<u16> = None;
            for (vi, &doc_id) in vecs.vec_doc_ids.iter().enumerate() {
                if vi >= max_vi {
                    break;
                }
                let ci_opt = if doc_id == last_doc {
                    last_ci
                } else {
                    last_doc = doc_id;
                    let c = doc_to_ci.get(&doc_id).copied();
                    last_ci = c;
                    c
                };
                if let Some(ci) = ci_opt {
                    tmp_pairs.push((ci, vi));
                }
            }
            // Guarantee chunks are grouped contiguously by `cand_idx`.
            tmp_pairs.sort_unstable_by_key(|&(ci, vi)| (ci, vi));
            let base_ptr = vecs.vectors_i4.as_ptr();
            let scales = &vecs.scales;
            for &(ci, vi) in &tmp_pairs {
                chunks.ptrs.push(unsafe { base_ptr.add(vi * stride) });
                chunks.scales.push(scales[vi]);
                chunks.cand_idxs.push(ci);
            }
        } else {
            let blks = &decoded_v12[pos];
            tmp_v12_pairs.clear();
            let mut last_doc = u32::MAX;
            let mut last_ci: Option<u16> = None;
            for (bi, (doc_ids, scales, vecs_i4)) in blks.iter().enumerate() {
                let max_vi = (vecs_i4.len() / stride).min(scales.len());
                for (vi, &doc_id) in doc_ids.iter().enumerate() {
                    if vi >= max_vi {
                        break;
                    }
                    let ci_opt = if doc_id == last_doc {
                        last_ci
                    } else {
                        last_doc = doc_id;
                        let c = doc_to_ci.get(&doc_id).copied();
                        last_ci = c;
                        c
                    };
                    if let Some(ci) = ci_opt {
                        tmp_v12_pairs.push((ci, bi, vi));
                    }
                }
            }
            tmp_v12_pairs.sort_unstable_by_key(|&(ci, bi, vi)| (ci, bi, vi));
            for &(ci, bi, vi) in &tmp_v12_pairs {
                let (_, ref scales, ref vecs_i4) = blks[bi];
                chunks.ptrs.push(unsafe { vecs_i4.as_ptr().add(vi * stride) });
                chunks.scales.push(scales[vi]);
                chunks.cand_idxs.push(ci);
            }
        }
    }

    if chunks.len() == 0 {
        return Ok(Vec::new());
    }

    let mut cands: Vec<VecCand> = Vec::with_capacity(chunks.len());
    let max_cs = unsafe {
        eval_vec_chunk_soa_nz_with_meta(
            &chunks,
            true,
            q_meta,
            &nz_both,
            &nz_lo,
            &nz_hi,
            &mut cands,
            None,
        )
    };
    if cands.is_empty() {
        return Ok(Vec::new());
    }

    let top_m = COARSE_TOP_M.max(k * 16);
    let inv_max_coarse = 0.30 / (max_cs.max(1) as f32);
    let mut best_per_cand = vec![f32::NEG_INFINITY; cand_ids.len()];
    if cands.len() <= top_m {
        for c in &cands {
            let blended = c.cos + (c.cs as f32) * inv_max_coarse;
            let slot = &mut best_per_cand[c.cand_idx as usize];
            if blended > *slot {
                *slot = blended;
            }
        }
    } else {
        let mut order: Vec<(u64, usize)> = cands
            .iter()
            .enumerate()
            .map(|(i, c)| ((((c.cs as u32) as u64) << 32) | ((!(i as u32)) as u64), i))
            .collect();
        order.select_nth_unstable_by(top_m, |a, b| b.0.cmp(&a.0));
        for &(_, idx_c) in &order[..top_m] {
            let c = cands[idx_c];
            let blended = c.cos + (c.cs as f32) * inv_max_coarse;
            let slot = &mut best_per_cand[c.cand_idx as usize];
            if blended > *slot {
                *slot = blended;
            }
        }
    }

    let mut hits: Vec<Hit> = Vec::with_capacity(cand_ids.len());
    for (ci, score) in best_per_cand.into_iter().enumerate() {
        if score > f32::NEG_INFINITY {
            hits.push(Hit {
                id: std::mem::take(&mut cand_ids[ci]),
                score,
            });
        }
    }
    merge_top_k_hits(hits, k)
}

/// Bounded cold vector search routed via the global keyword index (`g/`).
///
/// Loads `g/ids.bin` (header-only when locally cached) first so any [`GlobalCacheBlob`] learns
/// `store_id`, then loads `trigrams.bin` (also cached by [`GlobalCacheBlob`]), and executes at
/// most 3 remote rounds (`<= 2` `g/` rounds + `1` `vectors.bin` batch across `<= max_shards`).
pub fn cold_search_global_vec<B: Blob>(
    blob: &B,
    q: &str,
    k: usize,
) -> Result<(Vec<Hit>, BlobStats)> {
    // Primary path: compact Global `ExtRaBitQ3` IVF (`g/vec_ivf.bin`) — 1 round, < 500 KB at 1.14M!
    match cold_search_global_vec_ivf(blob, q, k, None) {
        Ok(res) => return Ok(res),
        Err(Error::NotFound(_)) => {}
        Err(e) => return Err(e),
    }

    let before = blob.stats();
    let (ids, trigram_idf) = if blob.is_ids_locally_cached() {
        let ids = crate::global::load_global_ids_header(blob)?;
        let trigram_bytes = blob.read_all(TRIGRAMS_FILE)?;
        (ids, decode_trigrams(&trigram_bytes)?)
    } else {
        // Batch `g/ids.bin` + `trigrams.bin` into 1 round (piggybacking `seal.json` when sealed).
        let bufs = blob.read_batch(&[
            ReadReq {
                name: crate::global::GLOBAL_IDS_FILE,
                range: ReadRange::All,
            },
            ReadReq {
                name: TRIGRAMS_FILE,
                range: ReadRange::All,
            },
        ])?;
        (GlobalIds::decode(&bufs[0])?, decode_trigrams(&bufs[1])?)
    };
    let hits = cold_search_global_vec_with_ids(
        blob,
        &ids,
        &trigram_idf,
        q,
        k,
        default_cold_vec_max_shards(),
    )?;
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((hits, delta))
}

/// Statistics returned by [`compact_store`] and [`compact_store_in_place`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactStoreStats {
    pub docs_before: u32,
    pub docs_after: u32,
    pub docs_dropped: u32,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub bytes_freed: u64,
}

/// Write (or replace) `tombstones.bin` atomically inside a store or shard directory.
pub fn write_tombstones(dir: impl AsRef<Path>, tombstones: &TombstoneSet) -> Result<u64> {
    tombstones.save(dir.as_ref().join(TOMBSTONES_FILE))
}

/// Merge additional tombstoned `doc_indices` and/or `doc_ids` into `dir/tombstones.bin` atomically.
pub fn add_tombstones(
    dir: impl AsRef<Path>,
    doc_indices: &[u32],
    doc_ids: &[String],
) -> Result<TombstoneSet> {
    let path = dir.as_ref().join(TOMBSTONES_FILE);
    let mut set = TombstoneSet::load(&path)?.unwrap_or_default();
    for &di in doc_indices {
        set.insert_index(di);
    }
    for id in doc_ids {
        set.insert_id(id.clone());
    }
    set.save(&path)?;
    Ok(set)
}

fn dir_bytes_recursive(dir: &Path) -> Result<u64> {
    let mut total = 0u64;
    if !dir.exists() {
        return Ok(0);
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_dir() {
            total = total.saturating_add(dir_bytes_recursive(&entry.path())?);
        } else {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

/// Physically rewrite a single-segment or sharded store from `src_dir` into `dst_dir`, dropping
/// every tombstoned document so none of its text, dictionary entries, postings, or vectors remain
/// on disk.
pub fn compact_store(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
) -> Result<CompactStoreStats> {
    let src_dir = src_dir.as_ref();
    let dst_dir = dst_dir.as_ref();
    let store = MultiStore::open(src_dir)?;
    let bytes_before = dir_bytes_recursive(src_dir)?;
    let docs_before = store.total_docs();
    let is_sharded = store.is_sharded();
    let shard_bytes_target = store
        .manifest()
        .map(|m| m.shard_bytes_target)
        .unwrap_or(crate::ingest::DEFAULT_SHARD_BYTES);

    let mut live_traces: Vec<crate::ingest::Trace> = Vec::new();
    let mut docs_dropped = 0u32;
    for (si, shard) in store.shards.iter().enumerate() {
        let n = shard.meta().num_docs;
        for local in 0..n {
            let id = shard.doc_id_at(local);
            if store.is_shard_doc_tombstoned(si, local, id)? {
                docs_dropped += 1;
                continue;
            }
            let raw_steps = shard.raw_get_steps_by_idx(local as usize)?;
            let repo = shard.doc_repo(local)?.unwrap_or("").to_owned();
            let steps = raw_steps
                .into_iter()
                .map(|text| crate::ingest::Step {
                    role: "user".to_owned(),
                    text,
                })
                .collect();
            live_traces.push(crate::ingest::Trace {
                id: id.to_owned(),
                repo,
                steps,
            });
        }
    }
    let docs_after = live_traces.len() as u32;
    std::fs::create_dir_all(dst_dir)?;
    if is_sharded {
        let opts = crate::ingest::ShardOptions {
            shard_bytes: shard_bytes_target.max(1),
            ..crate::ingest::ShardOptions::default()
        };
        crate::ingest::ingest_sharded(live_traces.into_iter(), dst_dir, &opts)?;
    } else {
        crate::ingest::ingest(
            live_traces.into_iter(),
            dst_dir,
            &crate::ingest::IngestOptions::default(),
        )?;
    }
    let bytes_after = dir_bytes_recursive(dst_dir)?;
    let bytes_freed = bytes_before.saturating_sub(bytes_after);
    Ok(CompactStoreStats {
        docs_before,
        docs_after,
        docs_dropped,
        bytes_before,
        bytes_after,
        bytes_freed,
    })
}

/// Physically compact a single-segment or sharded store in place by staging into a sibling
/// directory and atomically swapping all store entries before removing old tombstoned files.
pub fn compact_store_in_place(dir: impl AsRef<Path>) -> Result<CompactStoreStats> {
    let dir = dir.as_ref();
    let parent = dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base_name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "store".to_owned());
    let pid = std::process::id();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let stage = parent.join(format!(".{base_name}.compact-stage-{pid}-{nonce}"));
    let backup = parent.join(format!(".{base_name}.compact-backup-{pid}-{nonce}"));

    let stats = match compact_store(dir, &stage) {
        Ok(s) => s,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&stage);
            return Err(e);
        }
    };

    std::fs::create_dir_all(&backup)?;
    let mut moved_old = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let src = dir.join(&name);
        let dst = backup.join(&name);
        if let Err(e) = std::fs::rename(&src, &dst) {
            for old_name in moved_old {
                let _ = std::fs::rename(backup.join(&old_name), dir.join(&old_name));
            }
            let _ = std::fs::remove_dir_all(&stage);
            let _ = std::fs::remove_dir_all(&backup);
            return Err(Error::Io(e));
        }
        moved_old.push(name);
    }

    let mut moved_new = Vec::new();
    for entry in std::fs::read_dir(&stage)? {
        let entry = entry?;
        let name = entry.file_name();
        let src = stage.join(&name);
        let dst = dir.join(&name);
        if let Err(e) = std::fs::rename(&src, &dst) {
            for new_name in moved_new {
                let _ = std::fs::rename(dir.join(&new_name), stage.join(&new_name));
            }
            for old_name in moved_old {
                let _ = std::fs::rename(backup.join(&old_name), dir.join(&old_name));
            }
            let _ = std::fs::remove_dir_all(&stage);
            let _ = std::fs::remove_dir_all(&backup);
            return Err(Error::Io(e));
        }
        moved_new.push(name);
    }

    let _ = std::fs::remove_dir_all(&stage);
    let _ = std::fs::remove_dir_all(&backup);
    let bytes_after = dir_bytes_recursive(dir)?;
    Ok(CompactStoreStats {
        bytes_after,
        bytes_freed: stats.bytes_before.saturating_sub(bytes_after),
        ..stats
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        compress_dict_block_with, encode_dict_block_raw, encode_meta, encode_postings,
        encode_routing, encode_trigrams, encode_vectors, DictBlockMeta, DictBuildEntry,
        StoreMeta,
    };
    use crate::global::{build_global_index, GlobalBuildOptions, GlobalCacheBlob};
    use crate::text::{hash_word_bucket, quantize_i4_packed};
    use std::collections::HashSet;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Mutex as StdMutex;
    use std::time::Instant;

    struct CleanupDir(PathBuf);
    impl Drop for CleanupDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct RecordingBlob<B: Blob> {
        inner: B,
        reqs: StdMutex<Vec<String>>,
    }
    impl<B: Blob> RecordingBlob<B> {
        fn new(inner: B) -> Self {
            Self {
                inner,
                reqs: StdMutex::new(Vec::new()),
            }
        }
        fn take_names(&self) -> Vec<String> {
            std::mem::take(&mut *self.reqs.lock().unwrap())
        }
    }
    impl<B: Blob> Blob for RecordingBlob<B> {
        fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
            {
                let mut g = self.reqs.lock().unwrap();
                for r in reqs {
                    g.push(r.name.to_owned());
                }
            }
            self.inner.read_batch(reqs)
        }
        fn blob_len(&self, name: &str) -> Result<u64> {
            self.inner.blob_len(name)
        }
        fn stats(&self) -> BlobStats {
            self.inner.stats()
        }
        fn sharded_hint(&self) -> Option<bool> {
            self.inner.sharded_hint()
        }
        fn prefer_sharded_probe(&self) -> bool {
            self.inner.prefer_sharded_probe()
        }
        fn configure_parts(&self, part_size: u64, object_sizes: &BTreeMap<String, u64>) {
            self.inner.configure_parts(part_size, object_sizes);
        }
        fn is_ids_locally_cached(&self) -> bool {
            self.inner.is_ids_locally_cached()
        }
    }

    #[test]
    fn scale_142_shards_warm_vec_oov_and_cold_vec_bounded() {
        let base = std::env::temp_dir().join(format!(
            "tsp_scale_142s_vec_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let store_dir = base.join("store");
        let cache_dir = base.join("cache");
        fs::create_dir_all(&store_dir).unwrap();
        let _guard = CleanupDir(base.clone());

        let n_shards = 142usize;
        let docs_per_shard = 500usize; // 71,000 docs (> 65,536!)
        let total_docs = (n_shards * docs_per_shard) as u32;
        let trigram_idf = vec![1.0f32; TRIGRAM_SLOTS];
        fs::write(store_dir.join(TRIGRAMS_FILE), encode_trigrams(&trigram_idf).unwrap()).unwrap();

        let make_doc_vec = |terms: &[&str], out: &mut [u8; VEC_DIM / 2]| -> f32 {
            let mut v = [0.0f32; VEC_DIM];
            for &t in terms {
                let (idx, sign) = hash_word_bucket(t);
                v[idx] += sign;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
            quantize_i4_packed(&v, out)
        };

        let mut vec_needle = [0u8; VEC_DIM / 2];
        let sc_needle = make_doc_vec(&["needle_alpha", "needle_beta", "common_all"], &mut vec_needle);
        let mut vec_broad = [0u8; VEC_DIM / 2];
        let sc_broad = make_doc_vec(&["common_all", "topic_vec"], &mut vec_broad);
        let mut vec_bg = [0u8; VEC_DIM / 2];
        let sc_bg = make_doc_vec(&["bg_noise"], &mut vec_bg);

        let mut shard_entries = Vec::with_capacity(n_shards);
        let mut routing_blocks = Vec::with_capacity(n_shards);
        let mut routing_blooms = Vec::with_capacity(n_shards);
        let mut total_store_bytes = 0u64;

        for si in 0..n_shards {
            let sname = format!("shard-{si:04}");
            let sdir = store_dir.join(&sname);
            fs::create_dir_all(&sdir).unwrap();

            let mut doc_ids = Vec::with_capacity(docs_per_shard);
            let mut doc_lens = vec![100u32; docs_per_shard];
            let mut vec_doc_ids = Vec::with_capacity(docs_per_shard * 2 + 16);
            let mut scales = Vec::with_capacity(docs_per_shard * 2 + 16);
            let mut vectors_i4 = Vec::with_capacity((docs_per_shard * 2 + 16) * (VEC_DIM / 2));

            let is_needle_shard = si == 73;
            let is_topic_shard = si % 2 == 0;
            for di in 0..docs_per_shard {
                doc_ids.push(format!("s{si:03}-d{di:04}"));
                let is_needle = is_needle_shard && di == 42;
                let is_topic = is_topic_shard && di == 10;
                if is_needle {
                    doc_lens[di] = 40;
                    for _ in 0..8 {
                        vec_doc_ids.push(di as u32);
                        scales.push(sc_needle);
                        vectors_i4.extend_from_slice(&vec_needle);
                    }
                } else if is_topic {
                    doc_lens[di] = 60;
                    for _ in 0..8 {
                        vec_doc_ids.push(di as u32);
                        scales.push(sc_broad);
                        vectors_i4.extend_from_slice(&vec_broad);
                    }
                } else {
                    for _ in 0..2 {
                        vec_doc_ids.push(di as u32);
                        scales.push(sc_bg);
                        vectors_i4.extend_from_slice(&vec_bg);
                    }
                }
            }

            // Build sorted term postings: bg_noise (all docs), common_all (every 5th doc),
            // topic_vec (even shards doc 10), needle_alpha/needle_beta (shard 73 doc 42).
            let mut terms: Vec<(&str, Vec<(u32, u32, u32, u32)>)> = Vec::new();
            let bg_posts: Vec<(u32, u32, u32, u32)> = (0..docs_per_shard as u32)
                .map(|d| (d, 1, 0, 0))
                .collect();
            terms.push(("bg_noise", bg_posts));
            let common_posts: Vec<(u32, u32, u32, u32)> = (0..docs_per_shard as u32)
                .step_by(5)
                .map(|d| (d, if d == 10 && is_topic_shard { 3 } else { 1 }, 0, 0))
                .collect();
            terms.push(("common_all", common_posts));
            if is_needle_shard {
                terms.push(("needle_alpha", vec![(42, 4, 0, 0)]));
                terms.push(("needle_beta", vec![(42, 4, 0, 0)]));
            }
            if is_topic_shard {
                terms.push(("topic_vec", vec![(10, 3, 0, 0)]));
            }
            terms.sort_by_key(|(t, _)| *t);

            let mut bf = BloomFilter::new(terms.len().max(16), 12, 4);
            let mut postings_bin = Vec::new();
            let mut entry_bufs: Vec<Vec<u8>> = Vec::with_capacity(terms.len());
            let mut dict_entries = Vec::with_capacity(terms.len());
            for (t, posts) in &terms {
                bf.insert(t.as_bytes());
                let mut enc = Vec::new();
                encode_postings(posts, &mut enc);
                entry_bufs.push(enc);
            }
            let mut ext_meta: Vec<Option<(u64, u32)>> = Vec::with_capacity(terms.len());
            for ((_t, posts), enc) in terms.iter().zip(entry_bufs.iter()) {
                if posts.len() <= (crate::format::INLINE_POSTING_MAX_DF as usize) {
                    ext_meta.push(None);
                } else {
                    let off = postings_bin.len() as u64;
                    postings_bin.extend_from_slice(enc);
                    ext_meta.push(Some((off, enc.len() as u32)));
                }
            }
            for (i, (t, posts)) in terms.iter().enumerate() {
                if let Some((off, len)) = ext_meta[i] {
                    dict_entries.push(DictBuildEntry::External {
                        term: t,
                        df: posts.len() as u32,
                        post_offset: off,
                        post_len: len,
                    });
                } else {
                    dict_entries.push(DictBuildEntry::Inline {
                        term: t,
                        df: posts.len() as u32,
                        postings: &entry_bufs[i],
                    });
                }
            }
            let mut raw_blk = Vec::new();
            encode_dict_block_raw(&dict_entries, &mut raw_blk);
            let enc_prep = crate::codec::PreparedEncoder::new(1, &[]);
            let mut comp = enc_prep.compressor().unwrap();
            let dict_bin = compress_dict_block_with(&raw_blk, &mut comp).unwrap();
            let dblocks = vec![DictBlockMeta {
                first_term: terms[0].0.to_owned(),
                offset: 0,
                len: dict_bin.len() as u32,
            }];
            let meta = StoreMeta {
                num_docs: docs_per_shard as u32,
                avg_dl: 100.0,
                avg_user_dl: 0.0,
                avg_key_dl: 0.0,
                avg_passage_dl: 0.0,
                has_user_field: true,
                has_key_field: true,
                has_passage_field: false,
                doc_ids,
                doc_lens,
                user_doc_lens: vec![0u32; docs_per_shard],
                key_doc_lens: vec![0u32; docs_per_shard],
                passage_counts: Vec::new(),
                passage_talk_masks: Vec::new(),
                passage_lens_q: Vec::new(),
                dict_blocks: dblocks.clone(),
            };
            let meta_bin = encode_meta(&meta).unwrap();
            let vec_bin = encode_vectors(
                vec_doc_ids.len() as u32,
                VEC_DIM as u32,
                &trigram_idf,
                &vec_doc_ids,
                &scales,
                &vectors_i4,
            )
            .unwrap();
            let bloom_bin = bf.encode();

            let sz = (meta_bin.len() + dict_bin.len() + postings_bin.len() + vec_bin.len() + bloom_bin.len()) as u64;
            fs::write(sdir.join(META_FILE), &meta_bin).unwrap();
            fs::write(sdir.join(DICT_FILE), &dict_bin).unwrap();
            fs::write(sdir.join(POSTINGS_FILE), &postings_bin).unwrap();
            fs::write(sdir.join(VECTORS_FILE), &vec_bin).unwrap();
            fs::write(sdir.join(BLOOM_FILE), &bloom_bin).unwrap();
            total_store_bytes += sz;

            routing_blocks.push(dblocks);
            routing_blooms.push(bf);
            shard_entries.push(ShardEntry {
                name: sname,
                docs: docs_per_shard as u32,
                total_weighted_dl: (docs_per_shard * 100) as u64,
                avg_weighted_doc_len: 100.0,
                store_bytes: sz,
                input_bytes: sz,
                dict_blocks: 1,
                unique_terms: terms.len(),
                bloom_bytes: bloom_bin.len() as u64,
            });
        }

        let manifest = Manifest {
            format_version: 1,
            codec: crate::codec::active_codec_name().to_owned(),
            shard_bytes_target: 1024 * 1024,
            total_docs,
            total_weighted_dl: (total_docs as u64) * 100,
            avg_weighted_doc_len: 100.0,
            total_user_dl: 0,
            user_docs: 0,
            avg_user_doc_len: 0.0,
            total_key_dl: 0,
            key_docs: 0,
            avg_key_doc_len: 0.0,
            total_store_bytes,
            total_input_bytes: total_store_bytes,
            has_routing: true,
            has_assoc: false,
            has_passages: false,
            shards: shard_entries,
        };
        fs::write(
            store_dir.join(MANIFEST_FILE),
            manifest.to_json_pretty().unwrap(),
        )
        .unwrap();
        let routing = RoutingData {
            dict_blocks: routing_blocks,
            near_universal: Vec::new(),
            blooms: routing_blooms,
        };
        fs::write(
            store_dir.join(ROUTING_FILE),
            encode_routing(&routing).unwrap(),
        )
        .unwrap();

        // Build global index `g/` (gives `g/ids.bin`, `g/slots.bin`, `g/post.bin`).
        #[cfg(feature = "seal")]
        let _gb = build_global_index(&store_dir, &store_dir, None, &GlobalBuildOptions::default()).unwrap();
        #[cfg(not(feature = "seal"))]
        let _gb = build_global_index(&store_dir, &store_dir, &GlobalBuildOptions::default()).unwrap();

        // 1. Warm VEC across 142 shards (N=71,000 > 65,536): verify latency, accuracy,
        //    and ZERO shards loading dict.bin or vec_bits_pn.
        let ms = MultiStore::open(&store_dir).unwrap();
        let needle_q = Query::new("needle_alpha needle_beta", Mode::Vector, 10);
        let broad_q = Query::new("common_all topic_vec", Mode::Vector, 10);
        let oov_q = Query::new("zzzz_completely_unknown_oov_token_999", Mode::Vector, 10);
        let empty_q = Query::new("", Mode::Vector, 10);

        let nh = ms.search(&needle_q).unwrap();
        assert_eq!(nh[0].id, "s073-d0042", "warm needle top-1 mismatch");
        let bh = ms.search(&broad_q).unwrap();
        assert!(!bh.is_empty(), "warm broad hits empty");
        assert!(
            ms.shards.iter().all(|s| !s.is_vec_loaded()),
            "warm global-routed VEC must NOT load dict.bin or vec_bits_pn"
        );

        let mut warm_times = Vec::with_capacity(40);
        for _ in 0..20 {
            let t0 = Instant::now();
            let h = ms.search(&needle_q).unwrap();
            warm_times.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(h[0].id, "s073-d0042");
            let t1 = Instant::now();
            let h2 = ms.search(&broad_q).unwrap();
            warm_times.push(t1.elapsed().as_secs_f64() * 1e3);
            assert!(!h2.is_empty());
        }
        warm_times.sort_by(|a, b| a.total_cmp(b));
        let wp50 = warm_times[warm_times.len() / 2];
        let wp95 = warm_times[((warm_times.len() - 1) * 95) / 100];

        // Pure-OOV and empty queries must NOT fall back to 142-shard bitplane/dict load.
        let t_oov = Instant::now();
        let oov_h = ms.search(&oov_q).unwrap();
        let oov_ms = t_oov.elapsed().as_secs_f64() * 1e3;
        assert!(oov_h.is_empty(), "OOV warm vec must return empty");
        let empty_h = ms.search(&empty_q).unwrap();
        assert!(empty_h.is_empty(), "empty warm vec must return empty");
        assert!(
            ms.shards.iter().all(|s| !s.is_vec_loaded()),
            "OOV/empty warm VEC must NOT trigger 142-shard dict/bitplane fallback"
        );
        if !cfg!(debug_assertions) {
            assert!(
                wp95 < 3.0,
                "142-shard warm VEC p95 {wp95:.3}ms exceeded 3.0ms target"
            );
            assert!(
                oov_ms < 1.0,
                "142-shard OOV warm VEC took {oov_ms:.3}ms (expected < 1ms)"
            );
        }

        // 2. Bounded global-routed cold VEC (with bootstrapped GlobalCacheBlob).
        let tkey = "test_142s_vec";
        {
            let boot = GlobalCacheBlob::new(LocalBlob::open(&store_dir), &cache_dir, tkey).unwrap();
            let _ = cold_search_global_vec(&boot, "needle_alpha needle_beta", 10).unwrap();
        }
        let run_rec_gvec = |q: &str| {
            let rec = RecordingBlob::new(
                GlobalCacheBlob::new(LocalBlob::open(&store_dir), &cache_dir, tkey).unwrap(),
            );
            let (hits, stats) = cold_search_global_vec(&rec, q, 10).unwrap();
            let names = rec.take_names();
            let vec_gets = names.iter().filter(|n| n.ends_with("/vectors.bin")).count();
            let distinct_vec_shards: HashSet<&str> = names
                .iter()
                .filter(|n| n.ends_with("/vectors.bin"))
                .map(|n| n.as_str())
                .collect();
            let bad_gets = names
                .iter()
                .filter(|n| {
                    n.as_str() == ROUTING_FILE
                        || n.ends_with("/meta.bin")
                        || n.ends_with("/dict.bin")
                })
                .count();
            (hits, stats, vec_gets, distinct_vec_shards.len(), bad_gets)
        };
        let (gn_h, gn_st, gn_vg, gn_sh, gn_bad) = run_rec_gvec("needle_alpha needle_beta");
        assert_eq!(gn_h[0].id, "s073-d0042", "cold global vec needle mismatch");
        assert!(gn_st.rounds <= 4, "cold global vec needle first-touch rounds={}", gn_st.rounds);
        assert!(gn_sh <= DEFAULT_COLD_VEC_MAX_SHARDS, "needle distinct_vec_shards={gn_sh}");
        assert!(gn_vg <= crate::http_blob::MAX_BATCH_RANGES, "needle vec_gets={gn_vg}");
        assert_eq!(gn_bad, 0, "cold global vec must not touch routing/meta/dict");
        let (gn2_h, gn2_st, _, gn2_sh, gn2_bad) = run_rec_gvec("needle_alpha needle_beta");
        assert_eq!(gn2_h[0].id, "s073-d0042");
        assert!(gn2_st.rounds <= 3, "cold global vec needle cached rounds={}", gn2_st.rounds);
        assert!(gn2_sh <= DEFAULT_COLD_VEC_MAX_SHARDS);
        assert_eq!(gn2_bad, 0);

        let (gb_h, gb_st, gb_vg, gb_sh, gb_bad) = run_rec_gvec("common_all topic_vec");
        assert!(!gb_h.is_empty(), "cold global vec broad empty");
        assert!(gb_st.rounds <= 4, "cold global vec broad first-touch rounds={}", gb_st.rounds);
        assert!(gb_sh <= DEFAULT_COLD_VEC_MAX_SHARDS, "broad distinct_vec_shards={gb_sh}");
        assert!(gb_vg <= crate::http_blob::MAX_BATCH_RANGES, "broad vec_gets={gb_vg}");
        assert_eq!(gb_bad, 0, "cold global vec broad must not touch routing/meta/dict");
        let (gb2_h, gb2_st, _, gb2_sh, gb2_bad) = run_rec_gvec("common_all topic_vec");
        assert!(!gb2_h.is_empty());
        assert!(gb2_st.rounds <= 3, "cold global vec broad cached rounds={}", gb2_st.rounds);
        assert!(gb2_sh <= DEFAULT_COLD_VEC_MAX_SHARDS);
        assert_eq!(gb2_bad, 0);

        let (go_h, _go_st, go_vg, go_sh, go_bad) = run_rec_gvec("zzzz_completely_unknown_oov_token_999");
        assert!(go_h.is_empty(), "cold global vec OOV must be empty");
        assert_eq!(go_vg, 0, "cold global vec OOV must fetch 0 vectors.bin");
        assert_eq!(go_sh, 0);
        assert_eq!(go_bad, 0);

        // 3. Legacy `cold_query_vec_sharded` bounded to <= DEFAULT_COLD_VEC_MAX_SHARDS shards.
        let rec_leg_needle = RecordingBlob::new(LocalBlob::open(&store_dir));
        let ln_h = cold_query_vec_sharded(&rec_leg_needle, "needle_alpha needle_beta", 10).unwrap();
        let ln_st = rec_leg_needle.stats();
        let ln_vg = rec_leg_needle
            .take_names()
            .iter()
            .filter(|n| n.ends_with("/vectors.bin"))
            .count();
        assert_eq!(ln_h[0].id, "s073-d0042", "legacy cold vec needle mismatch");
        assert!(ln_st.rounds <= 2, "legacy cold vec needle rounds={}", ln_st.rounds);
        assert!(ln_vg <= DEFAULT_COLD_VEC_MAX_SHARDS, "legacy needle vec_gets={ln_vg}");

        let rec_leg_broad = RecordingBlob::new(LocalBlob::open(&store_dir));
        let lb_h = cold_query_vec_sharded(&rec_leg_broad, "common_all topic_vec", 10).unwrap();
        let lb_st = rec_leg_broad.stats();
        let lb_vg = rec_leg_broad
            .take_names()
            .iter()
            .filter(|n| n.ends_with("/vectors.bin"))
            .count();
        assert!(!lb_h.is_empty(), "legacy cold vec broad empty");
        assert!(lb_st.rounds <= 2, "legacy cold vec broad rounds={}", lb_st.rounds);
        assert_eq!(lb_vg, DEFAULT_COLD_VEC_MAX_SHARDS, "legacy broad should cap at {DEFAULT_COLD_VEC_MAX_SHARDS}, got {lb_vg}");

        let rec_leg_oov = RecordingBlob::new(LocalBlob::open(&store_dir));
        let lo_h = cold_query_vec_sharded(&rec_leg_oov, "zzzz_completely_unknown_oov_token_999", 10).unwrap();
        let lo_st = rec_leg_oov.stats();
        let lo_vg = rec_leg_oov
            .take_names()
            .iter()
            .filter(|n| n.ends_with("/vectors.bin"))
            .count();
        assert!(lo_h.is_empty());
        assert_eq!(lo_st.rounds, 1);
        assert_eq!(lo_vg, 0);

        eprintln!(
            "BENCH_142S_WARM_VEC: N={total_docs} shards={n_shards} warm_p50={wp50:.3}ms warm_p95={wp95:.3}ms oov={oov_ms:.3}ms vec_loaded_shards=0"
        );
        eprintln!(
            "BENCH_142S_COLD_VEC_GLOBAL: needle=(rnd={} gets={} vec_gets={} bytes={}) broad=(rnd={} gets={} vec_gets={} bytes={}) oov=(vec_gets={})",
            gn_st.rounds, gn_st.gets, gn_vg, gn_st.bytes, gb_st.rounds, gb_st.gets, gb_vg, gb_st.bytes, go_vg
        );
        eprintln!(
            "BENCH_142S_COLD_VEC_LEGACY: needle=(rnd={} gets={} vec_gets={}) broad=(rnd={} gets={} vec_gets={}) oov=(rnd={} vec_gets={})",
            ln_st.rounds, ln_st.gets, ln_vg, lb_st.rounds, lb_st.gets, lb_vg, lo_st.rounds, lo_vg
        );
    }

    #[test]
    fn scale_142_shards_cold_vec_v12_vs_v11_bytes_and_parity() {
        use crate::format::{encode_vectors_blocked, encode_vectors_v11, DEFAULT_VEC_BLOCK_DOCS};

        let base = std::env::temp_dir().join(format!(
            "tsp_scale_8x8503_v12_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let store_v11 = base.join("store_v11");
        let store_v12 = base.join("store_v12");
        let cache_v11 = base.join("cache_v11");
        let cache_v12 = base.join("cache_v12");
        fs::create_dir_all(&store_v11).unwrap();
        fs::create_dir_all(&store_v12).unwrap();
        let _guard = CleanupDir(base.clone());

        // Realistic 1.14M worst-case 8-shard footprint: 8 shards x 8,503 docs/shard
        // with pseudo-random non-trivial 4-bit vectors (incompressible like real corpus, ~3.9x ratio).
        let n_shards = 8usize;
        let docs_per_shard = 8_503usize;
        let chunks_per_doc = 8usize;
        let total_docs = (n_shards * docs_per_shard) as u32;
        let trigram_idf = vec![1.0f32; TRIGRAM_SLOTS];
        let tri_bytes = encode_trigrams(&trigram_idf).unwrap();
        fs::write(store_v11.join(TRIGRAMS_FILE), &tri_bytes).unwrap();
        fs::write(store_v12.join(TRIGRAMS_FILE), &tri_bytes).unwrap();

        let make_doc_vec = |terms: &[&str], out: &mut [u8; VEC_DIM / 2]| -> f32 {
            let mut v = [0.0f32; VEC_DIM];
            for &t in terms {
                let (idx, sign) = hash_word_bucket(t);
                v[idx] += sign;
            }
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
            quantize_i4_packed(&v, out)
        };
        let mut vec_needle = [0u8; VEC_DIM / 2];
        let sc_needle = make_doc_vec(&["needle_x", "common_b"], &mut vec_needle);
        let mut vec_cand = [0u8; VEC_DIM / 2];
        let sc_cand = make_doc_vec(&["common_b", "topic_q"], &mut vec_cand);

        // Build one representative 8,503-doc background vector block pattern (~2.1 KB comp/doc
        // via sparse ~25% nonzero nibbles mirroring real quantized traces).
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let mut shard_entries = Vec::with_capacity(n_shards);
        let mut routing_blocks = Vec::with_capacity(n_shards);
        let mut routing_blooms = Vec::with_capacity(n_shards);
        let mut total_bytes_v11 = 0u64;
        let mut total_vec_v11 = 0u64;
        let mut total_vec_v12 = 0u64;

        let stride = VEC_DIM / 2;
        for si in 0..n_shards {
            let sname = format!("shard-{si:04}");
            let sdir11 = store_v11.join(&sname);
            let sdir12 = store_v12.join(&sname);
            fs::create_dir_all(&sdir11).unwrap();
            fs::create_dir_all(&sdir12).unwrap();

            let mut doc_ids = Vec::with_capacity(docs_per_shard);
            let mut doc_lens = vec![100u32; docs_per_shard];
            let mut vec_doc_ids = Vec::with_capacity(docs_per_shard * chunks_per_doc);
            let mut scales = Vec::with_capacity(docs_per_shard * chunks_per_doc);
            let mut vectors_i4 = vec![0u8; docs_per_shard * chunks_per_doc * stride];

            // Spread 12 matching candidates across each shard in different B=32 blocks.
            let cand_docs: Vec<usize> = (0..12).map(|j| 100 + j * 640).collect();
            for di in 0..docs_per_shard {
                doc_ids.push(format!("w{si:02}-d{di:05}"));
                let is_needle = si == 3 && di == 100;
                let is_cand = cand_docs.contains(&di);
                for _c in 0..chunks_per_doc {
                    let vi = vec_doc_ids.len();
                    vec_doc_ids.push(di as u32);
                    let dst = &mut vectors_i4[vi * stride..(vi + 1) * stride];
                    if is_needle {
                        doc_lens[di] = 40;
                        scales.push(sc_needle);
                        dst.copy_from_slice(&vec_needle);
                    } else if is_cand {
                        doc_lens[di] = 60;
                        scales.push(sc_cand);
                        dst.copy_from_slice(&vec_cand);
                    } else {
                        scales.push(0.25);
                        // ~25% sparse non-zero bytes giving realistic zstd compression (~3-4x)
                        for b in dst.iter_mut().step_by(4) {
                            *b = (next_u64() & 0xff) as u8;
                        }
                    }
                }
            }

            let mut terms: Vec<(&str, Vec<(u32, u32, u32, u32)>)> = Vec::new();
            let cb_posts: Vec<(u32, u32, u32, u32)> =
                cand_docs.iter().map(|&d| (d as u32, 3, 0, 0)).collect();
            terms.push(("common_b", cb_posts));
            let tq_posts: Vec<(u32, u32, u32, u32)> =
                cand_docs.iter().map(|&d| (d as u32, 2, 0, 0)).collect();
            terms.push(("topic_q", tq_posts));
            if si == 3 {
                terms.push(("needle_x", vec![(100, 5, 0, 0)]));
            }
            terms.sort_by_key(|(t, _)| *t);

            let mut bf = BloomFilter::new(16, 12, 4);
            let postings_bin = Vec::new();
            let mut dict_entries = Vec::new();
            let mut enc_bufs = Vec::new();
            for (t, posts) in &terms {
                bf.insert(t.as_bytes());
                let mut enc = Vec::new();
                encode_postings(posts, &mut enc);
                enc_bufs.push(enc);
            }
            for (i, (t, posts)) in terms.iter().enumerate() {
                dict_entries.push(DictBuildEntry::Inline {
                    term: t,
                    df: posts.len() as u32,
                    postings: &enc_bufs[i],
                });
            }
            let mut raw_blk = Vec::new();
            encode_dict_block_raw(&dict_entries, &mut raw_blk);
            let enc_prep = crate::codec::PreparedEncoder::new(1, &[]);
            let mut comp = enc_prep.compressor().unwrap();
            let dict_bin = compress_dict_block_with(&raw_blk, &mut comp).unwrap();
            let dblocks = vec![DictBlockMeta {
                first_term: terms[0].0.to_owned(),
                offset: 0,
                len: dict_bin.len() as u32,
            }];
            let meta = StoreMeta {
                num_docs: docs_per_shard as u32,
                avg_dl: 100.0,
                avg_user_dl: 0.0,
                avg_key_dl: 0.0,
                avg_passage_dl: 0.0,
                has_user_field: true,
                has_key_field: true,
                has_passage_field: false,
                doc_ids,
                doc_lens,
                user_doc_lens: vec![0u32; docs_per_shard],
                key_doc_lens: vec![0u32; docs_per_shard],
                passage_counts: Vec::new(),
                passage_talk_masks: Vec::new(),
                passage_lens_q: Vec::new(),
                dict_blocks: dblocks.clone(),
            };
            let meta_bin = encode_meta(&meta).unwrap();
            let vec_v11 = encode_vectors_v11(
                vec_doc_ids.len() as u32,
                VEC_DIM as u32,
                &trigram_idf,
                &vec_doc_ids,
                &scales,
                &vectors_i4,
            )
            .unwrap();
            let vec_v12 = encode_vectors_blocked(
                vec_doc_ids.len() as u32,
                VEC_DIM as u32,
                &trigram_idf,
                &vec_doc_ids,
                &scales,
                &vectors_i4,
                DEFAULT_VEC_BLOCK_DOCS,
            )
            .unwrap();
            total_vec_v11 += vec_v11.len() as u64;
            total_vec_v12 += vec_v12.len() as u64;

            let bloom_bin = bf.encode();
            for sdir in [&sdir11, &sdir12] {
                fs::write(sdir.join(META_FILE), &meta_bin).unwrap();
                fs::write(sdir.join(DICT_FILE), &dict_bin).unwrap();
                fs::write(sdir.join(POSTINGS_FILE), &postings_bin).unwrap();
                fs::write(sdir.join(BLOOM_FILE), &bloom_bin).unwrap();
            }
            fs::write(sdir11.join(VECTORS_FILE), &vec_v11).unwrap();
            fs::write(sdir12.join(VECTORS_FILE), &vec_v12).unwrap();

            let sz = (meta_bin.len() + dict_bin.len() + postings_bin.len() + vec_v11.len() + bloom_bin.len()) as u64;
            total_bytes_v11 += sz;
            routing_blocks.push(dblocks);
            routing_blooms.push(bf);
            shard_entries.push(ShardEntry {
                name: sname,
                docs: docs_per_shard as u32,
                total_weighted_dl: (docs_per_shard * 100) as u64,
                avg_weighted_doc_len: 100.0,
                store_bytes: sz,
                input_bytes: sz,
                dict_blocks: 1,
                unique_terms: terms.len(),
                bloom_bytes: bloom_bin.len() as u64,
            });
        }

        let manifest = Manifest {
            format_version: 1,
            codec: crate::codec::active_codec_name().to_owned(),
            shard_bytes_target: 64 * 1024 * 1024,
            total_docs,
            total_weighted_dl: (total_docs as u64) * 100,
            avg_weighted_doc_len: 100.0,
            total_user_dl: 0,
            user_docs: 0,
            avg_user_doc_len: 0.0,
            total_key_dl: 0,
            key_docs: 0,
            avg_key_doc_len: 0.0,
            total_store_bytes: total_bytes_v11,
            total_input_bytes: total_bytes_v11,
            has_routing: true,
            has_assoc: false,
            has_passages: false,
            shards: shard_entries,
        };
        let manifest_json = manifest.to_json_pretty().unwrap();
        let routing_bin = encode_routing(&RoutingData {
            dict_blocks: routing_blocks,
            near_universal: Vec::new(),
            blooms: routing_blooms,
        })
        .unwrap();
        for dir in [&store_v11, &store_v12] {
            fs::write(dir.join(MANIFEST_FILE), &manifest_json).unwrap();
            fs::write(dir.join(ROUTING_FILE), &routing_bin).unwrap();
            let _ = build_global_index(dir, dir, None, &GlobalBuildOptions::default()).unwrap();
        }

        // Bootstrap both caches
        {
            let b11 = GlobalCacheBlob::new(LocalBlob::open(&store_v11), &cache_v11, "v11").unwrap();
            let _ = cold_search_global_vec(&b11, "needle_x common_b", 10).unwrap();
            let b12 = GlobalCacheBlob::new(LocalBlob::open(&store_v12), &cache_v12, "v12").unwrap();
            let _ = cold_search_global_vec(&b12, "needle_x common_b", 10).unwrap();
            let _ = cold_search_global_vec(&b12, "common_b topic_q", 10).unwrap();
        }

        for q in ["needle_x common_b", "common_b topic_q"] {
            let b11 = GlobalCacheBlob::new(LocalBlob::open(&store_v11), &cache_v11, "v11").unwrap();
            let t0 = Instant::now();
            let (h11, st11) = cold_search_global_vec(&b11, q, 10).unwrap();
            let ms11 = t0.elapsed().as_secs_f64() * 1e3;

            let b12 = GlobalCacheBlob::new(LocalBlob::open(&store_v12), &cache_v12, "v12").unwrap();
            let t1 = Instant::now();
            let (h12, st12) = cold_search_global_vec(&b12, q, 10).unwrap();
            let ms12 = t1.elapsed().as_secs_f64() * 1e3;

            assert_eq!(h11.len(), h12.len(), "hit len mismatch for {q}");
            for (a, b) in h11.iter().zip(h12.iter()) {
                assert_eq!(a.id, b.id, "doc id mismatch for {q}");
                assert_eq!(a.score.to_bits(), b.score.to_bits(), "score mismatch for {q}");
            }
            assert!(st12.rounds <= 3, "cached v12 rounds={} > 3", st12.rounds);
            assert!(
                st12.bytes < 15 * 1024 * 1024,
                "8x8503 v12 bytes {} >= 15 MiB",
                st12.bytes
            );
            eprintln!(
                "BENCH_8X8503_WORSTCASE_V12_VS_V11 q={q:?} v11=(bytes={} rnd={} gets={} ms={ms11:.2}) v12=(bytes={} rnd={} gets={} ms={ms12:.2}) reduct={:.2}x",
                st11.bytes, st11.rounds, st11.gets, st12.bytes, st12.rounds, st12.gets,
                st11.bytes as f64 / st12.bytes.max(1) as f64
            );
        }

        // Verify sealed-64K & sealed-16K worst-case byte bounds
        #[cfg(feature = "seal")]
        {
            use crate::seal::{seal_store_dir, SealOptions, SealedBlob, StoreKey};
            let key = StoreKey::generate().unwrap();
            let s11_64 = base.join("sealed_v11_64k");
            let s12_64 = base.join("sealed_v12_64k");
            let s12_16 = base.join("sealed_v12_16k");
            let sc11 = base.join("scache_v11");
            let sc12_64 = base.join("scache_v12_64");
            let sc12_16 = base.join("scache_v12_16");
            seal_store_dir(&store_v11, &s11_64, &key, &SealOptions::default()).unwrap();
            seal_store_dir(&store_v12, &s12_64, &key, &SealOptions::default()).unwrap();
            let mut opts16 = SealOptions::default();
            opts16.object_block_sizes.insert("vectors.bin".to_owned(), 16 * 1024);
            seal_store_dir(&store_v12, &s12_16, &key, &opts16).unwrap();

            let open_sealed = |dir: &Path, cdir: &Path, tag: &str| {
                let g = GlobalCacheBlob::new(LocalBlob::open(dir), cdir, tag).unwrap();
                SealedBlob::new(g, key.clone()).with_coalesce_gap(0)
            };
            // Bootstrap caches (including v12 prefix ciphertext)
            let _ = cold_search_global_vec(&open_sealed(&s11_64, &sc11, "s11"), "common_b topic_q", 10).unwrap();
            let _ = cold_search_global_vec(&open_sealed(&s12_64, &sc12_64, "s12_64"), "common_b topic_q", 10).unwrap();
            let _ = cold_search_global_vec(&open_sealed(&s12_16, &sc12_16, "s12_16"), "common_b topic_q", 10).unwrap();

            let (hs11, ss11) = cold_search_global_vec(&open_sealed(&s11_64, &sc11, "s11"), "common_b topic_q", 10).unwrap();
            let (hs12_64, ss12_64) = cold_search_global_vec(&open_sealed(&s12_64, &sc12_64, "s12_64"), "common_b topic_q", 10).unwrap();
            let (hs12_16, ss12_16) = cold_search_global_vec(&open_sealed(&s12_16, &sc12_16, "s12_16"), "common_b topic_q", 10).unwrap();
            assert_eq!(hs11.len(), hs12_64.len());
            assert_eq!(hs11.len(), hs12_16.len());
            for ((a, b), c) in hs11.iter().zip(hs12_64.iter()).zip(hs12_16.iter()) {
                assert_eq!(a.id, b.id);
                assert_eq!(a.id, c.id);
                assert_eq!(a.score.to_bits(), b.score.to_bits());
                assert_eq!(a.score.to_bits(), c.score.to_bits());
            }
            assert!(ss12_64.rounds <= 3, "sealed-64K cached rounds={}", ss12_64.rounds);
            assert!(ss12_16.rounds <= 3, "sealed-16K cached rounds={}", ss12_16.rounds);
            assert!(
                ss12_64.bytes < 15 * 1024 * 1024,
                "8x8503 sealed-64K v12 bytes {} >= 15 MiB",
                ss12_64.bytes
            );
            eprintln!(
                "BENCH_8X8503_SEALED_V12_VS_V11 v11_64=(bytes={} rnd={} gets={}) v12_64=(bytes={} rnd={} gets={} reduct={:.2}x) v12_16=(bytes={} rnd={} gets={} reduct={:.2}x)",
                ss11.bytes, ss11.rounds, ss11.gets,
                ss12_64.bytes, ss12_64.rounds, ss12_64.gets, ss11.bytes as f64 / ss12_64.bytes.max(1) as f64,
                ss12_16.bytes, ss12_16.rounds, ss12_16.gets, ss11.bytes as f64 / ss12_16.bytes.max(1) as f64
            );
        }

        let growth_pct = (total_vec_v12 as f64 - total_vec_v11 as f64) * 100.0 / total_vec_v11 as f64;
        eprintln!(
            "BENCH_8X8503_DISK_SIZE v11_bytes={total_vec_v11} v12_bytes={total_vec_v12} growth_pct={growth_pct:+.2}%"
        );
    }
}

// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::assoc::{decode_sem_vectors, AssocModel, ASSOC_FILE, SEM_VECS_FILE};
use crate::blob::{Blob, LocalBlob, PrefixedBlob, ReadRange, ReadReq};
use crate::bloom::BloomFilter;
use crate::error::{Error, Result};
use crate::format::{
    decode_docs_idx, decode_meta, decode_routing, decode_trigrams, decode_vectors,
    find_dict_block, lookup_terms_in_block, ColdTermEntry, RoutingData, BLOOM_FILE,
    BOILERPLATE_FILE, DICT_FILE, DOCS_FILE, DOCS_IDX_FILE, MANIFEST_FILE, META_FILE,
    POSTINGS_FILE, ROUTING_FILE, TRIGRAMS_FILE, VECTORS_FILE,
};
use crate::query::{
    compile_query_word_masks, cosine_top_k, embed_query, embed_sem_query, hybrid_fuse_adaptive,
    query_oov_fraction, reconstruct_doc_prefixed, rrf_fuse_weighted,
    score_bm25_postings_with_avg_dl, score_sem_vecs, Hit, Mode, Query, Store, StoreStats, BM25_K3,
    COARSE_TOP_M, HYBRID_RRF_K, SEM_PREFILTER_TOP_K, SEM_PREFILTER_VECS_THRESHOLD,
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
pub struct MultiStore<B: Blob = LocalBlob> {
    blob: Arc<B>,
    manifest: Option<Manifest>,
    shards: Vec<Store<PrefixedBlob<B>>>,
    blooms: Vec<BloomFilter>,
    mixed_format_versions: bool,
    trigram_guard: Mutex<()>,
    global_trigram_idf: OnceLock<Vec<f32>>,
    assoc: OnceLock<Option<AssocModel>>,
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
                blooms: Vec::new(),
                mixed_format_versions: false,
                trigram_guard: Mutex::new(()),
                global_trigram_idf: OnceLock::new(),
                assoc: OnceLock::new(),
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

        Ok(Self {
            blob: root,
            manifest: Some(manifest),
            shards,
            blooms,
            mixed_format_versions,
            trigram_guard: Mutex::new(()),
            global_trigram_idf: OnceLock::new(),
            assoc: OnceLock::new(),
        })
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

    /// Execute a warm search across all shards (in parallel when the `parallel` feature is enabled).
    pub fn search(&self, query: &Query) -> Result<Vec<Hit>> {
        if self.shards.is_empty() || query.k == 0 {
            return Ok(Vec::new());
        }
        if self.manifest.is_none() {
            return self.shards[0].search(query);
        }
        match query.mode {
            Mode::Keyword => self.search_kw(&query.text, query.k),
            Mode::Vector => self.search_vec(&query.text, query.k),
            Mode::Hybrid => {
                let cand_k = (query.k * 6).max(60);
                let total_sem_vecs = self.total_sem_vecs()?;
                let use_prefilter = total_sem_vecs > SEM_PREFILTER_VECS_THRESHOLD;
                let fetch_k = if use_prefilter {
                    cand_k.max(SEM_PREFILTER_TOP_K)
                } else {
                    cand_k
                };
                let mut kw_hits = self.search_kw(&query.text, fetch_k)?;
                let mut hash_hits = self.search_hash_vec(&query.text, fetch_k)?;
                let sem_hits = if use_prefilter {
                    let mut cand_ids: Vec<&str> =
                        Vec::with_capacity(kw_hits.len() + hash_hits.len());
                    for h in &kw_hits {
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
                hash_hits.truncate(cand_k);
                let oov_frac = self
                    .ensure_assoc()?
                    .map(|a| query_oov_fraction(&query.text, a))
                    .unwrap_or(0.0);
                Ok(hybrid_fuse_adaptive(
                    &query.text,
                    oov_frac,
                    &kw_hits,
                    &hash_hits,
                    &sem_hits,
                    query.k,
                ))
            }
        }
    }

    fn search_kw(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 || k == 0 {
            return Ok(Vec::new());
        }

        let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
        tokenize(q, |tok| {
            *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
        });
        if qtf_map.is_empty() {
            return Ok(Vec::new());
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
            return Ok(Vec::new());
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
            return Ok(Vec::new());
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

        let shard_indices: Vec<usize> = active_shards.iter().map(|&(si, _)| si).collect();

        #[cfg(feature = "parallel")]
        let per_shard_hits: Vec<Result<Vec<Hit>>> = shard_indices
            .par_iter()
            .map(|&si| {
                self.shards[si].search_kw_with_weights(
                    &term_weights,
                    global_avg_dl,
                    global_avg_user_dl,
                    global_avg_key_dl,
                    k,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let per_shard_hits: Vec<Result<Vec<Hit>>> = shard_indices
            .iter()
            .map(|&si| {
                self.shards[si].search_kw_with_weights(
                    &term_weights,
                    global_avg_dl,
                    global_avg_user_dl,
                    global_avg_key_dl,
                    k,
                )
            })
            .collect();

        let mut merged: Vec<Hit> = Vec::with_capacity(shard_indices.len() * k);
        for res in per_shard_hits {
            merged.extend(res?);
        }
        merge_top_k_hits(merged, k)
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

    fn search_hash_vec(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let manifest = self.manifest.as_ref().expect("sharded manifest");
        if manifest.total_docs == 0 || k == 0 {
            return Ok(Vec::new());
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
        let top_m = COARSE_TOP_M.max(k * 16);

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
        for shard in &self.shards {
            if shard.has_doc_id(id) {
                return shard.get(id);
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
                + self.blob.blob_len(ASSOC_FILE)?;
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
    match query.mode {
        Mode::Keyword => cold_query_kw_sharded(blob, &query.text, query.k),
        Mode::Vector => cold_query_vec_sharded(blob, &query.text, query.k),
        Mode::Hybrid => cold_query_hybrid_sharded(blob, &query.text, query.k),
    }
}

/// 3-round cold hybrid search on a sharded store with zero duplicate blob fetches:
/// - Round 1: `manifest.json` + `routing.bin` + `trigrams.bin`
/// - Round 2: Bloom-filtered `dict.bin` blocks + all shards' `meta.bin` + `vectors.bin`
/// - Round 3: surviving external `postings.bin` slices (only if needed)
fn cold_query_hybrid_sharded<B: Blob>(blob: &B, q: &str, k: usize) -> Result<Vec<Hit>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    let cand_k = (k * 6).max(60);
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
    let mut r2_reqs: Vec<ReadReq<'_>> = Vec::with_capacity(
        num_shards * (if has_assoc { 3 } else { 2 }) + by_shard_block.len() + 1,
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

    let kw_hits = if global_weights.is_empty() {
        Vec::new()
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
        let mut merged = Vec::with_capacity(plans.len() * cand_k);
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
            merged.extend(score_bm25_postings_with_avg_dl(
                &metas[plan.si],
                global_avg_dl,
                global_avg_user_dl,
                global_avg_key_dl,
                &term_postings,
                cand_k,
            ));
        }
        merge_top_k_hits(merged, cand_k)?
    };

    Ok(hybrid_fuse_adaptive(
        q, oov_frac, &kw_hits, &hash_hits, &sem_hits, k,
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

    // Round 2: read all shards' meta.bin + vectors.bin + Bloom-filtered dict blocks in one batch.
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
    let cand_k = if has_assoc { k.max(60) } else { k };
    let mut r2_reqs: Vec<ReadReq<'_>> = Vec::with_capacity(
        num_shards * (if has_assoc { 3 } else { 2 }) + by_shard_block.len() + 1,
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

    let hash_hits = if let Some(qvec) = embed_query(q, manifest.total_docs, &global_trigram_idf, |term| {
        let mut sum = 0u32;
        for f in &per_shard_found {
            if let Some(e) = f.get(term) {
                sum = sum.saturating_add(e.df);
            }
        }
        sum
    }) {
        let mut merged: Vec<Hit> = Vec::with_capacity(num_shards * cand_k);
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

    let sem_hits = if let Some(aidx) = assoc_idx {
        let assoc = AssocModel::from_bytes(&r2_bufs[aidx])?;
        let global_q = if assoc.has_nonzero_pc1() {
            embed_sem_query(q, &assoc, &assoc.pc1, manifest.total_docs)?
        } else {
            None
        };
        let mut merged: Vec<Hit> = Vec::with_capacity(num_shards * cand_k);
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

    let docs_idx_name = format!("{}/{}", manifest.shards[si].name, DOCS_IDX_FILE);
    let docs_bin_name = format!("{}/{}", manifest.shards[si].name, DOCS_FILE);
    let docs_idx_bytes = blob.read_all(&docs_idx_name)?;
    let docs_idx = decode_docs_idx(&docs_idx_bytes)?;
    reconstruct_doc_prefixed(blob, &docs_bin_name, &docs_idx, doc_idx).map(Some)
}

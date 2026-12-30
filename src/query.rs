// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use crate::assoc::{
    decode_sem_vectors, AssocModel, SemVectorsData, ASSOC_FILE, SEM_VECS_FILE,
};
use crate::blob::{Blob, BlobStats, LocalBlob, ReadRange, ReadReq};
use crate::error::{Error, Result};
use crate::format::{
    decode_chunk_block, decode_docs_idx, decode_full_dict, decode_meta, decode_vectors,
    find_dict_block, for_each_key_posting, for_each_posting, for_each_user_posting,
    lookup_terms_in_block, ColdTermEntry, DocsIndex, StoreMeta, TermEntry, VectorsData,
    DICT_BLOCK_SIZE, DICT_FILE, DOCS_FILE, DOCS_IDX_FILE, INLINE_OFFSET_FLAG,
    INLINE_POSTING_MAX_DF, MANIFEST_FILE, META_FILE, POSTINGS_FILE, POSTING_SKIP_BLOCK,
    VECTORS_FILE,
};
use crate::text::{
    for_each_trigram, hash_trigram_bucket, hash_trigram_slot, hash_word_bucket, idf,
    l2_normalize_slice, quantize_i8, tokenize, VEC_DIM, VEC_WORD_DIM,
};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25F_USER_WEIGHT: f32 = 4.0;
const USER_FIELD_BONUS: f32 = 0.25;
const BM25F_KEY_WEIGHT: f32 = 4.0;
const KEY_FIELD_BONUS: f32 = 0.25;
pub(crate) const BM25_K3: f32 = 1.2;
pub(crate) const SEM_VEC_RRF_WEIGHT: f32 = 0.50;
pub(crate) const HYBRID_RRF_K: f32 = 20.0;
pub(crate) const HYBRID_HASH_WEIGHT: f32 = 0.35;
pub(crate) const HYBRID_SEM_WEIGHT: f32 = 0.45;
const HYBRID_NEEDLE_SEM_DAMP: f32 = 0.90;
const HYBRID_NEEDLE_HASH_DAMP: f32 = 0.45;
const HYBRID_CONF_LO: f32 = 1.08;
const HYBRID_CONF_HI: f32 = 1.32;
const HYBRID_TOP1_LOCK_RATIO: f32 = 1.15;
const HYBRID_BM25_SCORE_WEIGHT: f32 = 0.75;
pub(crate) const SEM_PREFILTER_VECS_THRESHOLD: usize = 400_000;
pub(crate) const SEM_PREFILTER_TOP_K: usize = 500;
const BITPLANE_WORDS: usize = VEC_DIM / 64;
const BITPLANE_TILE: usize = 1024;
pub(crate) const COARSE_TOP_M: usize = 512;

/// Search mode for [`Query`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Keyword,
    Vector,
    Hybrid,
}

/// Search query passed to [`Store::search`] and [`cold_search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    pub text: String,
    pub mode: Mode,
    pub k: usize,
}

impl Query {
    pub fn new(text: impl Into<String>, mode: Mode, k: usize) -> Self {
        Self {
            text: text.into(),
            mode,
            k,
        }
    }
}

/// Ranked search result hit.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub id: String,
    pub score: f32,
}

/// Store metadata and per-blob size breakdown returned by [`Store::stats`].
#[derive(Debug, Clone, PartialEq)]
pub struct StoreStats {
    pub docs: u32,
    pub avg_weighted_doc_len: f32,
    pub dict_blocks: usize,
    pub dict_block_size: usize,
    pub inline_posting_max_df: u32,
    pub posting_skip_block: usize,
    pub chunk_blocks: usize,
    pub zstd_dict_bytes: usize,
    pub vector_chunks: u32,
    pub vector_dim: u32,
    pub total_bytes: u64,
    pub files: Vec<(String, u64)>,
}

struct LoadedDict {
    dict: HashMap<String, TermEntry>,
    inline_postings: Vec<u8>,
}

struct LoadedVectors {
    vecs: VectorsData,
    /// Tiled word-major `[pos_u64, neg_u64]` bitplanes:
    /// `num_tiles * BITPLANE_WORDS * BITPLANE_TILE`, where tile `t`, word `w`, local vec `j`
    /// sits at `((t * BITPLANE_WORDS + w) * BITPLANE_TILE) + j`.
    bits_pn: Vec<[u64; 2]>,
}

struct WarmNorms {
    avg_dl: f32,
    avg_user_dl: f32,
    avg_key_dl: f32,
    inv_dl_norm: Vec<f32>,
    inv_udl_norm: Vec<f32>,
    inv_kdl_norm: Vec<f32>,
}

struct LoadedSemVecs {
    sv: SemVectorsData,
    doc_offsets: Vec<u32>,
}

/// Thread-safe, zero-global-state trace store handle backed by any [`Blob`] implementation.
///
/// Warm index structures are loaded lazily per instance on first use of each search mode
/// (e.g., keyword search never loads vectors, and hybrid shares one dictionary across both).
pub struct Store<B: Blob = LocalBlob> {
    blob: B,
    meta: StoreMeta,
    load_guard: Mutex<()>,
    dict: OnceLock<LoadedDict>,
    postings: OnceLock<Vec<u8>>,
    vectors: OnceLock<LoadedVectors>,
    docs_idx: OnceLock<DocsIndex>,
    doc_id_index: OnceLock<HashMap<String, usize>>,
    warm_norms: OnceLock<WarmNorms>,
    assoc: OnceLock<Option<AssocModel>>,
    sem_vecs: OnceLock<Option<LoadedSemVecs>>,
}

impl Store<LocalBlob> {
    /// Open an existing trace store stored in a local directory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_blob(LocalBlob::open(path))
    }
}

impl<B: Blob> Store<B> {
    /// Open an existing trace store backed by a custom [`Blob`] implementation.
    pub fn open_blob(blob: B) -> Result<Self> {
        let meta_bytes = blob.read_all(META_FILE)?;
        let meta = decode_meta(&meta_bytes)?;
        Ok(Self::from_blob_and_meta(blob, meta))
    }

    pub(crate) fn from_blob_and_meta(blob: B, meta: StoreMeta) -> Self {
        Self {
            blob,
            meta,
            load_guard: Mutex::new(()),
            dict: OnceLock::new(),
            postings: OnceLock::new(),
            vectors: OnceLock::new(),
            docs_idx: OnceLock::new(),
            doc_id_index: OnceLock::new(),
            warm_norms: OnceLock::new(),
            assoc: OnceLock::new(),
            sem_vecs: OnceLock::new(),
        }
    }

    /// Access the underlying [`Blob`] backend.
    pub fn blob(&self) -> &B {
        &self.blob
    }

    pub(crate) fn meta(&self) -> &StoreMeta {
        &self.meta
    }

    pub(crate) fn has_doc_id(&self, id: &str) -> bool {
        self.doc_id_map().contains_key(id)
    }

    pub(crate) fn doc_id_at(&self, doc_idx: u32) -> &str {
        self.meta.doc_ids[doc_idx as usize].as_str()
    }

    pub(crate) fn term_df(&self, term: &str) -> Result<u32> {
        let d = self.ensure_dict()?;
        Ok(d.dict.get(term).map(|e| e.df).unwrap_or(0))
    }

    pub(crate) fn is_kw_loaded(&self) -> bool {
        self.dict.get().is_some() && self.postings.get().is_some()
    }

    pub(crate) fn is_vec_loaded(&self) -> bool {
        self.dict.get().is_some() && self.vectors.get().is_some()
    }

    pub(crate) fn ensure_kw_loaded(&self) -> Result<()> {
        let _ = self.ensure_dict()?;
        let _ = self.ensure_postings()?;
        Ok(())
    }

    pub(crate) fn ensure_vec_loaded(&self) -> Result<()> {
        let _ = self.ensure_dict()?;
        let _ = self.ensure_vectors()?;
        Ok(())
    }

    pub(crate) fn ensure_assoc(&self) -> Result<Option<&AssocModel>> {
        if let Some(a) = self.assoc.get() {
            return Ok(a.as_ref());
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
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

    pub(crate) fn ensure_sem_vecs(&self) -> Result<Option<&SemVectorsData>> {
        Ok(self.ensure_loaded_sem_vecs()?.map(|l| &l.sv))
    }

    fn ensure_loaded_sem_vecs(&self) -> Result<Option<&LoadedSemVecs>> {
        if let Some(s) = self.sem_vecs.get() {
            return Ok(s.as_ref());
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = self.sem_vecs.get() {
            return Ok(s.as_ref());
        }
        let loaded = match self.blob.read_all(SEM_VECS_FILE) {
            Ok(bytes) => {
                let sv = decode_sem_vectors(&bytes)?;
                let doc_offsets =
                    build_sem_doc_offsets(self.meta.num_docs as usize, &sv.vec_doc_ids);
                Some(LoadedSemVecs { sv, doc_offsets })
            }
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.sem_vecs.set(loaded);
        Ok(self.sem_vecs.get().and_then(|o| o.as_ref()))
    }

    pub(crate) fn search_sem_vec_with_q(&self, q_i8: &[i8], q_scale: f32, k: usize) -> Result<Vec<Hit>> {
        let Some(loaded) = self.ensure_loaded_sem_vecs()? else {
            return Ok(Vec::new());
        };
        Ok(score_sem_vecs(&self.meta, &loaded.sv, q_i8, q_scale, k))
    }

    pub(crate) fn search_sem_vec_candidates_with_q(
        &self,
        cand_ids: &[&str],
        q_i8: &[i8],
        q_scale: f32,
        k: usize,
    ) -> Result<Vec<Hit>> {
        let Some(loaded) = self.ensure_loaded_sem_vecs()? else {
            return Ok(Vec::new());
        };
        if loaded.doc_offsets.len() != self.meta.num_docs as usize + 1 {
            return Ok(score_sem_vecs(&self.meta, &loaded.sv, q_i8, q_scale, k));
        }
        let id_map = self.doc_id_map();
        let mut cands: Vec<u32> = Vec::with_capacity(cand_ids.len().min(self.meta.num_docs as usize));
        for &id in cand_ids {
            if let Some(&di) = id_map.get(id) {
                cands.push(di as u32);
            }
        }
        if cands.is_empty() {
            return Ok(Vec::new());
        }
        cands.sort_unstable();
        cands.dedup();
        Ok(score_sem_vecs_candidates(
            &self.meta,
            &loaded.sv,
            &loaded.doc_offsets,
            &cands,
            q_i8,
            q_scale,
            k,
        ))
    }

    pub(crate) fn trigram_idf(&self) -> Result<&[f32]> {
        Ok(&self.ensure_vectors()?.vecs.trigram_idf)
    }

    pub(crate) fn search_kw_with_weights(
        &self,
        term_weights: &[(&str, f32)],
        global_avg_dl: f32,
        global_avg_user_dl: f32,
        global_avg_key_dl: f32,
        k: usize,
    ) -> Result<Vec<Hit>> {
        if k == 0 || self.meta.num_docs == 0 || term_weights.is_empty() {
            return Ok(Vec::new());
        }
        let loaded_dict = self.ensure_dict()?;
        let postings = self.ensure_postings()?;
        let mut term_postings: Vec<(f32, u32, &[u8])> = Vec::with_capacity(term_weights.len());
        for &(term, weight) in term_weights {
            if let Some(entry) = loaded_dict.dict.get(term) {
                let slice = if (entry.post_offset & INLINE_OFFSET_FLAG) != 0 {
                    let start = (entry.post_offset & !INLINE_OFFSET_FLAG) as usize;
                    let end = start + entry.post_len as usize;
                    loaded_dict.inline_postings.get(start..end)
                } else {
                    let start = entry.post_offset as usize;
                    let end = start + entry.post_len as usize;
                    postings.get(start..end)
                };
                if let Some(bytes) = slice {
                    term_postings.push((weight, entry.df, bytes));
                }
            }
        }
        if term_postings.is_empty() {
            return Ok(Vec::new());
        }
        let eff_avg_user_dl = if global_avg_user_dl > 0.0 {
            global_avg_user_dl
        } else {
            self.meta.avg_user_dl
        };
        let eff_avg_key_dl = if global_avg_key_dl > 0.0 {
            global_avg_key_dl
        } else {
            self.meta.avg_key_dl
        };
        let norms = self.ensure_warm_norms(global_avg_dl, eff_avg_user_dl, eff_avg_key_dl);
        if norms.avg_dl.to_bits() == global_avg_dl.to_bits()
            && norms.avg_user_dl.to_bits() == eff_avg_user_dl.to_bits()
            && norms.avg_key_dl.to_bits() == eff_avg_key_dl.to_bits()
        {
            Ok(score_bm25_postings_with_norms(
                &self.meta,
                &norms.inv_dl_norm,
                &norms.inv_udl_norm,
                &norms.inv_kdl_norm,
                &term_postings,
                k,
            ))
        } else {
            Ok(score_bm25_postings_with_avg_dl(
                &self.meta,
                global_avg_dl,
                eff_avg_user_dl,
                eff_avg_key_dl,
                &term_postings,
                k,
            ))
        }
    }

    fn ensure_warm_norms(&self, avg_dl: f32, avg_user_dl: f32, avg_key_dl: f32) -> &WarmNorms {
        self.warm_norms.get_or_init(|| {
            let inv_avg_dl = BM25_B / avg_dl.max(1e-6);
            let inv_avg_user_dl = BM25_B / avg_user_dl.max(1e-6);
            let inv_avg_key_dl = BM25_B / avg_key_dl.max(1e-6);
            let base_norm = 1.0 - BM25_B;
            let inv_dl_norm: Vec<f32> = self
                .meta
                .doc_lens
                .iter()
                .map(|&dl| 1.0f32 / (base_norm + (dl as f32) * inv_avg_dl))
                .collect();
            let inv_udl_norm: Vec<f32> = if self.meta.has_user_field {
                self.meta
                    .user_doc_lens
                    .iter()
                    .map(|&udl| 1.0f32 / (base_norm + (udl as f32) * inv_avg_user_dl))
                    .collect()
            } else {
                Vec::new()
            };
            let inv_kdl_norm: Vec<f32> = if self.meta.has_key_field {
                self.meta
                    .key_doc_lens
                    .iter()
                    .map(|&kdl| 1.0f32 / (base_norm + (kdl as f32) * inv_avg_key_dl))
                    .collect()
            } else {
                Vec::new()
            };
            WarmNorms {
                avg_dl,
                avg_user_dl,
                avg_key_dl,
                inv_dl_norm,
                inv_udl_norm,
                inv_kdl_norm,
            }
        })
    }

    pub(crate) fn coarse_vec_candidates(
        &self,
        q_words: &[QueryWordMask],
        top_m: usize,
    ) -> Result<Vec<(u32, i32)>> {
        let loaded_vecs = self.ensure_vectors()?;
        Ok(coarse_bitplane_scan(
            &loaded_vecs.vecs,
            &loaded_vecs.bits_pn,
            q_words,
            top_m,
        ))
    }

    pub(crate) fn rescore_vec_chunk(
        &self,
        vi: u32,
        q_lo: &[i8; VEC_DIM / 2],
        q_hi: &[i8; VEC_DIM / 2],
    ) -> Result<(u32, f32)> {
        let loaded_vecs = self.ensure_vectors()?;
        let vi_u = vi as usize;
        let stride = VEC_DIM / 2;
        let base = vi_u * stride;
        let dv = &loaded_vecs.vecs.vectors_i4[base..base + stride];
        let cos = (dot_q8_d4(q_lo, q_hi, dv) as f32) * loaded_vecs.vecs.scales[vi_u];
        Ok((loaded_vecs.vecs.vec_doc_ids[vi_u], cos))
    }

    pub(crate) fn cosine_top_k_with_qvec(&self, qvec: &[i8; VEC_DIM], k: usize) -> Result<Vec<Hit>> {
        let loaded_vecs = self.ensure_vectors()?;
        Ok(cosine_top_k(&self.meta, &loaded_vecs.vecs, qvec, k))
    }

    fn ensure_dict(&self) -> Result<&LoadedDict> {
        if let Some(d) = self.dict.get() {
            return Ok(d);
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = self.dict.get() {
            return Ok(d);
        }
        let dict_bytes = self.blob.read_all(DICT_FILE)?;
        let (dict, inline_postings) = decode_full_dict(&dict_bytes, &self.meta.dict_blocks)?;
        let _ = self.dict.set(LoadedDict {
            dict,
            inline_postings,
        });
        Ok(self.dict.get().expect("dict initialized"))
    }

    fn ensure_postings(&self) -> Result<&[u8]> {
        if let Some(p) = self.postings.get() {
            return Ok(p.as_slice());
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = self.postings.get() {
            return Ok(p.as_slice());
        }
        let p = self.blob.read_all(POSTINGS_FILE)?;
        let _ = self.postings.set(p);
        Ok(self.postings.get().expect("postings initialized").as_slice())
    }

    fn ensure_vectors(&self) -> Result<&LoadedVectors> {
        if let Some(v) = self.vectors.get() {
            return Ok(v);
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = self.vectors.get() {
            return Ok(v);
        }
        let vec_bytes = self.blob.read_all(VECTORS_FILE)?;
        let vecs = decode_vectors(&vec_bytes)?;
        if vecs.dim as usize != VEC_DIM {
            return Err(Error::Format("vectors.bin dimensions mismatch".into()));
        }
        let bits_pn = build_interleaved_bitplanes(&vecs.vectors_i4, vecs.num_vecs as usize);
        let _ = self.vectors.set(LoadedVectors { vecs, bits_pn });
        Ok(self.vectors.get().expect("vectors initialized"))
    }

    fn ensure_docs_idx(&self) -> Result<&DocsIndex> {
        if let Some(d) = self.docs_idx.get() {
            return Ok(d);
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = self.docs_idx.get() {
            return Ok(d);
        }
        let bytes = self.blob.read_all(DOCS_IDX_FILE)?;
        let idx = decode_docs_idx(&bytes)?;
        let _ = self.docs_idx.set(idx);
        Ok(self.docs_idx.get().expect("docs_idx initialized"))
    }

    fn doc_id_map(&self) -> &HashMap<String, usize> {
        self.doc_id_index.get_or_init(|| {
            let mut m = HashMap::with_capacity(self.meta.doc_ids.len());
            for (i, id) in self.meta.doc_ids.iter().enumerate() {
                m.insert(id.clone(), i);
            }
            m
        })
    }

    /// Execute a warm search over the store.
    pub fn search(&self, query: &Query) -> Result<Vec<Hit>> {
        match query.mode {
            Mode::Keyword => self.search_kw(&query.text, query.k),
            Mode::Vector => self.search_vec(&query.text, query.k),
            Mode::Hybrid => {
                let cand_k = (query.k * 6).max(60);
                let total_sem_vecs = self
                    .ensure_sem_vecs()?
                    .map(|sv| sv.num_vecs as usize)
                    .unwrap_or(0);
                let use_prefilter = total_sem_vecs > SEM_PREFILTER_VECS_THRESHOLD;
                let fetch_k = if use_prefilter {
                    cand_k.max(SEM_PREFILTER_TOP_K)
                } else {
                    cand_k
                };
                let mut kw_hits = self.search_kw(&query.text, fetch_k)?;
                let mut hash_hits = self.search_hash_vec_only(&query.text, fetch_k)?;
                let sem_hits = if use_prefilter {
                    let mut cand_ids: Vec<&str> =
                        Vec::with_capacity(kw_hits.len() + hash_hits.len());
                    for h in &kw_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    for h in &hash_hits {
                        cand_ids.push(h.id.as_str());
                    }
                    self.search_sem_vec_for_query(&query.text, Some(&cand_ids), cand_k)?
                } else {
                    self.search_sem_vec_for_query(&query.text, None, cand_k)?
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
        let loaded_dict = self.ensure_dict()?;
        let postings = self.ensure_postings()?;

        let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
        tokenize(q, |tok| {
            *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
        });

        let max_common_df = ((self.meta.num_docs as u64) * 85 / 100) as u32;
        let mut raw_entries: Vec<(u32, f32, u32, &[u8])> = Vec::with_capacity(qtf_map.len());
        let mut non_common_count = 0usize;
        for (term, qtf) in &qtf_map {
            if let Some(entry) = loaded_dict.dict.get(term) {
                let slice = if (entry.post_offset & INLINE_OFFSET_FLAG) != 0 {
                    let start = (entry.post_offset & !INLINE_OFFSET_FLAG) as usize;
                    let end = start + entry.post_len as usize;
                    loaded_dict.inline_postings.get(start..end)
                } else {
                    let start = entry.post_offset as usize;
                    let end = start + entry.post_len as usize;
                    postings.get(start..end)
                };
                if let Some(bytes) = slice {
                    let qtf_f = *qtf as f32;
                    let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
                    let term_idf = idf(self.meta.num_docs, entry.df) * qw;
                    if entry.df <= max_common_df {
                        non_common_count += 1;
                    }
                    raw_entries.push((entry.df, term_idf, entry.df, bytes));
                }
            }
        }
        let skip_common = non_common_count >= 2;
        let term_postings: Vec<(f32, u32, &[u8])> = raw_entries
            .into_iter()
            .filter(|&(df, _, _, _)| !skip_common || df <= max_common_df)
            .map(|(_, term_idf, df, bytes)| (term_idf, df, bytes))
            .collect();
        let norms = self.ensure_warm_norms(
            self.meta.avg_dl,
            self.meta.avg_user_dl,
            self.meta.avg_key_dl,
        );
        Ok(score_bm25_postings_with_norms(
            &self.meta,
            &norms.inv_dl_norm,
            &norms.inv_udl_norm,
            &norms.inv_kdl_norm,
            &term_postings,
            k,
        ))
    }

    fn search_hash_vec_only(&self, q: &str, cand_k: usize) -> Result<Vec<Hit>> {
        let loaded_dict = self.ensure_dict()?;
        let loaded_vecs = self.ensure_vectors()?;
        if let Some(qvec) = embed_query(q, self.meta.num_docs, &loaded_vecs.vecs.trigram_idf, |t| {
            loaded_dict.dict.get(t).map(|e| e.df).unwrap_or(0)
        }) {
            Ok(search_vec_with_qvec(
                &self.meta,
                &loaded_vecs.vecs,
                &loaded_vecs.bits_pn,
                &qvec,
                cand_k,
            ))
        } else {
            Ok(Vec::new())
        }
    }

    fn search_sem_vec_for_query(
        &self,
        q: &str,
        cand_ids: Option<&[&str]>,
        cand_k: usize,
    ) -> Result<Vec<Hit>> {
        if let (Some(assoc), Some(sv)) = (self.ensure_assoc()?, self.ensure_sem_vecs()?) {
            if sv.dim as usize != assoc.dim {
                return Err(Error::Format(format!(
                    "sem_vecs dim ({}) != assoc dim ({})",
                    sv.dim, assoc.dim
                )));
            }
            let pc1 = if assoc.has_nonzero_pc1() {
                &assoc.pc1
            } else {
                &sv.pc1
            };
            if let Some((q_i8, q_sc)) = embed_sem_query(q, assoc, pc1, self.meta.num_docs)? {
                return match cand_ids {
                    Some(ids) => self.search_sem_vec_candidates_with_q(ids, &q_i8, q_sc, cand_k),
                    None => Ok(score_sem_vecs(&self.meta, sv, &q_i8, q_sc, cand_k)),
                };
            }
        }
        Ok(Vec::new())
    }

    fn search_vec_legs(&self, q: &str, cand_k: usize) -> Result<(Vec<Hit>, Vec<Hit>)> {
        let hash_hits = self.search_hash_vec_only(q, cand_k)?;
        let sem_hits = self.search_sem_vec_for_query(q, None, cand_k)?;
        Ok((hash_hits, sem_hits))
    }

    fn search_vec(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let has_sem = self.ensure_assoc()?.is_some() && self.ensure_sem_vecs()?.is_some();
        let cand_k = if has_sem { k.max(60) } else { k };
        let (hash_hits, sem_hits) = self.search_vec_legs(q, cand_k)?;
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

    /// Losslessly retrieve the full text of a trace by document ID.
    pub fn get(&self, id: &str) -> Result<Option<String>> {
        let Some(&doc_idx) = self.doc_id_map().get(id) else {
            return Ok(None);
        };
        let docs_idx = self.ensure_docs_idx()?;
        reconstruct_doc(&self.blob, docs_idx, doc_idx).map(Some)
    }

    /// Return metadata and per-blob byte counts for this store.
    pub fn stats(&self) -> Result<StoreStats> {
        let docs_idx = self.ensure_docs_idx()?;
        let loaded_vecs = self.ensure_vectors()?;
        let file_names = [
            DOCS_FILE,
            DOCS_IDX_FILE,
            DICT_FILE,
            POSTINGS_FILE,
            VECTORS_FILE,
            META_FILE,
        ];
        let mut files = Vec::with_capacity(file_names.len());
        let mut total_bytes = 0u64;
        for name in file_names {
            let sz = self.blob.blob_len(name)?;
            total_bytes += sz;
            files.push((name.to_owned(), sz));
        }
        for opt_name in [SEM_VECS_FILE, ASSOC_FILE] {
            let sz = self.blob.blob_len(opt_name)?;
            if sz > 0 {
                total_bytes += sz;
                files.push((opt_name.to_owned(), sz));
            }
        }
        Ok(StoreStats {
            docs: self.meta.num_docs,
            avg_weighted_doc_len: self.meta.avg_dl,
            dict_blocks: self.meta.dict_blocks.len(),
            dict_block_size: DICT_BLOCK_SIZE,
            inline_posting_max_df: INLINE_POSTING_MAX_DF,
            posting_skip_block: POSTING_SKIP_BLOCK,
            chunk_blocks: docs_idx.blocks.len(),
            zstd_dict_bytes: docs_idx.zstd_dict.len(),
            vector_chunks: loaded_vecs.vecs.num_vecs,
            vector_dim: loaded_vecs.vecs.dim,
            total_bytes,
            files,
        })
    }
}

pub(crate) fn reconstruct_doc_prefixed<B: Blob>(
    blob: &B,
    docs_blob_name: &str,
    docs_idx: &DocsIndex,
    doc_idx: usize,
) -> Result<String> {
    let runs = docs_idx
        .doc_runs
        .get(doc_idx)
        .ok_or_else(|| Error::Format("docs.idx out of bounds".into()))?;

    if runs.is_empty() {
        return Ok(String::new());
    }

    let mut chunk_ids: Vec<u32> = Vec::new();
    let mut needed_blocks: Vec<usize> = Vec::new();
    for &(start, len) in runs {
        for cid in start..start + len {
            chunk_ids.push(cid);
            let bi = docs_idx
                .blocks
                .partition_point(|b| b.first_chunk_id <= cid)
                .checked_sub(1)
                .ok_or_else(|| Error::Format("chunk id before first block".into()))?;
            needed_blocks.push(bi);
        }
    }
    needed_blocks.sort_unstable();
    needed_blocks.dedup();

    let reqs: Vec<ReadReq<'_>> = needed_blocks
        .iter()
        .map(|&bi| {
            let blk = &docs_idx.blocks[bi];
            ReadReq {
                name: docs_blob_name,
                range: ReadRange::Slice {
                    offset: blk.offset,
                    len: blk.comp_len as usize,
                },
            }
        })
        .collect();
    let block_bufs = blob.read_batch(&reqs)?;

    let mut decoded: HashMap<usize, Vec<Vec<u8>>> = HashMap::with_capacity(needed_blocks.len());
    for (&bi, buf) in needed_blocks.iter().zip(block_bufs.iter()) {
        let blk = &docs_idx.blocks[bi];
        decoded.insert(
            bi,
            decode_chunk_block(buf, blk.raw_len, &docs_idx.zstd_dict)?,
        );
    }

    let mut raw_text: Vec<u8> = Vec::new();
    for (i, cid) in chunk_ids.into_iter().enumerate() {
        if i > 0 {
            raw_text.push(b'\n');
        }
        let bi = docs_idx
            .blocks
            .partition_point(|b| b.first_chunk_id <= cid)
            - 1;
        let local_idx = (cid - docs_idx.blocks[bi].first_chunk_id) as usize;
        let chunk_bytes = decoded
            .get(&bi)
            .and_then(|v| v.get(local_idx))
            .ok_or_else(|| Error::Format("missing chunk in block".into()))?;
        raw_text.extend_from_slice(chunk_bytes);
    }

    String::from_utf8(raw_text).map_err(|e| Error::Format(e.to_string()))
}

fn reconstruct_doc<B: Blob>(blob: &B, docs_idx: &DocsIndex, doc_idx: usize) -> Result<String> {
    reconstruct_doc_prefixed(blob, DOCS_FILE, docs_idx, doc_idx)
}

/// Losslessly retrieve a document's text directly through any [`Blob`] without keeping a warm [`Store`].
/// Automatically detects sharded stores (`manifest.json`) as well as plain single-segment stores.
pub fn get_doc<B: Blob>(blob: &B, id: &str) -> Result<Option<String>> {
    match blob.sharded_hint() {
        Some(true) => return crate::shard::cold_get_sharded(blob, id),
        Some(false) => {}
        None if blob.prefer_sharded_probe() => match crate::shard::cold_get_sharded(blob, id) {
            Ok(res) => return Ok(res),
            Err(Error::NotFound(_)) => {}
            Err(e) => return Err(e),
        },
        None => {
            if blob.blob_len(MANIFEST_FILE)? > 0 {
                return crate::shard::cold_get_sharded(blob, id);
            }
        }
    }
    let bufs = blob.read_batch(&[
        ReadReq {
            name: META_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: DOCS_IDX_FILE,
            range: ReadRange::All,
        },
    ])?;
    let meta = decode_meta(&bufs[0])?;
    let docs_idx = decode_docs_idx(&bufs[1])?;

    let doc_idx = match meta.doc_ids.iter().position(|d| d == id) {
        Some(i) => i,
        None => return Ok(None),
    };
    reconstruct_doc(blob, &docs_idx, doc_idx).map(Some)
}

struct Bm25Scratch {
    scores: Vec<f32>,
    term_nb: Vec<f32>,
    touched: Vec<u32>,
    scored: Vec<(u32, f32)>,
    dirty: bool,
}

thread_local! {
    static BM25_SCRATCH: RefCell<Bm25Scratch> = const {
        RefCell::new(Bm25Scratch {
            scores: Vec::new(),
            term_nb: Vec::new(),
            touched: Vec::new(),
            scored: Vec::new(),
            dirty: false,
        })
    };
}

fn score_bm25_postings_with_norms(
    meta: &StoreMeta,
    inv_dl_norm: &[f32],
    inv_udl_norm: &[f32],
    inv_kdl_norm: &[f32],
    term_postings: &[(f32, u32, &[u8])],
    k: usize,
) -> Vec<Hit> {
    let n = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(inv_dl_norm.len());
    if k == 0 || n == 0 || term_postings.is_empty() {
        return Vec::new();
    }
    let use_user = meta.has_user_field && inv_udl_norm.len() >= n;
    let use_key = meta.has_key_field && inv_kdl_norm.len() >= n;
    let need_term_nb = use_user || use_key;
    BM25_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        // Reset on entry so a prior panic can never poison subsequent queries.
        if sc.dirty {
            sc.scores.fill(0.0);
            sc.term_nb.fill(0.0);
            sc.touched.clear();
            sc.dirty = false;
        } else if !sc.touched.is_empty() {
            let slen = sc.scores.len();
            let tlen = sc.term_nb.len();
            let Bm25Scratch {
                scores,
                term_nb,
                touched,
                ..
            } = &mut *sc;
            for &di in touched.iter() {
                let idx = di as usize;
                if idx < slen {
                    scores[idx] = 0.0;
                }
                if idx < tlen {
                    term_nb[idx] = 0.0;
                }
            }
            touched.clear();
        }
        sc.scored.clear();
        if sc.scores.len() < n {
            sc.scores.resize(n, 0.0);
        }
        if need_term_nb && sc.term_nb.len() < n {
            sc.term_nb.resize(n, 0.0);
        }
        sc.dirty = true;

        let Bm25Scratch {
            scores,
            term_nb,
            touched,
            scored,
            dirty,
        } = &mut *sc;

        let inv_dl = &inv_dl_norm[..n];
        for &(term_idf, df, bytes) in term_postings {
            let idf_k1p1 = term_idf * (BM25_K1 + 1.0);
            if need_term_nb {
                let tail = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = (tf_u32 as f32) * inv_dl[doc_idx];
                    term_nb[doc_idx] = nb;
                    let contrib = idf_k1p1 * nb / (nb + BM25_K1);
                    if scores[doc_idx] == 0.0 && contrib > 0.0 {
                        touched.push(doc_u32);
                    }
                    scores[doc_idx] += contrib;
                });
                let ktail = if use_user {
                    let inv_udl = &inv_udl_norm[..n];
                    for_each_user_posting(tail, |doc_u32, utf_u32| {
                        let doc_idx = doc_u32 as usize;
                        if doc_idx >= n {
                            return;
                        }
                        let nb = term_nb[doc_idx];
                        let nu = (utf_u32 as f32) * inv_udl[doc_idx];
                        let p = nb + BM25F_USER_WEIGHT * nu;
                        term_nb[doc_idx] = p;
                        let d1 = p + BM25_K1;
                        let d2 = nu + BM25_K1;
                        let new_s =
                            idf_k1p1 * (p * d2 + (USER_FIELD_BONUS * nu) * d1) / (d1 * d2);
                        let old_s = idf_k1p1 * nb / (nb + BM25_K1);
                        let delta = new_s - old_s;
                        if scores[doc_idx] == 0.0 && delta > 0.0 {
                            touched.push(doc_u32);
                        }
                        scores[doc_idx] += delta;
                    })
                } else {
                    for_each_user_posting(tail, |_, _| {})
                };
                if use_key {
                    let inv_kdl = &inv_kdl_norm[..n];
                    for_each_key_posting(ktail, |doc_u32, ktf_u32| {
                        let doc_idx = doc_u32 as usize;
                        if doc_idx >= n {
                            return;
                        }
                        let p_old = term_nb[doc_idx];
                        let nk = (ktf_u32 as f32) * inv_kdl[doc_idx];
                        let p_new = p_old + BM25F_KEY_WEIGHT * nk;
                        let delta = idf_k1p1
                            * (p_new / (p_new + BM25_K1) - p_old / (p_old + BM25_K1)
                                + KEY_FIELD_BONUS * nk / (nk + BM25_K1));
                        if scores[doc_idx] == 0.0 && delta > 0.0 {
                            touched.push(doc_u32);
                        }
                        scores[doc_idx] += delta;
                    });
                }
            } else {
                // Format 9 / body-only BM25 compatibility path.
                let _ = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = (tf_u32 as f32) * inv_dl[doc_idx];
                    let contrib = idf_k1p1 * nb / (nb + BM25_K1);
                    if scores[doc_idx] == 0.0 && contrib > 0.0 {
                        touched.push(doc_u32);
                    }
                    scores[doc_idx] += contrib;
                });
            }
        }

        if touched.is_empty() {
            *dirty = false;
            return Vec::new();
        }
        scored.reserve(touched.len());
        if need_term_nb {
            for &di in touched.iter() {
                let idx = di as usize;
                let s = scores[idx];
                scores[idx] = 0.0;
                term_nb[idx] = 0.0;
                scored.push((di, s));
            }
        } else {
            for &di in touched.iter() {
                let idx = di as usize;
                let s = scores[idx];
                scores[idx] = 0.0;
                scored.push((di, s));
            }
        }
        touched.clear();
        *dirty = false;

        let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
            b.1.total_cmp(&a.1)
                .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
        };

        if scored.len() > k {
            scored.select_nth_unstable_by(k, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);

        scored
            .iter()
            .map(|&(di, score)| Hit {
                id: meta.doc_ids[di as usize].clone(),
                score,
            })
            .collect()
    })
}

fn score_bm25_postings(
    meta: &StoreMeta,
    term_postings: &[(f32, u32, &[u8])],
    k: usize,
) -> Vec<Hit> {
    score_bm25_postings_with_avg_dl(
        meta,
        meta.avg_dl,
        meta.avg_user_dl,
        meta.avg_key_dl,
        term_postings,
        k,
    )
}

pub(crate) fn score_bm25_postings_with_avg_dl(
    meta: &StoreMeta,
    avg_dl: f32,
    avg_user_dl: f32,
    avg_key_dl: f32,
    term_postings: &[(f32, u32, &[u8])],
    k: usize,
) -> Vec<Hit> {
    let n = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(meta.doc_lens.len());
    if k == 0 || n == 0 || term_postings.is_empty() {
        return Vec::new();
    }
    let use_user = meta.has_user_field && meta.user_doc_lens.len() >= n;
    let use_key = meta.has_key_field && meta.key_doc_lens.len() >= n;
    let need_term_nb = use_user || use_key;
    let eff_avg_user_dl = if avg_user_dl > 0.0 {
        avg_user_dl
    } else {
        meta.avg_user_dl
    };
    let eff_avg_key_dl = if avg_key_dl > 0.0 {
        avg_key_dl
    } else {
        meta.avg_key_dl
    };
    let inv_avg_dl = BM25_B / avg_dl.max(1e-6);
    let inv_avg_user_dl = BM25_B / eff_avg_user_dl.max(1e-6);
    let inv_avg_key_dl = BM25_B / eff_avg_key_dl.max(1e-6);
    let base_norm = 1.0 - BM25_B;
    let mut scores = vec![0.0f32; n];
    let mut term_nb = if need_term_nb {
        vec![0.0f32; n]
    } else {
        Vec::new()
    };
    let mut touched: Vec<u32> = Vec::new();
    let doc_lens = &meta.doc_lens[..n];
    let user_doc_lens = if use_user {
        &meta.user_doc_lens[..n]
    } else {
        &[][..]
    };
    let key_doc_lens = if use_key {
        &meta.key_doc_lens[..n]
    } else {
        &[][..]
    };

    for &(term_idf, df, bytes) in term_postings {
        let idf_k1p1 = term_idf * (BM25_K1 + 1.0);
        if need_term_nb {
            let tail = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                let doc_idx = doc_u32 as usize;
                if doc_idx >= n {
                    return;
                }
                // Multiply by reciprocal to match warm path bit-for-bit.
                let inv_dl = 1.0f32 / (base_norm + (doc_lens[doc_idx] as f32) * inv_avg_dl);
                let nb = (tf_u32 as f32) * inv_dl;
                term_nb[doc_idx] = nb;
                let contrib = idf_k1p1 * nb / (nb + BM25_K1);
                if scores[doc_idx] == 0.0 && contrib > 0.0 {
                    touched.push(doc_u32);
                }
                scores[doc_idx] += contrib;
            });
            let ktail = if use_user {
                for_each_user_posting(tail, |doc_u32, utf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = term_nb[doc_idx];
                    let inv_udl =
                        1.0f32 / (base_norm + (user_doc_lens[doc_idx] as f32) * inv_avg_user_dl);
                    let nu = (utf_u32 as f32) * inv_udl;
                    let p = nb + BM25F_USER_WEIGHT * nu;
                    term_nb[doc_idx] = p;
                    let d1 = p + BM25_K1;
                    let d2 = nu + BM25_K1;
                    let new_s = idf_k1p1 * (p * d2 + (USER_FIELD_BONUS * nu) * d1) / (d1 * d2);
                    let old_s = idf_k1p1 * nb / (nb + BM25_K1);
                    let delta = new_s - old_s;
                    if scores[doc_idx] == 0.0 && delta > 0.0 {
                        touched.push(doc_u32);
                    }
                    scores[doc_idx] += delta;
                })
            } else {
                for_each_user_posting(tail, |_, _| {})
            };
            if use_key {
                for_each_key_posting(ktail, |doc_u32, ktf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let p_old = term_nb[doc_idx];
                    let inv_kdl =
                        1.0f32 / (base_norm + (key_doc_lens[doc_idx] as f32) * inv_avg_key_dl);
                    let nk = (ktf_u32 as f32) * inv_kdl;
                    let p_new = p_old + BM25F_KEY_WEIGHT * nk;
                    let delta = idf_k1p1
                        * (p_new / (p_new + BM25_K1) - p_old / (p_old + BM25_K1)
                            + KEY_FIELD_BONUS * nk / (nk + BM25_K1));
                    if scores[doc_idx] == 0.0 && delta > 0.0 {
                        touched.push(doc_u32);
                    }
                    scores[doc_idx] += delta;
                });
            }
        } else {
            let _ = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                let doc_idx = doc_u32 as usize;
                if doc_idx >= n {
                    return;
                }
                let inv_dl = 1.0f32 / (base_norm + (doc_lens[doc_idx] as f32) * inv_avg_dl);
                let nb = (tf_u32 as f32) * inv_dl;
                let contrib = idf_k1p1 * nb / (nb + BM25_K1);
                if scores[doc_idx] == 0.0 && contrib > 0.0 {
                    touched.push(doc_u32);
                }
                scores[doc_idx] += contrib;
            });
        }
    }

    if touched.is_empty() {
        return Vec::new();
    }

    let cmp = |&a: &u32, &b: &u32| -> Ordering {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then_with(|| meta.doc_ids[a as usize].cmp(&meta.doc_ids[b as usize]))
    };

    if touched.len() > k {
        touched.select_nth_unstable_by(k, cmp);
        touched.truncate(k);
    }
    touched.sort_unstable_by(cmp);

    touched
        .into_iter()
        .map(|di| Hit {
            id: meta.doc_ids[di as usize].clone(),
            score: scores[di as usize],
        })
        .collect()
}

pub(crate) fn embed_query(
    q: &str,
    num_docs: u32,
    trigram_idf: &[f32],
    df_lookup: impl Fn(&str) -> u32,
) -> Option<[i8; VEC_DIM]> {
    let mut tf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *tf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });
    if tf_map.is_empty() {
        return None;
    }

    let max_vec_df = (num_docs / 2).max(1);
    let mut vec = [0.0f32; VEC_DIM];
    let mut tri_contribs: Vec<(usize, f32)> = Vec::with_capacity(64);

    for (term, tf) in &tf_map {
        let df = df_lookup(term);
        if df > max_vec_df {
            continue;
        }
        let sub_tf = 1.0 + (*tf as f32).ln();
        let w_idf = idf(num_docs, df);
        let (wb, ws) = hash_word_bucket(term);
        vec[wb] += sub_tf * ws * w_idf;

        tri_contribs.clear();
        let tri_count = for_each_trigram(term, |tri| {
            let slot = hash_trigram_slot(tri);
            let t_idf = trigram_idf[slot];
            let (tb, ts) = hash_trigram_bucket(tri);
            tri_contribs.push((tb, ts * t_idf));
        });
        if tri_count > 0 {
            let scale = 1.0 / (tri_count as f32).sqrt();
            for &(tb, tv) in &tri_contribs {
                vec[tb] += sub_tf * tv * scale;
            }
        }
    }

    l2_normalize_slice(&mut vec[..VEC_WORD_DIM]);
    l2_normalize_slice(&mut vec[VEC_WORD_DIM..VEC_DIM]);
    for x in &mut vec[VEC_WORD_DIM..VEC_DIM] {
        *x *= 0.35;
    }
    if l2_normalize_slice(&mut vec) == 0.0 {
        return None;
    }
    let mut q_i8 = [0i8; VEC_DIM];
    quantize_i8(&vec, &mut q_i8);
    Some(q_i8)
}

#[inline(always)]
fn dot_q8_d4(q_lo: &[i8; VEC_DIM / 2], q_hi: &[i8; VEC_DIM / 2], d_packed: &[u8]) -> i32 {
    let mut acc = 0i32;
    let len = VEC_DIM / 2;
    let d = &d_packed[..len];
    for i in 0..len {
        let b = d[i];
        let lo = (((b << 4) as i8) >> 4) as i32;
        let hi = ((b as i8) >> 4) as i32;
        acc += (q_lo[i] as i32) * lo + (q_hi[i] as i32) * hi;
    }
    acc
}

#[inline(always)]
fn dot_q8_d4_sparse(nz_lo: &[(usize, i32)], nz_hi: &[(usize, i32)], d_packed: &[u8]) -> i32 {
    let mut acc = 0i32;
    for &(idx, qv) in nz_lo {
        let b = d_packed[idx];
        let lo = (((b << 4) as i8) >> 4) as i32;
        acc += qv * lo;
    }
    for &(idx, qv) in nz_hi {
        let b = d_packed[idx];
        let hi = ((b as i8) >> 4) as i32;
        acc += qv * hi;
    }
    acc
}

pub(crate) fn cosine_top_k(
    meta: &StoreMeta,
    vecs: &VectorsData,
    qvec: &[i8; VEC_DIM],
    k: usize,
) -> Vec<Hit> {
    if k == 0 || meta.num_docs == 0 || vecs.num_vecs == 0 {
        return Vec::new();
    }
    let n_docs = meta.num_docs as usize;
    let n_vecs = vecs.num_vecs as usize;
    let stride = (vecs.dim as usize) / 2;

    let mut nz_lo: Vec<(usize, i32)> = Vec::with_capacity(128);
    let mut nz_hi: Vec<(usize, i32)> = Vec::with_capacity(128);
    for i in 0..(VEC_DIM / 2) {
        let a = qvec[2 * i] as i32;
        if a != 0 {
            nz_lo.push((i, a));
        }
        let b = qvec[2 * i + 1] as i32;
        if b != 0 {
            nz_hi.push((i, b));
        }
    }

    let mut best_scores = vec![f32::NEG_INFINITY; n_docs];

    if nz_lo.len() + nz_hi.len() <= 320 {
        for vi in 0..n_vecs {
            let base = vi * stride;
            let dv = &vecs.vectors_i4[base..base + stride];
            let dot = (dot_q8_d4_sparse(&nz_lo, &nz_hi, dv) as f32) * vecs.scales[vi];
            let di = vecs.vec_doc_ids[vi] as usize;
            if dot > best_scores[di] {
                best_scores[di] = dot;
            }
        }
    } else {
        let mut q_lo = [0i8; VEC_DIM / 2];
        let mut q_hi = [0i8; VEC_DIM / 2];
        for i in 0..(VEC_DIM / 2) {
            q_lo[i] = qvec[2 * i];
            q_hi[i] = qvec[2 * i + 1];
        }
        for vi in 0..n_vecs {
            let base = vi * stride;
            let dv = &vecs.vectors_i4[base..base + stride];
            let dot = (dot_q8_d4(&q_lo, &q_hi, dv) as f32) * vecs.scales[vi];
            let di = vecs.vec_doc_ids[vi] as usize;
            if dot > best_scores[di] {
                best_scores[di] = dot;
            }
        }
    }

    let mut scored: Vec<(u32, f32)> = Vec::with_capacity(n_docs);
    for (di, &s) in best_scores.iter().enumerate() {
        if s > f32::NEG_INFINITY {
            scored.push((di as u32, s));
        }
    }

    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    if scored.len() > k {
        scored.select_nth_unstable_by(k, cmp);
        scored.truncate(k);
    }
    scored.sort_unstable_by(cmp);

    scored
        .into_iter()
        .map(|(di, score)| Hit {
            id: meta.doc_ids[di as usize].clone(),
            score,
        })
        .collect()
}

fn build_interleaved_bitplanes(vectors_i4: &[u8], num_vecs: usize) -> Vec<[u64; 2]> {
    let stride = VEC_DIM / 2;
    let num_tiles = (num_vecs + BITPLANE_TILE - 1) / BITPLANE_TILE;
    let mut bits_pn = vec![[0u64; 2]; num_tiles * BITPLANE_WORDS * BITPLANE_TILE];
    for vi in 0..num_vecs {
        let tile = vi / BITPLANE_TILE;
        let local = vi % BITPLANE_TILE;
        let tile_base = tile * BITPLANE_WORDS * BITPLANE_TILE;
        let src = &vectors_i4[vi * stride..(vi + 1) * stride];
        for w in 0..BITPLANE_WORDS {
            let mut pb = 0u64;
            let mut nb = 0u64;
            let byte_base = w * 32;
            for bi in 0..32 {
                let b = src[byte_base + bi];
                let lo = ((b << 4) as i8) >> 4;
                let hi = (b as i8) >> 4;
                let bit_lo = 1u64 << (2 * bi);
                let bit_hi = 1u64 << (2 * bi + 1);
                if lo > 0 {
                    pb |= bit_lo;
                } else if lo < 0 {
                    nb |= bit_lo;
                }
                if hi > 0 {
                    pb |= bit_hi;
                } else if hi < 0 {
                    nb |= bit_hi;
                }
            }
            bits_pn[tile_base + w * BITPLANE_TILE + local] = [pb, nb];
        }
    }
    bits_pn
}

#[derive(Clone, Copy)]
pub(crate) struct QueryWordMask {
    w: usize,
    p_hi: u64,
    n_hi: u64,
    p_md: u64,
    n_md: u64,
    p_lo: u64,
    n_lo: u64,
    /// Bitmask of active tiers: bit 0 = lo (1), bit 1 = md (2), bit 2 = hi (4).
    tier_flags: u8,
}

pub(crate) fn compile_query_word_masks(qvec: &[i8; VEC_DIM]) -> Vec<QueryWordMask> {
    let mut masks = Vec::with_capacity(BITPLANE_WORDS);
    for w in 0..BITPLANE_WORDS {
        let base = w * 64;
        let mut p_hi = 0u64;
        let mut n_hi = 0u64;
        let mut p_md = 0u64;
        let mut n_md = 0u64;
        let mut p_lo = 0u64;
        let mut n_lo = 0u64;
        for b in 0..64 {
            let v = qvec[base + b];
            if v == 0 {
                continue;
            }
            let mask = 1u64 << b;
            let av = v.unsigned_abs();
            if av >= 48 {
                if v > 0 {
                    p_hi |= mask;
                } else {
                    n_hi |= mask;
                }
            } else if av >= 16 {
                if v > 0 {
                    p_md |= mask;
                } else {
                    n_md |= mask;
                }
            } else if v > 0 {
                p_lo |= mask;
            } else {
                n_lo |= mask;
            }
        }
        let mut tier_flags = 0u8;
        if (p_lo | n_lo) != 0 {
            tier_flags |= 1;
        }
        if (p_md | n_md) != 0 {
            tier_flags |= 2;
        }
        if (p_hi | n_hi) != 0 {
            tier_flags |= 4;
        }
        if tier_flags != 0 {
            masks.push(QueryWordMask {
                w,
                p_hi,
                n_hi,
                p_md,
                n_md,
                p_lo,
                n_lo,
                tier_flags,
            });
        }
    }
    masks
}

fn coarse_bitplane_scan(
    vecs: &VectorsData,
    bits_pn: &[[u64; 2]],
    q_words: &[QueryWordMask],
    top_m: usize,
) -> Vec<(u32, i32)> {
    let n_vecs = vecs.num_vecs as usize;
    if n_vecs == 0 || q_words.is_empty() || top_m == 0 {
        return Vec::new();
    }

    // Stage 1: tiled word-major ternary bitplane scan.
    // Only non-zero query words are streamed from memory, loading each [dp, dn] pair ONCE
    // per active word while accumulating tile scores in a 2 KiB L1-resident buffer.
    let mut coarse: Vec<(u32, i32)> = Vec::with_capacity(top_m * 4);
    let mut min_thresh: i32 = 1;
    let cmp_c = |a: &(u32, i32), b: &(u32, i32)| -> Ordering {
        b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    let num_tiles = (n_vecs + BITPLANE_TILE - 1) / BITPLANE_TILE;
    let mut tile_scores = [0i16; BITPLANE_TILE];

    for tile in 0..num_tiles {
        let base_vi = tile * BITPLANE_TILE;
        let len = (n_vecs - base_vi).min(BITPLANE_TILE);
        let sc = &mut tile_scores[..len];
        sc.fill(0);
        let tile_base = tile * BITPLANE_WORDS * BITPLANE_TILE;

        for qm in q_words {
            let col = &bits_pn
                [tile_base + qm.w * BITPLANE_TILE..tile_base + qm.w * BITPLANE_TILE + len];
            match qm.tier_flags {
                1 => {
                    let (pl, nl) = (qm.p_lo, qm.n_lo);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let p = (pl & dp).count_ones() as i16 + (nl & dn).count_ones() as i16;
                        let n = (pl & dn).count_ones() as i16 + (nl & dp).count_ones() as i16;
                        *s += p - n;
                    }
                }
                2 => {
                    let (pm, nm) = (qm.p_md, qm.n_md);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let p = (pm & dp).count_ones() as i16 + (nm & dn).count_ones() as i16;
                        let n = (pm & dn).count_ones() as i16 + (nm & dp).count_ones() as i16;
                        *s += (p - n) << 1;
                    }
                }
                4 => {
                    let (ph, nh) = (qm.p_hi, qm.n_hi);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let p = (ph & dp).count_ones() as i16 + (nh & dn).count_ones() as i16;
                        let n = (ph & dn).count_ones() as i16 + (nh & dp).count_ones() as i16;
                        *s += (p - n) << 2;
                    }
                }
                3 => {
                    let (pm, nm, pl, nl) = (qm.p_md, qm.n_md, qm.p_lo, qm.n_lo);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let dm = ((pm & dp).count_ones() as i16 + (nm & dn).count_ones() as i16)
                            - ((pm & dn).count_ones() as i16 + (nm & dp).count_ones() as i16);
                        let dl = ((pl & dp).count_ones() as i16 + (nl & dn).count_ones() as i16)
                            - ((pl & dn).count_ones() as i16 + (nl & dp).count_ones() as i16);
                        *s += (dm << 1) + dl;
                    }
                }
                5 => {
                    let (ph, nh, pl, nl) = (qm.p_hi, qm.n_hi, qm.p_lo, qm.n_lo);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let dh = ((ph & dp).count_ones() as i16 + (nh & dn).count_ones() as i16)
                            - ((ph & dn).count_ones() as i16 + (nh & dp).count_ones() as i16);
                        let dl = ((pl & dp).count_ones() as i16 + (nl & dn).count_ones() as i16)
                            - ((pl & dn).count_ones() as i16 + (nl & dp).count_ones() as i16);
                        *s += (dh << 2) + dl;
                    }
                }
                6 => {
                    let (ph, nh, pm, nm) = (qm.p_hi, qm.n_hi, qm.p_md, qm.n_md);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let dh = ((ph & dp).count_ones() as i16 + (nh & dn).count_ones() as i16)
                            - ((ph & dn).count_ones() as i16 + (nh & dp).count_ones() as i16);
                        let dm = ((pm & dp).count_ones() as i16 + (nm & dn).count_ones() as i16)
                            - ((pm & dn).count_ones() as i16 + (nm & dp).count_ones() as i16);
                        *s += (dh << 2) + (dm << 1);
                    }
                }
                _ => {
                    let (ph, nh, pm, nm, pl, nl) =
                        (qm.p_hi, qm.n_hi, qm.p_md, qm.n_md, qm.p_lo, qm.n_lo);
                    for (s, &[dp, dn]) in sc.iter_mut().zip(col.iter()) {
                        let dh = ((ph & dp).count_ones() as i16 + (nh & dn).count_ones() as i16)
                            - ((ph & dn).count_ones() as i16 + (nh & dp).count_ones() as i16);
                        let dm = ((pm & dp).count_ones() as i16 + (nm & dn).count_ones() as i16)
                            - ((pm & dn).count_ones() as i16 + (nm & dp).count_ones() as i16);
                        let dl = ((pl & dp).count_ones() as i16 + (nl & dn).count_ones() as i16)
                            - ((pl & dn).count_ones() as i16 + (nl & dp).count_ones() as i16);
                        *s += (dh << 2) + (dm << 1) + dl;
                    }
                }
            }
        }

        let thresh_i16 = min_thresh as i16;
        for (j, &s) in sc.iter().enumerate() {
            if s >= thresh_i16 {
                coarse.push(((base_vi + j) as u32, s as i32));
            }
        }
        if coarse.len() >= top_m * 4 {
            coarse.select_nth_unstable_by(top_m, cmp_c);
            min_thresh = coarse[top_m].1.max(min_thresh);
            coarse.truncate(top_m);
        }
    }
    if coarse.len() > top_m {
        coarse.select_nth_unstable_by(top_m, cmp_c);
        coarse.truncate(top_m);
    }
    coarse
}

fn search_vec_with_qvec(
    meta: &StoreMeta,
    vecs: &VectorsData,
    bits_pn: &[[u64; 2]],
    qvec: &[i8; VEC_DIM],
    k: usize,
) -> Vec<Hit> {
    if k == 0 || meta.num_docs == 0 || vecs.num_vecs == 0 {
        return Vec::new();
    }
    let q_words = compile_query_word_masks(qvec);
    if q_words.is_empty() {
        return Vec::new();
    }

    let top_m = COARSE_TOP_M.max(k * 16);
    let coarse = coarse_bitplane_scan(vecs, bits_pn, &q_words, top_m);
    if coarse.is_empty() {
        return cosine_top_k(meta, vecs, qvec, k);
    }

    // Stage 2: exact 4-bit cosine rescore blended with normalized ternary overlap.
    let mut q_lo = [0i8; VEC_DIM / 2];
    let mut q_hi = [0i8; VEC_DIM / 2];
    for i in 0..(VEC_DIM / 2) {
        q_lo[i] = qvec[2 * i];
        q_hi[i] = qvec[2 * i + 1];
    }
    let stride = VEC_DIM / 2;
    let max_coarse = coarse.iter().map(|x| x.1).max().unwrap_or(1).max(1) as f32;
    let mut doc_best: HashMap<u32, f32> = HashMap::with_capacity(top_m);
    for &(vi_u32, cs) in &coarse {
        let vi = vi_u32 as usize;
        let base = vi * stride;
        let dv = &vecs.vectors_i4[base..base + stride];
        let cos = (dot_q8_d4(&q_lo, &q_hi, dv) as f32) * vecs.scales[vi];
        let blended = cos + 0.30 * (cs as f32 / max_coarse);
        let di = vecs.vec_doc_ids[vi];
        doc_best
            .entry(di)
            .and_modify(|cur| {
                if blended > *cur {
                    *cur = blended;
                }
            })
            .or_insert(blended);
    }

    let mut scored: Vec<(u32, f32)> = doc_best.into_iter().collect();
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if scored.len() > k {
        scored.select_nth_unstable_by(k, cmp);
        scored.truncate(k);
    }
    scored.sort_unstable_by(cmp);

    scored
        .into_iter()
        .map(|(di, score)| Hit {
            id: meta.doc_ids[di as usize].clone(),
            score,
        })
        .collect()
}

/// Embed a query into the corpus-learned dense space (`assoc.bin`), subtracting `pc1`.
/// Validates that `pc1.len() == assoc.dim`.
pub(crate) fn embed_sem_query(
    q: &str,
    assoc: &AssocModel,
    pc1: &[f32],
    total_docs: u32,
) -> Result<Option<(Vec<i8>, f32)>> {
    assoc.validate_pc1(pc1)?;
    let mut tf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *tf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });
    if tf_map.is_empty() {
        return Ok(None);
    }
    let items: Vec<(&str, f32)> = tf_map
        .iter()
        .filter_map(|(t, &tf)| {
            let tid = assoc.term_id(t)?;
            let eff_df = assoc.vocab_df[tid];
            let w = (1.0 + (tf as f32).ln()) * idf(total_docs.max(assoc.total_docs), eff_df);
            Some((t.as_str(), w))
        })
        .collect();
    if items.is_empty() {
        return Ok(None);
    }
    let Some(vec_f) = assoc.embed_weighted(items.into_iter(), Some(pc1))? else {
        return Ok(None);
    };
    let mut q_i8 = vec![0i8; assoc.dim];
    let q_sc = quantize_i8(&vec_f, &mut q_i8);
    Ok(Some((q_i8, q_sc)))
}

/// Build `doc_offsets` (`len == num_docs + 1`) when `vec_doc_ids` is non-decreasing and in-bounds.
/// Returns an empty `Vec` if unsorted (caller falls back to full scan).
pub(crate) fn build_sem_doc_offsets(num_docs: usize, vec_doc_ids: &[u32]) -> Vec<u32> {
    if num_docs == 0 {
        return vec![0];
    }
    let mut offsets = vec![0u32; num_docs + 1];
    let mut prev = 0u32;
    for (i, &di) in vec_doc_ids.iter().enumerate() {
        if (di as usize) >= num_docs || (i > 0 && di < prev) {
            return Vec::new();
        }
        offsets[di as usize + 1] += 1;
        prev = di;
    }
    let mut acc = 0u32;
    for slot in &mut offsets {
        acc += *slot;
        *slot = acc;
    }
    offsets
}

/// Score exact `i8` cosine max-over-chunks in `sem_vecs.bin` restricted to `cand_doc_indices`
/// using precomputed `doc_offsets`. Keeps warm semantic rescoring under ~0.1 ms even at 1M docs.
pub(crate) fn score_sem_vecs_candidates(
    meta: &StoreMeta,
    sv: &SemVectorsData,
    doc_offsets: &[u32],
    cand_doc_indices: &[u32],
    q_i8: &[i8],
    q_scale: f32,
    k: usize,
) -> Vec<Hit> {
    let n_docs = (meta.num_docs as usize).min(meta.doc_ids.len());
    let d = sv.dim as usize;
    if k == 0
        || n_docs == 0
        || sv.num_vecs == 0
        || q_i8.len() != d
        || doc_offsets.len() != n_docs + 1
    {
        return Vec::new();
    }
    let mut scored: Vec<(u32, f32)> = Vec::with_capacity(cand_doc_indices.len());
    for &di_u32 in cand_doc_indices {
        let di = di_u32 as usize;
        if di >= n_docs {
            continue;
        }
        let lo = doc_offsets[di] as usize;
        let hi = (doc_offsets[di + 1] as usize).min(sv.num_vecs as usize);
        let mut best = f32::NEG_INFINITY;
        for vi in lo..hi {
            let base = vi * d;
            let dv = &sv.vecs_i8[base..base + d];
            let mut dot = 0i32;
            for i in 0..d {
                dot += (q_i8[i] as i32) * (dv[i] as i32);
            }
            let cos = (dot as f32) * q_scale * sv.scales[vi];
            if cos > best {
                best = cos;
            }
        }
        if best > f32::NEG_INFINITY {
            scored.push((di_u32, best));
        }
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1)
            .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
    };
    if scored.len() > k {
        scored.select_nth_unstable_by(k, cmp);
        scored.truncate(k);
    }
    scored.sort_unstable_by(cmp);
    scored
        .into_iter()
        .map(|(di, score)| Hit {
            id: meta.doc_ids[di as usize].clone(),
            score,
        })
        .collect()
}

/// Score exact `i8` cosine max-over-chunks in `sem_vecs.bin`.
pub(crate) fn score_sem_vecs(
    meta: &StoreMeta,
    sv: &SemVectorsData,
    q_i8: &[i8],
    q_scale: f32,
    k: usize,
) -> Vec<Hit> {
    let n_docs = (meta.num_docs as usize).min(meta.doc_ids.len());
    let n_vecs = sv.num_vecs as usize;
    let d = sv.dim as usize;
    if k == 0 || n_docs == 0 || n_vecs == 0 || q_i8.len() != d {
        return Vec::new();
    }
    let mut best = vec![f32::NEG_INFINITY; n_docs];
    for vi in 0..n_vecs {
        let base = vi * d;
        let dv = &sv.vecs_i8[base..base + d];
        let mut dot = 0i32;
        for i in 0..d {
            dot += (q_i8[i] as i32) * (dv[i] as i32);
        }
        let cos = (dot as f32) * q_scale * sv.scales[vi];
        let di = sv.vec_doc_ids[vi] as usize;
        if di < n_docs && cos > best[di] {
            best[di] = cos;
        }
    }
    let mut scored: Vec<(u32, f32)> = Vec::with_capacity(n_docs);
    for (di, &s) in best.iter().enumerate() {
        if s > f32::NEG_INFINITY {
            scored.push((di as u32, s));
        }
    }
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1)
            .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
    };
    if scored.len() > k {
        scored.select_nth_unstable_by(k, cmp);
        scored.truncate(k);
    }
    scored.sort_unstable_by(cmp);
    scored
        .into_iter()
        .map(|(di, score)| Hit {
            id: meta.doc_ids[di as usize].clone(),
            score,
        })
        .collect()
}

pub(crate) fn rrf_fuse_weighted(
    a_hits: &[Hit],
    a_w: f32,
    b_hits: &[Hit],
    b_w: f32,
    rrf_k: f32,
    k: usize,
) -> Vec<Hit> {
    let mut scores: HashMap<&str, (f32, usize)> =
        HashMap::with_capacity(a_hits.len() + b_hits.len());
    for (rank, hit) in a_hits.iter().enumerate() {
        let s = a_w / (rrf_k + (rank + 1) as f32);
        scores
            .entry(hit.id.as_str())
            .and_modify(|e| e.0 += s)
            .or_insert((s, rank));
    }
    for (rank, hit) in b_hits.iter().enumerate() {
        let s = b_w / (rrf_k + (rank + 1) as f32);
        scores
            .entry(hit.id.as_str())
            .and_modify(|e| e.0 += s)
            .or_insert((s, a_hits.len() + rank));
    }
    let mut ranked: Vec<(&str, f32, usize)> = scores
        .into_iter()
        .map(|(id, (s, tie))| (id, s, tie))
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(b.0))
    });
    ranked.truncate(k);
    ranked
        .into_iter()
        .map(|(id, score, _)| Hit {
            id: id.to_owned(),
            score,
        })
        .collect()
}

/// Fraction of non-stopword query tokens that are out-of-vocabulary in `assoc`.
pub(crate) fn query_oov_fraction(q: &str, assoc: &AssocModel) -> f32 {
    let mut total = 0u32;
    let mut oov = 0u32;
    crate::text::tokenize_primary(q, |tok| {
        if tok.len() >= 2 && !crate::assoc::is_stopword(tok) {
            total += 1;
            if assoc.term_id(tok).is_none() {
                oov += 1;
            }
        }
    });
    if total == 0 {
        0.0
    } else {
        (oov as f32) / (total as f32)
    }
}

/// Structural needle-query strength in `[0.0, 1.0]` based on paths, quoted strings,
/// code identifiers (`_`, `::`, `->`, camelCase, mixed alpha+digit codes), and OOV share.
pub(crate) fn query_needle_strength(q: &str, oov_frac: f32) -> f32 {
    let has_quote = q.contains('"') || q.contains('`');
    let mut has_path = false;
    let mut ident_count = 0usize;
    let mut word_count = 0usize;

    for raw in q.split_whitespace() {
        let w = raw.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '<' | '>' | '?' | '!'
            )
        });
        if w.is_empty() {
            continue;
        }
        word_count += 1;
        if !w.starts_with("http://") && !w.starts_with("https://") {
            let low = w.to_ascii_lowercase();
            let is_ext = [
                ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".json", ".toml", ".md",
                ".sql", ".sh", ".yaml", ".yml", ".c", ".cpp", ".h", ".java", ".swift", ".rb",
            ]
            .iter()
            .any(|ext| low.ends_with(ext) && low.len() > ext.len());
            // A capitalised name ending in an extension ("Node.js", "Vue.js") is a product
            // name, not a file, unless the whole stem is upper case ("README.md").
            let stem = &w[..w.rfind('.').unwrap_or(w.len())];
            let capital_name = stem.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && stem.chars().any(|c| c.is_ascii_lowercase());
            let is_file = is_ext && !capital_name;
            // A slash alone ("and/or", "CI/CD", "TCP/IP") is not a path: require an anchored
            // start, two or more separators, or a file name after the slash.
            let slashes = w.matches(|c| c == '/' || c == '\\').count();
            let anchored = ["/", "./", "../", "~/", ".\\"].iter().any(|p| w.starts_with(p));
            let is_path = slashes > 0 && (anchored || slashes >= 2 || is_file);
            if is_path || is_file {
                has_path = true;
            }
        }
        let has_sep = w.contains('_') || w.contains("::") || w.contains("->");
        let bytes = w.as_bytes();
        let has_camel = bytes
            .windows(2)
            .any(|p| p[0].is_ascii_lowercase() && p[1].is_ascii_uppercase());
        let has_alpha = bytes.iter().any(|b| b.is_ascii_alphabetic());
        let has_digit = bytes.iter().any(|b| b.is_ascii_digit());
        let has_alnum_code = has_alpha && has_digit && bytes.len() >= 3;
        if has_sep || has_camel || has_alnum_code {
            ident_count += 1;
        }
    }

    let mut s = 0.0f32;
    if has_quote {
        s += 0.7;
    }
    if has_path {
        s += 0.8;
    }
    if ident_count >= 1 {
        let frac = (ident_count as f32) / (word_count.max(1) as f32);
        s += if ident_count >= 2 || frac >= 0.25 {
            0.8
        } else {
            0.5
        };
    }
    if oov_frac >= 0.45 {
        s += ((oov_frac - 0.35) * 1.2).min(0.8);
    }
    s.min(1.0)
}

/// Confidence- and query-type-aware 3-way Reciprocal Rank Fusion shared by warm and cold Hybrid.
pub(crate) fn hybrid_fuse_adaptive(
    q: &str,
    oov_frac: f32,
    kw_hits: &[Hit],
    hash_hits: &[Hit],
    sem_hits: &[Hit],
    k: usize,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    let needle = query_needle_strength(q, oov_frac);
    let r12 = if kw_hits.len() == 1 {
        10.0f32
    } else if kw_hits.len() >= 2 && kw_hits[1].score > 0.0 {
        kw_hits[0].score / kw_hits[1].score
    } else {
        1.0f32
    };
    let conf_mult = if r12 >= HYBRID_CONF_HI {
        0.0
    } else if r12 <= HYBRID_CONF_LO {
        1.0
    } else {
        1.0 - (r12 - HYBRID_CONF_LO) / (HYBRID_CONF_HI - HYBRID_CONF_LO)
    };
    let needle_sem_mult = (1.0 - HYBRID_NEEDLE_SEM_DAMP * needle).max(0.0);
    let needle_hash_mult = (1.0 - HYBRID_NEEDLE_HASH_DAMP * needle).max(0.0);
    let hash_conf_mult = 0.35 + 0.65 * conf_mult;

    let eff_sem_w = HYBRID_SEM_WEIGHT * needle_sem_mult * conf_mult;
    let eff_hash_w = HYBRID_HASH_WEIGHT * needle_hash_mult * hash_conf_mult;

    let mut scores: HashMap<&str, (f32, usize)> =
        HashMap::with_capacity(kw_hits.len() + hash_hits.len() + sem_hits.len());
    let top_kw_score = kw_hits.first().map(|h| h.score).unwrap_or(0.0).max(1e-6);
    for (rank, hit) in kw_hits.iter().enumerate() {
        let s = 1.0 / (HYBRID_RRF_K + (rank + 1) as f32)
            + HYBRID_BM25_SCORE_WEIGHT * (hit.score / top_kw_score) / (HYBRID_RRF_K + 1.0);
        scores
            .entry(hit.id.as_str())
            .and_modify(|e| e.0 += s)
            .or_insert((s, rank));
    }
    let off_b = kw_hits.len();
    if eff_hash_w > 0.0 {
        for (rank, hit) in hash_hits.iter().enumerate() {
            let s = eff_hash_w / (HYBRID_RRF_K + (rank + 1) as f32);
            scores
                .entry(hit.id.as_str())
                .and_modify(|e| e.0 += s)
                .or_insert((s, off_b + rank));
        }
    }
    let off_c = off_b + hash_hits.len();
    if eff_sem_w > 0.0 {
        for (rank, hit) in sem_hits.iter().enumerate() {
            let s = eff_sem_w / (HYBRID_RRF_K + (rank + 1) as f32);
            scores
                .entry(hit.id.as_str())
                .and_modify(|e| e.0 += s)
                .or_insert((s, off_c + rank));
        }
    }

    // Confidence rank-1 preservation: if BM25 top hit beats #2 by >= HYBRID_TOP1_LOCK_RATIO,
    // keep it at rank 1 so noisy semantic vectors cannot demote exact lexical matches.
    if !kw_hits.is_empty() && r12 >= HYBRID_TOP1_LOCK_RATIO {
        let max_s = scores.values().map(|v| v.0).fold(0.0f32, f32::max);
        if let Some(e) = scores.get_mut(kw_hits[0].id.as_str()) {
            if e.0 < max_s + 1e-4 {
                e.0 = max_s + 1e-4;
            }
        }
    }

    let mut ranked: Vec<(&str, f32, usize)> = scores
        .into_iter()
        .map(|(id, (s, tie))| (id, s, tie))
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(b.0))
    });
    ranked.truncate(k);
    ranked
        .into_iter()
        .map(|(id, score, _)| Hit {
            id: id.to_owned(),
            score,
        })
        .collect()
}

/// Weighted Reciprocal Rank Fusion (RRF) combining keyword (primary) and vector rankings.
pub fn rrf_fuse(kw_hits: &[Hit], vec_hits: &[Hit], k: usize) -> Vec<Hit> {
    const RRF_K: f32 = 20.0;
    const KW_WEIGHT: f32 = 1.0;
    const VEC_WEIGHT: f32 = 0.35;
    let mut scores: HashMap<&str, (f32, usize)> =
        HashMap::with_capacity(kw_hits.len() + vec_hits.len());
    for (rank, hit) in kw_hits.iter().enumerate() {
        let s = KW_WEIGHT / (RRF_K + (rank + 1) as f32);
        scores
            .entry(hit.id.as_str())
            .and_modify(|e| e.0 += s)
            .or_insert((s, rank));
    }
    for (rank, hit) in vec_hits.iter().enumerate() {
        let s = VEC_WEIGHT / (RRF_K + (rank + 1) as f32);
        scores
            .entry(hit.id.as_str())
            .and_modify(|e| e.0 += s)
            .or_insert((s, kw_hits.len() + rank));
    }
    let mut ranked: Vec<(&str, f32, usize)> = scores
        .into_iter()
        .map(|(id, (s, tie))| (id, s, tie))
        .collect();
    ranked.sort_unstable_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(b.0))
    });
    ranked.truncate(k);
    ranked
        .into_iter()
        .map(|(id, score, _)| Hit {
            id: id.to_owned(),
            score,
        })
        .collect()
}

/// Helper for cold mode: look up a sorted deduplicated slice of query terms in `dict.bin`
/// using one batched round trip over only the matching dictionary blocks.
fn cold_lookup_terms<'a, B: Blob>(
    blob: &B,
    meta: &StoreMeta,
    sorted_terms: &[&'a str],
) -> Result<HashMap<&'a str, ColdTermEntry>> {
    let mut by_block: BTreeMap<usize, Vec<&'a str>> = BTreeMap::new();
    for &term in sorted_terms {
        if let Some(blk_idx) = find_dict_block(&meta.dict_blocks, term) {
            by_block.entry(blk_idx).or_default().push(term);
        }
    }
    if by_block.is_empty() {
        return Ok(HashMap::new());
    }

    let reqs: Vec<ReadReq<'_>> = by_block
        .keys()
        .map(|&bi| {
            let blk = &meta.dict_blocks[bi];
            ReadReq {
                name: DICT_FILE,
                range: ReadRange::Slice {
                    offset: blk.offset,
                    len: blk.len as usize,
                },
            }
        })
        .collect();

    let block_bufs = blob.read_batch(&reqs)?;
    let mut found: HashMap<&'a str, ColdTermEntry> = HashMap::new();
    for ((_, terms_in_blk), buf) in by_block.into_iter().zip(block_bufs.iter()) {
        lookup_terms_in_block(buf, &terms_in_blk, &mut found)?;
    }
    Ok(found)
}

fn cold_query_kw<B: Blob>(blob: &B, q: &str, k: usize) -> Result<Vec<Hit>> {
    // Round 1: read meta.bin (includes sparse dict block index).
    let meta_bytes = blob.read_all(META_FILE)?;
    let meta = decode_meta(&meta_bytes)?;

    let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });

    if qtf_map.is_empty() {
        return Ok(Vec::new());
    }

    // Round 2: batch-read only the needed dictionary blocks.
    let qrefs: Vec<&str> = qtf_map.keys().map(|s| s.as_str()).collect();
    let found = cold_lookup_terms(blob, &meta, &qrefs)?;

    // Separate inline postings (already fetched in Round 2!) from external postings,
    // pruning near-universal terms (df > 85% of docs) before Round 3 when >=2 rarer terms exist.
    let max_common_df = ((meta.num_docs as u64) * 85 / 100) as u32;
    let non_common_count = qrefs
        .iter()
        .filter(|&&t| found.get(t).map(|e| e.df <= max_common_df).unwrap_or(false))
        .count();
    let skip_common = non_common_count >= 2;

    enum ColdEntry<'a> {
        Inline(f32, u32, &'a [u8]),
        Ext(f32, u32, usize),
    }
    let mut ordered_entries: Vec<ColdEntry<'_>> = Vec::new();
    let mut post_reqs: Vec<ReadReq<'_>> = Vec::new();
    for (&t, &qtf) in qrefs.iter().zip(qtf_map.values()) {
        if let Some(entry) = found.get(t) {
            if skip_common && entry.df > max_common_df {
                continue;
            }
            let qtf_f = qtf as f32;
            let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
            let w_idf = idf(meta.num_docs, entry.df) * qw;
            if let Some(ref ibytes) = entry.inline {
                ordered_entries.push(ColdEntry::Inline(w_idf, entry.df, ibytes.as_slice()));
            } else {
                let req_idx = post_reqs.len();
                post_reqs.push(ReadReq {
                    name: POSTINGS_FILE,
                    range: ReadRange::Slice {
                        offset: entry.post_offset,
                        len: entry.post_len as usize,
                    },
                });
                ordered_entries.push(ColdEntry::Ext(w_idf, entry.df, req_idx));
            }
        }
    }
    if ordered_entries.is_empty() {
        return Ok(Vec::new());
    }

    let post_bufs = if post_reqs.is_empty() {
        Vec::new()
    } else {
        blob.read_batch(&post_reqs)?
    };

    let mut term_postings: Vec<(f32, u32, &[u8])> = Vec::with_capacity(ordered_entries.len());
    for e in ordered_entries {
        match e {
            ColdEntry::Inline(w_idf, df, b) => term_postings.push((w_idf, df, b)),
            ColdEntry::Ext(w_idf, df, idx) => {
                term_postings.push((w_idf, df, post_bufs[idx].as_slice()))
            }
        }
    }

    Ok(score_bm25_postings(&meta, &term_postings, k))
}

fn cold_query_vec_legs_with_oov<B: Blob>(
    blob: &B,
    q: &str,
    cand_k: usize,
) -> Result<(Vec<Hit>, Vec<Hit>, f32)> {
    let has_sem = blob.blob_len(ASSOC_FILE)? > 0 && blob.blob_len(SEM_VECS_FILE)? > 0;
    let mut r1_reqs = vec![
        ReadReq {
            name: META_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: VECTORS_FILE,
            range: ReadRange::All,
        },
    ];
    if has_sem {
        r1_reqs.push(ReadReq {
            name: ASSOC_FILE,
            range: ReadRange::All,
        });
        r1_reqs.push(ReadReq {
            name: SEM_VECS_FILE,
            range: ReadRange::All,
        });
    }
    let bufs = blob.read_batch(&r1_reqs)?;
    let meta = decode_meta(&bufs[0])?;
    let vecs = decode_vectors(&bufs[1])?;
    if vecs.dim as usize != VEC_DIM {
        return Err(Error::Format("vectors.bin dimensions mismatch".into()));
    }

    let mut qterms: Vec<String> = Vec::new();
    tokenize(q, |tok| qterms.push(tok.to_owned()));
    qterms.sort_unstable();
    qterms.dedup();
    if qterms.is_empty() {
        return Ok((Vec::new(), Vec::new(), 0.0));
    }

    // Round 2: batch-read needed dict blocks for exact query word DF.
    let qrefs: Vec<&str> = qterms.iter().map(|s| s.as_str()).collect();
    let found = cold_lookup_terms(blob, &meta, &qrefs)?;

    let hash_hits = if let Some(qvec) = embed_query(q, meta.num_docs, &vecs.trigram_idf, |t| {
        found.get(t).map(|e| e.df).unwrap_or(0)
    }) {
        cosine_top_k(&meta, &vecs, &qvec, cand_k)
    } else {
        Vec::new()
    };

    let (sem_hits, oov_frac) = if has_sem {
        let assoc = AssocModel::from_bytes(&bufs[2])?;
        let sv = decode_sem_vectors(&bufs[3])?;
        if sv.dim as usize != assoc.dim {
            return Err(Error::Format(format!(
                "sem_vecs dim ({}) != assoc dim ({})",
                sv.dim, assoc.dim
            )));
        }
        let pc1 = if assoc.has_nonzero_pc1() {
            &assoc.pc1
        } else {
            &sv.pc1
        };
        let oov = query_oov_fraction(q, &assoc);
        let hits = if let Some((q_i8, q_sc)) = embed_sem_query(q, &assoc, pc1, meta.num_docs)? {
            score_sem_vecs(&meta, &sv, &q_i8, q_sc, cand_k)
        } else {
            Vec::new()
        };
        (hits, oov)
    } else {
        (Vec::new(), 0.0)
    };

    Ok((hash_hits, sem_hits, oov_frac))
}

fn cold_query_vec_legs<B: Blob>(blob: &B, q: &str, cand_k: usize) -> Result<(Vec<Hit>, Vec<Hit>)> {
    let (h, s, _) = cold_query_vec_legs_with_oov(blob, q, cand_k)?;
    Ok((h, s))
}

fn cold_query_vec<B: Blob>(blob: &B, q: &str, k: usize) -> Result<Vec<Hit>> {
    let cand_k = k.max(60);
    let (hash_hits, sem_hits) = cold_query_vec_legs(blob, q, cand_k)?;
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

fn cold_search_single<B: Blob>(blob: &B, query: &Query) -> Result<Vec<Hit>> {
    match query.mode {
        Mode::Keyword => cold_query_kw(blob, &query.text, query.k),
        Mode::Vector => cold_query_vec(blob, &query.text, query.k),
        Mode::Hybrid => {
            let cand_k = (query.k * 6).max(60);
            let kw_hits = cold_query_kw(blob, &query.text, cand_k)?;
            let (hash_hits, sem_hits, oov_frac) =
                cold_query_vec_legs_with_oov(blob, &query.text, cand_k)?;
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

/// Run an uncached cold query directly through any [`Blob`], returning ranked hits and I/O stats.
/// Automatically handles both sharded stores (`manifest.json`) and plain single-segment stores.
pub fn cold_search<B: Blob>(blob: &B, query: &Query) -> Result<(Vec<Hit>, BlobStats)> {
    let before = blob.stats();
    let hits = match blob.sharded_hint() {
        Some(true) => crate::shard::cold_search_sharded(blob, query)?,
        Some(false) => cold_search_single(blob, query)?,
        None if blob.prefer_sharded_probe() => match crate::shard::cold_search_sharded(blob, query) {
            Ok(h) => h,
            Err(Error::NotFound(_)) => cold_search_single(blob, query)?,
            Err(e) => return Err(e),
        },
        None => {
            if blob.blob_len(MANIFEST_FILE)? > 0 {
                crate::shard::cold_search_sharded(blob, query)?
            } else {
                cold_search_single(blob, query)?
            }
        }
    };
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((hits, delta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{encode_postings, StoreMeta};

    #[test]
    fn needle_detector_ignores_slash_words_and_product_names() {
        for q in [
            "how did we decide on and/or wording in the CI/CD docs",
            "what broke the TCP/IP retry when moving input/output handling",
            "why did we move the Node.js server to a worker",
        ] {
            assert!(query_needle_strength(q, 0.0) < 0.5, "plain question marked needle: {q}");
        }
        for q in [
            "error in src/query.rs fusion",
            "where did we edit ./scripts/run.sh",
            "change to README.md install steps",
            "fix app.js crash",
        ] {
            assert!(query_needle_strength(q, 0.0) >= 0.8, "file query not marked needle: {q}");
        }
    }

    fn dummy_meta(n: u32, has_user_field: bool) -> StoreMeta {
        StoreMeta {
            num_docs: n,
            avg_dl: 100.0,
            avg_user_dl: 20.0,
            avg_key_dl: 15.0,
            has_user_field,
            has_key_field: has_user_field,
            doc_ids: (0..n).map(|i| format!("d{i}")).collect(),
            doc_lens: (0..n).map(|i| 50 + i * 25).collect(),
            user_doc_lens: if has_user_field {
                (0..n).map(|i| 10 + i * 5).collect()
            } else {
                Vec::new()
            },
            key_doc_lens: if has_user_field {
                (0..n).map(|i| 8 + i * 4).collect()
            } else {
                Vec::new()
            },
            dict_blocks: Vec::new(),
        }
    }

    #[test]
    fn bounds_checked_scoring_and_warm_cold_bit_parity() {
        let meta = dummy_meta(4, true);
        let mut pbuf = Vec::new();
        // Include an out-of-bounds doc_idx (99) to verify bounds checks do not panic.
        encode_postings(
            &[(0, 2, 1, 2), (2, 5, 3, 1), (3, 1, 0, 1), (99, 7, 4, 2)],
            &mut pbuf,
        );
        let term_postings = vec![(1.75f32, 4u32, pbuf.as_slice())];

        let base_norm = 1.0 - BM25_B;
        let inv_avg_dl = BM25_B / meta.avg_dl.max(1e-6);
        let inv_avg_udl = BM25_B / meta.avg_user_dl.max(1e-6);
        let inv_avg_kdl = BM25_B / meta.avg_key_dl.max(1e-6);
        let inv_dl: Vec<f32> = meta
            .doc_lens
            .iter()
            .map(|&dl| 1.0f32 / (base_norm + (dl as f32) * inv_avg_dl))
            .collect();
        let inv_udl: Vec<f32> = meta
            .user_doc_lens
            .iter()
            .map(|&udl| 1.0f32 / (base_norm + (udl as f32) * inv_avg_udl))
            .collect();
        let inv_kdl: Vec<f32> = meta
            .key_doc_lens
            .iter()
            .map(|&kdl| 1.0f32 / (base_norm + (kdl as f32) * inv_avg_kdl))
            .collect();

        let warm =
            score_bm25_postings_with_norms(&meta, &inv_dl, &inv_udl, &inv_kdl, &term_postings, 10);
        let cold = score_bm25_postings_with_avg_dl(
            &meta,
            meta.avg_dl,
            meta.avg_user_dl,
            meta.avg_key_dl,
            &term_postings,
            10,
        );
        assert_eq!(warm.len(), 3);
        assert_eq!(cold.len(), 3);
        for (w, c) in warm.iter().zip(cold.iter()) {
            assert_eq!(w.id, c.id);
            assert_eq!(
                w.score.to_bits(),
                c.score.to_bits(),
                "warm and cold must produce bit-identical f32 scores"
            );
        }

        // Also test truncated inv_dl_norm slice: must clamp safely instead of panicking.
        let truncated = score_bm25_postings_with_norms(
            &meta,
            &inv_dl[..2],
            &inv_udl[..2],
            &inv_kdl[..2],
            &term_postings,
            10,
        );
        assert_eq!(truncated.len(), 1);
        assert_eq!(truncated[0].id, "d0");
    }

    #[test]
    fn thread_local_scratch_resets_after_panic() {
        let meta = dummy_meta(4, true);
        let mut pbuf = Vec::new();
        encode_postings(&[(1, 3, 1, 1), (3, 1, 0, 0)], &mut pbuf);
        let term_postings = vec![(2.0f32, 2u32, pbuf.as_slice())];

        let base_norm = 1.0 - BM25_B;
        let inv_avg_dl = BM25_B / meta.avg_dl.max(1e-6);
        let inv_avg_udl = BM25_B / meta.avg_user_dl.max(1e-6);
        let inv_avg_kdl = BM25_B / meta.avg_key_dl.max(1e-6);
        let inv_dl: Vec<f32> = meta
            .doc_lens
            .iter()
            .map(|&dl| 1.0f32 / (base_norm + (dl as f32) * inv_avg_dl))
            .collect();
        let inv_udl: Vec<f32> = meta
            .user_doc_lens
            .iter()
            .map(|&udl| 1.0f32 / (base_norm + (udl as f32) * inv_avg_udl))
            .collect();
        let inv_kdl: Vec<f32> = meta
            .key_doc_lens
            .iter()
            .map(|&kdl| 1.0f32 / (base_norm + (kdl as f32) * inv_avg_kdl))
            .collect();

        let expected =
            score_bm25_postings_with_norms(&meta, &inv_dl, &inv_udl, &inv_kdl, &term_postings, 10);

        // Simulate a prior panic leaving dirty non-zero values in BM25_SCRATCH.
        let res = std::panic::catch_unwind(|| {
            BM25_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.scores.resize(4, 0.0);
                sc.term_nb.resize(4, 0.0);
                sc.scores[0] = 999.0;
                sc.scores[1] = 888.0;
                sc.term_nb[1] = 777.0;
                sc.touched.push(0);
                sc.dirty = true;
                panic!("simulated mid-query panic");
            });
        });
        assert!(res.is_err());

        // Subsequent query must reset scratch on entry and produce exact unpoisoned scores.
        let after =
            score_bm25_postings_with_norms(&meta, &inv_dl, &inv_udl, &inv_kdl, &term_postings, 10);
        assert_eq!(after.len(), expected.len());
        for (a, e) in after.iter().zip(expected.iter()) {
            assert_eq!(a.id, e.id);
            assert_eq!(a.score.to_bits(), e.score.to_bits());
        }
    }

    #[test]
    fn adaptive_fusion_protects_confident_needles_and_sem_prefilter_matches_exact() {
        // Needle cues separate exact code/path queries from plain-language queries.
        assert!(query_needle_strength("error E0382 in src/query.rs", 0.5) >= 0.8);
        assert!(query_needle_strength("how did we fix memory growth during ingest", 0.0) == 0.0);

        // Confident BM25 rank-1 hit must stay #1 even when HashVec & SemVec rank a distractor #1.
        let kw = vec![
            Hit { id: "target".into(), score: 25.0 },
            Hit { id: "distractor".into(), score: 15.0 },
        ];
        let hash = vec![Hit { id: "distractor".into(), score: 0.9 }];
        let sem = vec![Hit { id: "distractor".into(), score: 0.95 }];
        let fused = hybrid_fuse_adaptive("find src/query.rs E0382", 0.5, &kw, &hash, &sem, 5);
        assert_eq!(fused[0].id, "target");

        // Uncertain BM25 on a plain-language query allows HashVec + SemVec consensus to surface a hit.
        let kw_unc = vec![
            Hit { id: "d0".into(), score: 5.05 },
            Hit { id: "d1".into(), score: 5.00 },
        ];
        let hash_unc = vec![Hit { id: "d1".into(), score: 0.85 }];
        let sem_unc = vec![Hit { id: "d1".into(), score: 0.90 }];
        let fused_unc = hybrid_fuse_adaptive(
            "how did we resolve peak memory growth during indexing",
            0.0,
            &kw_unc,
            &hash_unc,
            &sem_unc,
            5,
        );
        assert_eq!(fused_unc[0].id, "d1");

        // Candidate prefilter via doc_offsets must match brute-force score_sem_vecs bit-for-bit.
        let meta = dummy_meta(4, true);
        let sv = SemVectorsData {
            num_vecs: 6,
            dim: 4,
            pc1: vec![0.0; 4],
            vec_doc_ids: vec![0, 0, 1, 2, 2, 3],
            scales: vec![0.01; 6],
            vecs_i8: vec![
                10, 20, 30, 40,
                50, 10, 0, -10,
                -5, 15, 25, 35,
                100, 100, 100, 100,
                1, 2, 3, 4,
                5, 5, 5, 5,
            ],
        };
        let offsets = build_sem_doc_offsets(4, &sv.vec_doc_ids);
        let q_i8 = [10i8, 20, 30, 40];
        let full = score_sem_vecs(&meta, &sv, &q_i8, 0.01, 4);
        let filt = score_sem_vecs_candidates(&meta, &sv, &offsets, &[0, 2, 3], &q_i8, 0.01, 4);
        assert_eq!(filt.len(), 3);
        let full_map: HashMap<&str, u32> = full.iter().map(|h| (h.id.as_str(), h.score.to_bits())).collect();
        for h in &filt {
            assert_eq!(full_map.get(h.id.as_str()), Some(&h.score.to_bits()));
        }
    }
}

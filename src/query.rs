// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::assoc::{
    decode_sem_vectors, AssocModel, SemVectorsData, ASSOC_FILE, SEM_VECS_FILE,
};
use crate::ingest::BoilerplateTable;
use crate::passage::{
    compute_bigram_weights, compute_passage_term_weights_with_groups, decode_passage_index,
    extract_query_bigrams, extract_query_fps, localize_shard_passages, rank_hierarchical_passages,
    resolve_passage_step_span_from_steps_with_bp, score_passage_votes_and_bigrams,
    score_passage_votes_and_bigrams_multi, LocalPassageCand, PassageCitation, PassageHit,
    PassageIndex, GROUP_FLAG_CARD, PASSAGES_FILE,
};
use crate::blob::{Blob, BlobStats, LocalBlob, ReadRange, ReadReq};
use crate::error::{Error, Result};
use crate::format::{
    decode_chunk_block, decode_docs_idx, decode_full_dict, decode_meta, decode_repos,
    decode_tombstones, decode_vectors, find_dict_block, for_each_key_posting,
    for_each_passage_mask, for_each_posting, for_each_user_posting, lookup_terms_in_block,
    ColdTermEntry, DocsIndex, RepoIndex, StoreMeta, TermEntry, TombstoneSet,
    VectorsData, BOILERPLATE_FILE, DENSE_IVF_FILE, DENSE_IVF_HEADER_PREFETCH_BYTES,
    DICT_BLOCK_SIZE, DICT_FILE, DOCS_FILE, DOCS_IDX_FILE, INLINE_OFFSET_FLAG,
    INLINE_POSTING_MAX_DF, MANIFEST_FILE, META_FILE, POSTINGS_FILE, POSTING_SKIP_BLOCK,
    REPOS_FILE, TOMBSTONES_FILE, VECTORS_FILE,
};
use crate::ivf::{
    choose_dense_nprobe, decode_dense_ivf_cluster_with_mode, decode_dense_ivf_full,
    decode_dense_ivf_header, search_dense_ivf_clusters, select_dense_probe_clusters,
    DenseIvfCluster, DenseIvfIndex,
};
use crate::text::{
    for_each_trigram, hash_trigram_bucket, hash_trigram_slot, hash_trigram_slot_and_bucket_3,
    hash_word_bucket, hash_word_bucket_bytes, idf,
    l2_normalize_slice, quantize_i8, tokenize, VEC_DIM, VEC_WORD_DIM,
};

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25F_USER_WEIGHT: f32 = 4.0;
const USER_FIELD_BONUS: f32 = 0.25;
const BM25F_KEY_WEIGHT: f32 = 4.0;
const KEY_FIELD_BONUS: f32 = 0.25;
const PASS_BM25_K1: f32 = 1.2;
const PASS_BM25_B: f32 = 0.65;
const PASS_TALK_BOOST: f32 = 1.15;
const PASS_ADJ_SPILL: f32 = 0.65;
const PASS_SECOND_WEIGHT: f32 = 0.25;
pub(crate) const BM25_K3: f32 = 1.2;
pub(crate) const SEM_VEC_RRF_WEIGHT: f32 = 0.50;
/// Sub-linear IDF exponent for semantic query embedding (`embed_sem_query`): prevents noisy
/// low-DF PPMI-SVD term vectors from dominating well-estimated domain words and preserves
/// complementarity with rare-word-heavy lexical `PassVote` (`idf^1.15`).
const SEM_QUERY_IDF_POWER: f32 = 0.65;
pub(crate) const HYBRID_RRF_K: f32 = 20.0;
pub(crate) const HYBRID_KW_WITH_PASS_WEIGHT: f32 = 0.85;
pub(crate) const HYBRID_PASS_WEIGHT: f32 = 1.10;
pub(crate) const HYBRID_HASH_WEIGHT: f32 = 0.45;
pub(crate) const HYBRID_SEM_WEIGHT: f32 = 0.75;
pub(crate) const HYBRID_SEM_WITH_PASS_WEIGHT: f32 = 0.80;
pub(crate) const HYBRID_BIGRAM_WEIGHT: f32 = 0.40;
const HYBRID_NEEDLE_PASS_DAMP: f32 = 0.50;
const HYBRID_Z_BLEND: f32 = 0.15;
const HYBRID_MM_BLEND: f32 = 0.25;
const HYBRID_Z_SCALE: f32 = 3.5;
const HYBRID_MAX_LEG_BONUS: f32 = 0.45;
const HYBRID_STAT_WINDOW: usize = 500;
pub(crate) const HYBRID_NEEDLE_GATE_MIN: f32 = 0.70;
const HYBRID_NEEDLE_SEM_DAMP: f32 = 0.85;
const HYBRID_NEEDLE_HASH_DAMP: f32 = 0.35;
const HYBRID_CONF_LO: f32 = 1.20;
const HYBRID_CONF_HI: f32 = 1.45;
const HYBRID_TOP1_LOCK_RATIO: f32 = 1.20;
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

/// Fusion strategy for [`Store::search_multi_query`], [`MultiStore::search_multi_query`], and
/// [`fuse_multi_query_hits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiQueryFusion {
    /// Reciprocal Rank Fusion: `sum_i w_i / (rrf_k + rank_i + 1)`.
    Rrf,
    /// CombMNZ over per-sub-query min-max normalized scores multiplied by match count.
    CombMnz,
    /// Rank-calibrated fusion combining RRF (0.70), min-max (0.20), and saturating z-score
    /// (0.10) with mild log-count consensus boost and max-sub-query bonus.
    Calibrated,
}

/// Options passed to [`Store::search_multi_query`] and [`MultiStore::search_multi_query`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiQueryOptions {
    pub mode: Mode,
    pub k: usize,
    /// Optional per-sub-query weights. Empty defaults all weights to `1.0`; shorter vectors
    /// repeat the last weight for trailing sub-queries.
    pub weights: Vec<f32>,
    pub fusion: MultiQueryFusion,
    pub rrf_k: f32,
    /// If true, strong structural needle queries (quotes, paths, identifiers) short-circuit to
    /// single-query search on `queries[0]` to preserve exact-needle precision.
    pub needle_gate: bool,
    /// Per-sub-query depth before fusion (`0` = auto `(k * 10).max(100)`).
    pub sub_k: usize,
}

impl Default for MultiQueryOptions {
    fn default() -> Self {
        Self {
            mode: Mode::Hybrid,
            k: 10,
            weights: Vec::new(),
            fusion: MultiQueryFusion::Calibrated,
            rrf_k: HYBRID_RRF_K,
            needle_gate: true,
            sub_k: 0,
        }
    }
}

impl MultiQueryOptions {
    pub fn new(mode: Mode, k: usize) -> Self {
        Self {
            mode,
            k,
            ..Self::default()
        }
    }

    #[inline]
    pub(crate) fn effective_sub_k(&self) -> usize {
        if self.sub_k > 0 {
            self.sub_k
        } else {
            (self.k * 10).max(100)
        }
    }
}

#[inline]
fn resolve_sub_weight(weights: &[f32], qi: usize) -> f32 {
    if weights.is_empty() {
        1.0
    } else {
        weights
            .get(qi)
            .copied()
            .unwrap_or_else(|| *weights.last().unwrap_or(&1.0))
    }
}

/// Fuse ranked hit lists from multiple sub-queries using `Rrf`, `CombMnz`, or `Calibrated`.
pub fn fuse_multi_query_hits(
    sub_hits: &[Vec<Hit>],
    weights: &[f32],
    fusion: MultiQueryFusion,
    rrf_k: f32,
    k: usize,
) -> Vec<Hit> {
    if k == 0 || sub_hits.is_empty() {
        return Vec::new();
    }
    if sub_hits.len() == 1 {
        return sub_hits[0].iter().take(k).cloned().collect();
    }
    let eff_rrf_k = rrf_k.max(1.0);
    let cap = sub_hits.iter().map(|v| v.len()).sum::<usize>().min(4096);

    let mut ranked: Vec<(&str, f32, usize, usize)> = match fusion {
        MultiQueryFusion::Rrf => {
            let mut acc: HashMap<&str, (f32, usize, usize)> = HashMap::with_capacity(cap);
            for (qi, hits) in sub_hits.iter().enumerate() {
                let w = resolve_sub_weight(weights, qi);
                if w <= 0.0 || hits.is_empty() {
                    continue;
                }
                for (rank, hit) in hits.iter().enumerate() {
                    let s = w / (eff_rrf_k + (rank + 1) as f32);
                    acc.entry(hit.id.as_str())
                        .and_modify(|e| {
                            e.0 += s;
                            if (rank, qi) < (e.1, e.2) {
                                e.1 = rank;
                                e.2 = qi;
                            }
                        })
                        .or_insert((s, rank, qi));
                }
            }
            acc.into_iter()
                .map(|(id, (s, r, q))| (id, s, r, q))
                .collect()
        }
        MultiQueryFusion::CombMnz => {
            let mut acc: HashMap<&str, (f32, u32, usize, usize)> = HashMap::with_capacity(cap);
            for (qi, hits) in sub_hits.iter().enumerate() {
                let w = resolve_sub_weight(weights, qi);
                if w <= 0.0 || hits.is_empty() {
                    continue;
                }
                let s_max = hits[0].score;
                let s_min = hits.last().map(|h| h.score).unwrap_or(0.0);
                let span = s_max - s_min;
                for (rank, hit) in hits.iter().enumerate() {
                    let norm = if span > 1e-6 {
                        ((hit.score - s_min) / span).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let v = w * norm;
                    acc.entry(hit.id.as_str())
                        .and_modify(|e| {
                            e.0 += v;
                            e.1 += 1;
                            if (rank, qi) < (e.2, e.3) {
                                e.2 = rank;
                                e.3 = qi;
                            }
                        })
                        .or_insert((v, 1, rank, qi));
                }
            }
            acc.into_iter()
                .map(|(id, (sum_v, cnt, r, q))| (id, sum_v * (cnt as f32), r, q))
                .collect()
        }
        MultiQueryFusion::Calibrated => {
            let mut acc: HashMap<&str, (f32, f32, u32, usize, usize)> =
                HashMap::with_capacity(cap);
            let rrf_num = eff_rrf_k + 1.0;
            for (qi, hits) in sub_hits.iter().enumerate() {
                let w = resolve_sub_weight(weights, qi);
                if w <= 0.0 || hits.is_empty() {
                    continue;
                }
                let stat_n = hits.len().min(100);
                let inv_n = 1.0f32 / (stat_n as f32);
                let mu = hits[..stat_n].iter().map(|h| h.score).sum::<f32>() * inv_n;
                let var = hits[..stat_n]
                    .iter()
                    .map(|h| {
                        let d = h.score - mu;
                        d * d
                    })
                    .sum::<f32>()
                    * inv_n;
                let sd = if var > 1e-12 { var.sqrt() } else { 1.0 };
                let s_max = hits[0].score;
                let s_min = hits[stat_n - 1].score;
                let s_span = s_max - s_min;
                for (rank, hit) in hits.iter().enumerate() {
                    let rrf = rrf_num / (eff_rrf_k + (rank + 1) as f32);
                    let mm = if s_span > 1e-6 {
                        ((hit.score - s_min) / s_span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let z_pos = ((hit.score - mu) / sd).max(0.0);
                    let z_norm = (1.20 * z_pos) / (z_pos + HYBRID_Z_SCALE);
                    let v = w * (0.70 * rrf + 0.20 * mm + 0.10 * z_norm);
                    acc.entry(hit.id.as_str())
                        .and_modify(|e| {
                            e.0 += v;
                            if v > e.1 {
                                e.1 = v;
                            }
                            e.2 += 1;
                            if (rank, qi) < (e.3, e.4) {
                                e.3 = rank;
                                e.4 = qi;
                            }
                        })
                        .or_insert((v, v, 1, rank, qi));
                }
            }
            acc.into_iter()
                .map(|(id, (sum_v, max_v, cnt, r, q))| {
                    let sc = sum_v * (1.0 + 0.10 * (cnt as f32).ln()) + 0.15 * max_v;
                    (id, sc, r, q)
                })
                .collect()
        }
    };

    let cmp = |a: &(&str, f32, usize, usize), b: &(&str, f32, usize, usize)| -> Ordering {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.0.cmp(b.0))
    };
    if ranked.len() > k {
        ranked.select_nth_unstable_by(k, cmp);
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(cmp);
    ranked
        .into_iter()
        .map(|(id, score, _, _)| Hit {
            id: id.to_owned(),
            score,
        })
        .collect()
}

/// Strategy for fusing a quantized dense IVF (`ExtRaBitQ3`) hit list with lexical/hybrid hits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseFusionMode {
    /// Fixed-weight Reciprocal Rank Fusion:
    /// `1 / (rrf_k + r_lex + 1) + dense_weight / (rrf_k + r_dense + 1)`.
    Rrf,
    /// Margin-gated RRF: modulates `dense_weight` by `clamp((cos_top1 - cos_rank20) / 0.06, 0.5, 1.5)`
    /// so peaked dense queries receive stronger weight and flat dense queries stay conservative.
    MarginGatedRrf,
    /// Calibrated rank + min-max + saturating z-score + consensus fusion (`fuse_multi_query_hits`).
    Calibrated,
}

/// Options controlling quantized dense IVF (`dense_ivf.bin`) fusion with single-query or
/// batched multi-query search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseFusionOptions {
    pub mode: DenseFusionMode,
    /// Base weight of the dense IVF leg relative to the lexical/hybrid leg (`1.0`).
    pub dense_weight: f32,
    /// RRF denominator constant (default `20.0`).
    pub rrf_k: f32,
    /// Optional IVF `nprobe` override (`None` = auto `choose_dense_nprobe`).
    pub nprobe: Option<usize>,
    /// Candidate pool depth fetched from both lexical and dense legs before fusion
    /// (`0` = auto `(k * 2).max(100)`).
    pub cand_k: usize,
    /// If true, strong structural needle queries (`query_needle_strength >= HYBRID_NEEDLE_GATE_MIN`)
    /// skip dense fusion and return lexical/hybrid results directly to protect exact-needle recall.
    pub needle_gate: bool,
}

impl Default for DenseFusionOptions {
    fn default() -> Self {
        Self {
            mode: DenseFusionMode::MarginGatedRrf,
            dense_weight: 0.50,
            rrf_k: HYBRID_RRF_K,
            nprobe: None,
            cand_k: 0,
            needle_gate: true,
        }
    }
}

impl DenseFusionOptions {
    #[inline]
    pub(crate) fn effective_cand_k(&self, k: usize) -> usize {
        if self.cand_k > 0 {
            self.cand_k
        } else {
            (k * 2).max(100)
        }
    }
}

/// Fuse a lexical/hybrid hit list with a quantized dense IVF (`ExtRaBitQ3`) hit list.
pub fn fuse_lexical_and_dense_hits(
    lex_hits: &[Hit],
    dense_hits: &[Hit],
    opts: &DenseFusionOptions,
    k: usize,
) -> Vec<Hit> {
    if k == 0 {
        return Vec::new();
    }
    if dense_hits.is_empty() || opts.dense_weight <= 0.0 || !opts.dense_weight.is_finite() {
        return lex_hits.iter().take(k).cloned().collect();
    }
    if lex_hits.is_empty() {
        return dense_hits.iter().take(k).cloned().collect();
    }
    let eff_rrf_k = opts.rrf_k.max(1.0);
    match opts.mode {
        DenseFusionMode::Rrf => {
            rrf_fuse_weighted(lex_hits, 1.0, dense_hits, opts.dense_weight, eff_rrf_k, k)
        }
        DenseFusionMode::MarginGatedRrf => {
            let ref_idx = 19usize.min(dense_hits.len() - 1);
            let margin = (dense_hits[0].score - dense_hits[ref_idx].score).max(0.0);
            let mult = (margin / 0.06).clamp(0.5, 1.5);
            rrf_fuse_weighted(
                lex_hits,
                1.0,
                dense_hits,
                opts.dense_weight * mult,
                eff_rrf_k,
                k,
            )
        }
        DenseFusionMode::Calibrated => {
            let lists = [lex_hits.to_vec(), dense_hits.to_vec()];
            let weights = [1.0, opts.dense_weight];
            fuse_multi_query_hits(&lists, &weights, MultiQueryFusion::Calibrated, eff_rrf_k, k)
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

struct LoadedVectorsRaw {
    vecs: VectorsData,
    /// Prefix sums of chunk counts per local doc (`len = num_docs + 1`).
    /// When `doc_chunk_indices` is empty (the standard monotonic-`doc_id` layout written by
    /// `tsp ingest`), `doc_offsets[d]..doc_offsets[d + 1]` directly indexes `vecs`.
    doc_offsets: Vec<u32>,
    /// Optional CSR chunk-index indirection populated only if `vecs.vec_doc_ids` is non-monotonic.
    doc_chunk_indices: Vec<u32>,
    /// When `true` (all monotonic shards), each doc's full 8-chunk groups
    /// (`start .. start + ((end - start) & !7)`) in `vecs.vectors_i4` are transposed in-place
    /// from `[8][VEC_DIM/2]` to `[VEC_DIM/2][8]` (`T8`) so Stage-2 NEON loads all 8 chunks of a
    /// doc at dim `i` in one 64-bit `vld1_u8` instruction and 1 cache line instead of 8.
    is_t8: bool,
}

impl LoadedVectorsRaw {
    #[inline]
    fn copy_chunk(&self, vi: usize, dst: &mut [u8; VEC_DIM / 2]) {
        const S: usize = VEC_DIM / 2;
        if self.is_t8 {
            let di = self.vecs.vec_doc_ids[vi] as usize;
            if di + 1 < self.doc_offsets.len() {
                let start = self.doc_offsets[di] as usize;
                let end = self.doc_offsets[di + 1] as usize;
                let full8_end = start + ((end.saturating_sub(start)) & !7);
                if vi >= start && vi < full8_end {
                    let rel = vi - start;
                    let blk_base = (start + (rel & !7)) * S;
                    let lane = rel & 7;
                    let src = &self.vecs.vectors_i4[blk_base..blk_base + 8 * S];
                    for i in 0..S {
                        dst[i] = src[i * 8 + lane];
                    }
                    return;
                }
            }
        }
        let base = vi * S;
        dst.copy_from_slice(&self.vecs.vectors_i4[base..base + S]);
    }
}

/// Transpose an 8-chunk block (`[8][VEC_DIM/2]` = 8 KiB) in-place into `[VEC_DIM/2][8]` (`T8`).
#[inline]
fn transpose_8x1024_inplace(blk: &mut [u8], tmp: &mut [u8; 8 * (VEC_DIM / 2)]) {
    const S: usize = VEC_DIM / 2;
    debug_assert_eq!(blk.len(), 8 * S);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let sp = blk.as_ptr();
        let dp = tmp.as_mut_ptr();
        let mut col = 0usize;
        while col < S {
            let r0 = vld1_u8(sp.add(col));
            let r1 = vld1_u8(sp.add(S + col));
            let r2 = vld1_u8(sp.add(2 * S + col));
            let r3 = vld1_u8(sp.add(3 * S + col));
            let r4 = vld1_u8(sp.add(4 * S + col));
            let r5 = vld1_u8(sp.add(5 * S + col));
            let r6 = vld1_u8(sp.add(6 * S + col));
            let r7 = vld1_u8(sp.add(7 * S + col));

            let a0 = vzip_u8(r0, r1);
            let a1 = vzip_u8(r2, r3);
            let a2 = vzip_u8(r4, r5);
            let a3 = vzip_u8(r6, r7);

            let b0 = vzip_u16(vreinterpret_u16_u8(a0.0), vreinterpret_u16_u8(a1.0));
            let b1 = vzip_u16(vreinterpret_u16_u8(a2.0), vreinterpret_u16_u8(a3.0));
            let b2 = vzip_u16(vreinterpret_u16_u8(a0.1), vreinterpret_u16_u8(a1.1));
            let b3 = vzip_u16(vreinterpret_u16_u8(a2.1), vreinterpret_u16_u8(a3.1));

            let c01 = vzip_u32(vreinterpret_u32_u16(b0.0), vreinterpret_u32_u16(b1.0));
            let c23 = vzip_u32(vreinterpret_u32_u16(b0.1), vreinterpret_u32_u16(b1.1));
            let c45 = vzip_u32(vreinterpret_u32_u16(b2.0), vreinterpret_u32_u16(b3.0));
            let c67 = vzip_u32(vreinterpret_u32_u16(b2.1), vreinterpret_u32_u16(b3.1));

            let out = dp.add(col * 8);
            vst1_u8(out, vreinterpret_u8_u32(c01.0));
            vst1_u8(out.add(8), vreinterpret_u8_u32(c01.1));
            vst1_u8(out.add(16), vreinterpret_u8_u32(c23.0));
            vst1_u8(out.add(24), vreinterpret_u8_u32(c23.1));
            vst1_u8(out.add(32), vreinterpret_u8_u32(c45.0));
            vst1_u8(out.add(40), vreinterpret_u8_u32(c45.1));
            vst1_u8(out.add(48), vreinterpret_u8_u32(c67.0));
            vst1_u8(out.add(56), vreinterpret_u8_u32(c67.1));
            col += 8;
        }
        std::ptr::copy_nonoverlapping(dp, blk.as_mut_ptr(), 8 * S);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for c in 0..8 {
            let row = &blk[c * S..(c + 1) * S];
            for i in 0..S {
                tmp[i * 8 + c] = row[i];
            }
        }
        blk.copy_from_slice(tmp);
    }
}

struct WarmNorms {
    avg_dl: f32,
    avg_user_dl: f32,
    avg_key_dl: f32,
    avg_passage_dl: f32,
    inv_dl_norm: Vec<f32>,
    inv_udl_norm: Vec<f32>,
    inv_kdl_norm: Vec<f32>,
    passage_offsets: Vec<u32>,
    inv_plen_norm: Vec<f32>,
}

struct LoadedSemVecs {
    sv: SemVectorsData,
    doc_offsets: Vec<u32>,
}

pub(crate) struct ResolvedTombstones {
    pub(crate) raw: TombstoneSet,
    bits: Vec<u64>,
    pub(crate) matched_docs: usize,
}

impl ResolvedTombstones {
    fn new(raw: TombstoneSet, num_docs: usize, doc_id_map: &HashMap<String, usize>) -> Self {
        let words = num_docs.div_ceil(64);
        let mut bits = vec![0u64; words];
        let mut matched_docs = 0usize;
        let mut mark = |di: usize| {
            if di < num_docs {
                let w = di >> 6;
                let m = 1u64 << (di & 63);
                if (bits[w] & m) == 0 {
                    bits[w] |= m;
                    matched_docs += 1;
                }
            }
        };
        for &di in raw.doc_indices() {
            mark(di as usize);
        }
        for id in raw.doc_ids() {
            if let Some(&di) = doc_id_map.get(id.as_str()) {
                mark(di);
            }
        }
        Self {
            raw,
            bits,
            matched_docs,
        }
    }

    #[inline]
    pub(crate) fn contains_idx(&self, doc_idx: u32) -> bool {
        let di = doc_idx as usize;
        let w = di >> 6;
        w < self.bits.len() && ((self.bits[w] >> (di & 63)) & 1) != 0
    }

    #[inline]
    pub(crate) fn contains_id(&self, id: &str, doc_id_map: &HashMap<String, usize>) -> bool {
        if self.raw.contains_id(id) {
            return true;
        }
        doc_id_map
            .get(id)
            .is_some_and(|&di| self.contains_idx(di as u32))
    }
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
    vectors_raw: OnceLock<LoadedVectorsRaw>,
    vec_bits_pn: OnceLock<Vec<[u64; 2]>>,
    docs_idx: OnceLock<DocsIndex>,
    doc_id_index: OnceLock<HashMap<String, usize>>,
    warm_norms: OnceLock<WarmNorms>,
    assoc: OnceLock<Option<AssocModel>>,
    sem_vecs: OnceLock<Option<LoadedSemVecs>>,
    passages: OnceLock<Option<PassageIndex>>,
    boilerplate: OnceLock<Option<BoilerplateTable>>,
    dense_ivf: OnceLock<Option<DenseIvfIndex>>,
    repos: OnceLock<Option<RepoIndex>>,
    tombstones_loaded: AtomicBool,
    has_tombstones: AtomicBool,
    tombstones: RwLock<Option<Arc<ResolvedTombstones>>>,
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
            vectors_raw: OnceLock::new(),
            vec_bits_pn: OnceLock::new(),
            docs_idx: OnceLock::new(),
            doc_id_index: OnceLock::new(),
            warm_norms: OnceLock::new(),
            assoc: OnceLock::new(),
            sem_vecs: OnceLock::new(),
            passages: OnceLock::new(),
            boilerplate: OnceLock::new(),
            dense_ivf: OnceLock::new(),
            repos: OnceLock::new(),
            tombstones_loaded: AtomicBool::new(false),
            has_tombstones: AtomicBool::new(false),
            tombstones: RwLock::new(None),
        }
    }

    pub(crate) fn ensure_tombstones(&self) -> Result<Option<Arc<ResolvedTombstones>>> {
        if self.tombstones_loaded.load(AtomicOrdering::Acquire) {
            if !self.has_tombstones.load(AtomicOrdering::Relaxed) {
                return Ok(None);
            }
            let g = self.tombstones.read().unwrap_or_else(|e| e.into_inner());
            return Ok(g.clone());
        }
        let mut g = self.tombstones.write().unwrap_or_else(|e| e.into_inner());
        if self.tombstones_loaded.load(AtomicOrdering::Relaxed) {
            return Ok(g.clone());
        }
        let loaded = if !self.blob.prefer_sharded_probe() && self.blob.blob_len(TOMBSTONES_FILE)? > 0
        {
            let bytes = self.blob.read_all(TOMBSTONES_FILE)?;
            let raw = decode_tombstones(&bytes)?;
            if raw.is_empty() {
                None
            } else {
                Some(Arc::new(ResolvedTombstones::new(
                    raw,
                    self.meta.num_docs as usize,
                    self.doc_id_map(),
                )))
            }
        } else {
            None
        };
        self.has_tombstones
            .store(loaded.is_some(), AtomicOrdering::Relaxed);
        *g = loaded.clone();
        self.tombstones_loaded
            .store(true, AtomicOrdering::Release);
        Ok(loaded)
    }

    /// Return a copy of the active shard tombstone set, if any.
    pub fn tombstones(&self) -> Result<Option<TombstoneSet>> {
        Ok(self.ensure_tombstones()?.map(|ts| ts.raw.clone()))
    }

    pub(crate) fn ensure_repos(&self) -> Result<Option<&RepoIndex>> {
        if let Some(opt) = self.repos.get() {
            return Ok(opt.as_ref());
        }
        let _guard = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(opt) = self.repos.get() {
            return Ok(opt.as_ref());
        }
        let loaded = if self.blob.blob_len(REPOS_FILE)? > 0 {
            let bytes = self.blob.read_all(REPOS_FILE)?;
            Some(decode_repos(&bytes)?)
        } else {
            None
        };
        let _ = self.repos.set(loaded);
        Ok(self.repos.get().and_then(|o| o.as_ref()))
    }

    /// Return the repository name recorded for local `doc_idx`, if `repos.bin` is present.
    pub fn doc_repo(&self, doc_idx: u32) -> Result<Option<&str>> {
        Ok(self
            .ensure_repos()?
            .and_then(|ri| ri.repo_at(doc_idx))
            .filter(|s| !s.is_empty()))
    }

    /// Return the repository name recorded for `id`, if `repos.bin` is present.
    pub fn doc_repo_by_id(&self, id: &str) -> Result<Option<&str>> {
        let Some(&idx) = self.doc_id_map().get(id) else {
            return Ok(None);
        };
        self.doc_repo(idx as u32)
    }

    /// Return `true` if any document in this shard matches `repo_filter`.
    pub fn has_repo_match(&self, repo_filter: &str) -> Result<bool> {
        let f = repo_filter.trim();
        if f.is_empty() {
            return Ok(true);
        }
        Ok(self
            .ensure_repos()?
            .is_some_and(|ri| ri.any_matches(f)))
    }

    /// Return all document IDs stored in this shard (in local doc-index order).
    pub fn doc_ids(&self) -> &[String] {
        &self.meta.doc_ids
    }

    /// Sum `(raw_bytes, compressed_bytes)` across all chunk blocks in `docs.idx`.
    pub fn raw_doc_bytes(&self) -> Result<(u64, u64)> {
        let idx = self.ensure_docs_idx()?;
        let mut raw = 0u64;
        let mut comp = 0u64;
        for blk in &idx.blocks {
            raw = raw.saturating_add(blk.raw_len as u64);
            comp = comp.saturating_add(blk.comp_len as u64);
        }
        Ok((raw, comp))
    }

    /// Replace the in-memory tombstone set for this open store handle immediately.
    pub fn set_tombstones(&self, set: TombstoneSet) {
        let mut g = self.tombstones.write().unwrap_or_else(|e| e.into_inner());
        let resolved = if set.is_empty() {
            None
        } else {
            Some(Arc::new(ResolvedTombstones::new(
                set,
                self.meta.num_docs as usize,
                self.doc_id_map(),
            )))
        };
        self.has_tombstones
            .store(resolved.is_some(), AtomicOrdering::Relaxed);
        *g = resolved;
        self.tombstones_loaded
            .store(true, AtomicOrdering::Release);
    }

    /// Reload `tombstones.bin` from the underlying [`Blob`], returning the number of matched local docs.
    pub fn reload_tombstones(&self) -> Result<usize> {
        let mut g = self.tombstones.write().unwrap_or_else(|e| e.into_inner());
        let loaded = if self.blob.blob_len(TOMBSTONES_FILE)? > 0 {
            let bytes = self.blob.read_all(TOMBSTONES_FILE)?;
            let raw = decode_tombstones(&bytes)?;
            if raw.is_empty() {
                None
            } else {
                Some(Arc::new(ResolvedTombstones::new(
                    raw,
                    self.meta.num_docs as usize,
                    self.doc_id_map(),
                )))
            }
        } else {
            None
        };
        let count = loaded.as_ref().map(|t| t.matched_docs).unwrap_or(0);
        self.has_tombstones
            .store(loaded.is_some(), AtomicOrdering::Relaxed);
        *g = loaded;
        self.tombstones_loaded
            .store(true, AtomicOrdering::Release);
        Ok(count)
    }

    /// Count of local documents hidden by active tombstones.
    pub fn tombstone_count(&self) -> Result<usize> {
        Ok(self.ensure_tombstones()?.map_or(0, |t| t.matched_docs))
    }

    pub(crate) fn is_doc_idx_tombstoned(&self, doc_idx: u32) -> Result<bool> {
        Ok(self
            .ensure_tombstones()?
            .is_some_and(|t| t.contains_idx(doc_idx)))
    }

    pub(crate) fn is_doc_id_tombstoned(&self, id: &str) -> Result<bool> {
        Ok(self
            .ensure_tombstones()?
            .is_some_and(|t| t.contains_id(id, self.doc_id_map())))
    }

    pub(crate) fn raw_get_steps_by_idx(&self, doc_idx: usize) -> Result<Vec<String>> {
        let docs_idx = self.ensure_docs_idx()?;
        reconstruct_doc_steps_prefixed(&self.blob, DOCS_FILE, docs_idx, doc_idx)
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
        self.dict.get().is_some()
            && self.vectors_raw.get().is_some()
            && self.vec_bits_pn.get().is_some()
    }

    pub(crate) fn is_raw_vec_loaded(&self) -> bool {
        self.vectors_raw.get().is_some()
    }

    pub(crate) fn ensure_kw_loaded(&self) -> Result<()> {
        let _ = self.ensure_dict()?;
        let _ = self.ensure_postings()?;
        Ok(())
    }

    pub(crate) fn ensure_vec_loaded(&self) -> Result<()> {
        let _ = self.ensure_dict()?;
        let _ = self.ensure_vectors_with_bitplanes()?;
        Ok(())
    }

    pub(crate) fn ensure_raw_vec_loaded(&self) -> Result<()> {
        let _ = self.ensure_raw_vectors()?;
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

    pub(crate) fn ensure_boilerplate(&self) -> Result<Option<&BoilerplateTable>> {
        if let Some(b) = self.boilerplate.get() {
            return Ok(b.as_ref());
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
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

    pub(crate) fn ensure_sem_vecs(&self) -> Result<Option<&SemVectorsData>> {
        Ok(self.ensure_loaded_sem_vecs()?.map(|l| &l.sv))
    }

    /// Lazily load `dense_ivf.bin` if present in the store.
    pub fn ensure_dense_ivf(&self) -> Result<Option<&DenseIvfIndex>> {
        if let Some(d) = self.dense_ivf.get() {
            return Ok(d.as_ref());
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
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

    /// Warm quantized dense IVF search using a precomputed L2-normalized query vector.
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
        if k == 0 || self.meta.num_docs == 0 {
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
        let ts = self.ensure_tombstones()?;
        let fetch_k = if let Some(ref ts) = ts {
            (k + ts.matched_docs).min(self.meta.num_docs as usize)
        } else {
            k
        };
        let top = search_dense_ivf_clusters(
            &idx.header,
            &idx.rotor,
            self.meta.num_docs as usize,
            &refs,
            qvec,
            fetch_k,
            crate::ivf::DEFAULT_FASTSCAN_TOP_M,
        )?;
        Ok(top
            .into_iter()
            .filter(|(di, _)| ts.as_ref().is_none_or(|t| !t.contains_idx(*di)))
            .filter_map(|(di, score)| {
                self.meta.doc_ids.get(di as usize).map(|id| Hit {
                    id: id.clone(),
                    score,
                })
            })
            .take(k)
            .collect())
    }

    /// Warm lexical + quantized dense IVF hybrid search (RRF, k=20, equal weights).
    pub fn search_dense_hybrid(
        &self,
        query_text: &str,
        qvec: &[f32],
        k: usize,
    ) -> Result<Vec<Hit>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let fetch_k = k.max(60);
        let kw_hits = self.search_kw(query_text, fetch_k)?;
        let dense_hits = self.search_dense(qvec, fetch_k)?;
        if dense_hits.is_empty() {
            let mut kh = kw_hits;
            kh.truncate(k);
            return Ok(kh);
        }
        if kw_hits.is_empty() {
            let mut dh = dense_hits;
            dh.truncate(k);
            return Ok(dh);
        }
        Ok(rrf_fuse_weighted(&kw_hits, 1.0, &dense_hits, 1.0, 20.0, k))
    }

    /// Warm single-query search (`Mode::Keyword`, `Mode::Vector`, or `Mode::Hybrid`) fused with
    /// quantized dense IVF (`dense_ivf.bin`, `ExtRaBitQ3`) using [`DenseFusionOptions`].
    ///
    /// Falls back cleanly to `self.search(query)` when `dense_ivf.bin` is absent or when
    /// `dense_opts.needle_gate` detects a strong structural needle query.
    pub fn search_hybrid_with_dense(
        &self,
        query: &Query,
        qvec: &[f32],
        dense_opts: &DenseFusionOptions,
    ) -> Result<Vec<Hit>> {
        if query.k == 0 || self.meta.num_docs == 0 {
            return Ok(Vec::new());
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
            // Pre-warm lazy caches before rayon::join so Store::load_guard is never contended.
            self.ensure_kw_loaded()?;
            if matches!(query.mode, Mode::Vector | Mode::Hybrid) {
                self.ensure_vec_loaded()?;
                let _ = self.ensure_assoc()?;
                let _ = self.ensure_sem_vecs()?;
                let _ = self.ensure_passages()?;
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

    /// Warm batched multi-query search fused with quantized dense IVF (`dense_ivf.bin`, `ExtRaBitQ3`).
    ///
    /// Runs batched multi-query lexical/hybrid retrieval and `ExtRaBitQ3` dense IVF search in
    /// parallel when `parallel` is enabled. Falls back cleanly to `self.search_multi_query` when
    /// `qvec` is `None`, `dense_ivf.bin` is absent, or `dense_opts.needle_gate` triggers.
    pub fn search_multi_query_with_dense(
        &self,
        queries: &[&str],
        opts: &MultiQueryOptions,
        qvec: Option<&[f32]>,
        dense_opts: &DenseFusionOptions,
    ) -> Result<Vec<Hit>> {
        if queries.is_empty() || opts.k == 0 || self.meta.num_docs == 0 {
            return Ok(Vec::new());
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
            // Pre-warm lazy caches before rayon::join so Store::load_guard is never contended.
            self.ensure_kw_loaded()?;
            if matches!(opts.mode, Mode::Vector | Mode::Hybrid) {
                self.ensure_vec_loaded()?;
                let _ = self.ensure_assoc()?;
                let _ = self.ensure_sem_vecs()?;
                let _ = self.ensure_passages()?;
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

    pub(crate) fn is_passages_loaded(&self) -> bool {
        self.passages.get().is_some()
    }

    pub(crate) fn ensure_passages(&self) -> Result<Option<&PassageIndex>> {
        if let Some(p) = self.passages.get() {
            return Ok(p.as_ref());
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = self.passages.get() {
            return Ok(p.as_ref());
        }
        let loaded = match self.blob.read_all(PASSAGES_FILE) {
            Ok(bytes) => Some(decode_passage_index(&bytes)?),
            Err(Error::NotFound(_)) => None,
            Err(e) => return Err(e),
        };
        let _ = self.passages.set(loaded);
        Ok(self.passages.get().and_then(|o| o.as_ref()))
    }


    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_passage_votes_and_bigrams_with_weights(
        &self,
        term_weights: &[(u64, f32)],
        bigram_weights: &[(u8, u8, u32, f32)],
        global_avg_group_len: f32,
        global_avg_doc_groups: f32,
        k: usize,
        bg_k: usize,
    ) -> Result<(Vec<Hit>, Vec<Hit>)> {
        let Some(pidx) = self.ensure_passages()? else {
            return Ok((Vec::new(), Vec::new()));
        };
        Ok(score_passage_votes_and_bigrams(
            &self.meta,
            pidx,
            term_weights,
            bigram_weights,
            global_avg_group_len,
            global_avg_doc_groups,
            k,
            bg_k,
        ))
    }

    fn search_passage_votes_and_bigrams(&self, q: &str, k: usize, bg_k: usize) -> Result<(Vec<Hit>, Vec<Hit>)> {
        let Some(pidx) = self.ensure_passages()? else {
            return Ok((Vec::new(), Vec::new()));
        };
        if (k == 0 && bg_k == 0) || self.meta.num_docs == 0 || pidx.num_groups == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let q_fps = extract_query_fps(q);
        if q_fps.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut dfs = Vec::with_capacity(q_fps.len());
        let mut gdfs = Vec::with_capacity(q_fps.len());
        let mut omitted = Vec::with_capacity(q_fps.len());
        for &fp in &q_fps {
            let (d, g, om) = pidx.term_doc_and_group_df(fp);
            dfs.push(d);
            gdfs.push(g);
            omitted.push(om);
        }
        let term_weights = compute_passage_term_weights_with_groups(
            &q_fps,
            &dfs,
            &gdfs,
            &omitted,
            self.meta.num_docs,
            pidx.num_groups as u64,
        );
        if term_weights.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let bg_weights = if bg_k > 0 && pidx.has_bigrams() {
            let q_bgs = extract_query_bigrams(q, &term_weights, pidx.bg_buckets);
            let bg_dfs: Vec<u32> = q_bgs.iter().map(|&(_, _, bk)| pidx.bg_bucket_df(bk)).collect();
            compute_bigram_weights(&q_bgs, &bg_dfs, self.meta.num_docs)
        } else {
            Vec::new()
        };
        let avg_dg = (pidx.num_groups as f32 / pidx.num_docs.max(1) as f32).max(1.0);
        Ok(score_passage_votes_and_bigrams(
            &self.meta,
            pidx,
            &term_weights,
            &bg_weights,
            pidx.avg_group_len,
            avg_dg,
            k,
            bg_k,
        ))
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
        Ok(&self.ensure_raw_vectors()?.vecs.trigram_idf)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_kw_and_pass_with_weights(
        &self,
        term_weights: &[(&str, f32)],
        global_avg_dl: f32,
        global_avg_user_dl: f32,
        global_avg_key_dl: f32,
        global_avg_passage_dl: f32,
        kw_k: usize,
        pass_k: usize,
    ) -> Result<(Vec<Hit>, Vec<Hit>)> {
        if (kw_k == 0 && pass_k == 0) || self.meta.num_docs == 0 || term_weights.is_empty() {
            return Ok((Vec::new(), Vec::new()));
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
            return Ok((Vec::new(), Vec::new()));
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
        let eff_avg_pass_dl = if global_avg_passage_dl > 0.0 {
            global_avg_passage_dl
        } else {
            self.meta.avg_passage_dl
        };
        let norms = self.ensure_warm_norms(
            global_avg_dl,
            eff_avg_user_dl,
            eff_avg_key_dl,
            eff_avg_pass_dl,
        );
        let kw_hits = if kw_k == 0 {
            Vec::new()
        } else if norms.avg_dl.to_bits() == global_avg_dl.to_bits()
            && norms.avg_user_dl.to_bits() == eff_avg_user_dl.to_bits()
            && norms.avg_key_dl.to_bits() == eff_avg_key_dl.to_bits()
        {
            score_bm25_postings_with_norms(
                &self.meta,
                &norms.inv_dl_norm,
                &norms.inv_udl_norm,
                &norms.inv_kdl_norm,
                &term_postings,
                kw_k,
            )
        } else {
            score_bm25_postings_with_avg_dl(
                &self.meta,
                global_avg_dl,
                eff_avg_user_dl,
                eff_avg_key_dl,
                &term_postings,
                kw_k,
            )
        };
        let pass_hits = if pass_k == 0 || !self.meta.has_passage_field {
            Vec::new()
        } else if norms.avg_passage_dl.to_bits() == eff_avg_pass_dl.to_bits() {
            score_passage_maxp_with_norms(
                &self.meta,
                &norms.passage_offsets,
                &norms.inv_plen_norm,
                &term_postings,
                pass_k,
            )
        } else {
            score_passage_maxp_with_avg_dl(&self.meta, eff_avg_pass_dl, &term_postings, pass_k)
        };
        Ok((kw_hits, pass_hits))
    }

    fn ensure_warm_norms(
        &self,
        avg_dl: f32,
        avg_user_dl: f32,
        avg_key_dl: f32,
        avg_passage_dl: f32,
    ) -> &WarmNorms {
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
            let (passage_offsets, inv_plen_norm) = if self.meta.has_passage_field
                && self.meta.passage_counts.len() >= self.meta.num_docs as usize
            {
                let n = self.meta.num_docs as usize;
                let mut offsets = Vec::with_capacity(n + 1);
                let mut acc = 0u32;
                offsets.push(0);
                for &c in &self.meta.passage_counts[..n] {
                    acc = acc.saturating_add(c as u32);
                    offsets.push(acc);
                }
                let p_base = 1.0 - PASS_BM25_B;
                let inv_avg_p = PASS_BM25_B / avg_passage_dl.max(1e-6);
                let inv_p: Vec<f32> = self
                    .meta
                    .passage_lens_q
                    .iter()
                    .map(|&q| {
                        let plen = (q as f32) * (q as f32);
                        1.0f32 / (p_base + plen * inv_avg_p)
                    })
                    .collect();
                (offsets, inv_p)
            } else {
                (Vec::new(), Vec::new())
            };
            WarmNorms {
                avg_dl,
                avg_user_dl,
                avg_key_dl,
                avg_passage_dl,
                inv_dl_norm,
                inv_udl_norm,
                inv_kdl_norm,
                passage_offsets,
                inv_plen_norm,
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_passage_votes_and_bigrams_multi_with_weights(
        &self,
        sub_term_weights: &[Vec<(u64, f32)>],
        sub_bigram_weights: &[Vec<(u8, u8, u32, f32)>],
        global_avg_group_len: f32,
        global_avg_doc_groups: f32,
        k: usize,
        bg_k: usize,
    ) -> Result<Vec<(Vec<Hit>, Vec<Hit>)>> {
        let Some(pidx) = self.ensure_passages()? else {
            return Ok(vec![(Vec::new(), Vec::new()); sub_term_weights.len()]);
        };
        Ok(score_passage_votes_and_bigrams_multi(
            &self.meta,
            pidx,
            sub_term_weights,
            sub_bigram_weights,
            global_avg_group_len,
            global_avg_doc_groups,
            k,
            bg_k,
        ))
    }

    pub(crate) fn search_sem_vec_multi_with_qs(
        &self,
        qs: &[Option<(Vec<i8>, f32)>],
        k: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        let Some(loaded) = self.ensure_loaded_sem_vecs()? else {
            return Ok(vec![Vec::new(); qs.len()]);
        };
        Ok(score_sem_vecs_multi(&self.meta, &loaded.sv, qs, k))
    }

    pub(crate) fn search_sem_vec_candidates_multi_with_qs(
        &self,
        sub_cand_ids: &[Vec<&str>],
        qs: &[Option<(Vec<i8>, f32)>],
        k: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        let n_q = qs.len();
        let Some(loaded) = self.ensure_loaded_sem_vecs()? else {
            return Ok(vec![Vec::new(); n_q]);
        };
        if loaded.doc_offsets.len() != self.meta.num_docs as usize + 1 {
            return Ok(score_sem_vecs_multi(&self.meta, &loaded.sv, qs, k));
        }
        let id_map = self.doc_id_map();
        let mut sub_cands: Vec<Vec<u32>> = Vec::with_capacity(n_q);
        for ids in sub_cand_ids {
            let mut cands: Vec<u32> = Vec::with_capacity(ids.len().min(self.meta.num_docs as usize));
            for &id in ids {
                if let Some(&di) = id_map.get(id) {
                    cands.push(di as u32);
                }
            }
            cands.sort_unstable();
            cands.dedup();
            sub_cands.push(cands);
        }
        Ok(score_sem_vecs_candidates_multi(
            &self.meta,
            &loaded.sv,
            &loaded.doc_offsets,
            &sub_cands,
            qs,
            k,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_kw_multi_with_weights(
        &self,
        num_queries: usize,
        unique_terms: &[(&str, Vec<(usize, f32)>)],
        global_avg_dl: f32,
        global_avg_user_dl: f32,
        global_avg_key_dl: f32,
        kw_k: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        if num_queries == 0 || kw_k == 0 || self.meta.num_docs == 0 || unique_terms.is_empty() {
            return Ok(vec![Vec::new(); num_queries]);
        }
        let loaded_dict = self.ensure_dict()?;
        let postings = self.ensure_postings()?;
        let mut resolved: Vec<(u32, &[u8], &[(usize, f32)])> =
            Vec::with_capacity(unique_terms.len());
        for (term, subs) in unique_terms {
            if subs.is_empty() {
                continue;
            }
            if let Some(entry) = loaded_dict.dict.get(*term) {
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
                    resolved.push((entry.df, bytes, subs.as_slice()));
                }
            }
        }
        if resolved.is_empty() {
            return Ok(vec![Vec::new(); num_queries]);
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
        let norms = self.ensure_warm_norms(
            global_avg_dl,
            eff_avg_user_dl,
            eff_avg_key_dl,
            self.meta.avg_passage_dl,
        );
        Ok(score_bm25_postings_multi_with_norms(
            &self.meta,
            &norms.inv_dl_norm,
            &norms.inv_udl_norm,
            &norms.inv_kdl_norm,
            num_queries,
            &resolved,
            kw_k,
        ))
    }

    pub(crate) fn coarse_vec_candidates_multi(
        &self,
        q_words_list: &[Vec<QueryWordMask>],
        top_m: usize,
    ) -> Result<Vec<Vec<(u32, i32)>>> {
        let (raw, bits_pn) = self.ensure_vectors_with_bitplanes()?;
        Ok(coarse_bitplane_scan_multi(&raw.vecs, bits_pn, q_words_list, top_m))
    }

    pub(crate) fn coarse_vec_candidates(
        &self,
        q_words: &[QueryWordMask],
        top_m: usize,
    ) -> Result<Vec<(u32, i32)>> {
        let (raw, bits_pn) = self.ensure_vectors_with_bitplanes()?;
        Ok(coarse_bitplane_scan(&raw.vecs, bits_pn, q_words, top_m))
    }

    pub(crate) fn rescore_vec_chunk(
        &self,
        vi: u32,
        q_lo: &[i8; VEC_DIM / 2],
        q_hi: &[i8; VEC_DIM / 2],
    ) -> Result<(u32, f32)> {
        let raw = self.ensure_raw_vectors()?;
        let vi_u = vi as usize;
        let mut tmp = [0u8; VEC_DIM / 2];
        raw.copy_chunk(vi_u, &mut tmp);
        let cos = (dot_q8_d4(q_lo, q_hi, &tmp) as f32) * raw.vecs.scales[vi_u];
        Ok((raw.vecs.vec_doc_ids[vi_u], cos))
    }

    /// Collect raw 4-bit chunk vector references for a batch of `(cand_idx, local_doc_id)` pairs
    /// belonging to this shard so Stage-2 scoring can run full cross-shard 16-chunk SIMD batches
    /// even when candidate docs are spread across 142 shards at 1.14M traces.
    /// Returns `true` when chunk indices in this shard are strictly monotonic with `local_doc_id`
    /// (`doc_chunk_indices.is_empty()`), so `chunk_idx` equals `(shard_idx, vi)` tie-break order.
    /// Collect compact per-doc `T8` 8-chunk transposed blocks (plus any `<8` tail chunks)
    /// for a monotonic shard. Returns `Ok(true)` if the shard uses `T8`, or `Ok(false)` if
    /// legacy non-monotonic fallback (`collect_doc_vec_chunks`) is needed.
    pub(crate) fn collect_doc_vec_t8(
        &self,
        gdocs: &[u32],
        doc_base: u32,
        cand_idx_base: u16,
        out: &mut Vec<VecT8Entry>,
    ) -> Result<bool> {
        if gdocs.is_empty() {
            return Ok(true);
        }
        let raw = self.ensure_raw_vectors()?;
        if !raw.is_t8 {
            return Ok(false);
        }
        const S: usize = VEC_DIM / 2;
        let doc_offsets = &raw.doc_offsets;
        let vecs_i4 = &raw.vecs.vectors_i4;
        let scales = &raw.vecs.scales;
        let max_vi = (vecs_i4.len() / S).min(scales.len());
        let base_ptr = vecs_i4.as_ptr();
        let scale_base = scales.as_ptr();
        out.reserve(gdocs.len());
        for (k, &gdoc) in gdocs.iter().enumerate() {
            let di = gdoc.saturating_sub(doc_base) as usize;
            if di + 1 >= doc_offsets.len() {
                continue;
            }
            let start = doc_offsets[di] as usize;
            let end = (doc_offsets[di + 1] as usize).min(max_vi);
            if start >= end {
                continue;
            }
            let cnt = end - start;
            let cand_idx = cand_idx_base + (k as u16);
            let full8 = cnt / 8;
            let rem = cnt & 7;
            for g in 0..full8 {
                let vi = start + g * 8;
                out.push(VecT8Entry {
                    ptr: unsafe { base_ptr.add(vi * S) },
                    scales: unsafe { scale_base.add(vi) },
                    cand_idx,
                    count: 8,
                });
            }
            if rem > 0 {
                let vi = start + full8 * 8;
                out.push(VecT8Entry {
                    ptr: unsafe { base_ptr.add(vi * S) },
                    scales: unsafe { scale_base.add(vi) },
                    cand_idx,
                    count: rem as u8,
                });
            }
        }
        Ok(true)
    }

    pub(crate) fn collect_doc_vec_chunks(
        &self,
        gdocs: &[u32],
        doc_base: u32,
        cand_idx_base: u16,
        out: &mut VecChunkBatch,
    ) -> Result<bool> {
        if gdocs.is_empty() {
            return Ok(true);
        }
        let raw = self.ensure_raw_vectors()?;
        let stride = VEC_DIM / 2;
        let doc_offsets = &raw.doc_offsets;
        let vecs_i4 = &raw.vecs.vectors_i4;
        let scales = &raw.vecs.scales;
        let max_vi = (vecs_i4.len() / stride).min(scales.len());
        let base_ptr = vecs_i4.as_ptr();

        if raw.doc_chunk_indices.is_empty() {
            let mut total_cnt = 0usize;
            for &gdoc in gdocs {
                let di = gdoc.saturating_sub(doc_base) as usize;
                if di + 1 < doc_offsets.len() {
                    let start = doc_offsets[di] as usize;
                    let end = (doc_offsets[di + 1] as usize).min(max_vi);
                    total_cnt += end.saturating_sub(start);
                }
            }
            if total_cnt == 0 {
                return Ok(true);
            }
            out.ptrs.reserve(total_cnt);
            out.scales.reserve(total_cnt);
            out.cand_idxs.reserve(total_cnt);
            let mut len = out.ptrs.len();
            let p_dst = out.ptrs.as_mut_ptr();
            let s_dst = out.scales.as_mut_ptr();
            let c_dst = out.cand_idxs.as_mut_ptr();
            let s_src = scales.as_ptr();
            for (k, &gdoc) in gdocs.iter().enumerate() {
                let di = gdoc.saturating_sub(doc_base) as usize;
                if di + 1 >= doc_offsets.len() {
                    continue;
                }
                let start = doc_offsets[di] as usize;
                let end = (doc_offsets[di + 1] as usize).min(max_vi);
                if start >= end {
                    continue;
                }
                let cnt = end - start;
                let cand_idx = cand_idx_base + (k as u16);
                unsafe {
                    std::ptr::copy_nonoverlapping(s_src.add(start), s_dst.add(len), cnt);
                    let mut p = base_ptr.add(start * stride);
                    for j in 0..cnt {
                        p_dst.add(len + j).write(p);
                        c_dst.add(len + j).write(cand_idx);
                        p = p.add(stride);
                    }
                }
                len += cnt;
            }
            unsafe {
                out.ptrs.set_len(len);
                out.scales.set_len(len);
                out.cand_idxs.set_len(len);
            }
            Ok(true)
        } else {
            let indices = &raw.doc_chunk_indices;
            for (k, &gdoc) in gdocs.iter().enumerate() {
                let di = gdoc.saturating_sub(doc_base) as usize;
                if di + 1 >= doc_offsets.len() {
                    continue;
                }
                let start = doc_offsets[di] as usize;
                let end = doc_offsets[di + 1] as usize;
                let cand_idx = cand_idx_base + (k as u16);
                for &vi_u32 in &indices[start..end] {
                    let vi = vi_u32 as usize;
                    if vi < max_vi {
                        let ptr = unsafe { base_ptr.add(vi * stride) };
                        out.ptrs.push(ptr);
                        out.scales.push(scales[vi]);
                        out.cand_idxs.push(cand_idx);
                    }
                }
            }
            Ok(false)
        }
    }

    /// Cold helper used only when a shard has non-monotonic `vec_doc_ids` (`!doc_chunk_indices.is_empty()`),
    /// recording exact `(shard_idx, vi)` pairs matching `collect_doc_vec_chunks` emission order.
    #[cold]
    pub(crate) fn collect_doc_vec_tie_ids(
        &self,
        shard_idx: u32,
        gdocs: &[u32],
        doc_base: u32,
        out: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        let raw = self.ensure_raw_vectors()?;
        let stride = VEC_DIM / 2;
        let doc_offsets = &raw.doc_offsets;
        let max_vi = (raw.vecs.vectors_i4.len() / stride).min(raw.vecs.scales.len());
        if raw.doc_chunk_indices.is_empty() {
            for &gdoc in gdocs {
                let di = gdoc.saturating_sub(doc_base) as usize;
                if di + 1 >= doc_offsets.len() {
                    continue;
                }
                let start = doc_offsets[di] as usize;
                let end = (doc_offsets[di + 1] as usize).min(max_vi);
                for vi in start..end {
                    out.push((shard_idx, vi as u32));
                }
            }
        } else {
            let indices = &raw.doc_chunk_indices;
            for &gdoc in gdocs {
                let di = gdoc.saturating_sub(doc_base) as usize;
                if di + 1 >= doc_offsets.len() {
                    continue;
                }
                let start = doc_offsets[di] as usize;
                let end = doc_offsets[di + 1] as usize;
                for &vi_u32 in &indices[start..end] {
                    if (vi_u32 as usize) < max_vi {
                        out.push((shard_idx, vi_u32));
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn cosine_top_k_with_qvec(&self, qvec: &[i8; VEC_DIM], k: usize) -> Result<Vec<Hit>> {
        let raw = self.ensure_raw_vectors()?;
        Ok(cosine_top_k_raw(&self.meta, raw, qvec, k))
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

    fn ensure_raw_vectors(&self) -> Result<&LoadedVectorsRaw> {
        if let Some(v) = self.vectors_raw.get() {
            return Ok(v);
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = self.vectors_raw.get() {
            return Ok(v);
        }
        let vec_bytes = self.blob.read_all(VECTORS_FILE)?;
        let mut vecs = decode_vectors(&vec_bytes)?;
        if vecs.dim as usize != VEC_DIM {
            return Err(Error::Format("vectors.bin dimensions mismatch".into()));
        }
        let (doc_offsets, doc_chunk_indices) =
            build_vec_doc_offsets(self.meta.num_docs as usize, &vecs.vec_doc_ids);
        let is_t8 = doc_chunk_indices.is_empty();
        if is_t8 {
            const S: usize = VEC_DIM / 2;
            let max_vi = (vecs.vectors_i4.len() / S).min(vecs.scales.len());
            let mut tmp = [0u8; 8 * S];
            for di in 0..self.meta.num_docs as usize {
                let start = doc_offsets[di] as usize;
                let end = (doc_offsets[di + 1] as usize).min(max_vi);
                let full8 = end.saturating_sub(start) / 8;
                for g in 0..full8 {
                    let b_start = (start + g * 8) * S;
                    transpose_8x1024_inplace(&mut vecs.vectors_i4[b_start..b_start + 8 * S], &mut tmp);
                }
            }
        }
        let _ = self.vectors_raw.set(LoadedVectorsRaw {
            vecs,
            doc_offsets,
            doc_chunk_indices,
            is_t8,
        });
        Ok(self.vectors_raw.get().expect("raw vectors initialized"))
    }

    fn ensure_vectors_with_bitplanes(&self) -> Result<(&LoadedVectorsRaw, &[[u64; 2]])> {
        let raw = self.ensure_raw_vectors()?;
        if let Some(bp) = self.vec_bits_pn.get() {
            return Ok((raw, bp.as_slice()));
        }
        let _g = self.load_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bp) = self.vec_bits_pn.get() {
            return Ok((raw, bp.as_slice()));
        }
        let bits_pn = build_interleaved_bitplanes_raw(raw);
        let _ = self.vec_bits_pn.set(bits_pn);
        Ok((
            raw,
            self.vec_bits_pn.get().expect("bitplanes initialized").as_slice(),
        ))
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
        if let Some(ts) = self.ensure_tombstones()? {
            return self.search_with_tombstones(query, &ts);
        }
        self.search_unfiltered(query)
    }

    /// Execute a warm search filtered by exact or prefix `repo_filter` (zero overhead when unused).
    pub fn search_with_repo(&self, query: &Query, repo_filter: &str) -> Result<Vec<Hit>> {
        let filter = repo_filter.trim();
        if filter.is_empty() {
            return self.search(query);
        }
        let num_docs = self.meta.num_docs as usize;
        if query.k == 0 || num_docs == 0 {
            return Ok(Vec::new());
        }
        let Some(repo_idx) = self.ensure_repos()? else {
            return Ok(Vec::new());
        };
        if !repo_idx.any_matches(filter) {
            return Ok(Vec::new());
        }
        let ts = self.ensure_tombstones()?;
        let id_map = self.doc_id_map();
        let keep = |id: &str| -> bool {
            if let Some(ref t) = ts {
                if t.contains_id(id, id_map) {
                    return false;
                }
            }
            id_map
                .get(id)
                .is_some_and(|&di| repo_idx.doc_matches(di as u32, filter))
        };
        let mut want = (query.k.saturating_mul(16)).max(64).min(num_docs);
        loop {
            let mut hits = self.search_unfiltered(&Query::new(&query.text, query.mode, want))?;
            let raw_len = hits.len();
            hits.retain(|h| keep(&h.id));
            if hits.len() >= query.k
                || want >= num_docs
                || (query.mode != Mode::Hybrid && raw_len < want)
            {
                hits.truncate(query.k);
                return Ok(hits);
            }
            want = want.saturating_mul(4).min(num_docs);
        }
    }

    fn search_with_tombstones(
        &self,
        query: &Query,
        ts: &ResolvedTombstones,
    ) -> Result<Vec<Hit>> {
        let num_docs = self.meta.num_docs as usize;
        if query.k == 0 || num_docs == 0 || ts.matched_docs >= num_docs {
            return Ok(Vec::new());
        }
        let id_map = self.doc_id_map();
        match query.mode {
            Mode::Keyword | Mode::Vector => {
                let mut want = (query.k + ts.matched_docs.min(query.k.max(16) * 4)).min(num_docs);
                loop {
                    let mut hits = match query.mode {
                        Mode::Keyword => self.search_kw(&query.text, want)?,
                        Mode::Vector => self.search_vec(&query.text, want)?,
                        Mode::Hybrid => unreachable!(),
                    };
                    hits.retain(|h| !ts.contains_id(&h.id, id_map));
                    if hits.len() >= query.k || want >= num_docs {
                        hits.truncate(query.k);
                        return Ok(hits);
                    }
                    want = (want.saturating_mul(4)).min(num_docs);
                }
            }
            Mode::Hybrid => {
                let extra = ts.matched_docs.min(num_docs);
                let cand_k = ((query.k + extra.min(500)) * 10)
                    .max(500)
                    .min(num_docs.max(500));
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
                let (mut kw_hits, mut pass_hits, mut bg_hits) =
                    if self.ensure_passages()?.is_some() {
                        let kh = self.search_kw(&query.text, fetch_k)?;
                        let (ph, bh) =
                            self.search_passage_votes_and_bigrams(&query.text, fetch_k, cand_k)?;
                        (kh, ph, bh)
                    } else {
                        let (kh, ph) = self.search_kw_and_pass(&query.text, fetch_k, fetch_k)?;
                        (kh, ph, Vec::new())
                    };
                let mut hash_hits = self.search_hash_vec_only(&query.text, fetch_k)?;
                kw_hits.retain(|h| !ts.contains_id(&h.id, id_map));
                pass_hits.retain(|h| !ts.contains_id(&h.id, id_map));
                bg_hits.retain(|h| !ts.contains_id(&h.id, id_map));
                hash_hits.retain(|h| !ts.contains_id(&h.id, id_map));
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
                    self.search_sem_vec_for_query(&query.text, Some(&cand_ids), cand_k)?
                } else {
                    self.search_sem_vec_for_query(&query.text, None, cand_k)?
                };
                sem_hits.retain(|h| !ts.contains_id(&h.id, id_map));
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
                fused.retain(|h| !ts.contains_id(&h.id, id_map));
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
                let (mut kw_hits, mut pass_hits, mut bg_hits) = if self.ensure_passages()?.is_some() {
                    let kh = self.search_kw(&query.text, fetch_k)?;
                    let (ph, bh) = self.search_passage_votes_and_bigrams(&query.text, fetch_k, cand_k)?;
                    (kh, ph, bh)
                } else {
                    let (kh, ph) = self.search_kw_and_pass(&query.text, fetch_k, fetch_k)?;
                    (kh, ph, Vec::new())
                };
                let mut hash_hits = self.search_hash_vec_only(&query.text, fetch_k)?;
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
                    self.search_sem_vec_for_query(&query.text, Some(&cand_ids), cand_k)?
                } else {
                    self.search_sem_vec_for_query(&query.text, None, cand_k)?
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

    /// Execute a warm batched multi-query search sharing posting, passage, hash-vector, and
    /// semantic-vector scans across sub-queries.
    pub fn search_multi_query(
        &self,
        queries: &[&str],
        opts: &MultiQueryOptions,
    ) -> Result<Vec<Hit>> {
        if let Some(ts) = self.ensure_tombstones()? {
            let num_docs = self.meta.num_docs as usize;
            if queries.is_empty() || opts.k == 0 || ts.matched_docs >= num_docs {
                return Ok(Vec::new());
            }
            let extra = ts.matched_docs.min(num_docs);
            let mut widened = opts.clone();
            widened.k = (opts.k + extra).min(num_docs);
            widened.sub_k = (opts.effective_sub_k() + extra).min(num_docs);
            let mut hits = self.search_multi_query_unfiltered(queries, &widened)?;
            let id_map = self.doc_id_map();
            hits.retain(|h| !ts.contains_id(&h.id, id_map));
            hits.truncate(opts.k);
            return Ok(hits);
        }
        self.search_multi_query_unfiltered(queries, opts)
    }

    fn search_multi_query_unfiltered(
        &self,
        queries: &[&str],
        opts: &MultiQueryOptions,
    ) -> Result<Vec<Hit>> {
        if queries.is_empty() || opts.k == 0 {
            return Ok(Vec::new());
        }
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
                let has_sem = self.ensure_assoc()?.is_some() && self.ensure_sem_vecs()?.is_some();
                let cand_k = if has_sem { sub_k.max(60) } else { sub_k };
                #[cfg(feature = "parallel")]
                let (hash_all, sem_all) = if has_sem {
                    // Pre-warm lazy caches before rayon::join so load_guard is never contended across Rayon.
                    self.ensure_vec_loaded()?;
                    let (hr, sr) = rayon::join(
                        || self.search_hash_vec_multi(queries, cand_k),
                        || self.search_sem_vec_multi_for_queries(queries, None, cand_k),
                    );
                    (hr?, sr?)
                } else {
                    (self.search_hash_vec_multi(queries, cand_k)?, vec![Vec::new(); n_q])
                };
                #[cfg(not(feature = "parallel"))]
                let (hash_all, sem_all) = {
                    let h = self.search_hash_vec_multi(queries, cand_k)?;
                    let s = if has_sem {
                        self.search_sem_vec_multi_for_queries(queries, None, cand_k)?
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
                let has_passages = self.ensure_passages()?.is_some();
                #[cfg(feature = "parallel")]
                if has_passages {
                    // Pre-warm all lazy OnceLock caches before rayon::join so Store::load_guard
                    // is never acquired inside parallel work-stealing tasks.
                    self.ensure_kw_loaded()?;
                    self.ensure_vec_loaded()?;
                    let _ = self.ensure_assoc()?;
                    let _ = self.ensure_sem_vecs()?;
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
                                || self.search_sem_vec_multi_for_queries(queries, None, cand_k),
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
                    let sa = self.search_sem_vec_multi_for_queries(queries, Some(&sub_cands), cand_k)?;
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
                        self.search_sem_vec_multi_for_queries(queries, Some(&sub_cands), cand_k)?
                    } else {
                        self.search_sem_vec_multi_for_queries(queries, None, cand_k)?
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
                        self.search_sem_vec_multi_for_queries(queries, Some(&sub_cands), cand_k)?
                    } else {
                        self.search_sem_vec_multi_for_queries(queries, None, cand_k)?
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

    fn search_kw_multi(&self, queries: &[&str], k: usize) -> Result<Vec<Vec<Hit>>> {
        let n_q = queries.len();
        if n_q == 0 || k == 0 || self.meta.num_docs == 0 {
            return Ok(vec![Vec::new(); n_q]);
        }
        let loaded_dict = self.ensure_dict()?;
        let max_common_df = ((self.meta.num_docs as u64) * 85 / 100) as u32;
        let mut term_subs: BTreeMap<String, Vec<(usize, f32)>> = BTreeMap::new();
        for (qi, &q) in queries.iter().enumerate() {
            let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
            tokenize(q, |tok| {
                *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
            });
            let mut raw: Vec<(u32, String, f32)> = Vec::with_capacity(qtf_map.len());
            let mut non_common = 0usize;
            for (term, qtf) in qtf_map {
                if let Some(entry) = loaded_dict.dict.get(&term) {
                    let qtf_f = qtf as f32;
                    let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
                    let w = idf(self.meta.num_docs, entry.df) * qw;
                    if entry.df <= max_common_df {
                        non_common += 1;
                    }
                    raw.push((entry.df, term, w));
                }
            }
            let skip_common = non_common >= 2;
            for (df, term, w) in raw {
                if !skip_common || df <= max_common_df {
                    term_subs.entry(term).or_default().push((qi, w));
                }
            }
        }
        if term_subs.is_empty() {
            return Ok(vec![Vec::new(); n_q]);
        }
        let unique_terms: Vec<(&str, Vec<(usize, f32)>)> = term_subs
            .iter()
            .map(|(t, subs)| (t.as_str(), subs.clone()))
            .collect();
        self.search_kw_multi_with_weights(
            n_q,
            &unique_terms,
            self.meta.avg_dl,
            self.meta.avg_user_dl,
            self.meta.avg_key_dl,
            k,
        )
    }

    fn search_passage_votes_and_bigrams_multi(
        &self,
        queries: &[&str],
        k: usize,
        bg_k: usize,
    ) -> Result<Vec<(Vec<Hit>, Vec<Hit>)>> {
        let n_q = queries.len();
        let Some(pidx) = self.ensure_passages()? else {
            return Ok(vec![(Vec::new(), Vec::new()); n_q]);
        };
        if (k == 0 && bg_k == 0) || self.meta.num_docs == 0 || pidx.num_groups == 0 {
            return Ok(vec![(Vec::new(), Vec::new()); n_q]);
        }
        let mut sub_tw: Vec<Vec<(u64, f32)>> = Vec::with_capacity(n_q);
        let mut sub_bw: Vec<Vec<(u8, u8, u32, f32)>> = Vec::with_capacity(n_q);
        for &q in queries {
            let q_fps = extract_query_fps(q);
            if q_fps.is_empty() {
                sub_tw.push(Vec::new());
                sub_bw.push(Vec::new());
                continue;
            }
            let mut dfs = Vec::with_capacity(q_fps.len());
            let mut gdfs = Vec::with_capacity(q_fps.len());
            let mut omitted = Vec::with_capacity(q_fps.len());
            for &fp in &q_fps {
                let (d, g, om) = pidx.term_doc_and_group_df(fp);
                dfs.push(d);
                gdfs.push(g);
                omitted.push(om);
            }
            let tw = compute_passage_term_weights_with_groups(
                &q_fps,
                &dfs,
                &gdfs,
                &omitted,
                self.meta.num_docs,
                pidx.num_groups as u64,
            );
            let bw = if !tw.is_empty() && bg_k > 0 && pidx.has_bigrams() {
                let q_bgs = extract_query_bigrams(q, &tw, pidx.bg_buckets);
                let bg_dfs: Vec<u32> = q_bgs.iter().map(|&(_, _, bk)| pidx.bg_bucket_df(bk)).collect();
                compute_bigram_weights(&q_bgs, &bg_dfs, self.meta.num_docs)
            } else {
                Vec::new()
            };
            sub_tw.push(tw);
            sub_bw.push(bw);
        }
        let avg_dg = (pidx.num_groups as f32 / pidx.num_docs.max(1) as f32).max(1.0);
        Ok(score_passage_votes_and_bigrams_multi(
            &self.meta,
            pidx,
            &sub_tw,
            &sub_bw,
            pidx.avg_group_len,
            avg_dg,
            k,
            bg_k,
        ))
    }

    fn search_hash_vec_multi(&self, queries: &[&str], cand_k: usize) -> Result<Vec<Vec<Hit>>> {
        let loaded_dict = self.ensure_dict()?;
        let (raw, bits_pn) = self.ensure_vectors_with_bitplanes()?;
        let qvecs: Vec<Option<[i8; VEC_DIM]>> = queries
            .iter()
            .map(|&q| {
                embed_query(q, self.meta.num_docs, &raw.vecs.trigram_idf, |t| {
                    loaded_dict.dict.get(t).map(|e| e.df).unwrap_or(0)
                })
            })
            .collect();
        Ok(search_vec_multi_with_qvecs_raw(
            &self.meta, raw, bits_pn, &qvecs, cand_k,
        ))
    }

    fn search_sem_vec_multi_for_queries(
        &self,
        queries: &[&str],
        sub_cand_ids: Option<&[Vec<&str>]>,
        cand_k: usize,
    ) -> Result<Vec<Vec<Hit>>> {
        let n_q = queries.len();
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
            let mut qs: Vec<Option<(Vec<i8>, f32)>> = Vec::with_capacity(n_q);
            for &q in queries {
                qs.push(embed_sem_query(q, assoc, pc1, self.meta.num_docs)?);
            }
            return match sub_cand_ids {
                Some(cands) => self.search_sem_vec_candidates_multi_with_qs(cands, &qs, cand_k),
                None => self.search_sem_vec_multi_with_qs(&qs, cand_k),
            };
        }
        Ok(vec![Vec::new(); n_q])
    }

    fn search_kw(&self, q: &str, k: usize) -> Result<Vec<Hit>> {
        let (kw, _) = self.search_kw_and_pass(q, k, 0)?;
        Ok(kw)
    }

    fn search_kw_and_pass(&self, q: &str, kw_k: usize, pass_k: usize) -> Result<(Vec<Hit>, Vec<Hit>)> {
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
            self.meta.avg_passage_dl,
        );
        let kw_hits = if kw_k == 0 {
            Vec::new()
        } else {
            score_bm25_postings_with_norms(
                &self.meta,
                &norms.inv_dl_norm,
                &norms.inv_udl_norm,
                &norms.inv_kdl_norm,
                &term_postings,
                kw_k,
            )
        };
        let pass_hits = if pass_k == 0 || !self.meta.has_passage_field {
            Vec::new()
        } else {
            score_passage_maxp_with_norms(
                &self.meta,
                &norms.passage_offsets,
                &norms.inv_plen_norm,
                &term_postings,
                pass_k,
            )
        };
        Ok((kw_hits, pass_hits))
    }

    fn search_hash_vec_only(&self, q: &str, cand_k: usize) -> Result<Vec<Hit>> {
        let loaded_dict = self.ensure_dict()?;
        let (raw, bits_pn) = self.ensure_vectors_with_bitplanes()?;
        if let Some(qvec) = embed_query(q, self.meta.num_docs, &raw.vecs.trigram_idf, |t| {
            loaded_dict.dict.get(t).map(|e| e.df).unwrap_or(0)
        }) {
            Ok(search_vec_with_qvec_raw(
                &self.meta,
                raw,
                bits_pn,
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
        if self.is_doc_idx_tombstoned(doc_idx as u32)? {
            return Ok(None);
        }
        let docs_idx = self.ensure_docs_idx()?;
        reconstruct_doc(&self.blob, docs_idx, doc_idx).map(Some)
    }

    /// Losslessly retrieve the original individual step texts of a trace by document ID.
    pub fn get_steps(&self, id: &str) -> Result<Option<Vec<String>>> {
        let Some(&doc_idx) = self.doc_id_map().get(id) else {
            return Ok(None);
        };
        if self.is_doc_idx_tombstoned(doc_idx as u32)? {
            return Ok(None);
        }
        let docs_idx = self.ensure_docs_idx()?;
        reconstruct_doc_steps_prefixed(&self.blob, DOCS_FILE, docs_idx, doc_idx).map(Some)
    }

    pub(crate) fn doc_group_meta(&self, id: &str) -> Result<Option<&[u8]>> {
        let Some(&doc_idx) = self.doc_id_map().get(id) else {
            return Ok(None);
        };
        let Some(pidx) = self.ensure_passages()? else {
            return Ok(None);
        };
        if doc_idx + 1 >= pidx.doc_group_starts.len() {
            return Ok(None);
        }
        let lo = pidx.doc_group_starts[doc_idx] as usize;
        let hi = pidx.doc_group_starts[doc_idx + 1] as usize;
        Ok(pidx.group_meta.get(lo..hi))
    }

    pub(crate) fn localize_passages_for_ids(
        &self,
        doc_ids: &[&str],
        term_weights: &[(u64, f32)],
        global_avg_gl: f32,
        q_sem: Option<(&[i8], f32)>,
    ) -> Result<HashMap<String, Vec<LocalPassageCand>>> {
        let Some(pidx) = self.ensure_passages()? else {
            return Ok(HashMap::new());
        };
        let id_map = self.doc_id_map();
        let mut target_docs: Vec<u32> = Vec::with_capacity(doc_ids.len());
        for &id in doc_ids {
            if let Some(&di) = id_map.get(id) {
                target_docs.push(di as u32);
            }
        }
        if target_docs.is_empty() {
            return Ok(HashMap::new());
        }
        let loaded_sem = self.ensure_loaded_sem_vecs()?;
        let (sv_opt, off_opt) = match loaded_sem {
            Some(l) if !l.doc_offsets.is_empty() => (Some(&l.sv), Some(l.doc_offsets.as_slice())),
            _ => (None, None),
        };
        let by_di = localize_shard_passages(
            pidx,
            term_weights,
            global_avg_gl,
            sv_opt,
            off_opt,
            q_sem,
            &target_docs,
        );
        let mut out = HashMap::with_capacity(by_di.len());
        for (di, cands) in by_di {
            if let Some(id) = self.meta.doc_ids.get(di as usize) {
                out.insert(id.clone(), cands);
            }
        }
        Ok(out)
    }

    /// Read-only hierarchical passage retrieval over unmodified `Mode::Hybrid` session hits.
    /// Does not modify session ranking, store layout, or cold read round trips.
    pub fn search_passages(&self, q: &str, k: usize) -> Result<Vec<PassageHit>> {
        if k == 0 || self.meta.num_docs == 0 {
            return Ok(Vec::new());
        }
        if self.ensure_passages()?.is_none() {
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
        if k == 0 || self.meta.num_docs == 0 || fused.is_empty() {
            return Ok(Vec::new());
        }
        let Some(pidx) = self.ensure_passages()? else {
            return Ok(Vec::new());
        };
        let q_fps = extract_query_fps(q);
        if q_fps.is_empty() {
            return Ok(Vec::new());
        }
        let mut dfs = Vec::with_capacity(q_fps.len());
        let mut gdfs = Vec::with_capacity(q_fps.len());
        let mut omitted = Vec::with_capacity(q_fps.len());
        for &fp in &q_fps {
            let (d, g, om) = pidx.term_doc_and_group_df(fp);
            dfs.push(d);
            gdfs.push(g);
            omitted.push(om);
        }
        let tw = compute_passage_term_weights_with_groups(
            &q_fps,
            &dfs,
            &gdfs,
            &omitted,
            self.meta.num_docs,
            pidx.num_groups as u64,
        );
        if tw.is_empty() {
            return Ok(Vec::new());
        }
        let q_sem_owned = if let (Some(assoc), Some(sv)) = (self.ensure_assoc()?, self.ensure_sem_vecs()?) {
            let pc1 = if assoc.has_nonzero_pc1() {
                &assoc.pc1
            } else {
                &sv.pc1
            };
            embed_sem_query(q, assoc, pc1, self.meta.num_docs)?
        } else {
            None
        };
        let q_sem_ref = q_sem_owned.as_ref().map(|(v, sc)| (v.as_slice(), *sc));
        let ids: Vec<&str> = fused.iter().take(100).map(|h| h.id.as_str()).collect();
        let doc_cands = self.localize_passages_for_ids(&ids, &tw, pidx.avg_group_len, q_sem_ref)?;
        Ok(rank_hierarchical_passages(fused, &doc_cands, k))
    }

    /// Resolve a [`PassageHit`] into verbatim stored step texts with inclusive step offsets.
    pub fn resolve_passage_citation(&self, hit: &PassageHit) -> Result<Option<PassageCitation>> {
        let Some(all_steps) = self.get_steps(&hit.doc_id)? else {
            return Ok(None);
        };
        let Some(gmeta) = self.doc_group_meta(&hit.doc_id)? else {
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
        Ok(Some(PassageCitation {
            doc_id: hit.doc_id.clone(),
            start_group: hit.start_group,
            end_group: hit.end_group,
            step_start: lo as u32,
            step_end: hi as u32,
            num_steps: all_steps.len() as u32,
            steps,
        }))
    }

    /// Return metadata and per-blob byte counts for this store.
    pub fn stats(&self) -> Result<StoreStats> {
        let docs_idx = self.ensure_docs_idx()?;
        let loaded_vecs = self.ensure_raw_vectors()?;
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
        for opt_name in [
            SEM_VECS_FILE,
            ASSOC_FILE,
            PASSAGES_FILE,
            DENSE_IVF_FILE,
            TOMBSTONES_FILE,
            REPOS_FILE,
        ] {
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

pub(crate) fn reconstruct_doc_steps_prefixed<B: Blob>(
    blob: &B,
    docs_blob_name: &str,
    docs_idx: &DocsIndex,
    doc_idx: usize,
) -> Result<Vec<String>> {
    let runs = docs_idx
        .doc_runs
        .get(doc_idx)
        .ok_or_else(|| Error::Format("docs.idx out of bounds".into()))?;
    if runs.is_empty() {
        return Ok(Vec::new());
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

    let mut steps: Vec<String> = Vec::with_capacity(chunk_ids.len());
    for cid in chunk_ids {
        let bi = docs_idx
            .blocks
            .partition_point(|b| b.first_chunk_id <= cid)
            - 1;
        let local_idx = (cid - docs_idx.blocks[bi].first_chunk_id) as usize;
        let chunk_bytes = decoded
            .get(&bi)
            .and_then(|v| v.get(local_idx))
            .ok_or_else(|| Error::Format("missing chunk in block".into()))?;
        steps.push(String::from_utf8(chunk_bytes.clone()).map_err(|e| Error::Format(e.to_string()))?);
    }
    Ok(steps)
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
    if !blob.prefer_sharded_probe() && blob.blob_len(TOMBSTONES_FILE)? > 0 {
        let ts = decode_tombstones(&blob.read_all(TOMBSTONES_FILE)?)?;
        if ts.is_tombstoned(Some(doc_idx as u32), id) {
            return Ok(None);
        }
    }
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

fn score_bm25_postings_multi_with_norms(
    meta: &StoreMeta,
    inv_dl_norm: &[f32],
    inv_udl_norm: &[f32],
    inv_kdl_norm: &[f32],
    num_queries: usize,
    resolved: &[(u32, &[u8], &[(usize, f32)])],
    k: usize,
) -> Vec<Vec<Hit>> {
    let mut results = vec![Vec::new(); num_queries];
    let n = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(inv_dl_norm.len());
    if num_queries == 0 || k == 0 || n == 0 || resolved.is_empty() {
        return results;
    }
    let use_user = meta.has_user_field && inv_udl_norm.len() >= n;
    let use_key = meta.has_key_field && inv_kdl_norm.len() >= n;
    let need_term_nb = use_user || use_key;
    let inv_dl = &inv_dl_norm[..n];

    let mut scores: Vec<f32> = vec![0.0; num_queries * n];
    let mut touched: Vec<Vec<u32>> = (0..num_queries).map(|_| Vec::new()).collect();
    let mut term_nb: Vec<f32> = if need_term_nb { vec![0.0; n] } else { Vec::new() };
    let mut term_unit: Vec<f32> = vec![0.0; n];
    let mut term_touched: Vec<u32> = Vec::new();

    for &(df, bytes, subs) in resolved {
        if subs.len() == 1 {
            let (qi, term_idf) = subs[0];
            let idf_k1p1 = term_idf * (BM25_K1 + 1.0);
            let q_scores = &mut scores[qi * n..(qi + 1) * n];
            let q_touched = &mut touched[qi];
            if need_term_nb {
                let tail = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = (tf_u32 as f32) * inv_dl[doc_idx];
                    term_nb[doc_idx] = nb;
                    let contrib = idf_k1p1 * nb / (nb + BM25_K1);
                    if q_scores[doc_idx] == 0.0 && contrib > 0.0 {
                        q_touched.push(doc_u32);
                    }
                    q_scores[doc_idx] += contrib;
                    term_touched.push(doc_u32);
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
                        if q_scores[doc_idx] == 0.0 && delta > 0.0 {
                            q_touched.push(doc_u32);
                        }
                        q_scores[doc_idx] += delta;
                    })
                } else {
                    for_each_user_posting(tail, |_, _| {})
                };
                if use_key {
                    let inv_kdl = &inv_kdl_norm[..n];
                    let _ = for_each_key_posting(ktail, |doc_u32, ktf_u32| {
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
                        if q_scores[doc_idx] == 0.0 && delta > 0.0 {
                            q_touched.push(doc_u32);
                        }
                        q_scores[doc_idx] += delta;
                    });
                }
                for di in term_touched.drain(..) {
                    term_nb[di as usize] = 0.0;
                }
            } else {
                let _ = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = (tf_u32 as f32) * inv_dl[doc_idx];
                    let contrib = idf_k1p1 * nb / (nb + BM25_K1);
                    if q_scores[doc_idx] == 0.0 && contrib > 0.0 {
                        q_touched.push(doc_u32);
                    }
                    q_scores[doc_idx] += contrib;
                });
            }
        } else {
            // Shared term across >= 2 sub-queries: decode posting + user + key streams ONCE
            // into term_unit[doc_idx], then scatter scaled values to each sub-query.
            if need_term_nb {
                let tail = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = (tf_u32 as f32) * inv_dl[doc_idx];
                    term_nb[doc_idx] = nb;
                    term_unit[doc_idx] = nb / (nb + BM25_K1);
                    term_touched.push(doc_u32);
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
                        let new_u = (p * d2 + (USER_FIELD_BONUS * nu) * d1) / (d1 * d2);
                        let old_u = nb / (nb + BM25_K1);
                        term_unit[doc_idx] += new_u - old_u;
                    })
                } else {
                    for_each_user_posting(tail, |_, _| {})
                };
                if use_key {
                    let inv_kdl = &inv_kdl_norm[..n];
                    let _ = for_each_key_posting(ktail, |doc_u32, ktf_u32| {
                        let doc_idx = doc_u32 as usize;
                        if doc_idx >= n {
                            return;
                        }
                        let p_old = term_nb[doc_idx];
                        let nk = (ktf_u32 as f32) * inv_kdl[doc_idx];
                        let p_new = p_old + BM25F_KEY_WEIGHT * nk;
                        let delta_u = p_new / (p_new + BM25_K1) - p_old / (p_old + BM25_K1)
                            + KEY_FIELD_BONUS * nk / (nk + BM25_K1);
                        term_unit[doc_idx] += delta_u;
                    });
                }
            } else {
                let _ = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                    let doc_idx = doc_u32 as usize;
                    if doc_idx >= n {
                        return;
                    }
                    let nb = (tf_u32 as f32) * inv_dl[doc_idx];
                    term_unit[doc_idx] = nb / (nb + BM25_K1);
                    term_touched.push(doc_u32);
                });
            }
            for &(qi, term_idf) in subs {
                let idf_k1p1 = term_idf * (BM25_K1 + 1.0);
                let q_scores = &mut scores[qi * n..(qi + 1) * n];
                let q_touched = &mut touched[qi];
                for &doc_u32 in &term_touched {
                    let doc_idx = doc_u32 as usize;
                    let contrib = idf_k1p1 * term_unit[doc_idx];
                    if contrib > 0.0 {
                        if q_scores[doc_idx] == 0.0 {
                            q_touched.push(doc_u32);
                        }
                        q_scores[doc_idx] += contrib;
                    }
                }
            }
            if need_term_nb {
                for di in term_touched.drain(..) {
                    let idx = di as usize;
                    term_unit[idx] = 0.0;
                    term_nb[idx] = 0.0;
                }
            } else {
                for di in term_touched.drain(..) {
                    term_unit[di as usize] = 0.0;
                }
            }
        }
    }

    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1)
            .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
    };
    for qi in 0..num_queries {
        if touched[qi].is_empty() {
            continue;
        }
        let q_scores = &scores[qi * n..(qi + 1) * n];
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(touched[qi].len());
        for &di in &touched[qi] {
            scored.push((di, q_scores[di as usize]));
        }
        if scored.len() > k {
            scored.select_nth_unstable_by(k, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);
        results[qi] = scored
            .into_iter()
            .map(|(di, score)| Hit {
                id: meta.doc_ids[di as usize].clone(),
                score,
            })
            .collect();
    }
    results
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
                    let _ = for_each_key_posting(ktail, |doc_u32, ktf_u32| {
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
                let _ = for_each_key_posting(ktail, |doc_u32, ktf_u32| {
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

struct PassScratch {
    p_scores: Vec<f32>,
    doc_seen: Vec<u8>,
    doc_touched: Vec<u32>,
    body_buf: Vec<(u32, u32)>,
    scored: Vec<(u32, f32)>,
    dirty: bool,
}

thread_local! {
    static PASS_SCRATCH: RefCell<PassScratch> = const {
        RefCell::new(PassScratch {
            p_scores: Vec::new(),
            doc_seen: Vec::new(),
            doc_touched: Vec::new(),
            body_buf: Vec::new(),
            scored: Vec::new(),
            dirty: false,
        })
    };
}

fn score_passage_maxp_with_norms(
    meta: &StoreMeta,
    passage_offsets: &[u32],
    inv_plen_norm: &[f32],
    term_postings: &[(f32, u32, &[u8])],
    k: usize,
) -> Vec<Hit> {
    let n = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(meta.passage_counts.len())
        .min(meta.passage_talk_masks.len());
    if k == 0
        || n == 0
        || !meta.has_passage_field
        || term_postings.is_empty()
        || passage_offsets.len() <= n
    {
        return Vec::new();
    }
    let total_p = (passage_offsets[n] as usize).min(inv_plen_norm.len());
    if total_p == 0 {
        return Vec::new();
    }

    PASS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.dirty {
            sc.p_scores.fill(0.0);
            sc.doc_seen.fill(0);
            sc.doc_touched.clear();
            sc.dirty = false;
        } else if !sc.doc_touched.is_empty() {
            let slen = sc.doc_seen.len();
            let plen_s = sc.p_scores.len();
            let PassScratch {
                p_scores,
                doc_seen,
                doc_touched,
                ..
            } = &mut *sc;
            for &di_u32 in doc_touched.iter() {
                let di = di_u32 as usize;
                if di < slen {
                    doc_seen[di] = 0;
                }
                if di < n {
                    let lo = (passage_offsets[di] as usize).min(plen_s);
                    let hi = (passage_offsets[di + 1] as usize).min(plen_s);
                    p_scores[lo..hi].fill(0.0);
                }
            }
            doc_touched.clear();
        }
        sc.scored.clear();
        if sc.p_scores.len() < total_p {
            sc.p_scores.resize(total_p, 0.0);
        }
        if sc.doc_seen.len() < n {
            sc.doc_seen.resize(n, 0);
        }
        sc.dirty = true;

        let PassScratch {
            p_scores,
            doc_seen,
            doc_touched,
            body_buf,
            scored,
            dirty,
        } = &mut *sc;

        let inv_p = &inv_plen_norm[..total_p];
        for &(term_idf, df, bytes) in term_postings {
            body_buf.clear();
            let tail = for_each_posting(bytes, df, |doc_u32, tf_u32| {
                body_buf.push((doc_u32, tf_u32));
            });
            let ktail = for_each_user_posting(tail, |_, _| {});
            let ptail = for_each_key_posting(ktail, |_, _| {});
            if ptail.is_empty() || ptail[0] == 0 {
                continue;
            }
            let idf_k1p1 = term_idf * (PASS_BM25_K1 + 1.0);
            let spill_k1p1 = PASS_ADJ_SPILL * idf_k1p1;
            let _ = for_each_passage_mask(ptail, df, |idx, pmask| {
                let Some(&(doc_u32, body_tf)) = body_buf.get(idx) else {
                    return;
                };
                let di = doc_u32 as usize;
                if di >= n {
                    return;
                }
                let p_start = passage_offsets[di] as usize;
                let p_end = (passage_offsets[di + 1] as usize).min(total_p);
                let np = p_end.saturating_sub(p_start);
                if np == 0 {
                    return;
                }
                let valid_mask = if np >= 64 { u64::MAX } else { (1u64 << np) - 1 };
                let m = pmask & valid_mask;
                if m == 0 {
                    return;
                }
                if doc_seen[di] == 0 {
                    doc_seen[di] = 1;
                    doc_touched.push(doc_u32);
                }
                let cnt = m.count_ones().max(1);
                let tf_p = ((body_tf as f32) / (cnt as f32)).clamp(1.0, 4.0);
                let mut bits = m;
                while bits != 0 {
                    let p = bits.trailing_zeros() as usize;
                    let gi = p_start + p;
                    let nb = tf_p * inv_p[gi];
                    p_scores[gi] += idf_k1p1 * nb / (nb + PASS_BM25_K1);
                    bits &= bits - 1;
                }
                let mut spill = (m >> 1) & !m;
                while spill != 0 {
                    let p = spill.trailing_zeros() as usize;
                    let gi = p_start + p;
                    let nb = tf_p * inv_p[gi];
                    p_scores[gi] += spill_k1p1 * nb / (nb + PASS_BM25_K1);
                    spill &= spill - 1;
                }
            });
        }

        if doc_touched.is_empty() {
            *dirty = false;
            return Vec::new();
        }
        scored.reserve(doc_touched.len());
        for &doc_u32 in doc_touched.iter() {
            let di = doc_u32 as usize;
            doc_seen[di] = 0;
            let p_start = passage_offsets[di] as usize;
            let p_end = (passage_offsets[di + 1] as usize).min(total_p);
            let np = p_end.saturating_sub(p_start);
            let talk_mask = meta.passage_talk_masks[di];
            let mut best1 = 0.0f32;
            let mut best2 = 0.0f32;
            for p in 0..np {
                let gi = p_start + p;
                let raw_s = p_scores[gi];
                p_scores[gi] = 0.0;
                if raw_s > 0.0 {
                    let mult = if ((talk_mask >> p) & 1) != 0 {
                        PASS_TALK_BOOST
                    } else {
                        1.0
                    };
                    let s = raw_s * mult;
                    if s > best1 {
                        best2 = best1;
                        best1 = s;
                    } else if s > best2 {
                        best2 = s;
                    }
                }
            }
            let doc_score = best1 + PASS_SECOND_WEIGHT * best2;
            if doc_score > 0.0 {
                scored.push((doc_u32, doc_score));
            }
        }
        doc_touched.clear();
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

pub(crate) fn score_passage_maxp_with_avg_dl(
    meta: &StoreMeta,
    avg_passage_dl: f32,
    term_postings: &[(f32, u32, &[u8])],
    k: usize,
) -> Vec<Hit> {
    let n = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(meta.passage_counts.len())
        .min(meta.passage_talk_masks.len());
    if k == 0 || n == 0 || !meta.has_passage_field || term_postings.is_empty() {
        return Vec::new();
    }
    let eff_avg_p = if avg_passage_dl > 0.0 {
        avg_passage_dl
    } else {
        meta.avg_passage_dl
    };
    let mut offsets = Vec::with_capacity(n + 1);
    let mut acc = 0u32;
    offsets.push(0);
    for &c in &meta.passage_counts[..n] {
        acc = acc.saturating_add(c as u32);
        offsets.push(acc);
    }
    let p_base = 1.0 - PASS_BM25_B;
    let inv_avg_p = PASS_BM25_B / eff_avg_p.max(1e-6);
    let inv_plen: Vec<f32> = meta
        .passage_lens_q
        .iter()
        .map(|&q| {
            let plen = (q as f32) * (q as f32);
            1.0f32 / (p_base + plen * inv_avg_p)
        })
        .collect();
    score_passage_maxp_with_norms(meta, &offsets, &inv_plen, term_postings, k)
}

pub(crate) fn embed_query(
    q: &str,
    num_docs: u32,
    trigram_idf: &[f32],
    mut df_lookup: impl FnMut(&str) -> u32,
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

/// Compact 4-byte active query dimension entry for sparse 4-bit chunk scoring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NzEntry {
    pub(crate) idx: u16,
    pub(crate) qv: i8,
    pub(crate) qw: i8,
}

/// Combined active query byte entry when both low and high 4-bit nibbles of byte `idx` are active,
/// letting the SIMD/scalar chunk scorer load each chunk byte once for both dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NzBothEntry {
    pub(crate) idx: u16,
    pub(crate) qv_lo: i8,
    pub(crate) qw_lo: i8,
    pub(crate) qv_hi: i8,
    pub(crate) qw_hi: i8,
}

/// Structure-of-Arrays cross-shard chunk batch for zero-copy 16-chunk SIMD scoring.
/// `ptrs` and `scales` are directly slice-addressable without per-batch AoS-to-SoA gather copies.
pub(crate) struct VecChunkBatch {
    pub(crate) ptrs: Vec<*const u8>,
    pub(crate) scales: Vec<f32>,
    pub(crate) cand_idxs: Vec<u16>,
}

impl VecChunkBatch {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            ptrs: Vec::with_capacity(cap),
            scales: Vec::with_capacity(cap),
            cand_idxs: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.ptrs.clear();
        self.scales.clear();
        self.cand_idxs.clear();
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.ptrs.len()
    }
}

/// Compact 8-byte Stage-2 scored chunk candidate.
/// Because chunks are emitted in strictly ascending `chunk_idx` order, every `cs` bucket is
/// already ordered by exact tie-break `chunk_idx` ascending, enabling O(n) counting-bucket
/// `top_m` selection fused directly into candidate aggregation without sorting.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub(crate) struct VecCand {
    pub(crate) cos: f32,
    pub(crate) cand_idx: u16,
    pub(crate) cs: i16,
}

/// Bitmask-sparse equivalent of [`embed_query`] over already-tokenized, lexicographically sorted
/// `(off, len, tf, df)` terms. Directly populates `nz_both`, `nz_lo`, and `nz_hi` with 100%
/// bit-exact float summation order while touching only the ~50–150 active buckets instead of all
/// 2048 dims, leaving `vec_scratch` all-zero on every exit path.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QuerySparseMeta {
    pub(crate) fits_fast: bool,
    pub(crate) cl_mask: u8,
    pub(crate) t8_cl_mask: u64,
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn embed_query_sparse_nz(
    term_buf: &[u8],
    terms: &[(u32, u32, u32, u32)],
    num_docs: u32,
    trigram_idf: &[f32],
    vec_scratch: &mut [f32; VEC_DIM],
    tri_contribs: &mut Vec<(usize, f32)>,
    nz_both: &mut Vec<NzBothEntry>,
    nz_lo: &mut Vec<NzEntry>,
    nz_hi: &mut Vec<NzEntry>,
) -> bool {
    embed_query_sparse_nz_meta(
        term_buf,
        terms,
        num_docs,
        trigram_idf,
        vec_scratch,
        tri_contribs,
        nz_both,
        nz_lo,
        nz_hi,
    )
    .is_some()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn embed_query_sparse_nz_meta(
    term_buf: &[u8],
    terms: &[(u32, u32, u32, u32)],
    num_docs: u32,
    trigram_idf: &[f32],
    vec_scratch: &mut [f32; VEC_DIM],
    tri_contribs: &mut Vec<(usize, f32)>,
    nz_both: &mut Vec<NzBothEntry>,
    nz_lo: &mut Vec<NzEntry>,
    nz_hi: &mut Vec<NzEntry>,
) -> Option<QuerySparseMeta> {
    nz_both.clear();
    nz_lo.clear();
    nz_hi.clear();
    if terms.is_empty() {
        return None;
    }

    const MASK_WORDS: usize = VEC_DIM / 64;
    const WORD_MASK_WORDS: usize = VEC_WORD_DIM / 64;
    let mut touched = [0u64; MASK_WORDS];

    let max_vec_df = (num_docs / 2).max(1);
    for &(off, len, tf, df) in terms {
        if df > max_vec_df {
            continue;
        }
        let b = &term_buf[off as usize..(off + len) as usize];
        let sub_tf = if tf == 1 { 1.0f32 } else { 1.0 + (tf as f32).ln() };
        let w_idf = idf(num_docs, df);
        let (wb, ws) = hash_word_bucket_bytes(b);
        vec_scratch[wb] += sub_tf * ws * w_idf;
        touched[wb >> 6] |= 1u64 << (wb & 63);

        if b.is_ascii() && !b.is_empty() && b.len() <= crate::text::MAX_TOKEN_BYTES {
            let blen = b.len();
            let scale = 1.0 / (blen as f32).sqrt();
            let sub_scale = sub_tf;
            let b0 = b[0];
            let b1 = if blen > 1 { b[1] } else { b'$' };
            {
                let (slot, tb, ts) = hash_trigram_slot_and_bucket_3(b'^', b0, b1);
                let t_idf = unsafe { *trigram_idf.get_unchecked(slot) };
                vec_scratch[tb] += sub_scale * (ts * t_idf) * scale;
                touched[tb >> 6] |= 1u64 << (tb & 63);
            }
            if blen >= 2 {
                let mut i = 1usize;
                while i + 1 < blen {
                    let (slot, tb, ts) =
                        hash_trigram_slot_and_bucket_3(b[i - 1], b[i], b[i + 1]);
                    let t_idf = unsafe { *trigram_idf.get_unchecked(slot) };
                    vec_scratch[tb] += sub_scale * (ts * t_idf) * scale;
                    touched[tb >> 6] |= 1u64 << (tb & 63);
                    i += 1;
                }
                let (slot, tb, ts) =
                    hash_trigram_slot_and_bucket_3(b[blen - 2], b[blen - 1], b'$');
                let t_idf = unsafe { *trigram_idf.get_unchecked(slot) };
                vec_scratch[tb] += sub_scale * (ts * t_idf) * scale;
                touched[tb >> 6] |= 1u64 << (tb & 63);
            }
        } else {
            let term = std::str::from_utf8(b).unwrap_or("");
            tri_contribs.clear();
            let tri_count = for_each_trigram(term, |tri| {
                let slot = hash_trigram_slot(tri);
                let t_idf = trigram_idf[slot];
                let (tb, ts) = hash_trigram_bucket(tri);
                tri_contribs.push((tb, ts * t_idf));
            });
            if tri_count > 0 {
                let scale = 1.0 / (tri_count as f32).sqrt();
                for &(tb, tv) in tri_contribs.iter() {
                    vec_scratch[tb] += sub_tf * tv * scale;
                    touched[tb >> 6] |= 1u64 << (tb & 63);
                }
            }
        }
    }

    // 1. Collect active ascending indices once and compute word + trigram L2 sums in 1 pass.
    let mut act_idx_u = [std::mem::MaybeUninit::<u16>::uninit(); VEC_DIM];
    let mut n_word = 0usize;
    let mut word_sum = 0.0f32;
    for (wi, &bits0) in touched[..WORD_MASK_WORDS].iter().enumerate() {
        let mut bits = bits0;
        let base = wi << 6;
        while bits != 0 {
            let i = base + (bits.trailing_zeros() as usize);
            act_idx_u[n_word].write(i as u16);
            n_word += 1;
            let x = vec_scratch[i];
            word_sum += x * x;
            bits &= bits - 1;
        }
    }
    let mut n_all = n_word;
    let mut tri_sum = 0.0f32;
    for (wi, &bits0) in touched[WORD_MASK_WORDS..].iter().enumerate() {
        let mut bits = bits0;
        let base = (WORD_MASK_WORDS + wi) << 6;
        while bits != 0 {
            let i = base + (bits.trailing_zeros() as usize);
            act_idx_u[n_all].write(i as u16);
            n_all += 1;
            let x = vec_scratch[i];
            tri_sum += x * x;
            bits &= bits - 1;
        }
    }
    if n_all == 0 {
        return None;
    }
    // SAFETY: `act_idx_u[..n_all]` were initialized above.
    let act_idx: &[u16] = unsafe { std::slice::from_raw_parts(act_idx_u.as_ptr() as *const u16, n_all) };

    // 2. Fuse word norm + trigram norm/0.35 scaling + exact `all_sum` + `raw_max` in 1 dense pass.
    let word_norm = word_sum.sqrt();
    let tri_norm = tri_sum.sqrt();
    let mut all_sum = 0.0f32;
    let mut raw_max = 0.0f32;
    if word_norm > 0.0 {
        let inv = 1.0 / word_norm;
        for &idx_u16 in &act_idx[..n_word] {
            let i = idx_u16 as usize;
            let v = vec_scratch[i] * inv;
            vec_scratch[i] = v;
            all_sum += v * v;
            let a = v.abs();
            if a > raw_max {
                raw_max = a;
            }
        }
    } else {
        for &idx_u16 in &act_idx[..n_word] {
            let i = idx_u16 as usize;
            let v = vec_scratch[i];
            all_sum += v * v;
            let a = v.abs();
            if a > raw_max {
                raw_max = a;
            }
        }
    }
    if tri_norm > 0.0 {
        let inv = 1.0 / tri_norm;
        for &idx_u16 in &act_idx[n_word..n_all] {
            let i = idx_u16 as usize;
            let mut v = vec_scratch[i] * inv;
            v *= 0.35;
            vec_scratch[i] = v;
            all_sum += v * v;
            let a = v.abs();
            if a > raw_max {
                raw_max = a;
            }
        }
    } else {
        for &idx_u16 in &act_idx[n_word..n_all] {
            let i = idx_u16 as usize;
            let v = vec_scratch[i] * 0.35;
            vec_scratch[i] = v;
            all_sum += v * v;
            let a = v.abs();
            if a > raw_max {
                raw_max = a;
            }
        }
    }

    let all_norm = all_sum.sqrt();
    if all_norm == 0.0 {
        for &idx_u16 in &act_idx[..n_all] {
            vec_scratch[idx_u16 as usize] = 0.0;
        }
        return None;
    }

    let inv_all = 1.0 / all_norm;
    let max_abs = raw_max * inv_all;
    if max_abs <= 1e-12 {
        for &idx_u16 in &act_idx[..n_all] {
            vec_scratch[idx_u16 as usize] = 0.0;
        }
        return Some(QuerySparseMeta { fits_fast: true, cl_mask: 0, t8_cl_mask: 0 });
    }

    // 3. Quantize to i8, emit compact `NzEntry` into `nz_lo`/`nz_hi`, zero touched floats,
    // and compute exact `fits_fast` overflow proof + active 128B cache-line mask in one pass.
    let inv_q = 127.0 / max_abs;
    let mut sum_abs_qv = 0u32;
    let mut sum_abs_qw = 0u32;
    let mut cl_mask = 0u8;
    let mut t8_cl_mask = 0u64;
    for &idx_u16 in &act_idx[..n_all] {
        let i = idx_u16 as usize;
        let x = vec_scratch[i] * inv_all;
        vec_scratch[i] = 0.0;
        let qv = (x * inv_q).round().clamp(-127.0, 127.0) as i8;
        if qv != 0 {
            let av = qv.unsigned_abs();
            let w: i8 = if av >= 48 {
                4
            } else if av >= 16 {
                2
            } else {
                1
            };
            sum_abs_qv += av as u32;
            sum_abs_qw += w as u32;
            let qw = if qv > 0 { w } else { -w };
            let byte_idx = (i >> 1) as u16;
            cl_mask |= 1u8 << (((byte_idx as usize) >> 7) & 7);
            t8_cl_mask |= 1u64 << (((byte_idx as usize) >> 4) & 63);
            if (i & 1) == 0 {
                nz_lo.push(NzEntry {
                    idx: byte_idx,
                    qv,
                    qw,
                });
            } else if nz_lo.last().is_some_and(|prev| prev.idx == byte_idx) {
                let prev = nz_lo.pop().unwrap();
                nz_both.push(NzBothEntry {
                    idx: byte_idx,
                    qv_lo: prev.qv,
                    qw_lo: prev.qw,
                    qv_hi: qv,
                    qw_hi: qw,
                });
            } else {
                nz_hi.push(NzEntry {
                    idx: byte_idx,
                    qv,
                    qw,
                });
            }
        }
    }
    let fits_fast = sum_abs_qv <= ((i16::MAX as u32) / 8) && sum_abs_qw <= (i8::MAX as u32);
    Some(QuerySparseMeta { fits_fast, cl_mask, t8_cl_mask })
}

#[inline(always)]
fn eval_1chunk_slice(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    d: &[u8; VEC_DIM / 2],
) -> (i32, i32) {
    let mut dot = 0i32;
    let mut cs = 0i32;
    for &e in nz_both {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let b = d[i];
        let vlo = (((b << 4) as i8) >> 4) as i32;
        let vhi = ((b as i8) >> 4) as i32;
        let qwl = e.qw_lo as i32;
        let qwh = e.qw_hi as i32;
        dot += (e.qv_lo as i32) * vlo + (e.qv_hi as i32) * vhi;
        cs += if vlo > 0 { qwl } else if vlo < 0 { -qwl } else { 0 };
        cs += if vhi > 0 { qwh } else if vhi < 0 { -qwh } else { 0 };
    }
    for &e in nz_lo {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let qv = e.qv as i32;
        let qw = e.qw as i32;
        let nqw = -qw;
        let v = (((d[i] << 4) as i8) >> 4) as i32;
        dot += qv * v;
        cs += if v > 0 {
            qw
        } else if v < 0 {
            nqw
        } else {
            0
        };
    }
    for &e in nz_hi {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let qv = e.qv as i32;
        let qw = e.qw as i32;
        let nqw = -qw;
        let v = ((d[i] as i8) >> 4) as i32;
        dot += qv * v;
        cs += if v > 0 {
            qw
        } else if v < 0 {
            nqw
        } else {
            0
        };
    }
    (cs, dot)
}

#[inline(always)]
fn eval_4chunks_slices(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    d0: &[u8; VEC_DIM / 2],
    d1: &[u8; VEC_DIM / 2],
    d2: &[u8; VEC_DIM / 2],
    d3: &[u8; VEC_DIM / 2],
) -> ([i32; 4], [i32; 4]) {
    let mut dot0 = 0i32;
    let mut dot1 = 0i32;
    let mut dot2 = 0i32;
    let mut dot3 = 0i32;
    let mut cs0 = 0i32;
    let mut cs1 = 0i32;
    let mut cs2 = 0i32;
    let mut cs3 = 0i32;

    for &e in nz_both {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let qvl = e.qv_lo as i32;
        let qwl = e.qw_lo as i32;
        let nqwl = -qwl;
        let qvh = e.qv_hi as i32;
        let qwh = e.qw_hi as i32;
        let nqwh = -qwh;

        let b0 = d0[i];
        let b1 = d1[i];
        let b2 = d2[i];
        let b3 = d3[i];

        let l0 = (((b0 << 4) as i8) >> 4) as i32;
        let l1 = (((b1 << 4) as i8) >> 4) as i32;
        let l2 = (((b2 << 4) as i8) >> 4) as i32;
        let l3 = (((b3 << 4) as i8) >> 4) as i32;
        let h0 = ((b0 as i8) >> 4) as i32;
        let h1 = ((b1 as i8) >> 4) as i32;
        let h2 = ((b2 as i8) >> 4) as i32;
        let h3 = ((b3 as i8) >> 4) as i32;

        dot0 += qvl * l0 + qvh * h0;
        cs0 += if l0 > 0 { qwl } else if l0 < 0 { nqwl } else { 0 };
        cs0 += if h0 > 0 { qwh } else if h0 < 0 { nqwh } else { 0 };
        dot1 += qvl * l1 + qvh * h1;
        cs1 += if l1 > 0 { qwl } else if l1 < 0 { nqwl } else { 0 };
        cs1 += if h1 > 0 { qwh } else if h1 < 0 { nqwh } else { 0 };
        dot2 += qvl * l2 + qvh * h2;
        cs2 += if l2 > 0 { qwl } else if l2 < 0 { nqwl } else { 0 };
        cs2 += if h2 > 0 { qwh } else if h2 < 0 { nqwh } else { 0 };
        dot3 += qvl * l3 + qvh * h3;
        cs3 += if l3 > 0 { qwl } else if l3 < 0 { nqwl } else { 0 };
        cs3 += if h3 > 0 { qwh } else if h3 < 0 { nqwh } else { 0 };
    }
    for &e in nz_lo {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let qv = e.qv as i32;
        let qw = e.qw as i32;
        let nqw = -qw;

        let v0 = (((d0[i] << 4) as i8) >> 4) as i32;
        let v1 = (((d1[i] << 4) as i8) >> 4) as i32;
        let v2 = (((d2[i] << 4) as i8) >> 4) as i32;
        let v3 = (((d3[i] << 4) as i8) >> 4) as i32;

        dot0 += qv * v0;
        cs0 += if v0 > 0 { qw } else if v0 < 0 { nqw } else { 0 };
        dot1 += qv * v1;
        cs1 += if v1 > 0 { qw } else if v1 < 0 { nqw } else { 0 };
        dot2 += qv * v2;
        cs2 += if v2 > 0 { qw } else if v2 < 0 { nqw } else { 0 };
        dot3 += qv * v3;
        cs3 += if v3 > 0 { qw } else if v3 < 0 { nqw } else { 0 };
    }
    for &e in nz_hi {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let qv = e.qv as i32;
        let qw = e.qw as i32;
        let nqw = -qw;

        let v0 = ((d0[i] as i8) >> 4) as i32;
        let v1 = ((d1[i] as i8) >> 4) as i32;
        let v2 = ((d2[i] as i8) >> 4) as i32;
        let v3 = ((d3[i] as i8) >> 4) as i32;

        dot0 += qv * v0;
        cs0 += if v0 > 0 { qw } else if v0 < 0 { nqw } else { 0 };
        dot1 += qv * v1;
        cs1 += if v1 > 0 { qw } else if v1 < 0 { nqw } else { 0 };
        dot2 += qv * v2;
        cs2 += if v2 > 0 { qw } else if v2 < 0 { nqw } else { 0 };
        dot3 += qv * v3;
        cs3 += if v3 > 0 { qw } else if v3 < 0 { nqw } else { 0 };
    }
    ([cs0, cs1, cs2, cs3], [dot0, dot1, dot2, dot3])
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_16_bytes_neon(p: &[*const u8; 16], i: usize) -> core::arch::aarch64::uint8x16_t {
    use core::arch::aarch64::*;
    let w0 = ((*p[0].add(i) as u32) | ((*p[1].add(i) as u32) << 8))
        | (((*p[2].add(i) as u32) | ((*p[3].add(i) as u32) << 8)) << 16);
    let w1 = ((*p[4].add(i) as u32) | ((*p[5].add(i) as u32) << 8))
        | (((*p[6].add(i) as u32) | ((*p[7].add(i) as u32) << 8)) << 16);
    let w2 = ((*p[8].add(i) as u32) | ((*p[9].add(i) as u32) << 8))
        | (((*p[10].add(i) as u32) | ((*p[11].add(i) as u32) << 8)) << 16);
    let w3 = ((*p[12].add(i) as u32) | ((*p[13].add(i) as u32) << 8))
        | (((*p[14].add(i) as u32) | ((*p[15].add(i) as u32) << 8)) << 16);
    let lo64 = (w0 as u64) | ((w1 as u64) << 32);
    let hi64 = (w2 as u64) | ((w3 as u64) << 32);
    vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo64), vcreate_u64(hi64)))
}

/// 4x4 contiguous-quad byte gather: loads 16 chunk bytes from only 4 base GPRs (`b0..b3`)
/// using ARM64 12-bit immediate offsets (`#0, #1024, #2048, #3072`), eliminating pointer-array
/// stack spills across all active query dimensions.
///
/// # Safety
/// Each of `b0..b3` must point to 4 contiguous `[u8; VEC_DIM / 2]` chunks within the same
/// `vectors_i4` allocation (`4 * (VEC_DIM / 2)` valid bytes).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_16_bytes_4x4_neon(
    b0: *const u8,
    b1: *const u8,
    b2: *const u8,
    b3: *const u8,
    i: usize,
) -> core::arch::aarch64::uint8x16_t {
    use core::arch::aarch64::*;
    const S: usize = VEC_DIM / 2;
    let p0 = b0.add(i);
    let w0 = ((*p0 as u32) | ((*p0.add(S) as u32) << 8))
        | (((*p0.add(2 * S) as u32) | ((*p0.add(3 * S) as u32) << 8)) << 16);
    let p1 = b1.add(i);
    let w1 = ((*p1 as u32) | ((*p1.add(S) as u32) << 8))
        | (((*p1.add(2 * S) as u32) | ((*p1.add(3 * S) as u32) << 8)) << 16);
    let p2 = b2.add(i);
    let w2 = ((*p2 as u32) | ((*p2.add(S) as u32) << 8))
        | (((*p2.add(2 * S) as u32) | ((*p2.add(3 * S) as u32) << 8)) << 16);
    let p3 = b3.add(i);
    let w3 = ((*p3 as u32) | ((*p3.add(S) as u32) << 8))
        | (((*p3.add(2 * S) as u32) | ((*p3.add(3 * S) as u32) << 8)) << 16);
    let lo64 = (w0 as u64) | ((w1 as u64) << 32);
    let hi64 = (w2 as u64) | ((w3 as u64) << 32);
    vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo64), vcreate_u64(hi64)))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_8_bytes_neon(p: &[*const u8; 8], i: usize) -> core::arch::aarch64::uint8x8_t {
    use core::arch::aarch64::*;
    let w0 = ((*p[0].add(i) as u32) | ((*p[1].add(i) as u32) << 8))
        | (((*p[2].add(i) as u32) | ((*p[3].add(i) as u32) << 8)) << 16);
    let w1 = ((*p[4].add(i) as u32) | ((*p[5].add(i) as u32) << 8))
        | (((*p[6].add(i) as u32) | ((*p[7].add(i) as u32) << 8)) << 16);
    let lo64 = (w0 as u64) | ((w1 as u64) << 32);
    vreinterpret_u8_u64(vcreate_u64(lo64))
}

/// ARM64 NEON 16-chunk single-pass scorer for queries proven overflow-safe in `i16`/`i8`
/// (`8 * sum(|qv|) <= 32767 && sum(|qw|) <= 127`, covering ~99% of real queries including p95).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[cold]
unsafe fn eval_16chunks_neon_fast(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    ptrs: &[*const u8; 16],
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> (
    core::arch::aarch64::int8x16_t,
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
) {
    use core::arch::aarch64::*;
    let mask0f = vdupq_n_u8(0x0f);
    let vneg1 = vdupq_n_s8(-1);
    let vpos1 = vdupq_n_s8(1);
    let mut dot16_lo = vdupq_n_s16(0);
    let mut dot16_hi = vdupq_n_s16(0);
    let mut cs8 = vdupq_n_s8(0);

    for &e in nz_both {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let bytes = load_16_bytes_neon(ptrs, i);

        let ulo = vandq_u8(bytes, mask0f);
        let vlo = vqtbl1q_s8(lut_val, ulo);
        let slo = vqtbl1q_s8(lut_sgn, ulo);
        let qvl16 = vdupq_n_s8(e.qv_lo);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vlo), vget_low_s8(qvl16));
        dot16_hi = vmlal_high_s8(dot16_hi, vlo, qvl16);
        cs8 = vmlaq_s8(cs8, slo, vdupq_n_s8(e.qw_lo));

        let vhi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
        let shi = vminq_s8(vmaxq_s8(vhi, vneg1), vpos1);
        let qvh16 = vdupq_n_s8(e.qv_hi);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vhi), vget_low_s8(qvh16));
        dot16_hi = vmlal_high_s8(dot16_hi, vhi, qvh16);
        cs8 = vmlaq_s8(cs8, shi, vdupq_n_s8(e.qw_hi));
    }
    for &e in nz_lo {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let bytes = load_16_bytes_neon(ptrs, i);
        let u = vandq_u8(bytes, mask0f);
        let v = vqtbl1q_s8(lut_val, u);
        let s = vqtbl1q_s8(lut_sgn, u);
        let qv16 = vdupq_n_s8(e.qv);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
        dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
        cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
    }
    for &e in nz_hi {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let bytes = load_16_bytes_neon(ptrs, i);
        let v = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
        let s = vminq_s8(vmaxq_s8(v, vneg1), vpos1);
        let qv16 = vdupq_n_s8(e.qv);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
        dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
        cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
    }
    (cs8, dot16_lo, dot16_hi)
}

/// 4x4 contiguous-quad specialization of [`eval_16chunks_neon_fast`] (zero pointer spills,
/// ARM64 12-bit immediate offsets `#0/#1024/#2048/#3072`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn eval_16chunks_neon_fast_4x4(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    b0: *const u8,
    b1: *const u8,
    b2: *const u8,
    b3: *const u8,
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> (
    core::arch::aarch64::int8x16_t,
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
) {
    use core::arch::aarch64::*;
    let mask0f = vdupq_n_u8(0x0f);
    let mut dot16_lo = vdupq_n_s16(0);
    let mut dot16_hi = vdupq_n_s16(0);
    let mut cs8 = vdupq_n_s8(0);

    for &e in nz_both {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let bytes = load_16_bytes_4x4_neon(b0, b1, b2, b3, i);

        let ulo = vandq_u8(bytes, mask0f);
        let vlo = vqtbl1q_s8(lut_val, ulo);
        let slo = vqtbl1q_s8(lut_sgn, ulo);
        let qvl16 = vld1q_dup_s8(&e.qv_lo);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vlo), vget_low_s8(qvl16));
        dot16_hi = vmlal_high_s8(dot16_hi, vlo, qvl16);
        cs8 = vmlaq_s8(cs8, slo, vld1q_dup_s8(&e.qw_lo));

        let vhi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
        let shi = vqtbl1q_s8(lut_sgn, vshrq_n_u8::<4>(bytes));
        let qvh16 = vld1q_dup_s8(&e.qv_hi);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vhi), vget_low_s8(qvh16));
        dot16_hi = vmlal_high_s8(dot16_hi, vhi, qvh16);
        cs8 = vmlaq_s8(cs8, shi, vld1q_dup_s8(&e.qw_hi));
    }
    for &e in nz_lo {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let bytes = load_16_bytes_4x4_neon(b0, b1, b2, b3, i);
        let u = vandq_u8(bytes, mask0f);
        let v = vqtbl1q_s8(lut_val, u);
        let s = vqtbl1q_s8(lut_sgn, u);
        let qv16 = vdupq_n_s8(e.qv);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
        dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
        cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
    }
    for &e in nz_hi {
        let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
        let bytes = load_16_bytes_4x4_neon(b0, b1, b2, b3, i);
        let v = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
        let s = vqtbl1q_s8(lut_sgn, vshrq_n_u8::<4>(bytes));
        let qv16 = vdupq_n_s8(e.qv);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
        dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
        cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
    }
    (cs8, dot16_lo, dot16_hi)
}

/// ARM64 NEON 16-chunk overflow-proof sub-batched scorer for queries where `8 * sum(|qv|) > 32767`
/// or `sum(|qw|) > 127`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn eval_16chunks_neon_wide(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    ptrs: &[*const u8; 16],
    contig_4x4: bool,
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> (
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
) {
    use core::arch::aarch64::*;
    let mask0f = vdupq_n_u8(0x0f);
    let vneg1 = vdupq_n_s8(-1);
    let vpos1 = vdupq_n_s8(1);
    let b0 = ptrs[0];
    let b1 = ptrs[4];
    let b2 = ptrs[8];
    let b3 = ptrs[12];

    let mut dot32_0 = vdupq_n_s32(0);
    let mut dot32_1 = vdupq_n_s32(0);
    let mut dot32_2 = vdupq_n_s32(0);
    let mut dot32_3 = vdupq_n_s32(0);
    let mut cs16_lo = vdupq_n_s16(0);
    let mut cs16_hi = vdupq_n_s16(0);

    for block in nz_both.chunks(15) {
        let mut dot16_lo = vdupq_n_s16(0);
        let mut dot16_hi = vdupq_n_s16(0);
        let mut cs8 = vdupq_n_s8(0);
        for &e in block {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = if contig_4x4 {
                load_16_bytes_4x4_neon(b0, b1, b2, b3, i)
            } else {
                load_16_bytes_neon(ptrs, i)
            };

            let ulo = vandq_u8(bytes, mask0f);
            let vlo = vqtbl1q_s8(lut_val, ulo);
            let slo = vqtbl1q_s8(lut_sgn, ulo);
            let qvl16 = vdupq_n_s8(e.qv_lo);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vlo), vget_low_s8(qvl16));
            dot16_hi = vmlal_high_s8(dot16_hi, vlo, qvl16);
            cs8 = vmlaq_s8(cs8, slo, vdupq_n_s8(e.qw_lo));

            let vhi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
            let shi = vminq_s8(vmaxq_s8(vhi, vneg1), vpos1);
            let qvh16 = vdupq_n_s8(e.qv_hi);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vhi), vget_low_s8(qvh16));
            dot16_hi = vmlal_high_s8(dot16_hi, vhi, qvh16);
            cs8 = vmlaq_s8(cs8, shi, vdupq_n_s8(e.qw_hi));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16_lo));
        dot32_1 = vaddw_high_s16(dot32_1, dot16_lo);
        dot32_2 = vaddw_s16(dot32_2, vget_low_s16(dot16_hi));
        dot32_3 = vaddw_high_s16(dot32_3, dot16_hi);
        cs16_lo = vaddw_s8(cs16_lo, vget_low_s8(cs8));
        cs16_hi = vaddw_high_s8(cs16_hi, cs8);
    }

    for block in nz_lo.chunks(31) {
        let mut dot16_lo = vdupq_n_s16(0);
        let mut dot16_hi = vdupq_n_s16(0);
        let mut cs8 = vdupq_n_s8(0);
        for &e in block {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = if contig_4x4 {
                load_16_bytes_4x4_neon(b0, b1, b2, b3, i)
            } else {
                load_16_bytes_neon(ptrs, i)
            };
            let u = vandq_u8(bytes, mask0f);
            let v = vqtbl1q_s8(lut_val, u);
            let s = vqtbl1q_s8(lut_sgn, u);
            let qv16 = vdupq_n_s8(e.qv);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
            dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
            cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16_lo));
        dot32_1 = vaddw_high_s16(dot32_1, dot16_lo);
        dot32_2 = vaddw_s16(dot32_2, vget_low_s16(dot16_hi));
        dot32_3 = vaddw_high_s16(dot32_3, dot16_hi);
        cs16_lo = vaddw_s8(cs16_lo, vget_low_s8(cs8));
        cs16_hi = vaddw_high_s8(cs16_hi, cs8);
    }

    for block in nz_hi.chunks(31) {
        let mut dot16_lo = vdupq_n_s16(0);
        let mut dot16_hi = vdupq_n_s16(0);
        let mut cs8 = vdupq_n_s8(0);
        for &e in block {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = if contig_4x4 {
                load_16_bytes_4x4_neon(b0, b1, b2, b3, i)
            } else {
                load_16_bytes_neon(ptrs, i)
            };
            let v = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
            let s = vminq_s8(vmaxq_s8(v, vneg1), vpos1);
            let qv16 = vdupq_n_s8(e.qv);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
            dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
            cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16_lo));
        dot32_1 = vaddw_high_s16(dot32_1, dot16_lo);
        dot32_2 = vaddw_s16(dot32_2, vget_low_s16(dot16_hi));
        dot32_3 = vaddw_high_s16(dot32_3, dot16_hi);
        cs16_lo = vaddw_s8(cs16_lo, vget_low_s8(cs8));
        cs16_hi = vaddw_high_s8(cs16_hi, cs8);
    }

    (cs16_lo, cs16_hi, dot32_0, dot32_1, dot32_2, dot32_3)
}

/// ARM64 NEON 8-chunk simultaneous 4-bit nibble scorer for 8-chunk tails.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn eval_8chunks_neon(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    ptrs: &[*const u8; 8],
    fits_fast: bool,
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> ([i16; 8], [i32; 8], i32) {
    use core::arch::aarch64::*;
    let mask0f = vdup_n_u8(0x0f);
    let vneg1 = vdup_n_s8(-1);
    let vpos1 = vdup_n_s8(1);

    if fits_fast {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in nz_both {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = load_8_bytes_neon(ptrs, i);

            let ulo = vand_u8(bytes, mask0f);
            let vlo = vqtbl1_s8(lut_val, ulo);
            let slo = vqtbl1_s8(lut_sgn, ulo);
            dot16 = vmlal_s8(dot16, vlo, vdup_n_s8(e.qv_lo));
            cs8 = vmla_s8(cs8, slo, vdup_n_s8(e.qw_lo));

            let vhi = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let shi = vmin_s8(vmax_s8(vhi, vneg1), vpos1);
            dot16 = vmlal_s8(dot16, vhi, vdup_n_s8(e.qv_hi));
            cs8 = vmla_s8(cs8, shi, vdup_n_s8(e.qw_hi));
        }
        for &e in nz_lo {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = load_8_bytes_neon(ptrs, i);
            let u = vand_u8(bytes, mask0f);
            let v = vqtbl1_s8(lut_val, u);
            let s = vqtbl1_s8(lut_sgn, u);
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        for &e in nz_hi {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = load_8_bytes_neon(ptrs, i);
            let v = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let s = vmin_s8(vmax_s8(v, vneg1), vpos1);
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        let max_cs = vmaxv_s8(cs8) as i32;
        if max_cs <= 0 {
            return ([0i16; 8], [0i32; 8], max_cs);
        }
        let mut dots = [0i32; 8];
        vst1q_s32(dots.as_mut_ptr(), vmovl_s16(vget_low_s16(dot16)));
        vst1q_s32(dots.as_mut_ptr().add(4), vmovl_high_s16(dot16));
        let mut cs16_arr = [0i16; 8];
        vst1q_s16(cs16_arr.as_mut_ptr(), vmovl_s8(cs8));
        return (cs16_arr, dots, max_cs);
    }

    let mut dot32_0 = vdupq_n_s32(0);
    let mut dot32_1 = vdupq_n_s32(0);
    let mut cs16 = vdupq_n_s16(0);

    for block in nz_both.chunks(15) {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in block {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = load_8_bytes_neon(ptrs, i);

            let ulo = vand_u8(bytes, mask0f);
            let vlo = vqtbl1_s8(lut_val, ulo);
            let slo = vqtbl1_s8(lut_sgn, ulo);
            dot16 = vmlal_s8(dot16, vlo, vdup_n_s8(e.qv_lo));
            cs8 = vmla_s8(cs8, slo, vdup_n_s8(e.qw_lo));

            let vhi = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let shi = vmin_s8(vmax_s8(vhi, vneg1), vpos1);
            dot16 = vmlal_s8(dot16, vhi, vdup_n_s8(e.qv_hi));
            cs8 = vmla_s8(cs8, shi, vdup_n_s8(e.qw_hi));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16));
        dot32_1 = vaddw_high_s16(dot32_1, dot16);
        cs16 = vaddw_s8(cs16, cs8);
    }

    for block in nz_lo.chunks(31) {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in block {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = load_8_bytes_neon(ptrs, i);
            let u = vand_u8(bytes, mask0f);
            let v = vqtbl1_s8(lut_val, u);
            let s = vqtbl1_s8(lut_sgn, u);
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16));
        dot32_1 = vaddw_high_s16(dot32_1, dot16);
        cs16 = vaddw_s8(cs16, cs8);
    }

    for block in nz_hi.chunks(31) {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in block {
            let i = (e.idx as usize) & ((VEC_DIM / 2) - 1);
            let bytes = load_8_bytes_neon(ptrs, i);
            let v = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let s = vmin_s8(vmax_s8(v, vneg1), vpos1);
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16));
        dot32_1 = vaddw_high_s16(dot32_1, dot16);
        cs16 = vaddw_s8(cs16, cs8);
    }

    let max_cs = vmaxvq_s16(cs16) as i32;
    if max_cs <= 0 {
        return ([0i16; 8], [0i32; 8], max_cs);
    }

    let mut dots = [0i32; 8];
    vst1q_s32(dots.as_mut_ptr(), dot32_0);
    vst1q_s32(dots.as_mut_ptr().add(4), dot32_1);

    let mut cs16_arr = [0i16; 8];
    vst1q_s16(cs16_arr.as_mut_ptr(), cs16);
    (cs16_arr, dots, max_cs)
}

/// Evaluate exact `(cs, cos)` across a SoA cross-shard batch of candidate chunks, writing
/// branchlessly into pre-reserved `out` as 8-byte [`VecCand`]s and returning `max_cs`.
///
/// When `out_ci` is `Some` (only for legacy non-monotonic shards), also writes the matching
/// emission index `chunk_idx` in lockstep.
///
/// # Safety
/// Every pointer in `chunks.ptrs` must point to a valid, live `[u8; VEC_DIM / 2]` slice for the
/// duration of this call, and `chunks.ptrs.len() == chunks.scales.len() == chunks.cand_idxs.len()`.
/// When `same_cand_implies_contig` is `true`, any 4 consecutive chunks sharing the same `cand_idx`
/// must be 4 contiguous `[u8; VEC_DIM / 2]` slices within the same `vectors_i4` allocation.
#[cfg(test)]
#[inline(never)]
#[cold]
fn compute_query_sparse_meta_cold(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
) -> QuerySparseMeta {
    let mut sum_abs_qv = 0u32;
    let mut sum_abs_qw = 0u32;
    let mut cl_mask = 0u8;
    let mut t8_cl_mask = 0u64;
    for &e in nz_both {
        sum_abs_qv += (e.qv_lo as i32).unsigned_abs() + (e.qv_hi as i32).unsigned_abs();
        sum_abs_qw += (e.qw_lo as i32).unsigned_abs() + (e.qw_hi as i32).unsigned_abs();
        cl_mask |= 1u8 << ((e.idx as usize >> 7) & 7);
        t8_cl_mask |= 1u64 << ((e.idx as usize >> 4) & 63);
    }
    for &e in nz_lo {
        sum_abs_qv += (e.qv as i32).unsigned_abs();
        sum_abs_qw += (e.qw as i32).unsigned_abs();
        cl_mask |= 1u8 << ((e.idx as usize >> 7) & 7);
        t8_cl_mask |= 1u64 << ((e.idx as usize >> 4) & 63);
    }
    for &e in nz_hi {
        sum_abs_qv += (e.qv as i32).unsigned_abs();
        sum_abs_qw += (e.qw as i32).unsigned_abs();
        cl_mask |= 1u8 << ((e.idx as usize >> 7) & 7);
        t8_cl_mask |= 1u64 << ((e.idx as usize >> 4) & 63);
    }
    let fits_fast = sum_abs_qv <= ((i16::MAX as u32) / 8) && sum_abs_qw <= (i8::MAX as u32);
    QuerySparseMeta { fits_fast, cl_mask, t8_cl_mask }
}

#[cold]
#[inline(never)]
unsafe fn eval_vec_chunk_soa_nz_track_ci(
    chunks: &VecChunkBatch,
    same_cand_implies_contig: bool,
    meta: QuerySparseMeta,
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    out: &mut Vec<VecCand>,
    ci_vec: &mut Vec<u32>,
) -> i32 {
    eval_vec_chunk_soa_nz_inner::<true>(
        chunks,
        same_cand_implies_contig,
        meta,
        nz_both,
        nz_lo,
        nz_hi,
        out,
        Some(ci_vec),
    )
}

#[cfg(test)]
pub(crate) unsafe fn eval_vec_chunk_soa_nz(
    chunks: &VecChunkBatch,
    same_cand_implies_contig: bool,
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    out: &mut Vec<VecCand>,
    out_ci: Option<&mut Vec<u32>>,
) -> i32 {
    let meta = compute_query_sparse_meta_cold(nz_both, nz_lo, nz_hi);
    eval_vec_chunk_soa_nz_with_meta(
        chunks,
        same_cand_implies_contig,
        meta,
        nz_both,
        nz_lo,
        nz_hi,
        out,
        out_ci,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn eval_vec_chunk_soa_nz_with_meta(
    chunks: &VecChunkBatch,
    same_cand_implies_contig: bool,
    meta: QuerySparseMeta,
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    out: &mut Vec<VecCand>,
    out_ci: Option<&mut Vec<u32>>,
) -> i32 {
    match out_ci {
        None => eval_vec_chunk_soa_nz_inner::<false>(
            chunks,
            same_cand_implies_contig,
            meta,
            nz_both,
            nz_lo,
            nz_hi,
            out,
            None,
        ),
        Some(ci_vec) => eval_vec_chunk_soa_nz_track_ci(
            chunks,
            same_cand_implies_contig,
            meta,
            nz_both,
            nz_lo,
            nz_hi,
            out,
            ci_vec,
        ),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VecT8Entry {
    pub(crate) ptr: *const u8,
    pub(crate) scales: *const f32,
    pub(crate) cand_idx: u16,
    pub(crate) count: u8,
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn eval_16chunks_neon_fast_t8<const DO_PF: bool>(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    d0: *const u8,
    d1: *const u8,
    pf0: *const u8,
    pf1: *const u8,
    cl_offs: &[usize],
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> (
    core::arch::aarch64::int8x16_t,
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
) {
    use core::arch::aarch64::*;
    let mask0f = vdupq_n_u8(0x0f);
    let mut dot16_lo = vdupq_n_s16(0);
    let mut dot16_hi = vdupq_n_s16(0);
    let mut cs8 = vdupq_n_s8(0);
    let mut pf_i = 0usize;
    let n_cl = cl_offs.len();

    for &e in nz_both {
        let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
        if DO_PF && pf_i < n_cl {
            let po = *cl_offs.get_unchecked(pf_i);
            pf_i += 1;
            core::arch::asm!(
                "prfm pldl2keep, [{p0}, {o}]",
                "prfm pldl2keep, [{p1}, {o}]",
                p0 = in(reg) pf0,
                p1 = in(reg) pf1,
                o = in(reg) po,
                options(nostack, preserves_flags),
            );
        }
        let bytes = vcombine_u8(vld1_u8(d0.add(off)), vld1_u8(d1.add(off)));
        let ulo = vandq_u8(bytes, mask0f);
        let vlo = vqtbl1q_s8(lut_val, ulo);
        let slo = vqtbl1q_s8(lut_sgn, ulo);
        let qvl16 = vdupq_n_s8(e.qv_lo);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vlo), vget_low_s8(qvl16));
        dot16_hi = vmlal_high_s8(dot16_hi, vlo, qvl16);
        cs8 = vmlaq_s8(cs8, slo, vdupq_n_s8(e.qw_lo));

        let vhi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
        let shi = vqtbl1q_s8(lut_sgn, vshrq_n_u8::<4>(bytes));
        let qvh16 = vdupq_n_s8(e.qv_hi);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vhi), vget_low_s8(qvh16));
        dot16_hi = vmlal_high_s8(dot16_hi, vhi, qvh16);
        cs8 = vmlaq_s8(cs8, shi, vdupq_n_s8(e.qw_hi));
    }
    for &e in nz_lo {
        let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
        if DO_PF && pf_i < n_cl {
            let po = *cl_offs.get_unchecked(pf_i);
            pf_i += 1;
            core::arch::asm!(
                "prfm pldl2keep, [{p0}, {o}]",
                "prfm pldl2keep, [{p1}, {o}]",
                p0 = in(reg) pf0,
                p1 = in(reg) pf1,
                o = in(reg) po,
                options(nostack, preserves_flags),
            );
        }
        let bytes = vcombine_u8(vld1_u8(d0.add(off)), vld1_u8(d1.add(off)));
        let u = vandq_u8(bytes, mask0f);
        let v = vqtbl1q_s8(lut_val, u);
        let s = vqtbl1q_s8(lut_sgn, u);
        let qv16 = vdupq_n_s8(e.qv);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
        dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
        cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
    }
    for &e in nz_hi {
        let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
        if DO_PF && pf_i < n_cl {
            let po = *cl_offs.get_unchecked(pf_i);
            pf_i += 1;
            core::arch::asm!(
                "prfm pldl2keep, [{p0}, {o}]",
                "prfm pldl2keep, [{p1}, {o}]",
                p0 = in(reg) pf0,
                p1 = in(reg) pf1,
                o = in(reg) po,
                options(nostack, preserves_flags),
            );
        }
        let bytes = vcombine_u8(vld1_u8(d0.add(off)), vld1_u8(d1.add(off)));
        let v = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
        let s = vqtbl1q_s8(lut_sgn, vshrq_n_u8::<4>(bytes));
        let qv16 = vdupq_n_s8(e.qv);
        dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
        dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
        cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
    }
    (cs8, dot16_lo, dot16_hi)
}

#[cfg(target_arch = "aarch64")]
#[cold]
#[inline(never)]
unsafe fn eval_16chunks_neon_wide_t8(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    d0: *const u8,
    d1: *const u8,
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> (
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
    core::arch::aarch64::int32x4_t,
) {
    use core::arch::aarch64::*;
    let mask0f = vdupq_n_u8(0x0f);
    let mut dot32_0 = vdupq_n_s32(0);
    let mut dot32_1 = vdupq_n_s32(0);
    let mut dot32_2 = vdupq_n_s32(0);
    let mut dot32_3 = vdupq_n_s32(0);
    let mut cs16_lo = vdupq_n_s16(0);
    let mut cs16_hi = vdupq_n_s16(0);

    for block in nz_both.chunks(15) {
        let mut dot16_lo = vdupq_n_s16(0);
        let mut dot16_hi = vdupq_n_s16(0);
        let mut cs8 = vdupq_n_s8(0);
        for &e in block {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vcombine_u8(vld1_u8(d0.add(off)), vld1_u8(d1.add(off)));
            let ulo = vandq_u8(bytes, mask0f);
            let vlo = vqtbl1q_s8(lut_val, ulo);
            let slo = vqtbl1q_s8(lut_sgn, ulo);
            let qvl16 = vdupq_n_s8(e.qv_lo);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vlo), vget_low_s8(qvl16));
            dot16_hi = vmlal_high_s8(dot16_hi, vlo, qvl16);
            cs8 = vmlaq_s8(cs8, slo, vdupq_n_s8(e.qw_lo));

            let vhi = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
            let shi = vqtbl1q_s8(lut_sgn, vshrq_n_u8::<4>(bytes));
            let qvh16 = vdupq_n_s8(e.qv_hi);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(vhi), vget_low_s8(qvh16));
            dot16_hi = vmlal_high_s8(dot16_hi, vhi, qvh16);
            cs8 = vmlaq_s8(cs8, shi, vdupq_n_s8(e.qw_hi));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16_lo));
        dot32_1 = vaddw_high_s16(dot32_1, dot16_lo);
        dot32_2 = vaddw_s16(dot32_2, vget_low_s16(dot16_hi));
        dot32_3 = vaddw_high_s16(dot32_3, dot16_hi);
        cs16_lo = vaddw_s8(cs16_lo, vget_low_s8(cs8));
        cs16_hi = vaddw_high_s8(cs16_hi, cs8);
    }
    for block in nz_lo.chunks(31) {
        let mut dot16_lo = vdupq_n_s16(0);
        let mut dot16_hi = vdupq_n_s16(0);
        let mut cs8 = vdupq_n_s8(0);
        for &e in block {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vcombine_u8(vld1_u8(d0.add(off)), vld1_u8(d1.add(off)));
            let u = vandq_u8(bytes, mask0f);
            let v = vqtbl1q_s8(lut_val, u);
            let s = vqtbl1q_s8(lut_sgn, u);
            let qv16 = vdupq_n_s8(e.qv);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
            dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
            cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16_lo));
        dot32_1 = vaddw_high_s16(dot32_1, dot16_lo);
        dot32_2 = vaddw_s16(dot32_2, vget_low_s16(dot16_hi));
        dot32_3 = vaddw_high_s16(dot32_3, dot16_hi);
        cs16_lo = vaddw_s8(cs16_lo, vget_low_s8(cs8));
        cs16_hi = vaddw_high_s8(cs16_hi, cs8);
    }
    for block in nz_hi.chunks(31) {
        let mut dot16_lo = vdupq_n_s16(0);
        let mut dot16_hi = vdupq_n_s16(0);
        let mut cs8 = vdupq_n_s8(0);
        for &e in block {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vcombine_u8(vld1_u8(d0.add(off)), vld1_u8(d1.add(off)));
            let v = vshrq_n_s8::<4>(vreinterpretq_s8_u8(bytes));
            let s = vqtbl1q_s8(lut_sgn, vshrq_n_u8::<4>(bytes));
            let qv16 = vdupq_n_s8(e.qv);
            dot16_lo = vmlal_s8(dot16_lo, vget_low_s8(v), vget_low_s8(qv16));
            dot16_hi = vmlal_high_s8(dot16_hi, v, qv16);
            cs8 = vmlaq_s8(cs8, s, vdupq_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16_lo));
        dot32_1 = vaddw_high_s16(dot32_1, dot16_lo);
        dot32_2 = vaddw_s16(dot32_2, vget_low_s16(dot16_hi));
        dot32_3 = vaddw_high_s16(dot32_3, dot16_hi);
        cs16_lo = vaddw_s8(cs16_lo, vget_low_s8(cs8));
        cs16_hi = vaddw_high_s8(cs16_hi, cs8);
    }
    (cs16_lo, cs16_hi, dot32_0, dot32_1, dot32_2, dot32_3)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn eval_8chunks_neon_t8(
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    d0: *const u8,
    fits_fast: bool,
    lut_val: core::arch::aarch64::int8x16_t,
    lut_sgn: core::arch::aarch64::int8x16_t,
) -> ([i16; 8], [i32; 8], i32) {
    use core::arch::aarch64::*;
    let mask0f = vdup_n_u8(0x0f);
    if fits_fast {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in nz_both {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vld1_u8(d0.add(off));
            let ulo = vand_u8(bytes, mask0f);
            let vlo = vqtbl1_s8(lut_val, ulo);
            let slo = vqtbl1_s8(lut_sgn, ulo);
            dot16 = vmlal_s8(dot16, vlo, vdup_n_s8(e.qv_lo));
            cs8 = vmla_s8(cs8, slo, vdup_n_s8(e.qw_lo));

            let vhi = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let shi = vqtbl1_s8(lut_sgn, vshr_n_u8::<4>(bytes));
            dot16 = vmlal_s8(dot16, vhi, vdup_n_s8(e.qv_hi));
            cs8 = vmla_s8(cs8, shi, vdup_n_s8(e.qw_hi));
        }
        for &e in nz_lo {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vld1_u8(d0.add(off));
            let u = vand_u8(bytes, mask0f);
            let v = vqtbl1_s8(lut_val, u);
            let s = vqtbl1_s8(lut_sgn, u);
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        for &e in nz_hi {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vld1_u8(d0.add(off));
            let v = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let s = vqtbl1_s8(lut_sgn, vshr_n_u8::<4>(bytes));
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        let max_cs = vmaxv_s8(cs8) as i32;
        if max_cs <= 0 {
            return ([0i16; 8], [0i32; 8], max_cs);
        }
        let mut dots = [0i32; 8];
        vst1q_s32(dots.as_mut_ptr(), vmovl_s16(vget_low_s16(dot16)));
        vst1q_s32(dots.as_mut_ptr().add(4), vmovl_high_s16(dot16));
        let mut cs16_arr = [0i16; 8];
        vst1q_s16(cs16_arr.as_mut_ptr(), vmovl_s8(cs8));
        return (cs16_arr, dots, max_cs);
    }
    let mut dot32_0 = vdupq_n_s32(0);
    let mut dot32_1 = vdupq_n_s32(0);
    let mut cs16 = vdupq_n_s16(0);
    for block in nz_both.chunks(15) {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in block {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vld1_u8(d0.add(off));
            let ulo = vand_u8(bytes, mask0f);
            let vlo = vqtbl1_s8(lut_val, ulo);
            let slo = vqtbl1_s8(lut_sgn, ulo);
            dot16 = vmlal_s8(dot16, vlo, vdup_n_s8(e.qv_lo));
            cs8 = vmla_s8(cs8, slo, vdup_n_s8(e.qw_lo));

            let vhi = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let shi = vqtbl1_s8(lut_sgn, vshr_n_u8::<4>(bytes));
            dot16 = vmlal_s8(dot16, vhi, vdup_n_s8(e.qv_hi));
            cs8 = vmla_s8(cs8, shi, vdup_n_s8(e.qw_hi));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16));
        dot32_1 = vaddw_high_s16(dot32_1, dot16);
        cs16 = vaddw_s8(cs16, cs8);
    }
    for block in nz_lo.chunks(31) {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in block {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vld1_u8(d0.add(off));
            let u = vand_u8(bytes, mask0f);
            let v = vqtbl1_s8(lut_val, u);
            let s = vqtbl1_s8(lut_sgn, u);
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16));
        dot32_1 = vaddw_high_s16(dot32_1, dot16);
        cs16 = vaddw_s8(cs16, cs8);
    }
    for block in nz_hi.chunks(31) {
        let mut dot16 = vdupq_n_s16(0);
        let mut cs8 = vdup_n_s8(0);
        for &e in block {
            let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
            let bytes = vld1_u8(d0.add(off));
            let v = vshr_n_s8::<4>(vreinterpret_s8_u8(bytes));
            let s = vqtbl1_s8(lut_sgn, vshr_n_u8::<4>(bytes));
            dot16 = vmlal_s8(dot16, v, vdup_n_s8(e.qv));
            cs8 = vmla_s8(cs8, s, vdup_n_s8(e.qw));
        }
        dot32_0 = vaddw_s16(dot32_0, vget_low_s16(dot16));
        dot32_1 = vaddw_high_s16(dot32_1, dot16);
        cs16 = vaddw_s8(cs16, cs8);
    }
    let max_cs = vmaxvq_s16(cs16) as i32;
    if max_cs <= 0 {
        return ([0i16; 8], [0i32; 8], max_cs);
    }
    let mut dots = [0i32; 8];
    vst1q_s32(dots.as_mut_ptr(), dot32_0);
    vst1q_s32(dots.as_mut_ptr().add(4), dot32_1);
    let mut cs16_arr = [0i16; 8];
    vst1q_s16(cs16_arr.as_mut_ptr(), cs16);
    (cs16_arr, dots, max_cs)
}

/// Evaluate exact `(cs, cos)` over compact `T8`-interleaved 8-chunk doc entries (plus `<8` tail
/// chunks in strict ascending order), writing branchlessly into `out` and returning `max_cs`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn eval_vec_t8_batch_nz(
    entries: &[VecT8Entry],
    meta: QuerySparseMeta,
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    out: &mut Vec<VecCand>,
) -> i32 {
    let ne = entries.len();
    if ne == 0 {
        return 0;
    }
    out.reserve(ne * 8 + 1);
    let base_ptr = out.as_mut_ptr();
    let mut dst = base_ptr.add(out.len());
    let mut max_cs = 0i32;
    let mut idx = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        const LUT_VAL_ARR: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
        const LUT_SGN_ARR: [i8; 16] = [0, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1];
        let lut_val = vld1q_s8(LUT_VAL_ARR.as_ptr());
        let lut_sgn = vld1q_s8(LUT_SGN_ARR.as_ptr());
        let fits_fast = meta.fits_fast;

        const T8_PF_DIST: usize = 8;
        let pf_dist: usize = T8_PF_DIST;
        let t8_cl_mask = meta.t8_cl_mask;
        // Deduplicated 128B cache-line offsets (`cl << 7`) for exact T8 warm-up & per-pair L2 prefetch.
        let mut cl_offs_u = [std::mem::MaybeUninit::<usize>::uninit(); 64];
        let mut n_cl = 0usize;
        {
            let mut m = t8_cl_mask;
            while m != 0 {
                let cl = m.trailing_zeros() as usize;
                m &= m - 1;
                cl_offs_u[n_cl].write(cl << 7);
                n_cl += 1;
            }
        }
        let cl_offs: &[usize] = std::slice::from_raw_parts(cl_offs_u.as_ptr() as *const usize, n_cl);
        {
            let w_end = ne.min(pf_dist);
            for w in 0..w_end {
                let ent = *entries.get_unchecked(w);
                if ent.count == 8 {
                    let dp = ent.ptr;
                    for &off in cl_offs {
                        core::arch::asm!("prfm pldl2keep, [{p}, {o}]", p = in(reg) dp, o = in(reg) off, options(nostack, preserves_flags));
                    }
                }
            }
        }

        while idx < ne {
            let e0 = *entries.get_unchecked(idx);
            if e0.count == 8 {
                if idx + 1 < ne && entries.get_unchecked(idx + 1).count == 8 {
                    let e1 = *entries.get_unchecked(idx + 1);
                    if fits_fast {
                        let (cs8, dot16_lo, dot16_hi) = if pf_dist > 0 && idx + pf_dist + 1 < ne {
                            let pe0 = *entries.get_unchecked(idx + pf_dist);
                            let pe1 = *entries.get_unchecked(idx + pf_dist + 1);
                            if pe0.count == 8 && pe1.count == 8 {
                                eval_16chunks_neon_fast_t8::<true>(
                                    nz_both, nz_lo, nz_hi, e0.ptr, e1.ptr, pe0.ptr, pe1.ptr, cl_offs, lut_val, lut_sgn,
                                )
                            } else {
                                eval_16chunks_neon_fast_t8::<false>(
                                    nz_both, nz_lo, nz_hi, e0.ptr, e1.ptr, std::ptr::null(), std::ptr::null(), &[], lut_val, lut_sgn,
                                )
                            }
                        } else {
                            eval_16chunks_neon_fast_t8::<false>(
                                nz_both, nz_lo, nz_hi, e0.ptr, e1.ptr, std::ptr::null(), std::ptr::null(), &[], lut_val, lut_sgn,
                            )
                        };
                        let batch_max = vmaxvq_s8(cs8) as i32;
                        if batch_max > 0 {
                            if batch_max > max_cs {
                                max_cs = batch_max;
                            }
                            let mut cs_arr = [0i8; 16];
                            vst1q_s8(cs_arr.as_mut_ptr(), cs8);
                            let mut cos_arr = [0.0f32; 16];
                            let cp = cos_arr.as_mut_ptr();
                            vst1q_f32(cp, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot16_lo))), vld1q_f32(e0.scales)));
                            vst1q_f32(cp.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(dot16_lo)), vld1q_f32(e0.scales.add(4))));
                            vst1q_f32(cp.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot16_hi))), vld1q_f32(e1.scales)));
                            vst1q_f32(cp.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(dot16_hi)), vld1q_f32(e1.scales.add(4))));
                            let c0 = e0.cand_idx;
                            let c1 = e1.cand_idx;
                            if vminvq_s8(cs8) > 0 {
                                for k in 0..8 {
                                    dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: c0, cs: cs_arr[k] as i16 });
                                }
                                for k in 8..16 {
                                    dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: c1, cs: cs_arr[k] as i16 });
                                }
                                dst = dst.add(16);
                            } else {
                                for k in 0..8 {
                                    let csk = cs_arr[k] as i32;
                                    dst.write(VecCand { cos: cos_arr[k], cand_idx: c0, cs: csk as i16 });
                                    dst = dst.add((csk > 0) as usize);
                                }
                                for k in 8..16 {
                                    let csk = cs_arr[k] as i32;
                                    dst.write(VecCand { cos: cos_arr[k], cand_idx: c1, cs: csk as i16 });
                                    dst = dst.add((csk > 0) as usize);
                                }
                            }
                        }
                    } else {
                        let (cs16_lo, cs16_hi, d0v, d1v, d2v, d3v) = eval_16chunks_neon_wide_t8(
                            nz_both, nz_lo, nz_hi, e0.ptr, e1.ptr, lut_val, lut_sgn,
                        );
                        let batch_max = vmaxvq_s16(vmaxq_s16(cs16_lo, cs16_hi)) as i32;
                        if batch_max > 0 {
                            if batch_max > max_cs {
                                max_cs = batch_max;
                            }
                            let mut cs_arr = [0i16; 16];
                            vst1q_s16(cs_arr.as_mut_ptr(), cs16_lo);
                            vst1q_s16(cs_arr.as_mut_ptr().add(8), cs16_hi);
                            let mut cos_arr = [0.0f32; 16];
                            let cp = cos_arr.as_mut_ptr();
                            vst1q_f32(cp, vmulq_f32(vcvtq_f32_s32(d0v), vld1q_f32(e0.scales)));
                            vst1q_f32(cp.add(4), vmulq_f32(vcvtq_f32_s32(d1v), vld1q_f32(e0.scales.add(4))));
                            vst1q_f32(cp.add(8), vmulq_f32(vcvtq_f32_s32(d2v), vld1q_f32(e1.scales)));
                            vst1q_f32(cp.add(12), vmulq_f32(vcvtq_f32_s32(d3v), vld1q_f32(e1.scales.add(4))));
                            let c0 = e0.cand_idx;
                            let c1 = e1.cand_idx;
                            for k in 0..8 {
                                let csk = cs_arr[k] as i32;
                                dst.write(VecCand { cos: cos_arr[k], cand_idx: c0, cs: cs_arr[k] });
                                dst = dst.add((csk > 0) as usize);
                            }
                            for k in 8..16 {
                                let csk = cs_arr[k] as i32;
                                dst.write(VecCand { cos: cos_arr[k], cand_idx: c1, cs: cs_arr[k] });
                                dst = dst.add((csk > 0) as usize);
                            }
                        }
                    }
                    idx += 2;
                    continue;
                }
                let (cs, dots, batch_max) = eval_8chunks_neon_t8(
                    nz_both, nz_lo, nz_hi, e0.ptr, fits_fast, lut_val, lut_sgn,
                );
                if batch_max > 0 {
                    if batch_max > max_cs {
                        max_cs = batch_max;
                    }
                    for k in 0..8 {
                        let csk = cs[k] as i32;
                        dst.write(VecCand { cos: (dots[k] as f32) * *e0.scales.add(k), cand_idx: e0.cand_idx, cs: cs[k] });
                        dst = dst.add((csk > 0) as usize);
                    }
                }
                idx += 1;
                continue;
            }
            for k in 0..e0.count as usize {
                let d = &*(e0.ptr.add(k * (VEC_DIM / 2)) as *const [u8; VEC_DIM / 2]);
                let (csk, dot) = eval_1chunk_slice(nz_both, nz_lo, nz_hi, d);
                if csk > max_cs {
                    max_cs = csk;
                }
                dst.write(VecCand { cos: (dot as f32) * *e0.scales.add(k), cand_idx: e0.cand_idx, cs: csk as i16 });
                dst = dst.add((csk > 0) as usize);
            }
            idx += 1;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = meta;
        while idx < ne {
            let e0 = *entries.get_unchecked(idx);
            if e0.count == 8 {
                let mut cs = [0i32; 8];
                let mut dots = [0i32; 8];
                for &e in nz_both {
                    let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
                    let qvl = e.qv_lo as i32;
                    let qwl = e.qw_lo as i32;
                    let qvh = e.qv_hi as i32;
                    let qwh = e.qw_hi as i32;
                    for k in 0..8 {
                        let b = *e0.ptr.add(off + k);
                        let vlo = (((b << 4) as i8) >> 4) as i32;
                        let vhi = ((b as i8) >> 4) as i32;
                        dots[k] += qvl * vlo + qvh * vhi;
                        cs[k] += if vlo > 0 { qwl } else if vlo < 0 { -qwl } else { 0 };
                        cs[k] += if vhi > 0 { qwh } else if vhi < 0 { -qwh } else { 0 };
                    }
                }
                for &e in nz_lo {
                    let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
                    let qv = e.qv as i32;
                    let qw = e.qw as i32;
                    for k in 0..8 {
                        let v = (((*e0.ptr.add(off + k) << 4) as i8) >> 4) as i32;
                        dots[k] += qv * v;
                        cs[k] += if v > 0 { qw } else if v < 0 { -qw } else { 0 };
                    }
                }
                for &e in nz_hi {
                    let off = ((e.idx as usize) & ((VEC_DIM / 2) - 1)) << 3;
                    let qv = e.qv as i32;
                    let qw = e.qw as i32;
                    for k in 0..8 {
                        let v = ((*e0.ptr.add(off + k) as i8) >> 4) as i32;
                        dots[k] += qv * v;
                        cs[k] += if v > 0 { qw } else if v < 0 { -qw } else { 0 };
                    }
                }
                for k in 0..8 {
                    let csk = cs[k];
                    if csk > max_cs {
                        max_cs = csk;
                    }
                    dst.write(VecCand { cos: (dots[k] as f32) * *e0.scales.add(k), cand_idx: e0.cand_idx, cs: csk as i16 });
                    dst = dst.add((csk > 0) as usize);
                }
            } else {
                for k in 0..e0.count as usize {
                    let d = &*(e0.ptr.add(k * (VEC_DIM / 2)) as *const [u8; VEC_DIM / 2]);
                    let (csk, dot) = eval_1chunk_slice(nz_both, nz_lo, nz_hi, d);
                    if csk > max_cs {
                        max_cs = csk;
                    }
                    dst.write(VecCand { cos: (dot as f32) * *e0.scales.add(k), cand_idx: e0.cand_idx, cs: csk as i16 });
                    dst = dst.add((csk > 0) as usize);
                }
            }
            idx += 1;
        }
    }

    out.set_len(dst.offset_from(base_ptr) as usize);
    max_cs
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_vec_chunk_soa_nz_inner<const TRACK_CI: bool>(
    chunks: &VecChunkBatch,
    same_cand_implies_contig: bool,
    meta: QuerySparseMeta,
    nz_both: &[NzBothEntry],
    nz_lo: &[NzEntry],
    nz_hi: &[NzEntry],
    out: &mut Vec<VecCand>,
    mut out_ci: Option<&mut Vec<u32>>,
) -> i32 {
    let n = chunks.len();
    if n == 0 {
        return 0;
    }
    debug_assert_eq!(chunks.scales.len(), n);
    debug_assert_eq!(chunks.cand_idxs.len(), n);

    out.reserve(n + 1);
    let base_ptr = out.as_mut_ptr();
    let mut dst = base_ptr.add(out.len());
    let (ci_base, mut ci_dst) = if TRACK_CI {
        let v = out_ci.as_deref_mut().unwrap();
        v.reserve(n + 1);
        let b = v.as_mut_ptr();
        (b, b.add(v.len()))
    } else {
        (std::ptr::null_mut(), std::ptr::null_mut())
    };

    let ptrs_base = chunks.ptrs.as_ptr();
    let scales_base = chunks.scales.as_ptr();
    let cands_base = chunks.cand_idxs.as_ptr();

    let mut max_cs = 0i32;
    let mut idx = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        const LUT_VAL_ARR: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
        const LUT_SGN_ARR: [i8; 16] = [0, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1];
        let lut_val = vld1q_s8(LUT_VAL_ARR.as_ptr());
        let lut_sgn = vld1q_s8(LUT_SGN_ARR.as_ptr());

        let fits_fast = meta.fits_fast;
        let cl_mask = meta.cl_mask;
        let mut cl_offs = [0usize; 8];
        let mut n_cl = 0usize;
        {
            let mut m = cl_mask;
            while m != 0 {
                cl_offs[n_cl] = (m.trailing_zeros() as usize) << 7;
                n_cl += 1;
                m &= m - 1;
            }
        }
        let cl_slice = &cl_offs[..n_cl];
        #[inline(always)]
        unsafe fn prefetch_batch_l2(
            ptrs_base: *const *const u8,
            cands_base: *const u16,
            same_cand_implies_contig: bool,
            base_idx: usize,
            cl_offs: &[usize],
        ) {
            let np = ptrs_base.add(base_idx);
            let nc = cands_base.add(base_idx);
            if same_cand_implies_contig
                && (*nc == *nc.add(3))
                & (*nc.add(4) == *nc.add(7))
                & (*nc.add(8) == *nc.add(11))
                & (*nc.add(12) == *nc.add(15))
            {
                let b0 = *np;
                let b1 = *np.add(4);
                let b2 = *np.add(8);
                let b3 = *np.add(12);
                for &off in cl_offs {
                    let p0 = b0.add(off);
                    let p1 = b1.add(off);
                    let p2 = b2.add(off);
                    let p3 = b3.add(off);
                    core::arch::asm!(
                        "prfm pldl2keep, [{p0}]",
                        "prfm pldl2keep, [{p0}, #1024]",
                        "prfm pldl2keep, [{p0}, #2048]",
                        "prfm pldl2keep, [{p0}, #3072]",
                        "prfm pldl2keep, [{p1}]",
                        "prfm pldl2keep, [{p1}, #1024]",
                        "prfm pldl2keep, [{p1}, #2048]",
                        "prfm pldl2keep, [{p1}, #3072]",
                        "prfm pldl2keep, [{p2}]",
                        "prfm pldl2keep, [{p2}, #1024]",
                        "prfm pldl2keep, [{p2}, #2048]",
                        "prfm pldl2keep, [{p2}, #3072]",
                        "prfm pldl2keep, [{p3}]",
                        "prfm pldl2keep, [{p3}, #1024]",
                        "prfm pldl2keep, [{p3}, #2048]",
                        "prfm pldl2keep, [{p3}, #3072]",
                        p0 = in(reg) p0,
                        p1 = in(reg) p1,
                        p2 = in(reg) p2,
                        p3 = in(reg) p3,
                        options(nostack, preserves_flags),
                    );
                }
            } else {
                for k in 0..16 {
                    let p = *np.add(k);
                    for &off in cl_offs {
                        core::arch::asm!(
                            "prfm pldl2keep, [{a}]",
                            a = in(reg) p.add(off),
                            options(nostack, preserves_flags),
                        );
                    }
                }
            }
        }

        // Warm-up prefetch the first 2 batches (32 chunks) into L2 before entering the main loop.
        let mut warm = 0usize;
        while warm + 16 <= n && warm < 32 {
            prefetch_batch_l2(ptrs_base, cands_base, same_cand_implies_contig, warm, cl_slice);
            warm += 16;
        }

        if fits_fast {
            while idx + 16 <= n {
                if idx + 48 <= n {
                    prefetch_batch_l2(ptrs_base, cands_base, same_cand_implies_contig, idx + 32, cl_slice);
                }
                let c_ptr = cands_base.add(idx);
                let contig_4x4 = same_cand_implies_contig
                    && (*c_ptr == *c_ptr.add(3))
                    & (*c_ptr.add(4) == *c_ptr.add(7))
                    & (*c_ptr.add(8) == *c_ptr.add(11))
                    & (*c_ptr.add(12) == *c_ptr.add(15));
                if !contig_4x4 && same_cand_implies_contig && *c_ptr != *c_ptr.add(3) {
                    // Drain the 1..3 remaining tail chunks of a short doc so subsequent 8-chunk
                    // docs stay 4-aligned and hit the zero-spill `4x4` NEON gather path.
                    let cur_cand = *c_ptr;
                    while idx < n && *cands_base.add(idx) == cur_cand {
                        let d = &*(*ptrs_base.add(idx) as *const [u8; VEC_DIM / 2]);
                        let (csk, dot) = eval_1chunk_slice(nz_both, nz_lo, nz_hi, d);
                        if csk > max_cs {
                            max_cs = csk;
                        }
                        let keep = (csk > 0) as usize;
                        dst.write(VecCand {
                            cos: (dot as f32) * *scales_base.add(idx),
                            cand_idx: cur_cand,
                            cs: csk as i16,
                        });
                        dst = dst.add(keep);
                        if TRACK_CI {
                            ci_dst.write(idx as u32);
                            ci_dst = ci_dst.add(keep);
                        }
                        idx += 1;
                    }
                    continue;
                }
                let p_arr = &*(ptrs_base.add(idx) as *const [*const u8; 16]);
                let (cs8, dot16_lo, dot16_hi) = if contig_4x4 {
                    eval_16chunks_neon_fast_4x4(
                        nz_both,
                        nz_lo,
                        nz_hi,
                        p_arr[0],
                        p_arr[4],
                        p_arr[8],
                        p_arr[12],
                        lut_val,
                        lut_sgn,
                    )
                } else {
                    eval_16chunks_neon_fast(nz_both, nz_lo, nz_hi, p_arr, lut_val, lut_sgn)
                };
                let batch_max = vmaxvq_s8(cs8) as i32;
                if batch_max > 0 {
                    if batch_max > max_cs {
                        max_cs = batch_max;
                    }
                    let mut cs_arr = [0i8; 16];
                    vst1q_s8(cs_arr.as_mut_ptr(), cs8);
                    let sp = scales_base.add(idx);
                    let mut cos_arr = [0.0f32; 16];
                    let cp = cos_arr.as_mut_ptr();
                    vst1q_f32(
                        cp,
                        vmulq_f32(
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot16_lo))),
                            vld1q_f32(sp),
                        ),
                    );
                    vst1q_f32(
                        cp.add(4),
                        vmulq_f32(
                            vcvtq_f32_s32(vmovl_high_s16(dot16_lo)),
                            vld1q_f32(sp.add(4)),
                        ),
                    );
                    vst1q_f32(
                        cp.add(8),
                        vmulq_f32(
                            vcvtq_f32_s32(vmovl_s16(vget_low_s16(dot16_hi))),
                            vld1q_f32(sp.add(8)),
                        ),
                    );
                    vst1q_f32(
                        cp.add(12),
                        vmulq_f32(
                            vcvtq_f32_s32(vmovl_high_s16(dot16_hi)),
                            vld1q_f32(sp.add(12)),
                        ),
                    );
                    if !TRACK_CI && vminvq_s8(cs8) > 0 {
                        if contig_4x4 {
                            let c0 = *c_ptr;
                            let c1 = *c_ptr.add(4);
                            let c2 = *c_ptr.add(8);
                            let c3 = *c_ptr.add(12);
                            for k in 0..4 {
                                dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: c0, cs: cs_arr[k] as i16 });
                            }
                            for k in 4..8 {
                                dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: c1, cs: cs_arr[k] as i16 });
                            }
                            for k in 8..12 {
                                dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: c2, cs: cs_arr[k] as i16 });
                            }
                            for k in 12..16 {
                                dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: c3, cs: cs_arr[k] as i16 });
                            }
                        } else {
                            for k in 0..16 {
                                dst.add(k).write(VecCand { cos: cos_arr[k], cand_idx: *c_ptr.add(k), cs: cs_arr[k] as i16 });
                            }
                        }
                        dst = dst.add(16);
                    } else {
                        for k in 0..16 {
                            let csk = cs_arr[k] as i32;
                            let keep = (csk > 0) as usize;
                            dst.write(VecCand {
                                cos: cos_arr[k],
                                cand_idx: *c_ptr.add(k),
                                cs: csk as i16,
                            });
                            dst = dst.add(keep);
                            if TRACK_CI {
                                ci_dst.write((idx + k) as u32);
                                ci_dst = ci_dst.add(keep);
                            }
                        }
                    }
                }
                idx += 16;
            }
        } else {
            while idx + 16 <= n {
                if idx + 48 <= n {
                    prefetch_batch_l2(ptrs_base, cands_base, same_cand_implies_contig, idx + 32, cl_slice);
                }
                let p_arr = &*(ptrs_base.add(idx) as *const [*const u8; 16]);
                let c_ptr = cands_base.add(idx);
                let contig_4x4 = same_cand_implies_contig
                    && (*c_ptr == *c_ptr.add(3))
                    & (*c_ptr.add(4) == *c_ptr.add(7))
                    & (*c_ptr.add(8) == *c_ptr.add(11))
                    & (*c_ptr.add(12) == *c_ptr.add(15));
                let (cs16_lo, cs16_hi, d0, d1, d2, d3) = eval_16chunks_neon_wide(
                    nz_both,
                    nz_lo,
                    nz_hi,
                    p_arr,
                    contig_4x4,
                    lut_val,
                    lut_sgn,
                );
                let batch_max = vmaxvq_s16(vmaxq_s16(cs16_lo, cs16_hi)) as i32;
                if batch_max > 0 {
                    if batch_max > max_cs {
                        max_cs = batch_max;
                    }
                    let mut cs_arr = [0i16; 16];
                    vst1q_s16(cs_arr.as_mut_ptr(), cs16_lo);
                    vst1q_s16(cs_arr.as_mut_ptr().add(8), cs16_hi);
                    let sp = scales_base.add(idx);
                    let mut cos_arr = [0.0f32; 16];
                    let cp = cos_arr.as_mut_ptr();
                    vst1q_f32(cp, vmulq_f32(vcvtq_f32_s32(d0), vld1q_f32(sp)));
                    vst1q_f32(cp.add(4), vmulq_f32(vcvtq_f32_s32(d1), vld1q_f32(sp.add(4))));
                    vst1q_f32(cp.add(8), vmulq_f32(vcvtq_f32_s32(d2), vld1q_f32(sp.add(8))));
                    vst1q_f32(cp.add(12), vmulq_f32(vcvtq_f32_s32(d3), vld1q_f32(sp.add(12))));
                    for k in 0..16 {
                        let csk = cs_arr[k] as i32;
                        let keep = (csk > 0) as usize;
                        dst.write(VecCand {
                            cos: cos_arr[k],
                            cand_idx: *c_ptr.add(k),
                            cs: cs_arr[k],
                        });
                        dst = dst.add(keep);
                        if TRACK_CI {
                            ci_dst.write((idx + k) as u32);
                            ci_dst = ci_dst.add(keep);
                        }
                    }
                }
                idx += 16;
            }
        }

        if idx + 8 <= n {
            let p_arr = &*(ptrs_base.add(idx) as *const [*const u8; 8]);
            let c_ptr = cands_base.add(idx);
            let sp = scales_base.add(idx);
            let (cs, dots, batch_max) =
                eval_8chunks_neon(nz_both, nz_lo, nz_hi, p_arr, fits_fast, lut_val, lut_sgn);
            if batch_max > 0 {
                if batch_max > max_cs {
                    max_cs = batch_max;
                }
                for k in 0..8 {
                    let csk = cs[k] as i32;
                    let keep = (csk > 0) as usize;
                    dst.write(VecCand {
                        cos: (dots[k] as f32) * *sp.add(k),
                        cand_idx: *c_ptr.add(k),
                        cs: cs[k],
                    });
                    dst = dst.add(keep);
                    if TRACK_CI {
                        ci_dst.write((idx + k) as u32);
                        ci_dst = ci_dst.add(keep);
                    }
                }
            }
            idx += 8;
        }
    }

    while idx + 4 <= n {
        let d0 = &*(*ptrs_base.add(idx) as *const [u8; VEC_DIM / 2]);
        let d1 = &*(*ptrs_base.add(idx + 1) as *const [u8; VEC_DIM / 2]);
        let d2 = &*(*ptrs_base.add(idx + 2) as *const [u8; VEC_DIM / 2]);
        let d3 = &*(*ptrs_base.add(idx + 3) as *const [u8; VEC_DIM / 2]);
        let (cs, dots) = eval_4chunks_slices(nz_both, nz_lo, nz_hi, d0, d1, d2, d3);
        for k in 0..4 {
            let csk = cs[k];
            if csk > max_cs {
                max_cs = csk;
            }
            let keep = (csk > 0) as usize;
            dst.write(VecCand {
                cos: (dots[k] as f32) * *scales_base.add(idx + k),
                cand_idx: *cands_base.add(idx + k),
                cs: csk as i16,
            });
            dst = dst.add(keep);
            if TRACK_CI {
                ci_dst.write((idx + k) as u32);
                ci_dst = ci_dst.add(keep);
            }
        }
        idx += 4;
    }

    while idx < n {
        let d = &*(*ptrs_base.add(idx) as *const [u8; VEC_DIM / 2]);
        let (csk, dot) = eval_1chunk_slice(nz_both, nz_lo, nz_hi, d);
        if csk > max_cs {
            max_cs = csk;
        }
        let keep = (csk > 0) as usize;
        dst.write(VecCand {
            cos: (dot as f32) * *scales_base.add(idx),
            cand_idx: *cands_base.add(idx),
            cs: csk as i16,
        });
        dst = dst.add(keep);
        if TRACK_CI {
            ci_dst.write(idx as u32);
            ci_dst = ci_dst.add(keep);
        }
        idx += 1;
    }

    out.set_len(dst.offset_from(base_ptr) as usize);
    if TRACK_CI {
        if let Some(v) = out_ci {
            v.set_len(ci_dst.offset_from(ci_base) as usize);
        }
    }
    max_cs
}

fn build_vec_doc_offsets(num_docs: usize, vec_doc_ids: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut counts = vec![0u32; num_docs];
    let mut monotonic = true;
    let mut prev = 0u32;
    for (i, &di) in vec_doc_ids.iter().enumerate() {
        if i > 0 && di < prev {
            monotonic = false;
        }
        prev = di;
        let d = di as usize;
        if d < num_docs {
            counts[d] += 1;
        }
    }
    let mut offsets = vec![0u32; num_docs + 1];
    let mut acc = 0u32;
    for d in 0..num_docs {
        offsets[d] = acc;
        acc += counts[d];
    }
    offsets[num_docs] = acc;
    if monotonic {
        return (offsets, Vec::new());
    }
    let mut cursor = offsets[..num_docs].to_vec();
    let mut indices = vec![0u32; acc as usize];
    for (vi, &di) in vec_doc_ids.iter().enumerate() {
        let d = di as usize;
        if d < num_docs {
            let pos = cursor[d] as usize;
            indices[pos] = vi as u32;
            cursor[d] += 1;
        }
    }
    (offsets, indices)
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

fn cosine_top_k_raw(meta: &StoreMeta, raw: &LoadedVectorsRaw, qvec: &[i8; VEC_DIM], k: usize) -> Vec<Hit> {
    if !raw.is_t8 {
        return cosine_top_k(meta, &raw.vecs, qvec, k);
    }
    let vecs = &raw.vecs;
    let n_docs = meta.num_docs as usize;
    let n_vecs = vecs.num_vecs as usize;
    if n_docs == 0 || n_vecs == 0 || k == 0 {
        return Vec::new();
    }
    let mut q_lo = [0i8; VEC_DIM / 2];
    let mut q_hi = [0i8; VEC_DIM / 2];
    for i in 0..(VEC_DIM / 2) {
        q_lo[i] = qvec[2 * i];
        q_hi[i] = qvec[2 * i + 1];
    }
    let mut best_scores = vec![f32::NEG_INFINITY; n_docs];
    let mut tmp = [0u8; VEC_DIM / 2];
    for vi in 0..n_vecs {
        raw.copy_chunk(vi, &mut tmp);
        let dot = (dot_q8_d4(&q_lo, &q_hi, &tmp) as f32) * vecs.scales[vi];
        let di = vecs.vec_doc_ids[vi] as usize;
        if dot > best_scores[di] {
            best_scores[di] = dot;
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

fn build_interleaved_bitplanes_raw(raw: &LoadedVectorsRaw) -> Vec<[u64; 2]> {
    if !raw.is_t8 {
        return build_interleaved_bitplanes(&raw.vecs.vectors_i4, raw.vecs.num_vecs as usize);
    }
    let num_vecs = raw.vecs.num_vecs as usize;
    let num_tiles = (num_vecs + BITPLANE_TILE - 1) / BITPLANE_TILE;
    let mut bits_pn = vec![[0u64; 2]; num_tiles * BITPLANE_WORDS * BITPLANE_TILE];
    let mut src = [0u8; VEC_DIM / 2];
    for vi in 0..num_vecs {
        let tile = vi / BITPLANE_TILE;
        let local = vi % BITPLANE_TILE;
        let tile_base = tile * BITPLANE_WORDS * BITPLANE_TILE;
        raw.copy_chunk(vi, &mut src);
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
                if lo > 0 { pb |= bit_lo; } else if lo < 0 { nb |= bit_lo; }
                if hi > 0 { pb |= bit_hi; } else if hi < 0 { nb |= bit_hi; }
            }
            bits_pn[tile_base + w * BITPLANE_TILE + local] = [pb, nb];
        }
    }
    bits_pn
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

/// Batched multi-query tiled ternary bitplane scan: iterates each tile of `bits_pn` ONCE while
/// scoring all active sub-queries against the L1-hot tile buffer.
fn coarse_bitplane_scan_multi(
    vecs: &VectorsData,
    bits_pn: &[[u64; 2]],
    q_words_list: &[Vec<QueryWordMask>],
    top_m: usize,
) -> Vec<Vec<(u32, i32)>> {
    let n_q = q_words_list.len();
    let mut results = vec![Vec::new(); n_q];
    let n_vecs = vecs.num_vecs as usize;
    if n_q == 0 || n_vecs == 0 || top_m == 0 {
        return results;
    }
    let active: Vec<usize> = (0..n_q)
        .filter(|&qi| !q_words_list[qi].is_empty())
        .collect();
    if active.is_empty() {
        return results;
    }
    if active.len() == 1 {
        let qi = active[0];
        results[qi] = coarse_bitplane_scan(vecs, bits_pn, &q_words_list[qi], top_m);
        return results;
    }

    let n_act = active.len();
    let cmp_c = |a: &(u32, i32), b: &(u32, i32)| -> Ordering {
        b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    // Group active `(word_idx -> [(ai, &QueryWordMask)])` so each word column in a tile is read ONCE.
    let mut by_word: Vec<Vec<(usize, &QueryWordMask)>> = vec![Vec::new(); BITPLANE_WORDS];
    for (ai, &qi) in active.iter().enumerate() {
        for qm in &q_words_list[qi] {
            if qm.w < BITPLANE_WORDS {
                by_word[qm.w].push((ai, qm));
            }
        }
    }

    let num_tiles = (n_vecs + BITPLANE_TILE - 1) / BITPLANE_TILE;

    let scan_tile_range = |t_lo: usize, t_hi: usize| -> Vec<Vec<(u32, i32)>> {
        let mut coarse_lists: Vec<Vec<(u32, i32)>> =
            (0..n_act).map(|_| Vec::with_capacity(top_m * 4)).collect();
        let mut min_thresh: Vec<i32> = vec![1; n_act];
        let mut tile_scores: Vec<[i16; BITPLANE_TILE]> = vec![[0i16; BITPLANE_TILE]; n_act];

        for tile in t_lo..t_hi {
            let base_vi = tile * BITPLANE_TILE;
            let len = (n_vecs - base_vi).min(BITPLANE_TILE);
            for ai in 0..n_act {
                tile_scores[ai][..len].fill(0);
            }
            let tile_base = tile * BITPLANE_WORDS * BITPLANE_TILE;

            for (w, qms) in by_word.iter().enumerate() {
                if qms.is_empty() {
                    continue;
                }
                let col = &bits_pn[tile_base + w * BITPLANE_TILE..tile_base + w * BITPLANE_TILE + len];
                for (j, &[dp, dn]) in col.iter().enumerate() {
                    for &(ai, qm) in qms {
                        let mut delta = 0i16;
                        if (qm.tier_flags & 4) != 0 {
                            let p = (qm.p_hi & dp).count_ones() as i16 + (qm.n_hi & dn).count_ones() as i16;
                            let n = (qm.p_hi & dn).count_ones() as i16 + (qm.n_hi & dp).count_ones() as i16;
                            delta += (p - n) << 2;
                        }
                        if (qm.tier_flags & 2) != 0 {
                            let p = (qm.p_md & dp).count_ones() as i16 + (qm.n_md & dn).count_ones() as i16;
                            let n = (qm.p_md & dn).count_ones() as i16 + (qm.n_md & dp).count_ones() as i16;
                            delta += (p - n) << 1;
                        }
                        if (qm.tier_flags & 1) != 0 {
                            let p = (qm.p_lo & dp).count_ones() as i16 + (qm.n_lo & dn).count_ones() as i16;
                            let n = (qm.p_lo & dn).count_ones() as i16 + (qm.n_lo & dp).count_ones() as i16;
                            delta += p - n;
                        }
                        tile_scores[ai][j] += delta;
                    }
                }
            }

            for ai in 0..n_act {
                let thresh_i16 = min_thresh[ai] as i16;
                let sc = &tile_scores[ai][..len];
                let coarse = &mut coarse_lists[ai];
                for (j, &s) in sc.iter().enumerate() {
                    if s >= thresh_i16 {
                        coarse.push(((base_vi + j) as u32, s as i32));
                    }
                }
                if coarse.len() >= top_m * 4 {
                    coarse.select_nth_unstable_by(top_m, cmp_c);
                    min_thresh[ai] = coarse[top_m].1.max(min_thresh[ai]);
                    coarse.truncate(top_m);
                }
            }
        }
        for coarse in &mut coarse_lists {
            if coarse.len() > top_m {
                coarse.select_nth_unstable_by(top_m, cmp_c);
                coarse.truncate(top_m);
            }
        }
        coarse_lists
    };

    #[cfg(feature = "parallel")]
    let merged_lists: Vec<Vec<(u32, i32)>> = if num_tiles >= 8 {
        let n_chunks = (num_tiles / 2).clamp(2, 8);
        let step = (num_tiles + n_chunks - 1) / n_chunks;
        let ranges: Vec<(usize, usize)> = (0..n_chunks)
            .map(|ci| (ci * step, ((ci + 1) * step).min(num_tiles)))
            .filter(|&(a, b)| a < b)
            .collect();
        let parts: Vec<Vec<Vec<(u32, i32)>>> = ranges
            .into_par_iter()
            .map(|(a, b)| scan_tile_range(a, b))
            .collect();
        let mut combined: Vec<Vec<(u32, i32)>> =
            (0..n_act).map(|_| Vec::with_capacity(top_m * parts.len())).collect();
        for part in parts {
            for (ai, mut v) in part.into_iter().enumerate() {
                combined[ai].append(&mut v);
            }
        }
        for coarse in &mut combined {
            if coarse.len() > top_m {
                coarse.select_nth_unstable_by(top_m, cmp_c);
                coarse.truncate(top_m);
            }
        }
        combined
    } else {
        scan_tile_range(0, num_tiles)
    };
    #[cfg(not(feature = "parallel"))]
    let merged_lists = scan_tile_range(0, num_tiles);

    for (ai, &qi) in active.iter().enumerate() {
        results[qi] = merged_lists[ai].clone();
    }
    results
}

fn search_vec_multi_with_qvecs_raw(
    meta: &StoreMeta,
    raw: &LoadedVectorsRaw,
    bits_pn: &[[u64; 2]],
    qvecs: &[Option<[i8; VEC_DIM]>],
    k: usize,
) -> Vec<Vec<Hit>> {
    let n_q = qvecs.len();
    let mut results = vec![Vec::new(); n_q];
    if n_q == 0 || k == 0 || meta.num_docs == 0 || raw.vecs.num_vecs == 0 {
        return results;
    }
    let q_words_list: Vec<Vec<QueryWordMask>> = qvecs
        .iter()
        .map(|opt| match opt {
            Some(qv) => compile_query_word_masks(qv),
            None => Vec::new(),
        })
        .collect();
    let top_m = COARSE_TOP_M.max(k * 16).min(2048);
    let all_coarse = coarse_bitplane_scan_multi(&raw.vecs, bits_pn, &q_words_list, top_m);
    let vecs = &raw.vecs;
    let stride = VEC_DIM / 2;
    let mut dv = [0u8; VEC_DIM / 2];
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    for qi in 0..n_q {
        let Some(ref qvec) = qvecs[qi] else {
            continue;
        };
        let coarse = &all_coarse[qi];
        if coarse.is_empty() {
            if !raw.is_t8 {
                results[qi] = cosine_top_k(meta, vecs, qvec, k);
            }
            continue;
        }
        let mut q_lo = [0i8; VEC_DIM / 2];
        let mut q_hi = [0i8; VEC_DIM / 2];
        for i in 0..stride {
            q_lo[i] = qvec[2 * i];
            q_hi[i] = qvec[2 * i + 1];
        }
        let max_coarse = coarse.iter().map(|x| x.1).max().unwrap_or(1).max(1) as f32;
        let mut doc_best: HashMap<u32, f32> = HashMap::with_capacity(top_m);
        for &(vi_u32, cs) in coarse {
            let vi = vi_u32 as usize;
            let cos = if raw.is_t8 {
                raw.copy_chunk(vi, &mut dv);
                (dot_q8_d4(&q_lo, &q_hi, &dv) as f32) * vecs.scales[vi]
            } else {
                let base = vi * stride;
                (dot_q8_d4(&q_lo, &q_hi, &vecs.vectors_i4[base..base + stride]) as f32)
                    * vecs.scales[vi]
            };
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
        if scored.len() > k {
            scored.select_nth_unstable_by(k, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);
        results[qi] = scored
            .into_iter()
            .map(|(di, score)| Hit {
                id: meta.doc_ids[di as usize].clone(),
                score,
            })
            .collect();
    }
    results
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

fn search_vec_with_qvec_raw(
    meta: &StoreMeta,
    raw: &LoadedVectorsRaw,
    bits_pn: &[[u64; 2]],
    qvec: &[i8; VEC_DIM],
    k: usize,
) -> Vec<Hit> {
    if !raw.is_t8 {
        return search_vec_with_qvec(meta, &raw.vecs, bits_pn, qvec, k);
    }
    let vecs = &raw.vecs;
    let n_docs = meta.num_docs as usize;
    let n_vecs = vecs.num_vecs as usize;
    if n_docs == 0 || n_vecs == 0 || k == 0 {
        return Vec::new();
    }
    let q_words = compile_query_word_masks(qvec);
    if q_words.is_empty() {
        return Vec::new();
    }
    let top_m = COARSE_TOP_M.max(k * 16);
    let coarse = coarse_bitplane_scan(vecs, bits_pn, &q_words, top_m);
    if coarse.is_empty() {
        return Vec::new();
    }
    let mut q_lo = [0i8; VEC_DIM / 2];
    let mut q_hi = [0i8; VEC_DIM / 2];
    for i in 0..(VEC_DIM / 2) {
        q_lo[i] = qvec[2 * i];
        q_hi[i] = qvec[2 * i + 1];
    }
    let max_coarse = coarse.iter().map(|x| x.1).max().unwrap_or(1).max(1) as f32;
    let mut doc_best: HashMap<u32, f32> = HashMap::with_capacity(top_m);
    let mut dv = [0u8; VEC_DIM / 2];
    for &(vi_u32, cs) in &coarse {
        let vi = vi_u32 as usize;
        raw.copy_chunk(vi, &mut dv);
        let cos = (dot_q8_d4(&q_lo, &q_hi, &dv) as f32) * vecs.scales[vi];
        let blended = cos + 0.30 * (cs as f32 / max_coarse);
        let di = vecs.vec_doc_ids[vi];
        doc_best
            .entry(di)
            .and_modify(|cur| {
                if blended > *cur { *cur = blended; }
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

    let top_m = COARSE_TOP_M.max(k * 16).min(2048);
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
            let w = (1.0 + (tf as f32).ln()) * idf(total_docs.max(assoc.total_docs), eff_df).powf(SEM_QUERY_IDF_POWER);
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

#[inline(always)]
pub(crate) fn dot_i8_slice(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut i = 0usize;
    let limit = n & !3usize;
    while i < limit {
        s0 += (a[i] as i32) * (b[i] as i32);
        s1 += (a[i + 1] as i32) * (b[i + 1] as i32);
        s2 += (a[i + 2] as i32) * (b[i + 2] as i32);
        s3 += (a[i + 3] as i32) * (b[i + 3] as i32);
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    sum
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
            let dot = dot_i8_slice(q_i8, dv);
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

/// Batched exact `i8` cosine max-over-chunks in `sem_vecs.bin` restricted per sub-query to
/// `sub_cand_doc_indices[qi]`.
pub(crate) fn score_sem_vecs_candidates_multi(
    meta: &StoreMeta,
    sv: &SemVectorsData,
    doc_offsets: &[u32],
    sub_cand_doc_indices: &[Vec<u32>],
    queries: &[Option<(Vec<i8>, f32)>],
    k: usize,
) -> Vec<Vec<Hit>> {
    let n_q = queries.len();
    let mut results = vec![Vec::new(); n_q];
    for qi in 0..n_q {
        if let Some((ref q_i8, q_sc)) = queries[qi] {
            if let Some(cands) = sub_cand_doc_indices.get(qi) {
                if !cands.is_empty() {
                    results[qi] =
                        score_sem_vecs_candidates(meta, sv, doc_offsets, cands, q_i8, q_sc, k);
                }
            }
        }
    }
    results
}

/// Batched exact `i8` cosine max-over-chunks in `sem_vecs.bin`: streams `sv.vecs_i8` ONCE from
/// memory and evaluates all active sub-queries while each chunk vector `dv` stays hot in L1.
pub(crate) fn score_sem_vecs_multi(
    meta: &StoreMeta,
    sv: &SemVectorsData,
    queries: &[Option<(Vec<i8>, f32)>],
    k: usize,
) -> Vec<Vec<Hit>> {
    let n_q = queries.len();
    let mut results = vec![Vec::new(); n_q];
    let n_docs = (meta.num_docs as usize).min(meta.doc_ids.len());
    let n_vecs = sv.num_vecs as usize;
    let d = sv.dim as usize;
    if n_q == 0 || k == 0 || n_docs == 0 || n_vecs == 0 || d == 0 {
        return results;
    }
    let active: Vec<(usize, &[i8], f32)> = queries
        .iter()
        .enumerate()
        .filter_map(|(qi, opt)| {
            let (ref v, sc) = opt.as_ref()?;
            if v.len() == d {
                Some((qi, v.as_slice(), *sc))
            } else {
                None
            }
        })
        .collect();
    if active.is_empty() {
        return results;
    }
    if active.len() == 1 {
        let (qi, q_i8, q_sc) = active[0];
        results[qi] = score_sem_vecs(meta, sv, q_i8, q_sc, k);
        return results;
    }
    let n_act = active.len();
    let scan_vec_range = |v_lo: usize, v_hi: usize| -> Vec<Vec<f32>> {
        let mut local: Vec<Vec<f32>> = (0..n_act)
            .map(|_| vec![f32::NEG_INFINITY; n_docs])
            .collect();
        for vi in v_lo..v_hi {
            let di = sv.vec_doc_ids[vi] as usize;
            if di >= n_docs {
                continue;
            }
            let base = vi * d;
            let dv = &sv.vecs_i8[base..base + d];
            let d_sc = sv.scales[vi];
            for (ai, &(_, q_i8, q_sc)) in active.iter().enumerate() {
                let dot = dot_i8_slice(q_i8, dv);
                let cos = (dot as f32) * q_sc * d_sc;
                if cos > local[ai][di] {
                    local[ai][di] = cos;
                }
            }
        }
        local
    };
    #[cfg(feature = "parallel")]
    let best: Vec<Vec<f32>> = if n_vecs >= 4096 {
        let n_chunks = (n_vecs / 1024).clamp(2, 8);
        let step = (n_vecs + n_chunks - 1) / n_chunks;
        let ranges: Vec<(usize, usize)> = (0..n_chunks)
            .map(|ci| (ci * step, ((ci + 1) * step).min(n_vecs)))
            .filter(|&(a, b)| a < b)
            .collect();
        let parts: Vec<Vec<Vec<f32>>> = ranges
            .into_par_iter()
            .map(|(a, b)| scan_vec_range(a, b))
            .collect();
        let mut merged: Vec<Vec<f32>> = (0..n_act)
            .map(|_| vec![f32::NEG_INFINITY; n_docs])
            .collect();
        for part in parts {
            for ai in 0..n_act {
                let dst = &mut merged[ai];
                let src = &part[ai];
                for di in 0..n_docs {
                    if src[di] > dst[di] {
                        dst[di] = src[di];
                    }
                }
            }
        }
        merged
    } else {
        scan_vec_range(0, n_vecs)
    };
    #[cfg(not(feature = "parallel"))]
    let best = scan_vec_range(0, n_vecs);
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1)
            .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
    };
    for (ai, &(qi, _, _)) in active.iter().enumerate() {
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(n_docs);
        for (di, &s) in best[ai].iter().enumerate() {
            if s > f32::NEG_INFINITY {
                scored.push((di as u32, s));
            }
        }
        if scored.len() > k {
            scored.select_nth_unstable_by(k, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);
        results[qi] = scored
            .into_iter()
            .map(|(di, score)| Hit {
                id: meta.doc_ids[di as usize].clone(),
                score,
            })
            .collect();
    }
    results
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
        let dot = dot_i8_slice(q_i8, dv);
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
    // Plain-language paraphrases frequently have high OOV relative to the corpus assoc
    // vocabulary; rely on structural needle cues (quotes, paths, code identifiers) rather
    // than OOV fraction so semantic retrieval is not damped on natural-language questions.
    let _ = oov_frac;
    s.min(1.0)
}

/// Consensus-balanced rank + min-max + saturating z-score 4-way fusion shared by warm and cold Hybrid.
///
/// Each active leg (`KW`, `PassVote`, `HashVec`, `SemVec`) contributes on a normalized `[0, ~1]` scale
/// combining reciprocal rank (`0.60`), bounded min-max score (`0.25`), and saturating positive
/// z-score (`0.15`) computed over a fixed `HYBRID_STAT_WINDOW` (`500`) so top-`k` rankings stay
/// invariant across `k`. Adding a moderate max-leg term (`sum + HYBRID_MAX_LEG_BONUS * max_leg`)
/// rewards 2–4 leg consensus while keeping standout single-leg winners competitive.
/// Vector damping triggers only on strong structural needles or clear BM25 dominance.
#[cfg(test)]
pub(crate) fn hybrid_fuse_adaptive(
    q: &str,
    oov_frac: f32,
    kw_hits: &[Hit],
    pass_hits: &[Hit],
    hash_hits: &[Hit],
    sem_hits: &[Hit],
    k: usize,
) -> Vec<Hit> {
    hybrid_fuse_adaptive_with_bigrams(q, oov_frac, kw_hits, pass_hits, &[], hash_hits, sem_hits, k)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hybrid_fuse_adaptive_with_bigrams(
    q: &str,
    oov_frac: f32,
    kw_hits: &[Hit],
    pass_hits: &[Hit],
    bg_hits: &[Hit],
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
    let (needle_sem_mult, needle_hash_mult) = if needle >= HYBRID_NEEDLE_GATE_MIN {
        (
            (1.0 - HYBRID_NEEDLE_SEM_DAMP * needle).max(0.0),
            (1.0 - HYBRID_NEEDLE_HASH_DAMP * needle).max(0.0),
        )
    } else {
        (1.0, 1.0)
    };
    let hash_conf_mult = 0.40 + 0.60 * conf_mult;

    let has_pass = !pass_hits.is_empty();
    let is_structural_needle = needle >= HYBRID_NEEDLE_GATE_MIN;
    let pass_needle_mult = if is_structural_needle {
        (1.0 - HYBRID_NEEDLE_PASS_DAMP * needle).max(0.25)
    } else {
        1.0
    };
    let pass_conf_mult = 0.50 + 0.50 * conf_mult;
    let eff_kw_w = if has_pass && !is_structural_needle {
        HYBRID_KW_WITH_PASS_WEIGHT
    } else {
        1.0f32
    };
    let eff_pass_w = if has_pass {
        HYBRID_PASS_WEIGHT * pass_needle_mult * pass_conf_mult
    } else {
        0.0
    };
    let base_sem_w = if has_pass {
        HYBRID_SEM_WITH_PASS_WEIGHT
    } else {
        HYBRID_SEM_WEIGHT
    };
    let eff_sem_w = base_sem_w * needle_sem_mult * conf_mult;
    let eff_hash_w = HYBRID_HASH_WEIGHT * needle_hash_mult * hash_conf_mult;

    // Map doc_id -> (sum_leg_scores, max_leg_score, earliest_tie_rank)
    let mut acc: HashMap<&str, (f32, f32, usize)> =
        HashMap::with_capacity(kw_hits.len() + pass_hits.len() + hash_hits.len() + sem_hits.len());

    let eff_bg_w = if !bg_hits.is_empty() {
        HYBRID_BIGRAM_WEIGHT * pass_needle_mult * pass_conf_mult
    } else {
        0.0
    };
    let off_p = kw_hits.len();
    let off_bg = off_p + pass_hits.len();
    let off_b = off_bg + bg_hits.len();
    let off_c = off_b + hash_hits.len();
    let rrf_num = HYBRID_RRF_K + 1.0;
    let rrf_blend = 1.0 - HYBRID_Z_BLEND - HYBRID_MM_BLEND;
    for (hits, weight, tie_offset, allow_max) in [
        (kw_hits, eff_kw_w, 0usize, true),
        (pass_hits, eff_pass_w, off_p, true),
        (bg_hits, eff_bg_w, off_bg, false),
        (hash_hits, eff_hash_w, off_b, true),
        (sem_hits, eff_sem_w, off_c, true),
    ] {
        if weight <= 0.0 || hits.is_empty() {
            continue;
        }
        let stat_n = hits.len().min(HYBRID_STAT_WINDOW);
        let inv_n = 1.0f32 / (stat_n as f32);
        let mu = hits[..stat_n].iter().map(|h| h.score).sum::<f32>() * inv_n;
        let var = hits[..stat_n]
            .iter()
            .map(|h| {
                let d = h.score - mu;
                d * d
            })
            .sum::<f32>()
            * inv_n;
        let sd = if var > 1e-12 { var.sqrt() } else { 1.0 };
        let s0 = hits[0].score;
        let s_min = hits[stat_n - 1].score;
        let s_span = s0 - s_min;
        for (rank, hit) in hits.iter().enumerate() {
            let rrf = rrf_num / (HYBRID_RRF_K + (rank + 1) as f32);
            let z_pos = ((hit.score - mu) / sd).max(0.0);
            let z_norm = (1.20 * z_pos) / (z_pos + HYBRID_Z_SCALE);
            let mm = if s_span > 1e-6 {
                ((hit.score - s_min) / s_span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let v = weight * (rrf_blend * rrf + HYBRID_Z_BLEND * z_norm + HYBRID_MM_BLEND * mm);
            let mv = if allow_max { v } else { 0.0 };
            acc.entry(hit.id.as_str())
                .and_modify(|e| {
                    e.0 += v;
                    if mv > e.1 {
                        e.1 = mv;
                    }
                })
                .or_insert((v, mv, tie_offset + rank));
        }
    }

    let mut scores: HashMap<&str, (f32, usize)> = HashMap::with_capacity(acc.len());
    for (id, (sum_v, max_v, tie)) in acc {
        scores.insert(id, (sum_v + HYBRID_MAX_LEG_BONUS * max_v, tie));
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
    let (kw, _) = cold_query_kw_and_pass(blob, q, k, 0)?;
    Ok(kw)
}

fn cold_query_kw_and_pass<B: Blob>(
    blob: &B,
    q: &str,
    kw_k: usize,
    pass_k: usize,
) -> Result<(Vec<Hit>, Vec<Hit>)> {
    // Round 1: read meta.bin (includes sparse dict block index).
    let meta_bytes = blob.read_all(META_FILE)?;
    let meta = decode_meta(&meta_bytes)?;

    let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });

    if qtf_map.is_empty() {
        return Ok((Vec::new(), Vec::new()));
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
        return Ok((Vec::new(), Vec::new()));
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

    let kw_hits = if kw_k == 0 {
        Vec::new()
    } else {
        score_bm25_postings(&meta, &term_postings, kw_k)
    };
    let pass_hits = if pass_k == 0 || !meta.has_passage_field {
        Vec::new()
    } else {
        score_passage_maxp_with_avg_dl(&meta, meta.avg_passage_dl, &term_postings, pass_k)
    };
    Ok((kw_hits, pass_hits))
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

fn cold_query_passage_votes_single<B: Blob>(
    blob: &B,
    q: &str,
    k: usize,
) -> Result<(Vec<Hit>, Vec<Hit>)> {
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let q_fps = extract_query_fps(q);
    if q_fps.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let bufs = blob.read_batch(&[
        ReadReq {
            name: META_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: PASSAGES_FILE,
            range: ReadRange::All,
        },
    ])?;
    let meta = decode_meta(&bufs[0])?;
    let pidx = decode_passage_index(&bufs[1])?;
    if meta.num_docs == 0 || pidx.num_groups == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut dfs = Vec::with_capacity(q_fps.len());
    let mut gdfs = Vec::with_capacity(q_fps.len());
    let mut omitted = Vec::with_capacity(q_fps.len());
    for &fp in &q_fps {
        let (d, g, om) = pidx.term_doc_and_group_df(fp);
        dfs.push(d);
        gdfs.push(g);
        omitted.push(om);
    }
    let term_weights = compute_passage_term_weights_with_groups(
        &q_fps,
        &dfs,
        &gdfs,
        &omitted,
        meta.num_docs,
        pidx.num_groups as u64,
    );
    if term_weights.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let bg_weights = if pidx.has_bigrams() {
        let q_bgs = extract_query_bigrams(q, &term_weights, pidx.bg_buckets);
        let bg_dfs: Vec<u32> = q_bgs.iter().map(|&(_, _, bk)| pidx.bg_bucket_df(bk)).collect();
        compute_bigram_weights(&q_bgs, &bg_dfs, meta.num_docs)
    } else {
        Vec::new()
    };
    let avg_dg = (pidx.num_groups as f32 / pidx.num_docs.max(1) as f32).max(1.0);
    Ok(score_passage_votes_and_bigrams(
        &meta,
        &pidx,
        &term_weights,
        &bg_weights,
        pidx.avg_group_len,
        avg_dg,
        k,
        k,
    ))
}

fn cold_search_single<B: Blob>(blob: &B, query: &Query) -> Result<Vec<Hit>> {
    let run_once = |k: usize| -> Result<Vec<Hit>> {
        match query.mode {
            Mode::Keyword => cold_query_kw(blob, &query.text, k),
            Mode::Vector => cold_query_vec(blob, &query.text, k),
            Mode::Hybrid => {
                let cand_k = (k * 10).max(500);
                let has_pv = blob.blob_len(PASSAGES_FILE)? > 0;
                let (kw_hits, pass_hits, bg_hits) = if has_pv {
                    let kh = cold_query_kw(blob, &query.text, cand_k)?;
                    let (ph, bh) = cold_query_passage_votes_single(blob, &query.text, cand_k)?;
                    (kh, ph, bh)
                } else {
                    let (kh, ph) = cold_query_kw_and_pass(blob, &query.text, cand_k, cand_k)?;
                    (kh, ph, Vec::new())
                };
                let (hash_hits, sem_hits, oov_frac) =
                    cold_query_vec_legs_with_oov(blob, &query.text, cand_k)?;
                Ok(hybrid_fuse_adaptive_with_bigrams(
                    &query.text,
                    oov_frac,
                    &kw_hits,
                    &pass_hits,
                    &bg_hits,
                    &hash_hits,
                    &sem_hits,
                    k,
                ))
            }
        }
    };
    let mut hits = run_once(query.k)?;
    // Probe tombstones.bin AFTER the query so SealedBlob's seal.json stays piggybacked in Round 1.
    if !blob.prefer_sharded_probe() && blob.blob_len(TOMBSTONES_FILE)? > 0 {
        let ts = decode_tombstones(&blob.read_all(TOMBSTONES_FILE)?)?;
        if !ts.is_empty() {
            let filter_hits = |list: &mut Vec<Hit>| -> Result<()> {
                if !ts.doc_indices().is_empty() {
                    let meta = decode_meta(&blob.read_all(META_FILE)?)?;
                    let id_to_idx: HashMap<&str, u32> = meta
                        .doc_ids
                        .iter()
                        .enumerate()
                        .map(|(i, id)| (id.as_str(), i as u32))
                        .collect();
                    list.retain(|h| !ts.is_tombstoned(id_to_idx.get(h.id.as_str()).copied(), &h.id));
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

/// Run an uncached cold quantized dense IVF search (`<= 2` round trips for `K <= 512`).
pub fn cold_search_dense<B: Blob>(blob: &B, qvec: &[f32], k: usize) -> Result<(Vec<Hit>, BlobStats)> {
    cold_search_dense_with_nprobe(blob, qvec, k, None)
}

/// Run an uncached cold quantized dense IVF search with an explicit `nprobe` override.
pub fn cold_search_dense_with_nprobe<B: Blob>(
    blob: &B,
    qvec: &[f32],
    k: usize,
    nprobe: Option<usize>,
) -> Result<(Vec<Hit>, BlobStats)> {
    let before = blob.stats();
    if k == 0 {
        return Ok((Vec::new(), BlobStats::default()));
    }
    let bufs = blob.read_batch(&[
        ReadReq {
            name: META_FILE,
            range: ReadRange::All,
        },
        ReadReq {
            name: DENSE_IVF_FILE,
            range: ReadRange::Clamped {
                offset: 0,
                max_len: DENSE_IVF_HEADER_PREFETCH_BYTES,
            },
        },
    ])?;
    let meta = decode_meta(&bufs[0])?;
    if meta.num_docs == 0 {
        let after = blob.stats();
        return Ok((
            Vec::new(),
            BlobStats {
                gets: after.gets.saturating_sub(before.gets),
                rounds: after.rounds.saturating_sub(before.rounds),
                bytes: after.bytes.saturating_sub(before.bytes),
            },
        ));
    }
    let prefix = &bufs[1];
    let (header, data_start) = if prefix.len() >= 40 {
        let hdr_comp_len = u32::from_le_bytes(prefix[36..40].try_into().unwrap()) as usize;
        let full_hdr_len = 40 + hdr_comp_len;
        if full_hdr_len <= prefix.len() {
            decode_dense_ivf_header(prefix)?
        } else {
            let full_hdr = blob.read_range(DENSE_IVF_FILE, 0, full_hdr_len)?;
            decode_dense_ivf_header(&full_hdr)?
        }
    } else {
        decode_dense_ivf_header(prefix)?
    };
    let _ = data_start;

    let np = nprobe
        .unwrap_or_else(|| choose_dense_nprobe(header.num_clusters as usize))
        .clamp(1, (header.num_clusters as usize).max(1));
    let probes = select_dense_probe_clusters(&header, qvec, np)?;
    if probes.is_empty() {
        let after = blob.stats();
        return Ok((
            Vec::new(),
            BlobStats {
                gets: after.gets.saturating_sub(before.gets),
                rounds: after.rounds.saturating_sub(before.rounds),
                bytes: after.bytes.saturating_sub(before.bytes),
            },
        ));
    }

    let mut missing: Vec<(usize, u64, u64)> = Vec::new();
    let mut decoded_clusters: Vec<Option<DenseIvfCluster>> = vec![None; probes.len()];
    let padded_dim = header.padded_dim as usize;
    let mode = header.mode;

    for (pi, &(ci, _)) in probes.iter().enumerate() {
        let cm = header.clusters[ci];
        let s = cm.offset as usize;
        let e = s + cm.comp_len as usize;
        if cm.count == 0 {
            decoded_clusters[pi] = Some(decode_dense_ivf_cluster_with_mode(&[], cm, padded_dim, mode)?);
        } else if e <= prefix.len() {
            decoded_clusters[pi] = Some(decode_dense_ivf_cluster_with_mode(&prefix[s..e], cm, padded_dim, mode)?);
        } else {
            missing.push((pi, cm.offset, cm.comp_len as u64));
        }
    }

    if !missing.is_empty() {
        // Coalesce strictly contiguous missing cluster byte ranges (zero wasted bytes)
        // to slash HTTP GET count while keeping Round 2 as a single batched read_ranges.
        missing.sort_unstable_by_key(|&(_, off, _)| off);
        let mut coalesced_reqs: Vec<(String, u64, u64)> = Vec::new();
        // (coalesced_idx, rel_start, rel_end, probe_idx)
        let mut slices: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(missing.len());
        for (pi, off, len) in missing {
            let end = off + len;
            let merge = coalesced_reqs
                .last()
                .map(|&(_, c_off, c_len)| c_off + c_len == off)
                .unwrap_or(false);
            if merge {
                let cidx = coalesced_reqs.len() - 1;
                let rel_start = coalesced_reqs[cidx].2 as usize;
                coalesced_reqs[cidx].2 += len;
                let rel_end = coalesced_reqs[cidx].2 as usize;
                slices.push((cidx, rel_start, rel_end, pi));
            } else {
                let cidx = coalesced_reqs.len();
                coalesced_reqs.push((DENSE_IVF_FILE.to_owned(), off, len));
                slices.push((cidx, 0, len as usize, pi));
            }
            let _ = end;
        }
        let fetched = blob.read_ranges(&coalesced_reqs)?;
        for (cidx, rel_start, rel_end, pi) in slices {
            let (ci, _) = probes[pi];
            let cm = header.clusters[ci];
            decoded_clusters[pi] = Some(decode_dense_ivf_cluster_with_mode(
                &fetched[cidx][rel_start..rel_end],
                cm,
                padded_dim,
                mode,
            )?);
        }
    }

    let cluster_storage: Vec<DenseIvfCluster> = decoded_clusters
        .into_iter()
        .map(|c| c.expect("cluster decoded"))
        .collect();
    let refs: Vec<(usize, f32, &DenseIvfCluster)> = probes
        .iter()
        .zip(cluster_storage.iter())
        .map(|(&(ci, cq), cl)| (ci, cq, cl))
        .collect();
    let rotor = crate::ivf::FwhtRotor::new(header.rotation_seed, header.padded_dim as usize);
    let top = search_dense_ivf_clusters(
        &header,
        &rotor,
        meta.num_docs as usize,
        &refs,
        qvec,
        k,
        crate::ivf::DEFAULT_FASTSCAN_TOP_M,
    )?;
    let hits: Vec<Hit> = top
        .into_iter()
        .filter_map(|(di, score)| {
            meta.doc_ids.get(di as usize).map(|id| Hit {
                id: id.clone(),
                score,
            })
        })
        .collect();
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((hits, delta))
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
            avg_passage_dl: 25.0,
            has_user_field,
            has_key_field: has_user_field,
            has_passage_field: false,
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
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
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
        let fused = hybrid_fuse_adaptive("find src/query.rs E0382", 0.5, &kw, &[], &hash, &sem, 5);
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
            &[],
            &hash_unc,
            &sem_unc,
            5,
        );
        assert_eq!(fused_unc[0].id, "d1");

        // Plain-language paraphrase with high OOV must not crush a strong SemVec-only #1 hit
        // below KW rank 10.
        let kw_plain: Vec<Hit> = (0..12)
            .map(|i| Hit {
                id: format!("kw_{i}"),
                score: 10.0 - (i as f32) * 0.4,
            })
            .collect();
        let sem_plain: Vec<Hit> = std::iter::once(Hit {
            id: "sem_winner".into(),
            score: 0.92,
        })
        .chain((0..12).map(|i| Hit {
            id: format!("sem_bg_{i}"),
            score: 0.45 - (i as f32) * 0.01,
        }))
        .collect();
        let fused_sem = hybrid_fuse_adaptive(
            "which conversation figured out why deployments hung",
            0.75,
            &kw_plain,
            &[],
            &[],
            &sem_plain,
            10,
        );
        assert!(
            fused_sem.iter().any(|h| h.id == "sem_winner"),
            "strong SemVec-only rank-1 paraphrase hit should survive into top 10"
        );

        // Consensus-balanced 4-leg fusion lets strong 2-leg KW+SemVec consensus beat a lone
        // single-leg PassVote distractor, and keeps top-10 rankings invariant when extra tail
        // hits beyond HYBRID_STAT_WINDOW are present.
        let mut kw_cons: Vec<Hit> = vec![Hit { id: "consensus".into(), score: 11.0 }];
        let mut pass_cons: Vec<Hit> = vec![Hit { id: "lone_pass".into(), score: 18.0 }];
        let mut sem_cons: Vec<Hit> = vec![Hit { id: "consensus".into(), score: 0.72 }];
        for i in 0..520 {
            kw_cons.push(Hit { id: format!("kw_bg_{i}"), score: 9.5 - (i as f32) * 0.01 });
            pass_cons.push(Hit { id: format!("pass_bg_{i}"), score: 11.0 - (i as f32) * 0.015 });
            sem_cons.push(Hit { id: format!("sem_bg_{i}"), score: 0.45 - (i as f32) * 0.0004 });
        }
        let f_500 = hybrid_fuse_adaptive(
            "which session changed the retry delay on failed webhooks",
            0.2,
            &kw_cons[..500],
            &pass_cons[..500],
            &[],
            &sem_cons[..500],
            10,
        );
        let f_full = hybrid_fuse_adaptive(
            "which session changed the retry delay on failed webhooks",
            0.2,
            &kw_cons,
            &pass_cons,
            &[],
            &sem_cons,
            10,
        );
        assert_eq!(f_500[0].id, "consensus", "2-leg KW+SemVec consensus should beat lone PassVote");
        assert_eq!(f_500, f_full, "top-10 fusion must be invariant beyond HYBRID_STAT_WINDOW");

        // Unrolled dot_i8_slice must match scalar dot product bit-for-bit for every length.
        for len in [0usize, 1, 2, 3, 4, 7, 15, 16, 127, 128, 131] {
            let a: Vec<i8> = (0..len).map(|i| ((i * 37) % 251) as i8).collect();
            let b: Vec<i8> = (0..len).map(|i| ((i * 53 + 11) % 241) as i8).collect();
            let scalar: i32 = a.iter().zip(b.iter()).map(|(&x, &y)| (x as i32) * (y as i32)).sum();
            assert_eq!(dot_i8_slice(&a, &b), scalar, "dot_i8_slice mismatch at len={len}");
        }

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

    #[test]
    fn sparse_embed_and_4chunk_branchless_nibble_scorer_match_exact() {
        let trigram_idf: Vec<f32> = (0..crate::text::TRIGRAM_SLOTS)
            .map(|i| 1.0 + ((i % 17) as f32) * 0.15)
            .collect();
        let num_docs = 10_000u32;
        let df_of = |term: &str| -> u32 {
            match term {
                "common" => 8000, // > max_vec_df (5000), filtered out
                "tokio" => 120,
                "async" => 340,
                "deadlock" => 12,
                "foo_bar" => 5,
                "foo" => 200,
                "bar" => 180,
                _ => 0,
            }
        };

        let mut vec_scratch = Box::new([0.0f32; VEC_DIM]);
        let mut tri_contribs = Vec::new();
        let mut nz_both = Vec::new();
        let mut nz_lo = Vec::new();
        let mut nz_hi = Vec::new();

        for q in [
            "tokio async deadlock tokio foo_bar common unknown_oov_xyz",
            "common",
            "a b",
            "error E0382 in src/query.rs::eval_docs_vec_chunks_nz serde_json tokio_runtime connection_pool_timeout",
        ] {
            let ref_qvec = embed_query(q, num_docs, &trigram_idf, df_of);

            let mut term_buf = Vec::new();
            let mut terms: Vec<(u32, u32, u32, u32)> = Vec::new();
            tokenize(q, |tok| {
                let off = term_buf.len() as u32;
                let len = tok.len() as u32;
                term_buf.extend_from_slice(tok.as_bytes());
                terms.push((off, len, 1, 0));
            });
            if terms.len() > 1 {
                terms.sort_unstable_by(|a, b| {
                    let sa = &term_buf[a.0 as usize..(a.0 + a.1) as usize];
                    let sb = &term_buf[b.0 as usize..(b.0 + b.1) as usize];
                    sa.cmp(sb)
                });
                let mut w = 0usize;
                for r in 1..terms.len() {
                    let sw = &term_buf[terms[w].0 as usize..(terms[w].0 + terms[w].1) as usize];
                    let sr = &term_buf[terms[r].0 as usize..(terms[r].0 + terms[r].1) as usize];
                    if sw == sr {
                        terms[w].2 += terms[r].2;
                    } else {
                        w += 1;
                        terms[w] = terms[r];
                    }
                }
                terms.truncate(w + 1);
            }
            for t in terms.iter_mut() {
                let tok = std::str::from_utf8(&term_buf[t.0 as usize..(t.0 + t.1) as usize]).unwrap();
                t.3 = df_of(tok);
            }

            let ok = embed_query_sparse_nz(
                &term_buf,
                &terms,
                num_docs,
                &trigram_idf,
                &mut vec_scratch,
                &mut tri_contribs,
                &mut nz_both,
                &mut nz_lo,
                &mut nz_hi,
            );
            assert!(
                vec_scratch.iter().all(|&x| x == 0.0),
                "vec_scratch must be completely zeroed after query {q:?}"
            );
            match ref_qvec {
                None => {
                    assert!(!ok, "expected false for zero-norm query {q:?}");
                    assert!(nz_both.is_empty() && nz_lo.is_empty() && nz_hi.is_empty());
                }
                Some(qv) => {
                    assert!(ok, "expected true for query {q:?}");
                    let mut exp_both = Vec::new();
                    let mut exp_lo = Vec::new();
                    let mut exp_hi = Vec::new();
                    for i in 0..(VEC_DIM / 2) {
                        let a = qv[2 * i];
                        let b = qv[2 * i + 1];
                        let w_of = |x: i8| -> i8 {
                            let av = x.unsigned_abs();
                            let w: i8 = if av >= 48 { 4 } else if av >= 16 { 2 } else { 1 };
                            if x > 0 { w } else { -w }
                        };
                        if a != 0 && b != 0 {
                            exp_both.push(NzBothEntry {
                                idx: i as u16,
                                qv_lo: a,
                                qw_lo: w_of(a),
                                qv_hi: b,
                                qw_hi: w_of(b),
                            });
                        } else if a != 0 {
                            exp_lo.push(NzEntry { idx: i as u16, qv: a, qw: w_of(a) });
                        } else if b != 0 {
                            exp_hi.push(NzEntry { idx: i as u16, qv: b, qw: w_of(b) });
                        }
                    }
                    assert_eq!(nz_both, exp_both, "nz_both mismatch for query {q:?}");
                    assert_eq!(nz_lo, exp_lo, "nz_lo mismatch for query {q:?}");
                    assert_eq!(nz_hi, exp_hi, "nz_hi mismatch for query {q:?}");
                }
            }
        }

        // Stress multi-flush (>64 dims in each bucket) + all 256 byte patterns across 29 chunks
        // (exercises 16-chunk NEON + 8-chunk NEON + 4-chunk scalar + 1-chunk scalar tail).
        let mut stress_both = Vec::new();
        let mut stress_lo = Vec::new();
        let mut stress_hi = Vec::new();
        for i in 0..40usize {
            let qvl = if i % 2 == 0 { 127i8 } else { -127i8 };
            let qvh = if i % 3 == 0 { -95i8 } else { 80i8 };
            stress_both.push(NzBothEntry {
                idx: (i * 5) as u16,
                qv_lo: qvl,
                qw_lo: if qvl > 0 { 4 } else { -4 },
                qv_hi: qvh,
                qw_hi: if qvh > 0 { 4 } else { -4 },
            });
        }
        for i in 0..75usize {
            let qv = (((i as i32 * 29) % 253) - 126) as i8;
            let qv = if qv == 0 { 1 } else { qv };
            let qw = if qv > 0 { 4 } else { -4 };
            stress_lo.push(NzEntry { idx: (250 + i * 3) as u16, qv, qw });
            stress_hi.push(NzEntry { idx: (500 + i * 3) as u16, qv: -qv, qw: -qw });
        }

        let mut chunks = [[0u8; VEC_DIM / 2]; 29];
        for c in 0..29 {
            for i in 0..(VEC_DIM / 2) {
                chunks[c][i] = ((i * 37 + c * 73 + 11) & 0xff) as u8;
            }
        }
        let mut batch_general = VecChunkBatch::with_capacity(29);
        let mut batch_contig4 = VecChunkBatch::with_capacity(29);
        for c in 0..29 {
            batch_general.ptrs.push(chunks[c].as_ptr());
            batch_general.scales.push(0.25 + (c as f32) * 0.01);
            batch_general.cand_idxs.push((c / 2) as u16);

            // `chunks` is a single contiguous `[ [u8; 1024]; 29 ]` array, so grouping by `c / 4`
            // safely exercises the `4x4` contiguous-quad NEON gather path.
            batch_contig4.ptrs.push(chunks[c].as_ptr());
            batch_contig4.scales.push(0.25 + (c as f32) * 0.01);
            batch_contig4.cand_idxs.push((c / 4) as u16);
        }

        // Cover: (1) small `<= 31` fast path, (2) realistic `nz = 50 > 31` with bounded norms that
        // fits the exact `8*sum(|qv|) <= 32767 && sum(|qw|) <= 127` fast path, (3) medium, (4) wide stress.
        let small_both: Vec<NzBothEntry> = nz_both.iter().copied().take(3).collect();
        let small_lo: Vec<NzEntry> = nz_lo.iter().copied().take(8).collect();
        let small_hi: Vec<NzEntry> = nz_hi.iter().copied().take(8).collect();

        let p95_both: Vec<NzBothEntry> = (0..5)
            .map(|i| NzBothEntry { idx: (i * 11) as u16, qv_lo: 45, qw_lo: 2, qv_hi: -30, qw_hi: -2 })
            .collect();
        let p95_lo: Vec<NzEntry> = (0..20)
            .map(|i| NzEntry { idx: (100 + i * 7) as u16, qv: if i % 2 == 0 { 25 } else { -15 }, qw: if i % 2 == 0 { 2 } else { -1 } })
            .collect();
        let p95_hi: Vec<NzEntry> = (0..20)
            .map(|i| NzEntry { idx: (400 + i * 7) as u16, qv: if i % 2 == 0 { 20 } else { -12 }, qw: if i % 2 == 0 { 2 } else { -1 } })
            .collect();

        for (batch, contig) in [(&batch_general, false), (&batch_contig4, true)] {
            for (tb, tl, th) in [
                (&small_both, &small_lo, &small_hi),
                (&p95_both, &p95_lo, &p95_hi),
                (&nz_both, &nz_lo, &nz_hi),
                (&stress_both, &stress_lo, &stress_hi),
            ] {
                let mut got: Vec<VecCand> = Vec::new();
                let mut got_ci: Vec<u32> = Vec::new();
                let got_max_cs = unsafe {
                    eval_vec_chunk_soa_nz(batch, contig, tb, tl, th, &mut got, Some(&mut got_ci))
                };
                let mut got_no_ci: Vec<VecCand> = Vec::new();
                let got_max_cs2 = unsafe {
                    eval_vec_chunk_soa_nz(batch, contig, tb, tl, th, &mut got_no_ci, None)
                };
                assert_eq!(got_max_cs, got_max_cs2);
                assert_eq!(got, got_no_ci);

                let mut expected = Vec::new();
                let mut expected_ci = Vec::new();
                let mut exp_max_cs = 0i32;
                for c in 0..29 {
                    let mut ref_cs = 0i32;
                    let mut ref_dot = 0i32;
                    for &e in tb {
                        let b = chunks[c][e.idx as usize];
                        let lo = (((b << 4) as i8) >> 4) as i32;
                        let hi = ((b as i8) >> 4) as i32;
                        if lo != 0 {
                            ref_dot += (e.qv_lo as i32) * lo;
                            ref_cs += if lo > 0 { e.qw_lo as i32 } else { -(e.qw_lo as i32) };
                        }
                        if hi != 0 {
                            ref_dot += (e.qv_hi as i32) * hi;
                            ref_cs += if hi > 0 { e.qw_hi as i32 } else { -(e.qw_hi as i32) };
                        }
                    }
                    for &e in tl {
                        let lo = (((chunks[c][e.idx as usize] << 4) as i8) >> 4) as i32;
                        if lo != 0 {
                            ref_dot += (e.qv as i32) * lo;
                            ref_cs += if lo > 0 { e.qw as i32 } else { -(e.qw as i32) };
                        }
                    }
                    for &e in th {
                        let hi = ((chunks[c][e.idx as usize] as i8) >> 4) as i32;
                        if hi != 0 {
                            ref_dot += (e.qv as i32) * hi;
                            ref_cs += if hi > 0 { e.qw as i32 } else { -(e.qw as i32) };
                        }
                    }
                    let (cs1, dot1) = eval_1chunk_slice(tb, tl, th, &chunks[c]);
                    assert_eq!(cs1, ref_cs);
                    assert_eq!(dot1, ref_dot);
                    if ref_cs > exp_max_cs {
                        exp_max_cs = ref_cs;
                    }
                    if ref_cs > 0 {
                        expected.push(VecCand {
                            cos: (ref_dot as f32) * batch.scales[c],
                            cand_idx: batch.cand_idxs[c],
                            cs: ref_cs as i16,
                        });
                        expected_ci.push(c as u32);
                    }
                }
                assert_eq!(got_max_cs, exp_max_cs);
                assert_eq!(got, expected);
                assert_eq!(got_ci, expected_ci);
            }
        }
    }

    #[test]
    fn t8_transpose_and_eval_batch_exact_parity() {
        const S: usize = VEC_DIM / 2;
        // Build 3 docs: doc0=8 chunks, doc1=3 chunks (<8 tail), doc2=16 chunks (2 T8 blocks),
        // doc3=9 chunks (1 T8 block + 1 tail) -> tests paired 16-chunk, odd 8-chunk, and <8 tails.
        let doc_counts = [8usize, 3, 16, 9];
        let total_chunks: usize = doc_counts.iter().sum();
        let mut orig = vec![0u8; total_chunks * S];
        let mut scales = vec![0.0f32; total_chunks];
        let mut vec_doc_ids = Vec::with_capacity(total_chunks);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for (di, &cnt) in doc_counts.iter().enumerate() {
            for _ in 0..cnt {
                vec_doc_ids.push(di as u32);
            }
        }
        for vi in 0..total_chunks {
            scales[vi] = 0.01 + ((vi % 17) as f32) * 0.007;
            for i in 0..S {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                // Mix zeros and all signed 4-bit nibbles.
                orig[vi * S + i] = if (seed & 3) == 0 { 0 } else { (seed >> 8) as u8 };
            }
        }

        // Transpose in-place into T8 per doc's full 8-chunk groups.
        let (doc_offsets, doc_chunk_indices) = build_vec_doc_offsets(doc_counts.len(), &vec_doc_ids);
        assert!(doc_chunk_indices.is_empty());
        let mut t8_buf = orig.clone();
        let mut tmp = [0u8; 8 * S];
        for di in 0..doc_counts.len() {
            let start = doc_offsets[di] as usize;
            let end = doc_offsets[di + 1] as usize;
            let full8 = (end - start) / 8;
            for g in 0..full8 {
                let b_start = (start + g * 8) * S;
                transpose_8x1024_inplace(&mut t8_buf[b_start..b_start + 8 * S], &mut tmp);
            }
        }

        let raw = LoadedVectorsRaw {
            vecs: VectorsData {
                dim: VEC_DIM as u32,
                num_vecs: total_chunks as u32,
                trigram_idf: vec![1.0; crate::text::TRIGRAM_SLOTS],
                vec_doc_ids: vec_doc_ids.clone(),
                scales: scales.clone(),
                vectors_i4: t8_buf,
            },
            doc_offsets: doc_offsets.clone(),
            doc_chunk_indices,
            is_t8: true,
        };

        // 1. Verify copy_chunk restores every chunk byte-for-byte.
        let mut restored = [0u8; S];
        for vi in 0..total_chunks {
            raw.copy_chunk(vi, &mut restored);
            assert_eq!(&restored[..], &orig[vi * S..(vi + 1) * S], "chunk {vi} mismatch");
        }

        // 2. Build both `VecT8Entry` list and original SoA `VecChunkBatch` and verify exact parity
        //    under both `fits_fast = true` and `fits_fast = false` (overflow stress).
        let mut entries = Vec::new();
        let mut soa = VecChunkBatch::with_capacity(total_chunks);
        for di in 0..doc_counts.len() {
            let start = doc_offsets[di] as usize;
            let end = doc_offsets[di + 1] as usize;
            let cnt = end - start;
            let full8 = cnt / 8;
            let rem = cnt & 7;
            for g in 0..full8 {
                let vi = start + g * 8;
                entries.push(VecT8Entry {
                    ptr: unsafe { raw.vecs.vectors_i4.as_ptr().add(vi * S) },
                    scales: unsafe { raw.vecs.scales.as_ptr().add(vi) },
                    cand_idx: di as u16,
                    count: 8,
                });
            }
            if rem > 0 {
                let vi = start + full8 * 8;
                entries.push(VecT8Entry {
                    ptr: unsafe { raw.vecs.vectors_i4.as_ptr().add(vi * S) },
                    scales: unsafe { raw.vecs.scales.as_ptr().add(vi) },
                    cand_idx: di as u16,
                    count: rem as u8,
                });
            }
            for vi in start..end {
                soa.ptrs.push(unsafe { orig.as_ptr().add(vi * S) });
                soa.scales.push(scales[vi]);
                soa.cand_idxs.push(di as u16);
            }
        }

        for &wide_stress in &[false, true] {
            let mut nz_both = Vec::new();
            let mut nz_lo = Vec::new();
            let mut nz_hi = Vec::new();
            let count_lo = if wide_stress { 70 } else { 12 };
            let count_hi = if wide_stress { 70 } else { 11 };
            let count_both = if wide_stress { 20 } else { 3 };
            for i in 0..count_both {
                let qvl = if wide_stress { 110 } else { 25 };
                let qvh = if wide_stress { -105 } else { -18 };
                nz_both.push(NzBothEntry {
                    idx: (i * 11) as u16,
                    qv_lo: qvl,
                    qw_lo: if qvl > 0 { 4 } else { -4 },
                    qv_hi: qvh,
                    qw_hi: if qvh > 0 { 2 } else { -2 },
                });
            }
            for i in 0..count_lo {
                let qv = if (i & 1) == 0 { 40 } else { -35 };
                nz_lo.push(NzEntry {
                    idx: (250 + i * 7) as u16,
                    qv,
                    qw: if qv > 0 { 2 } else { -2 },
                });
            }
            for i in 0..count_hi {
                let qv = if (i & 1) == 0 { -50 } else { 20 };
                nz_hi.push(NzEntry {
                    idx: (300 + i * 9) as u16,
                    qv,
                    qw: if qv > 0 { 2 } else { -4 },
                });
            }
            let meta = compute_query_sparse_meta_cold(&nz_both, &nz_lo, &nz_hi);
            assert_eq!(meta.fits_fast, !wide_stress);

            let mut got_t8 = Vec::new();
            let mut got_soa = Vec::new();
            let max_t8 = unsafe {
                eval_vec_t8_batch_nz(&entries, meta, &nz_both, &nz_lo, &nz_hi, &mut got_t8)
            };
            let max_soa = unsafe {
                eval_vec_chunk_soa_nz(&soa, true, &nz_both, &nz_lo, &nz_hi, &mut got_soa, None)
            };
            assert_eq!(max_t8, max_soa, "max_cs mismatch (wide={wide_stress})");
            assert_eq!(got_t8.len(), got_soa.len(), "len mismatch (wide={wide_stress})");
            for (k, (a, b)) in got_t8.iter().zip(got_soa.iter()).enumerate() {
                assert_eq!(a.cand_idx, b.cand_idx, "cand_idx mismatch at {k}");
                assert_eq!(a.cs, b.cs, "cs mismatch at {k}");
                assert_eq!(a.cos.to_bits(), b.cos.to_bits(), "cos bits mismatch at {k}");
            }
        }
    }

    #[test]
    fn t8_cl_mask_and_zero_copy_trigrams_exact_parity() {
        let mut tri_idf = vec![0.0f32; crate::text::TRIGRAM_SLOTS];
        for (i, v) in tri_idf.iter_mut().enumerate() {
            *v = 0.5 + ((i % 97) as f32) * 0.03;
        }
        // Exercise 1-char, 2-char, 3-char, normal, and MAX_TOKEN_BYTES ASCII tokens.
        let long_tok = "a".repeat(crate::text::MAX_TOKEN_BYTES);
        let q = format!("x ab foo_bar baz123 {long_tok} x");
        let mut term_buf = Vec::new();
        let mut terms: Vec<(u32, u32, u32, u32)> = Vec::new();
        let mut raw_counts = std::collections::BTreeMap::<String, u32>::new();
        crate::text::tokenize(&q, |tok| {
            *raw_counts.entry(tok.to_string()).or_insert(0) += 1;
        });
        let num_docs = 10_000u32;
        let df_of = |t: &str| -> u32 { 10 + (t.len() as u32 * 37) % 1500 };
        for (tok, tf) in &raw_counts {
            let off = term_buf.len() as u32;
            term_buf.extend_from_slice(tok.as_bytes());
            terms.push((off, tok.len() as u32, *tf, df_of(tok)));
        }
        let ref_q = embed_query(&q, num_docs, &tri_idf, |t| df_of(t));
        let mut vec_scratch = [0.0f32; VEC_DIM];
        let mut tri_contribs = Vec::new();
        let mut nz_both = Vec::new();
        let mut nz_lo = Vec::new();
        let mut nz_hi = Vec::new();
        let meta = embed_query_sparse_nz_meta(
            &term_buf,
            &terms,
            num_docs,
            &tri_idf,
            &mut vec_scratch,
            &mut tri_contribs,
            &mut nz_both,
            &mut nz_lo,
            &mut nz_hi,
        )
        .expect("non-empty query");
        assert!(vec_scratch.iter().all(|&v| v == 0.0));
        let ref_meta = compute_query_sparse_meta_cold(&nz_both, &nz_lo, &nz_hi);
        assert_eq!(meta.fits_fast, ref_meta.fits_fast);
        assert_eq!(meta.cl_mask, ref_meta.cl_mask);
        assert_eq!(meta.t8_cl_mask, ref_meta.t8_cl_mask);
        assert_ne!(meta.t8_cl_mask, 0);

        let mut got_qv = [0i8; VEC_DIM];
        for e in &nz_both {
            got_qv[(e.idx as usize) * 2] = e.qv_lo;
            got_qv[(e.idx as usize) * 2 + 1] = e.qv_hi;
        }
        for e in &nz_lo {
            got_qv[(e.idx as usize) * 2] = e.qv;
        }
        for e in &nz_hi {
            got_qv[(e.idx as usize) * 2 + 1] = e.qv;
        }
        assert_eq!(got_qv, ref_q.expect("ref qvec"));
    }

    #[test]
    fn passage_maxp_prefers_colocated_exchange_and_matches_warm_cold_bit_for_bit() {
        use crate::format::encode_postings_v12;
        // Doc 0 (colocated): both terms appear together in passage 3 (talk).
        // Doc 1 (scattered): term A in passage 0, term B in passage 5 (far apart).
        let meta = StoreMeta {
            num_docs: 2,
            avg_dl: 5000.0,
            avg_user_dl: 50.0,
            avg_key_dl: 30.0,
            avg_passage_dl: 256.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: true,
            doc_ids: vec!["colocated".into(), "scattered".into()],
            doc_lens: vec![5000, 5000],
            user_doc_lens: vec![50, 50],
            key_doc_lens: vec![30, 30],
            passage_counts: vec![6, 6],
            passage_talk_masks: vec![0b001001, 0b000001],
            passage_lens_q: vec![16; 12],
            dict_blocks: Vec::new(),
        };
        let mut p1 = Vec::new();
        encode_postings_v12(&[(0, 1, 0, 0, 1u64 << 3), (1, 1, 0, 0, 1u64 << 0)], true, &mut p1);
        let mut p2 = Vec::new();
        encode_postings_v12(&[(0, 1, 0, 0, 1u64 << 3), (1, 1, 0, 0, 1u64 << 5)], true, &mut p2);
        let term_postings = vec![(2.0f32, 2u32, p1.as_slice()), (2.0f32, 2u32, p2.as_slice())];

        let offsets = vec![0u32, 6, 12];
        let p_base = 1.0 - PASS_BM25_B;
        let inv_avg_p = PASS_BM25_B / meta.avg_passage_dl;
        let inv_plen: Vec<f32> = meta
            .passage_lens_q
            .iter()
            .map(|&q| 1.0f32 / (p_base + ((q as f32) * (q as f32)) * inv_avg_p))
            .collect();

        let warm = score_passage_maxp_with_norms(&meta, &offsets, &inv_plen, &term_postings, 10);
        let cold = score_passage_maxp_with_avg_dl(&meta, meta.avg_passage_dl, &term_postings, 10);
        assert_eq!(warm.len(), 2);
        assert_eq!(warm[0].id, "colocated");
        assert!(warm[0].score > warm[1].score * 1.5);
        for (w, c) in warm.iter().zip(cold.iter()) {
            assert_eq!(w.id, c.id);
            assert_eq!(w.score.to_bits(), c.score.to_bits());
        }
    }
}

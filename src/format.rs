// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::bloom::BloomFilter;
use crate::codec;
use crate::error::{Error, Result};

pub const META_FILE: &str = "meta.bin";
pub const DOCS_FILE: &str = "docs.bin";
pub const DOCS_IDX_FILE: &str = "docs.idx";
pub const DICT_FILE: &str = "dict.bin";
pub const POSTINGS_FILE: &str = "postings.bin";
pub const VECTORS_FILE: &str = "vectors.bin";
pub const BLOOM_FILE: &str = "bloom.bin";
pub const MANIFEST_FILE: &str = "manifest.json";
pub const ROUTING_FILE: &str = "routing.bin";
pub const TRIGRAMS_FILE: &str = "trigrams.bin";
pub const BOILERPLATE_FILE: &str = "boilerplate.bin";
pub const DENSE_IVF_FILE: &str = "dense_ivf.bin";
pub const TOMBSTONES_FILE: &str = "tombstones.bin";
pub const REPOS_FILE: &str = "repos.bin";
pub const DENSE_IVF_HEADER_PREFETCH_BYTES: usize = 512 * 1024;

pub const DICT_BLOCK_SIZE: usize = 512;
pub const POSTING_SKIP_BLOCK: usize = 128;
pub const INLINE_POSTING_MAX_DF: u32 = 32;
pub const INLINE_OFFSET_FLAG: u64 = 1u64 << 63;

pub const MAGIC_META: &[u8; 4] = b"TSPM";
pub const MAGIC_DOCS_IDX: &[u8; 4] = b"TSPD";
pub const MAGIC_DICT: &[u8; 4] = b"TSPX";
pub const MAGIC_POSTINGS: &[u8; 4] = b"TSPP";
pub const MAGIC_VECTORS: &[u8; 4] = b"TSPV";
pub const MAGIC_ROUTING: &[u8; 4] = b"TSPR";
pub const MAGIC_TRIGRAMS: &[u8; 4] = b"TSPT";
pub const MAGIC_BOILERPLATE: &[u8; 4] = b"TSPB";
pub const MAGIC_DENSE_IVF: &[u8; 4] = b"TSDQ";
pub const MAGIC_TOMBSTONES: &[u8; 4] = b"TSTM";
pub const MAGIC_REPOS: &[u8; 4] = b"TSRP";
pub const DENSE_IVF_VERSION: u32 = 1;
pub const TOMBSTONES_VERSION: u32 = 1;
pub const REPOS_VERSION: u32 = 1;
pub const FORMAT_VERSION_V9: u32 = 9;
pub const FORMAT_VERSION_V10: u32 = 10;
pub const FORMAT_VERSION_V11: u32 = 11;
pub const FORMAT_VERSION: u32 = 12;
pub const MAX_PASSAGES_PER_DOC: usize = 64;
pub const VECTORS_VERSION_BLOCKED: u32 = 12;
pub const DEFAULT_VEC_BLOCK_DOCS: u32 = 32;
pub const VEC_FLAG_FIXED_DOC_STRIDE: u32 = 1;
pub const VEC_V12_HEADER_LEN: usize = 48;
pub const VEC_V12_DIR_ENTRY_LEN: usize = 24;
pub const VEC_V12_PREFIX_READ_BYTES: usize = 16 * 1024;
pub const VEC_V12_MAX_DIR_BLOCKS: u32 = 1 << 20;
pub const ROUTING_VERSION: u32 = 2;
pub const BOILERPLATE_VERSION: u32 = 1;

/// Returns `true` when `vectors.bin` should be encoded in blocked `TSPV` v12 format.
/// Controlled by `TSP_VECTORS_FORMAT=v11|v12` (defaults to `true` / `v12`).
pub fn default_vectors_v12() -> bool {
    if let Ok(s) = std::env::var("TSP_VECTORS_FORMAT") {
        let t = s.trim();
        if t.eq_ignore_ascii_case("v11") || t == "11" {
            return false;
        }
    }
    true
}

/// Resolve `TSPV` v12 docs-per-block from `TSP_VEC_BLOCK_DOCS` (clamped `1..=4096`).
pub fn default_vec_block_docs() -> u32 {
    if let Ok(s) = std::env::var("TSP_VEC_BLOCK_DOCS") {
        if let Ok(v) = s.trim().parse::<u32>() {
            return v.clamp(1, 4096);
        }
    }
    DEFAULT_VEC_BLOCK_DOCS
}

#[inline(always)]
pub fn write_varint_u32(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
pub fn read_varint_u32(buf: &[u8], pos: &mut usize) -> u32 {
    let b0 = buf[*pos];
    *pos += 1;
    if b0 < 0x80 {
        return b0 as u32;
    }
    let mut val = (b0 & 0x7f) as u32;
    let mut shift = 7u32;
    loop {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u32) << shift;
        if b < 0x80 {
            return val;
        }
        shift += 7;
    }
}

#[inline(always)]
pub fn write_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
pub fn read_varint_u64(buf: &[u8], pos: &mut usize) -> u64 {
    let b0 = buf[*pos];
    *pos += 1;
    if b0 < 0x80 {
        return b0 as u64;
    }
    let mut val = (b0 & 0x7f) as u64;
    let mut shift = 7u32;
    loop {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if b < 0x80 {
            return val;
        }
        shift += 7;
    }
}

pub fn read_varint_u32_checked(buf: &[u8], pos: &mut usize) -> Result<u32> {
    let mut val = 0u32;
    let mut shift = 0u32;
    for _ in 0..5 {
        if *pos >= buf.len() {
            return Err(Error::Format("truncated varint u32".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if shift == 28 && (b & 0xf0) != 0 {
            return Err(Error::Format("overflowing varint u32".into()));
        }
        val |= ((b & 0x7f) as u32) << shift;
        if b < 0x80 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(Error::Format("unterminated varint u32".into()))
}

pub fn read_varint_u64_checked(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if *pos >= buf.len() {
            return Err(Error::Format("truncated varint u64".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if shift == 63 && (b & 0xfe) != 0 {
            return Err(Error::Format("overflowing varint u64".into()));
        }
        val |= ((b & 0x7f) as u64) << shift;
        if b < 0x80 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(Error::Format("unterminated varint u64".into()))
}

/// Encode sorted `(doc_idx, tf, user_tf, key_tf)` postings (no passage sub-stream).
#[allow(dead_code)]
pub fn encode_postings(postings: &[(u32, u32, u32, u32)], out: &mut Vec<u8>) {
    let tmp: Vec<(u32, u32, u32, u32, u64)> = postings
        .iter()
        .map(|&(d, tf, u, k)| (d, tf, u, k, 0u64))
        .collect();
    encode_postings_v12(&tmp, false, out);
}

/// Encode sorted `(doc_idx, tf, user_tf, key_tf, passage_mask)` postings using baseline 1-bit
/// delta+varint encoding for the body stream, followed by optional distinct-user `(doc_idx, user_tf)`,
/// session-key `(doc_idx, key_tf)`, and aligned passage-mask (`0` = empty, `(pid<<1)|1` = single
/// passage in 1 byte, `2 + varint_u64(mask)` = multi-passage) sub-streams.
pub fn encode_postings_v12(
    postings: &[(u32, u32, u32, u32, u64)],
    emit_passages: bool,
    out: &mut Vec<u8>,
) {
    let df = postings.len();
    if df == 0 {
        return;
    }
    if df <= POSTING_SKIP_BLOCK {
        let mut prev = 0u32;
        for (i, &(doc_idx, tf, _, _, _)) in postings.iter().enumerate() {
            let delta = if i == 0 { doc_idx } else { doc_idx - prev - 1 };
            prev = doc_idx;
            if tf == 1 {
                write_varint_u32((delta << 1) | 1, out);
            } else {
                write_varint_u32(delta << 1, out);
                write_varint_u32(tf - 2, out);
            }
        }
    } else {
        let mut skip_buf = Vec::with_capacity((df / POSTING_SKIP_BLOCK + 1) * 6);
        let mut blocks_buf = Vec::with_capacity(df * 2);
        let mut prev = 0u32;
        let mut prev_last_doc = 0u32;

        for (bi, chunk) in postings.chunks(POSTING_SKIP_BLOCK).enumerate() {
            let start_len = blocks_buf.len();
            let mut max_tf = 0u32;
            for (i, &(doc_idx, tf, _, _, _)) in chunk.iter().enumerate() {
                let delta = if bi == 0 && i == 0 {
                    doc_idx
                } else {
                    doc_idx - prev - 1
                };
                prev = doc_idx;
                if tf > max_tf {
                    max_tf = tf;
                }
                if tf == 1 {
                    write_varint_u32((delta << 1) | 1, &mut blocks_buf);
                } else {
                    write_varint_u32(delta << 1, &mut blocks_buf);
                    write_varint_u32(tf - 2, &mut blocks_buf);
                }
            }
            let blk_len = (blocks_buf.len() - start_len) as u32;
            let last_doc = chunk.last().unwrap().0;
            let last_doc_delta = if bi == 0 {
                last_doc
            } else {
                last_doc - prev_last_doc - 1
            };
            prev_last_doc = last_doc;
            write_varint_u32(last_doc_delta, &mut skip_buf);
            write_varint_u32(max_tf, &mut skip_buf);
            write_varint_u32(blk_len, &mut skip_buf);
        }

        write_varint_u32(skip_buf.len() as u32, out);
        out.extend_from_slice(&skip_buf);
        out.extend_from_slice(&blocks_buf);
    }

    // Append optional distinct-user, session-key, and passage-mask sub-streams.
    let udf = postings.iter().filter(|&&(_, _, u, _, _)| u > 0).count() as u32;
    let kdf = postings.iter().filter(|&&(_, _, _, kf, _)| kf > 0).count() as u32;
    let has_p = emit_passages && postings.iter().any(|&(_, _, _, _, pm)| pm != 0);
    if udf > 0 || kdf > 0 || has_p {
        write_varint_u32(udf, out);
        let mut prev = 0u32;
        let mut first = true;
        for &(doc_idx, _, utf, _, _) in postings {
            if utf == 0 {
                continue;
            }
            let delta = if first {
                first = false;
                doc_idx
            } else {
                doc_idx - prev - 1
            };
            prev = doc_idx;
            if utf == 1 {
                write_varint_u32((delta << 1) | 1, out);
            } else {
                write_varint_u32(delta << 1, out);
                write_varint_u32(utf - 2, out);
            }
        }
        if kdf > 0 || has_p {
            write_varint_u32(kdf, out);
            let mut kprev = 0u32;
            let mut kfirst = true;
            for &(doc_idx, _, _, ktf, _) in postings {
                if ktf == 0 {
                    continue;
                }
                let delta = if kfirst {
                    kfirst = false;
                    doc_idx
                } else {
                    doc_idx - kprev - 1
                };
                kprev = doc_idx;
                if ktf == 1 {
                    write_varint_u32((delta << 1) | 1, out);
                } else {
                    write_varint_u32(delta << 1, out);
                    write_varint_u32(ktf - 2, out);
                }
            }
            if has_p {
                out.push(1u8);
                for &(_, _, _, _, pm) in postings {
                    if pm == 0 {
                        out.push(0u8);
                    } else if (pm & (pm - 1)) == 0 {
                        let pid = pm.trailing_zeros() as u8;
                        out.push((pid << 1) | 1);
                    } else {
                        out.push(2u8);
                        write_varint_u64(pm, out);
                    }
                }
            }
        }
    }
}

/// Iterate body postings `(doc_idx, total_tf)` in a tight 1-bit loop, returning the remaining
/// byte slice (empty if no distinct-user sub-stream is present).
#[inline(always)]
pub fn for_each_posting<'a>(
    bytes: &'a [u8],
    df: u32,
    mut on_body: impl FnMut(u32, u32),
) -> &'a [u8] {
    if df == 0 || bytes.is_empty() {
        return &[];
    }
    let mut pos = 0usize;
    if df as usize > POSTING_SKIP_BLOCK {
        let skip_len = read_varint_u32(bytes, &mut pos) as usize;
        pos += skip_len;
    }
    let mut prev = 0u32;
    for i in 0..df {
        let code = read_varint_u32(bytes, &mut pos);
        let delta = code >> 1;
        let doc_idx = if i == 0 { delta } else { prev + 1 + delta };
        prev = doc_idx;
        let tf = if (code & 1) != 0 {
            1
        } else {
            read_varint_u32(bytes, &mut pos) + 2
        };
        on_body(doc_idx, tf);
    }
    &bytes[pos..]
}

/// Iterate the optional distinct-user sub-stream `(doc_idx, user_tf)` returned by `for_each_posting`,
/// returning any remaining byte slice (the optional session-key sub-stream in format 11+).
#[inline(always)]
pub fn for_each_user_posting<'a>(tail: &'a [u8], mut on_user: impl FnMut(u32, u32)) -> &'a [u8] {
    if tail.is_empty() {
        return &[];
    }
    let mut pos = 0usize;
    let udf = read_varint_u32(tail, &mut pos);
    let mut uprev = 0u32;
    for i in 0..udf {
        let code = read_varint_u32(tail, &mut pos);
        let delta = code >> 1;
        let doc_idx = if i == 0 { delta } else { uprev + 1 + delta };
        uprev = doc_idx;
        let utf = if (code & 1) != 0 {
            1
        } else {
            read_varint_u32(tail, &mut pos) + 2
        };
        on_user(doc_idx, utf);
    }
    &tail[pos..]
}

/// Iterate the optional session-key sub-stream `(doc_idx, key_tf)` returned by `for_each_user_posting`,
/// returning any remaining byte slice (the optional aligned passage-mask sub-stream in format 12+).
#[inline(always)]
pub fn for_each_key_posting<'a>(tail: &'a [u8], mut on_key: impl FnMut(u32, u32)) -> &'a [u8] {
    if tail.is_empty() {
        return &[];
    }
    let mut pos = 0usize;
    let kdf = read_varint_u32(tail, &mut pos);
    let mut kprev = 0u32;
    for i in 0..kdf {
        let code = read_varint_u32(tail, &mut pos);
        let delta = code >> 1;
        let doc_idx = if i == 0 { delta } else { kprev + 1 + delta };
        kprev = doc_idx;
        let ktf = if (code & 1) != 0 {
            1
        } else {
            read_varint_u32(tail, &mut pos) + 2
        };
        on_key(doc_idx, ktf);
    }
    &tail[pos..]
}

/// Iterate the optional aligned passage-mask sub-stream returned by `for_each_key_posting`.
/// Calls `on_mask(posting_index, pmask)` for each non-zero passage bitmask in `0..df`.
/// Returns `true` if a passage sub-stream was present.
#[inline(always)]
pub fn for_each_passage_mask(
    ptail: &[u8],
    df: u32,
    mut on_mask: impl FnMut(usize, u64),
) -> bool {
    if ptail.is_empty() || ptail[0] == 0 {
        return false;
    }
    let mut pos = 1usize;
    let n = df as usize;
    for i in 0..n {
        if pos >= ptail.len() {
            break;
        }
        let tag = ptail[pos];
        pos += 1;
        let mask = if tag == 0 {
            0u64
        } else if (tag & 1) != 0 {
            1u64 << (tag >> 1)
        } else {
            read_varint_u64(ptail, &mut pos)
        };
        if mask != 0 {
            on_mask(i, mask);
        }
    }
    true
}

#[derive(Debug, Clone)]
pub struct DictBlockMeta {
    pub first_term: String,
    pub offset: u64,
    pub len: u32,
}

#[derive(Debug, Clone)]
pub struct StoreMeta {
    pub num_docs: u32,
    pub avg_dl: f32,
    pub avg_user_dl: f32,
    pub avg_key_dl: f32,
    pub avg_passage_dl: f32,
    pub has_user_field: bool,
    pub has_key_field: bool,
    pub has_passage_field: bool,
    pub doc_ids: Vec<String>,
    pub doc_lens: Vec<u32>,
    pub user_doc_lens: Vec<u32>,
    pub key_doc_lens: Vec<u32>,
    pub passage_counts: Vec<u8>,
    pub passage_talk_masks: Vec<u64>,
    pub passage_lens_q: Vec<u8>,
    pub dict_blocks: Vec<DictBlockMeta>,
}

#[derive(Debug, Clone, Copy)]
pub struct ChunkBlockEntry {
    pub offset: u64,
    pub comp_len: u32,
    pub raw_len: u32,
    pub first_chunk_id: u32,
}

#[derive(Debug, Clone)]
pub struct DocsIndex {
    pub zstd_dict: Vec<u8>,
    pub blocks: Vec<ChunkBlockEntry>,
    /// Per-doc list of `(start_chunk_id, run_len)` runs reconstructing the doc's steps.
    pub doc_runs: Vec<Vec<(u32, u32)>>,
}

#[derive(Debug, Clone, Copy)]
pub struct TermEntry {
    pub df: u32,
    /// If top bit `INLINE_OFFSET_FLAG` is set, lower 63 bits index into `inline_postings`.
    /// Otherwise this is an offset in `postings.bin`.
    pub post_offset: u64,
    pub post_len: u32,
}

#[derive(Debug, Clone)]
pub struct ColdTermEntry {
    pub df: u32,
    pub post_offset: u64,
    pub post_len: u32,
    pub inline: Option<Vec<u8>>,
}

pub enum DictBuildEntry<'a> {
    Inline {
        term: &'a str,
        df: u32,
        postings: &'a [u8],
    },
    External {
        term: &'a str,
        df: u32,
        post_offset: u64,
        post_len: u32,
    },
}

#[derive(Debug, Clone)]
pub struct VectorsData {
    pub num_vecs: u32,
    pub dim: u32,
    pub trigram_idf: Vec<f32>,
    pub vec_doc_ids: Vec<u32>,
    pub scales: Vec<f32>,
    /// Packed signed 4-bit values: 2 dims per byte (dim/2 bytes per vector).
    pub vectors_i4: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorsHeader {
    pub version: u32,
    pub num_vecs: u32,
    pub dim: u32,
    pub trigram_slots: u32,
    pub block_docs: u32,
    pub num_blocks: u32,
    pub flags: u32,
    pub trigram_offset: u64,
    pub trigram_comp_len: u32,
    pub trigram_raw_len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VecBlockMeta {
    pub first_doc_id: u32,
    pub last_doc_id: u32,
    pub offset: u64,
    pub comp_len: u32,
    pub raw_len: u32,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(Error::Format("truncated binary data".into()));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn check_header_version(&mut self, magic: &[u8; 4], min_ver: u32, max_ver: u32) -> Result<u32> {
        let m = self.take(4)?;
        if m != magic {
            return Err(Error::Format("bad file magic".into()));
        }
        let ver = self.read_u32()?;
        if ver < min_ver || ver > max_ver {
            return Err(Error::Format(format!("unsupported format version {ver}")));
        }
        Ok(ver)
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

pub fn encode_meta(meta: &StoreMeta) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(
        meta.doc_lens.len() * 24 + meta.passage_lens_q.len() + meta.dict_blocks.len() * 20,
    );
    raw.extend_from_slice(&meta.num_docs.to_le_bytes());
    raw.extend_from_slice(&meta.avg_dl.to_le_bytes());
    raw.extend_from_slice(&meta.avg_user_dl.to_le_bytes());
    raw.extend_from_slice(&meta.avg_key_dl.to_le_bytes());
    raw.extend_from_slice(&meta.avg_passage_dl.to_le_bytes());
    for &dl in &meta.doc_lens {
        write_varint_u32(dl, &mut raw);
    }
    for &udl in &meta.user_doc_lens {
        write_varint_u32(udl, &mut raw);
    }
    for &kdl in &meta.key_doc_lens {
        write_varint_u32(kdl, &mut raw);
    }
    let mut prev_id: &[u8] = b"";
    for id in &meta.doc_ids {
        let b = id.as_bytes();
        let lcp = prev_id
            .iter()
            .zip(b.iter())
            .take_while(|(a, c)| a == c)
            .count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw);
        write_varint_u32(suf.len() as u32, &mut raw);
        raw.extend_from_slice(suf);
        prev_id = b;
    }
    write_varint_u32(meta.dict_blocks.len() as u32, &mut raw);
    let mut prev_term: &[u8] = b"";
    let mut prev_off: u64 = 0;
    for blk in &meta.dict_blocks {
        let b = blk.first_term.as_bytes();
        let lcp = prev_term
            .iter()
            .zip(b.iter())
            .take_while(|(a, c)| a == c)
            .count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw);
        write_varint_u32(suf.len() as u32, &mut raw);
        raw.extend_from_slice(suf);
        write_varint_u64(blk.offset - prev_off, &mut raw);
        write_varint_u32(blk.len, &mut raw);
        prev_term = b;
        prev_off = blk.offset;
    }
    let n_docs = meta.num_docs as usize;
    if meta.passage_counts.len() == n_docs && meta.passage_talk_masks.len() == n_docs {
        raw.extend_from_slice(&meta.passage_counts);
        for &tm in &meta.passage_talk_masks {
            write_varint_u64(tm, &mut raw);
        }
        write_varint_u32(meta.passage_lens_q.len() as u32, &mut raw);
        raw.extend_from_slice(&meta.passage_lens_q);
    } else {
        raw.resize(raw.len() + n_docs, 0u8);
        for _ in 0..n_docs {
            write_varint_u64(0, &mut raw);
        }
        write_varint_u32(0, &mut raw);
    }

    let comp = codec::compress(&raw, 6)?;
    let mut out = Vec::with_capacity(12 + comp.len());
    out.extend_from_slice(MAGIC_META);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_meta(bytes: &[u8]) -> Result<StoreMeta> {
    const MAX_META_RAW: usize = 256 * 1024 * 1024;
    let mut r = Reader::new(bytes);
    let ver = r.check_header_version(MAGIC_META, FORMAT_VERSION_V9, FORMAT_VERSION)?;
    let raw_len = r.read_u32()? as usize;
    if raw_len > MAX_META_RAW {
        return Err(Error::Format("meta raw_len exceeds limit".into()));
    }
    let raw = codec::decompress(&bytes[12..], raw_len)?;
    let has_user_field = ver >= FORMAT_VERSION_V10;
    let has_key_field = ver >= FORMAT_VERSION_V11;
    let has_passage_field = ver >= FORMAT_VERSION;
    let min_hdr = if has_passage_field {
        20
    } else if has_key_field {
        16
    } else if has_user_field {
        12
    } else {
        8
    };
    if raw.len() < min_hdr {
        return Err(Error::Format("truncated meta payload".into()));
    }
    let num_docs = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let avg_dl = f32::from_le_bytes(raw[4..8].try_into().unwrap());
    let (avg_user_dl, avg_key_dl, avg_passage_dl, mut pos) = if has_passage_field {
        (
            f32::from_le_bytes(raw[8..12].try_into().unwrap()),
            f32::from_le_bytes(raw[12..16].try_into().unwrap()),
            f32::from_le_bytes(raw[16..20].try_into().unwrap()),
            20usize,
        )
    } else if has_key_field {
        (
            f32::from_le_bytes(raw[8..12].try_into().unwrap()),
            f32::from_le_bytes(raw[12..16].try_into().unwrap()),
            256.0f32,
            16usize,
        )
    } else if has_user_field {
        (
            f32::from_le_bytes(raw[8..12].try_into().unwrap()),
            1.0f32,
            256.0f32,
            12usize,
        )
    } else {
        (1.0f32, 1.0f32, 256.0f32, 8usize)
    };
    if !avg_dl.is_finite()
        || !avg_user_dl.is_finite()
        || !avg_key_dl.is_finite()
        || !avg_passage_dl.is_finite()
    {
        return Err(Error::Format("non-finite avg_dl in meta".into()));
    }

    // Each doc requires at least 1 byte for doc_lens + 2 bytes for (lcp, slen) in doc_ids,
    // plus 1 byte each for user_doc_lens / key_doc_lens when present.
    let min_bytes_per_doc = 3usize + usize::from(has_user_field) + usize::from(has_key_field);
    let rem = raw.len().saturating_sub(pos);
    let n_docs = num_docs as usize;
    if n_docs > rem / min_bytes_per_doc {
        return Err(Error::Format(
            "meta num_docs exceeds remaining payload bytes".into(),
        ));
    }

    let mut doc_lens = Vec::with_capacity(n_docs);
    for _ in 0..n_docs {
        doc_lens.push(read_varint_u32_checked(&raw, &mut pos)?);
    }
    let mut user_doc_lens = Vec::with_capacity(if has_user_field { n_docs } else { 0 });
    if has_user_field {
        for _ in 0..n_docs {
            user_doc_lens.push(read_varint_u32_checked(&raw, &mut pos)?);
        }
    }
    let mut key_doc_lens = Vec::with_capacity(if has_key_field { n_docs } else { 0 });
    if has_key_field {
        for _ in 0..n_docs {
            key_doc_lens.push(read_varint_u32_checked(&raw, &mut pos)?);
        }
    }
    let mut doc_ids = Vec::with_capacity(n_docs);
    let mut id_buf: Vec<u8> = Vec::with_capacity(64);
    for _ in 0..n_docs {
        let lcp = read_varint_u32_checked(&raw, &mut pos)? as usize;
        let slen = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if lcp > id_buf.len() {
            return Err(Error::Format("corrupt meta doc_id lcp".into()));
        }
        if slen > raw.len().saturating_sub(pos) {
            return Err(Error::Format("truncated meta doc_id suffix".into()));
        }
        id_buf.truncate(lcp);
        id_buf.extend_from_slice(&raw[pos..pos + slen]);
        pos += slen;
        let s = std::str::from_utf8(&id_buf)
            .map_err(|e| Error::Format(e.to_string()))?
            .to_owned();
        doc_ids.push(s);
    }
    let num_blocks = read_varint_u32_checked(&raw, &mut pos)? as usize;
    // Each dict block takes at least 4 bytes: lcp, slen, offset delta, len.
    if num_blocks > raw.len().saturating_sub(pos) / 4 {
        return Err(Error::Format(
            "meta num_blocks exceeds remaining payload bytes".into(),
        ));
    }
    let mut dict_blocks = Vec::with_capacity(num_blocks);
    let mut term_buf: Vec<u8> = Vec::with_capacity(128);
    let mut prev_off: u64 = 0;
    for _ in 0..num_blocks {
        let lcp = read_varint_u32_checked(&raw, &mut pos)? as usize;
        let slen = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if lcp > term_buf.len() {
            return Err(Error::Format("corrupt meta dict_block lcp".into()));
        }
        if slen > raw.len().saturating_sub(pos) {
            return Err(Error::Format("truncated meta dict_block term".into()));
        }
        term_buf.truncate(lcp);
        term_buf.extend_from_slice(&raw[pos..pos + slen]);
        pos += slen;
        let first_term = std::str::from_utf8(&term_buf)
            .map_err(|e| Error::Format(e.to_string()))?
            .to_owned();
        let off_delta = read_varint_u64_checked(&raw, &mut pos)?;
        let offset = prev_off
            .checked_add(off_delta)
            .ok_or_else(|| Error::Format("meta dict_block offset overflow".into()))?;
        let len = read_varint_u32_checked(&raw, &mut pos)?;
        prev_off = offset;
        dict_blocks.push(DictBlockMeta {
            first_term,
            offset,
            len,
        });
    }
    let (passage_counts, passage_talk_masks, passage_lens_q) = if has_passage_field {
        if n_docs > raw.len().saturating_sub(pos) {
            return Err(Error::Format("truncated meta passage_counts".into()));
        }
        let pc = raw[pos..pos + n_docs].to_vec();
        pos += n_docs;
        let mut expected_total_p: usize = 0;
        for &c in &pc {
            if (c as usize) > MAX_PASSAGES_PER_DOC {
                return Err(Error::Format("meta passage_count exceeds max".into()));
            }
            expected_total_p = expected_total_p
                .checked_add(c as usize)
                .ok_or_else(|| Error::Format("meta passage_count sum overflow".into()))?;
        }
        let mut ptm = Vec::with_capacity(n_docs);
        for _ in 0..n_docs {
            ptm.push(read_varint_u64_checked(&raw, &mut pos)?);
        }
        let total_p = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if total_p != expected_total_p {
            return Err(Error::Format("meta total_passages count mismatch".into()));
        }
        if total_p > raw.len().saturating_sub(pos) {
            return Err(Error::Format("truncated meta passage_lens_q".into()));
        }
        let plq = raw[pos..pos + total_p].to_vec();
        (pc, ptm, plq)
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    Ok(StoreMeta {
        num_docs,
        avg_dl,
        avg_user_dl,
        avg_key_dl,
        avg_passage_dl,
        has_user_field,
        has_key_field,
        has_passage_field,
        doc_ids,
        doc_lens,
        user_doc_lens,
        key_doc_lens,
        passage_counts,
        passage_talk_masks,
        passage_lens_q,
        dict_blocks,
    })
}

pub fn encode_chunk_block_with(
    chunks: &[&[u8]],
    compressor: &mut codec::BlockCompressor<'_>,
) -> Result<(Vec<u8>, u32)> {
    let total_data: usize = chunks.iter().map(|c| c.len()).sum();
    let mut raw = Vec::with_capacity(8 + chunks.len() * 4 + total_data);
    write_varint_u32(chunks.len() as u32, &mut raw);
    for c in chunks {
        write_varint_u32(c.len() as u32, &mut raw);
    }
    for c in chunks {
        raw.extend_from_slice(c);
    }
    let raw_len = raw.len() as u32;
    let comp = compressor.compress(&raw)?;
    Ok((comp, raw_len))
}

pub fn decode_chunk_block(comp: &[u8], raw_len: u32, dict: &[u8]) -> Result<Vec<Vec<u8>>> {
    let raw = codec::decompress_with_dict(comp, raw_len as usize, dict)?;
    if raw.len() != raw_len as usize {
        return Err(Error::Format(
            "decompressed chunk block length mismatch".into(),
        ));
    }
    let mut pos = 0usize;
    let count = read_varint_u32(&raw, &mut pos) as usize;
    let mut lens = Vec::with_capacity(count);
    for _ in 0..count {
        lens.push(read_varint_u32(&raw, &mut pos) as usize);
    }
    let mut chunks = Vec::with_capacity(count);
    for len in lens {
        if pos + len > raw.len() {
            return Err(Error::Format("truncated chunk payload".into()));
        }
        chunks.push(raw[pos..pos + len].to_vec());
        pos += len;
    }
    Ok(chunks)
}

/// Compact a flat list of chunk IDs into consecutive `(start_id, run_len)` runs.
pub fn chunk_ids_to_runs(ids: &[u32]) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        let start = ids[i];
        let mut len = 1u32;
        while i + (len as usize) < ids.len() && ids[i + (len as usize)] == start + len {
            len += 1;
        }
        runs.push((start, len));
        i += len as usize;
    }
    runs
}

pub fn encode_docs_idx(idx: &DocsIndex) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(
        8 + idx.zstd_dict.len() + idx.blocks.len() * 20 + idx.doc_runs.len() * 16,
    );
    write_varint_u32(idx.zstd_dict.len() as u32, &mut raw);
    raw.extend_from_slice(&idx.zstd_dict);
    write_varint_u32(idx.blocks.len() as u32, &mut raw);
    let mut prev_off = 0u64;
    let mut prev_cid = 0u32;
    for b in &idx.blocks {
        write_varint_u64(b.offset - prev_off, &mut raw);
        write_varint_u32(b.comp_len, &mut raw);
        write_varint_u32(b.raw_len, &mut raw);
        write_varint_u32(b.first_chunk_id - prev_cid, &mut raw);
        prev_off = b.offset;
        prev_cid = b.first_chunk_id;
    }
    write_varint_u32(idx.doc_runs.len() as u32, &mut raw);
    for runs in &idx.doc_runs {
        write_varint_u32(runs.len() as u32, &mut raw);
        for &(start, len) in runs {
            write_varint_u32(start, &mut raw);
            write_varint_u32(len, &mut raw);
        }
    }
    let comp = codec::compress(&raw, 6)?;
    let mut out = Vec::with_capacity(12 + comp.len());
    out.extend_from_slice(MAGIC_DOCS_IDX);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_docs_idx(bytes: &[u8]) -> Result<DocsIndex> {
    let mut r = Reader::new(bytes);
    r.check_header_version(MAGIC_DOCS_IDX, FORMAT_VERSION_V9, FORMAT_VERSION)?;
    let raw_len = r.read_u32()? as usize;
    let comp = &bytes[12..];
    let raw = codec::decompress(comp, raw_len)?;
    let mut pos = 0usize;
    let dict_len = read_varint_u32(&raw, &mut pos) as usize;
    if pos + dict_len > raw.len() {
        return Err(Error::Format("truncated zstd dict in docs.idx".into()));
    }
    let zstd_dict = raw[pos..pos + dict_len].to_vec();
    pos += dict_len;

    let n_blocks = read_varint_u32(&raw, &mut pos) as usize;
    let mut blocks = Vec::with_capacity(n_blocks);
    let mut prev_off = 0u64;
    let mut prev_cid = 0u32;
    for _ in 0..n_blocks {
        let off = prev_off + read_varint_u64(&raw, &mut pos);
        let comp_len = read_varint_u32(&raw, &mut pos);
        let blk_raw_len = read_varint_u32(&raw, &mut pos);
        let first_cid = prev_cid + read_varint_u32(&raw, &mut pos);
        prev_off = off;
        prev_cid = first_cid;
        blocks.push(ChunkBlockEntry {
            offset: off,
            comp_len,
            raw_len: blk_raw_len,
            first_chunk_id: first_cid,
        });
    }
    let n_docs = read_varint_u32(&raw, &mut pos) as usize;
    let mut doc_runs = Vec::with_capacity(n_docs);
    for _ in 0..n_docs {
        let n_runs = read_varint_u32(&raw, &mut pos) as usize;
        let mut runs = Vec::with_capacity(n_runs);
        for _ in 0..n_runs {
            let start = read_varint_u32(&raw, &mut pos);
            let len = read_varint_u32(&raw, &mut pos);
            runs.push((start, len));
        }
        doc_runs.push(runs);
    }
    Ok(DocsIndex {
        zstd_dict,
        blocks,
        doc_runs,
    })
}

pub fn encode_dict_block_raw(entries: &[DictBuildEntry<'_>], out: &mut Vec<u8>) {
    write_varint_u32(entries.len() as u32, out);
    let base_ext_offset = entries
        .iter()
        .find_map(|e| match *e {
            DictBuildEntry::External { post_offset, .. } => Some(post_offset),
            DictBuildEntry::Inline { .. } => None,
        })
        .unwrap_or(0);
    write_varint_u64(base_ext_offset, out);

    let mut prev_term: &[u8] = b"";
    let mut prev_ext_offset = base_ext_offset;

    for e in entries {
        let term = match *e {
            DictBuildEntry::Inline { term, .. } | DictBuildEntry::External { term, .. } => {
                term.as_bytes()
            }
        };
        let lcp = prev_term
            .iter()
            .zip(term.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let suffix = &term[lcp..];
        write_varint_u32(lcp as u32, out);
        write_varint_u32(suffix.len() as u32, out);
        out.extend_from_slice(suffix);
        prev_term = term;

        match *e {
            DictBuildEntry::Inline { df, postings, .. } => {
                write_varint_u32(df, out);
                write_varint_u32(postings.len() as u32, out);
                out.extend_from_slice(postings);
            }
            DictBuildEntry::External {
                df,
                post_offset,
                post_len,
                ..
            } => {
                write_varint_u32(df, out);
                write_varint_u64(post_offset - prev_ext_offset, out);
                write_varint_u32(post_len, out);
                prev_ext_offset = post_offset;
            }
        }
    }
}

pub fn compress_dict_block_with(
    raw: &[u8],
    compressor: &mut codec::BlockCompressor<'_>,
) -> Result<Vec<u8>> {
    let comp = compressor.compress(raw)?;
    let mut out = Vec::with_capacity(4 + comp.len());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decompress_dict_block(block_bytes: &[u8]) -> Result<Vec<u8>> {
    if block_bytes.len() < 4 {
        return Err(Error::Format("truncated dict block header".into()));
    }
    let raw_len = u32::from_le_bytes(block_bytes[0..4].try_into().unwrap()) as usize;
    codec::decompress(&block_bytes[4..], raw_len)
}

/// Look up multiple sorted target terms in a single compressed front-coded dictionary block.
pub fn lookup_terms_in_block<'a>(
    block_bytes: &[u8],
    targets: &[&'a str],
    out: &mut HashMap<&'a str, ColdTermEntry>,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let raw = decompress_dict_block(block_bytes)?;
    let mut pos = 0usize;
    let count = read_varint_u32(&raw, &mut pos) as usize;
    let mut prev_ext_offset = read_varint_u64(&raw, &mut pos);

    let mut term_buf: Vec<u8> = Vec::with_capacity(128);
    let mut ti = 0usize;

    for _ in 0..count {
        let lcp = read_varint_u32(&raw, &mut pos) as usize;
        let suf_len = read_varint_u32(&raw, &mut pos) as usize;
        term_buf.truncate(lcp);
        term_buf.extend_from_slice(&raw[pos..pos + suf_len]);
        pos += suf_len;

        let df = read_varint_u32(&raw, &mut pos);
        let (post_offset, post_len, inline_slice) = if df <= INLINE_POSTING_MAX_DF {
            let ilen = read_varint_u32(&raw, &mut pos) as usize;
            let s = &raw[pos..pos + ilen];
            pos += ilen;
            (0u64, ilen as u32, Some(s))
        } else {
            let delta = read_varint_u64(&raw, &mut pos);
            let plen = read_varint_u32(&raw, &mut pos);
            prev_ext_offset += delta;
            (prev_ext_offset, plen, None)
        };

        while ti < targets.len() && targets[ti].as_bytes() < term_buf.as_slice() {
            ti += 1;
        }
        if ti >= targets.len() {
            break;
        }
        if targets[ti].as_bytes() == term_buf.as_slice() {
            out.insert(
                targets[ti],
                ColdTermEntry {
                    df,
                    post_offset,
                    post_len,
                    inline: inline_slice.map(|s| s.to_vec()),
                },
            );
            ti += 1;
            if ti >= targets.len() {
                break;
            }
        }
    }
    Ok(())
}

/// Decode the entire `dict.bin` file into a map + flat inline postings buffer for warm mode.
pub fn decode_full_dict(
    bytes: &[u8],
    blocks: &[DictBlockMeta],
) -> Result<(HashMap<String, TermEntry>, Vec<u8>)> {
    let mut r = Reader::new(bytes);
    r.check_header_version(MAGIC_DICT, FORMAT_VERSION_V9, FORMAT_VERSION)?;

    let decode_one = |blk: &DictBlockMeta| -> Result<Vec<u8>> {
        let start = blk.offset as usize;
        let end = start + blk.len as usize;
        if end > bytes.len() {
            return Err(Error::Format("dict block out of bounds".into()));
        }
        decompress_dict_block(&bytes[start..end])
    };

    #[cfg(feature = "parallel")]
    let raw_blocks: Vec<Result<Vec<u8>>> = {
        use rayon::prelude::*;
        blocks.par_iter().map(decode_one).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let raw_blocks: Vec<Result<Vec<u8>>> = blocks.iter().map(decode_one).collect();

    let mut map = HashMap::with_capacity(blocks.len() * DICT_BLOCK_SIZE);
    let mut inline_postings: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut term_buf: Vec<u8> = Vec::with_capacity(128);

    for raw_res in raw_blocks {
        let raw = raw_res?;
        let mut pos = 0usize;
        let count = read_varint_u32(&raw, &mut pos) as usize;
        let mut prev_ext_offset = read_varint_u64(&raw, &mut pos);
        term_buf.clear();

        for _ in 0..count {
            let lcp = read_varint_u32(&raw, &mut pos) as usize;
            let suf_len = read_varint_u32(&raw, &mut pos) as usize;
            term_buf.truncate(lcp);
            term_buf.extend_from_slice(&raw[pos..pos + suf_len]);
            pos += suf_len;

            let term = std::str::from_utf8(&term_buf)
                .map_err(|e| Error::Format(e.to_string()))?
                .to_owned();

            let df = read_varint_u32(&raw, &mut pos);
            if df <= INLINE_POSTING_MAX_DF {
                let ilen = read_varint_u32(&raw, &mut pos) as usize;
                let ioff = inline_postings.len() as u64;
                inline_postings.extend_from_slice(&raw[pos..pos + ilen]);
                pos += ilen;
                map.insert(
                    term,
                    TermEntry {
                        df,
                        post_offset: ioff | INLINE_OFFSET_FLAG,
                        post_len: ilen as u32,
                    },
                );
            } else {
                let delta = read_varint_u64(&raw, &mut pos);
                let plen = read_varint_u32(&raw, &mut pos);
                prev_ext_offset += delta;
                map.insert(
                    term,
                    TermEntry {
                        df,
                        post_offset: prev_ext_offset,
                        post_len: plen,
                    },
                );
            }
        }
    }
    Ok((map, inline_postings))
}

fn write_vec_v12_header(hdr: &VectorsHeader, out: &mut [u8; VEC_V12_HEADER_LEN]) {
    out[0..4].copy_from_slice(MAGIC_VECTORS);
    out[4..8].copy_from_slice(&hdr.version.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.num_vecs.to_le_bytes());
    out[12..16].copy_from_slice(&hdr.dim.to_le_bytes());
    out[16..20].copy_from_slice(&hdr.trigram_slots.to_le_bytes());
    out[20..24].copy_from_slice(&hdr.block_docs.to_le_bytes());
    out[24..28].copy_from_slice(&hdr.num_blocks.to_le_bytes());
    out[28..32].copy_from_slice(&hdr.flags.to_le_bytes());
    out[32..40].copy_from_slice(&hdr.trigram_offset.to_le_bytes());
    out[40..44].copy_from_slice(&hdr.trigram_comp_len.to_le_bytes());
    out[44..48].copy_from_slice(&hdr.trigram_raw_len.to_le_bytes());
}

fn write_vec_v12_dir_entry(meta: &VecBlockMeta, out: &mut [u8; VEC_V12_DIR_ENTRY_LEN]) {
    out[0..4].copy_from_slice(&meta.first_doc_id.to_le_bytes());
    out[4..8].copy_from_slice(&meta.last_doc_id.to_le_bytes());
    out[8..16].copy_from_slice(&meta.offset.to_le_bytes());
    out[16..20].copy_from_slice(&meta.comp_len.to_le_bytes());
    out[20..24].copy_from_slice(&meta.raw_len.to_le_bytes());
}

fn encode_trigram_idf_frame(trigram_idf: &[f32], comp_enc: &mut codec::BlockCompressor<'_>) -> Result<(Vec<u8>, u32)> {
    let raw_len = trigram_idf
        .len()
        .checked_mul(4)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| Error::Format("trigram_idf length overflow".into()))?;
    let mut raw = Vec::with_capacity(raw_len as usize);
    for &x in trigram_idf {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    let comp = comp_enc.compress(&raw)?;
    Ok((comp, raw_len))
}

fn serialize_vec_block_into(
    doc_ids: &[u32],
    scales: &[f32],
    vectors_i4: &[u8],
    raw_buf: &mut Vec<u8>,
) -> Result<u32> {
    let n = doc_ids.len();
    if n != scales.len() {
        return Err(Error::Format("vector block doc_ids/scales length mismatch".into()));
    }
    let n_u32 = u32::try_from(n).map_err(|_| Error::Format("vector block count overflow".into()))?;
    let raw_len = 4usize
        .checked_add(n.checked_mul(8).ok_or_else(|| Error::Format("vector block size overflow".into()))?)
        .and_then(|v| v.checked_add(vectors_i4.len()))
        .ok_or_else(|| Error::Format("vector block size overflow".into()))?;
    let raw_len_u32 =
        u32::try_from(raw_len).map_err(|_| Error::Format("vector block raw_len overflow".into()))?;
    raw_buf.clear();
    raw_buf.reserve(raw_len);
    raw_buf.extend_from_slice(&n_u32.to_le_bytes());
    for &d in doc_ids {
        raw_buf.extend_from_slice(&d.to_le_bytes());
    }
    for &s in scales {
        raw_buf.extend_from_slice(&s.to_le_bytes());
    }
    raw_buf.extend_from_slice(vectors_i4);
    Ok(raw_len_u32)
}

/// Legacy monolithic `TSPV` v11 encoder (preserved for `TSP_VECTORS_FORMAT=v11` and compat tests).
pub fn encode_vectors_v11(
    num_vecs: u32,
    dim: u32,
    trigram_idf: &[f32],
    vec_doc_ids: &[u32],
    scales: &[f32],
    vectors_i4: &[u8],
) -> Result<Vec<u8>> {
    let mut payload = Vec::with_capacity(
        (trigram_idf.len() + vec_doc_ids.len() + scales.len()) * 4 + vectors_i4.len(),
    );
    for &x in trigram_idf {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    for &d in vec_doc_ids {
        payload.extend_from_slice(&d.to_le_bytes());
    }
    for &s in scales {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    payload.extend_from_slice(vectors_i4);
    let comp = codec::compress(&payload, 9)?;

    let mut out = Vec::with_capacity(24 + comp.len());
    out.extend_from_slice(MAGIC_VECTORS);
    out.extend_from_slice(&FORMAT_VERSION_V11.to_le_bytes());
    out.extend_from_slice(&num_vecs.to_le_bytes());
    out.extend_from_slice(&dim.to_le_bytes());
    out.extend_from_slice(&(trigram_idf.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Blocked `TSPV` v12 encoder with fixed-record offset directory and tail-placed `trigram_idf`.
pub fn encode_vectors_blocked(
    num_vecs: u32,
    dim: u32,
    trigram_idf: &[f32],
    vec_doc_ids: &[u32],
    scales: &[f32],
    vectors_i4: &[u8],
    block_docs: u32,
) -> Result<Vec<u8>> {
    if dim == 0 || dim % 2 != 0 {
        return Err(Error::Format(format!("invalid vector dim {dim}")));
    }
    if block_docs == 0 {
        return Err(Error::Format("vector block_docs must be >= 1".into()));
    }
    let n = num_vecs as usize;
    let stride = (dim as usize) / 2;
    let expected_i4 = n
        .checked_mul(stride)
        .ok_or_else(|| Error::Format("vectors_i4 size overflow".into()))?;
    if vec_doc_ids.len() != n || scales.len() != n || vectors_i4.len() != expected_i4 {
        return Err(Error::Format("vectors encoder input length mismatch".into()));
    }

    let prep = codec::PreparedEncoder::new(3, &[]);
    let mut comp_enc = prep.compressor()?;

    if n == 0 {
        let (tri_comp, tri_raw_len) = encode_trigram_idf_frame(trigram_idf, &mut comp_enc)?;
        let tri_comp_len = u32::try_from(tri_comp.len())
            .map_err(|_| Error::Format("trigram frame length overflow".into()))?;
        let hdr = VectorsHeader {
            version: VECTORS_VERSION_BLOCKED,
            num_vecs: 0,
            dim,
            trigram_slots: trigram_idf.len() as u32,
            block_docs,
            num_blocks: 0,
            flags: VEC_FLAG_FIXED_DOC_STRIDE,
            trigram_offset: VEC_V12_HEADER_LEN as u64,
            trigram_comp_len: tri_comp_len,
            trigram_raw_len: tri_raw_len,
        };
        let mut out = vec![0u8; VEC_V12_HEADER_LEN + tri_comp.len()];
        let mut hdr_buf = [0u8; VEC_V12_HEADER_LEN];
        write_vec_v12_header(&hdr, &mut hdr_buf);
        out[..VEC_V12_HEADER_LEN].copy_from_slice(&hdr_buf);
        out[VEC_V12_HEADER_LEN..].copy_from_slice(&tri_comp);
        return Ok(out);
    }

    // Ensure monotonic `vec_doc_ids` (sort stably only if input is unsorted).
    let is_sorted = vec_doc_ids.windows(2).all(|w| w[0] <= w[1]);
    let (sorted_ids_owned, sorted_scs_owned, sorted_vecs_owned);
    let (ids_ref, scs_ref, vecs_ref): (&[u32], &[f32], &[u8]) = if is_sorted {
        (vec_doc_ids, scales, vectors_i4)
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (vec_doc_ids[i], i));
        let mut si = Vec::with_capacity(n);
        let mut ss = Vec::with_capacity(n);
        let mut sv = Vec::with_capacity(expected_i4);
        for idx in order {
            si.push(vec_doc_ids[idx]);
            ss.push(scales[idx]);
            let off = idx * stride;
            sv.extend_from_slice(&vectors_i4[off..off + stride]);
        }
        sorted_ids_owned = si;
        sorted_scs_owned = ss;
        sorted_vecs_owned = sv;
        (&sorted_ids_owned, &sorted_scs_owned, &sorted_vecs_owned)
    };

    let mut uniq_docs = 1usize;
    for w in ids_ref.windows(2) {
        if w[1] != w[0] {
            uniq_docs += 1;
        }
    }
    let max_doc_id = *ids_ref.last().unwrap();
    let stride_blocks_u64 = (max_doc_id as u64) / (block_docs as u64) + 1;
    let use_fixed_stride = stride_blocks_u64 <= VEC_V12_MAX_DIR_BLOCKS as u64
        && stride_blocks_u64 <= (uniq_docs as u64).saturating_mul(4).saturating_add(64);

    let mut raw_buf = Vec::new();
    let mut payload_bytes: Vec<u8> = Vec::new();
    let mut metas: Vec<VecBlockMeta>;
    let flags: u32;
    let dir_end: u64;

    if use_fixed_stride {
        flags = VEC_FLAG_FIXED_DOC_STRIDE;
        let num_blocks = stride_blocks_u64 as usize;
        dir_end = (VEC_V12_HEADER_LEN + num_blocks * VEC_V12_DIR_ENTRY_LEN) as u64;
        metas = vec![
            VecBlockMeta {
                first_doc_id: u32::MAX,
                last_doc_id: 0,
                offset: dir_end,
                comp_len: 0,
                raw_len: 0,
            };
            num_blocks
        ];
        let mut i = 0usize;
        while i < n {
            let bi = (ids_ref[i] / block_docs) as usize;
            let start = i;
            while i < n && (ids_ref[i] / block_docs) as usize == bi {
                i += 1;
            }
            let first_doc = ids_ref[start];
            let last_doc = ids_ref[i - 1];
            let raw_len = serialize_vec_block_into(
                &ids_ref[start..i],
                &scs_ref[start..i],
                &vecs_ref[start * stride..i * stride],
                &mut raw_buf,
            )?;
            let comp = comp_enc.compress(&raw_buf)?;
            let comp_len = u32::try_from(comp.len())
                .map_err(|_| Error::Format("vector block comp_len overflow".into()))?;
            let offset = dir_end + payload_bytes.len() as u64;
            payload_bytes.extend_from_slice(&comp);
            metas[bi] = VecBlockMeta {
                first_doc_id: first_doc,
                last_doc_id: last_doc,
                offset,
                comp_len,
                raw_len,
            };
        }
    } else {
        flags = 0;
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            let start = i;
            let mut distinct = 1usize;
            let mut prev_doc = ids_ref[i];
            i += 1;
            while i < n {
                let d = ids_ref[i];
                if d != prev_doc {
                    if distinct >= block_docs as usize {
                        break;
                    }
                    distinct += 1;
                    prev_doc = d;
                }
                i += 1;
            }
            ranges.push((start, i));
        }
        if ranges.len() > VEC_V12_MAX_DIR_BLOCKS as usize {
            return Err(Error::Format("vector directory exceeds maximum block count".into()));
        }
        dir_end = (VEC_V12_HEADER_LEN + ranges.len() * VEC_V12_DIR_ENTRY_LEN) as u64;
        metas = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            let first_doc = ids_ref[start];
            let last_doc = ids_ref[end - 1];
            let raw_len = serialize_vec_block_into(
                &ids_ref[start..end],
                &scs_ref[start..end],
                &vecs_ref[start * stride..end * stride],
                &mut raw_buf,
            )?;
            let comp = comp_enc.compress(&raw_buf)?;
            let comp_len = u32::try_from(comp.len())
                .map_err(|_| Error::Format("vector block comp_len overflow".into()))?;
            let offset = dir_end + payload_bytes.len() as u64;
            payload_bytes.extend_from_slice(&comp);
            metas.push(VecBlockMeta {
                first_doc_id: first_doc,
                last_doc_id: last_doc,
                offset,
                comp_len,
                raw_len,
            });
        }
    }

    let trigram_offset = dir_end + payload_bytes.len() as u64;
    let (tri_comp, tri_raw_len) = encode_trigram_idf_frame(trigram_idf, &mut comp_enc)?;
    let tri_comp_len = u32::try_from(tri_comp.len())
        .map_err(|_| Error::Format("trigram frame length overflow".into()))?;

    let hdr = VectorsHeader {
        version: VECTORS_VERSION_BLOCKED,
        num_vecs,
        dim,
        trigram_slots: trigram_idf.len() as u32,
        block_docs,
        num_blocks: metas.len() as u32,
        flags,
        trigram_offset,
        trigram_comp_len: tri_comp_len,
        trigram_raw_len: tri_raw_len,
    };

    let mut out = Vec::with_capacity((dir_end as usize) + payload_bytes.len() + tri_comp.len());
    let mut hdr_buf = [0u8; VEC_V12_HEADER_LEN];
    write_vec_v12_header(&hdr, &mut hdr_buf);
    out.extend_from_slice(&hdr_buf);
    let mut ent_buf = [0u8; VEC_V12_DIR_ENTRY_LEN];
    for m in &metas {
        write_vec_v12_dir_entry(m, &mut ent_buf);
        out.extend_from_slice(&ent_buf);
    }
    out.extend_from_slice(&payload_bytes);
    out.extend_from_slice(&tri_comp);
    Ok(out)
}

/// Streaming `TSPV` v12 writer used by `IngestBuilder::finish` to avoid allocating monolithic
/// `vec_doc_ids`, `scales`, and `flat_vectors` shard copies.
pub fn write_vectors_blocked_streaming(
    path: &Path,
    dim: u32,
    trigram_idf: &[f32],
    stripe_outputs: Vec<(Vec<u32>, Vec<f32>, Vec<u8>)>,
    block_docs: u32,
) -> Result<()> {
    if dim == 0 || dim % 2 != 0 {
        return Err(Error::Format(format!("invalid vector dim {dim}")));
    }
    if block_docs == 0 {
        return Err(Error::Format("vector block_docs must be >= 1".into()));
    }
    let stride = (dim as usize) / 2;
    let mut total_vecs: u64 = 0;
    let mut max_doc_id: Option<u32> = None;
    let mut prev_doc: Option<u32> = None;
    for (ids, scs, vecs) in &stripe_outputs {
        if ids.len() != scs.len() || vecs.len() != ids.len() * stride {
            return Err(Error::Format("stripe vector output length mismatch".into()));
        }
        for &d in ids {
            if let Some(p) = prev_doc {
                if d < p {
                    return Err(Error::Format(
                        "streaming v12 writer requires monotonic doc IDs".into(),
                    ));
                }
            }
            prev_doc = Some(d);
            max_doc_id = Some(d);
        }
        total_vecs += ids.len() as u64;
    }
    let num_vecs = u32::try_from(total_vecs)
        .map_err(|_| Error::Format("vector count exceeds u32::MAX".into()))?;

    let prep = codec::PreparedEncoder::new(3, &[]);
    let mut comp_enc = prep.compressor()?;

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);

    if num_vecs == 0 {
        let (tri_comp, tri_raw_len) = encode_trigram_idf_frame(trigram_idf, &mut comp_enc)?;
        let tri_comp_len = u32::try_from(tri_comp.len())
            .map_err(|_| Error::Format("trigram frame length overflow".into()))?;
        let hdr = VectorsHeader {
            version: VECTORS_VERSION_BLOCKED,
            num_vecs: 0,
            dim,
            trigram_slots: trigram_idf.len() as u32,
            block_docs,
            num_blocks: 0,
            flags: VEC_FLAG_FIXED_DOC_STRIDE,
            trigram_offset: VEC_V12_HEADER_LEN as u64,
            trigram_comp_len: tri_comp_len,
            trigram_raw_len: tri_raw_len,
        };
        let mut hdr_buf = [0u8; VEC_V12_HEADER_LEN];
        write_vec_v12_header(&hdr, &mut hdr_buf);
        w.write_all(&hdr_buf)?;
        w.write_all(&tri_comp)?;
        w.flush()?;
        return Ok(());
    }

    let max_d = max_doc_id.unwrap();
    let num_blocks_u64 = (max_d as u64) / (block_docs as u64) + 1;
    if num_blocks_u64 > VEC_V12_MAX_DIR_BLOCKS as u64 {
        return Err(Error::Format(
            "streaming v12 directory exceeds maximum block count".into(),
        ));
    }
    let num_blocks = num_blocks_u64 as usize;
    let dir_end = (VEC_V12_HEADER_LEN + num_blocks * VEC_V12_DIR_ENTRY_LEN) as u64;

    // Reserve header + directory bytes at offset 0.
    let zeros = vec![0u8; dir_end as usize];
    w.write_all(&zeros)?;

    let mut metas = vec![
        VecBlockMeta {
            first_doc_id: u32::MAX,
            last_doc_id: 0,
            offset: dir_end,
            comp_len: 0,
            raw_len: 0,
        };
        num_blocks
    ];

    let mut cur_bi: Option<usize> = None;
    let mut blk_ids: Vec<u32> = Vec::with_capacity((block_docs as usize).saturating_mul(8));
    let mut blk_scs: Vec<f32> = Vec::with_capacity((block_docs as usize).saturating_mul(8));
    let mut blk_vecs: Vec<u8> =
        Vec::with_capacity((block_docs as usize).saturating_mul(8).saturating_mul(stride));
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut cursor_off: u64 = dir_end;

    let flush_block = |bi: usize,
                       blk_ids: &mut Vec<u32>,
                       blk_scs: &mut Vec<f32>,
                       blk_vecs: &mut Vec<u8>,
                       raw_buf: &mut Vec<u8>,
                       comp_enc: &mut codec::BlockCompressor<'_>,
                       w: &mut BufWriter<File>,
                       cursor_off: &mut u64,
                       metas: &mut [VecBlockMeta]|
     -> Result<()> {
        if blk_ids.is_empty() {
            return Ok(());
        }
        let first_doc = blk_ids[0];
        let last_doc = *blk_ids.last().unwrap();
        let raw_len = serialize_vec_block_into(blk_ids, blk_scs, blk_vecs, raw_buf)?;
        let comp = comp_enc.compress(raw_buf)?;
        let comp_len = u32::try_from(comp.len())
            .map_err(|_| Error::Format("vector block comp_len overflow".into()))?;
        w.write_all(&comp)?;
        metas[bi] = VecBlockMeta {
            first_doc_id: first_doc,
            last_doc_id: last_doc,
            offset: *cursor_off,
            comp_len,
            raw_len,
        };
        *cursor_off += comp.len() as u64;
        blk_ids.clear();
        blk_scs.clear();
        blk_vecs.clear();
        Ok(())
    };

    for (ids, scs, vecs) in stripe_outputs {
        let mut pos = 0usize;
        while pos < ids.len() {
            let bi = (ids[pos] / block_docs) as usize;
            let start = pos;
            while pos < ids.len() && (ids[pos] / block_docs) as usize == bi {
                pos += 1;
            }
            if let Some(prev_bi) = cur_bi {
                if prev_bi != bi {
                    flush_block(
                        prev_bi,
                        &mut blk_ids,
                        &mut blk_scs,
                        &mut blk_vecs,
                        &mut raw_buf,
                        &mut comp_enc,
                        &mut w,
                        &mut cursor_off,
                        &mut metas,
                    )?;
                }
            }
            cur_bi = Some(bi);
            blk_ids.extend_from_slice(&ids[start..pos]);
            blk_scs.extend_from_slice(&scs[start..pos]);
            blk_vecs.extend_from_slice(&vecs[start * stride..pos * stride]);
        }
    }
    if let Some(last_bi) = cur_bi {
        flush_block(
            last_bi,
            &mut blk_ids,
            &mut blk_scs,
            &mut blk_vecs,
            &mut raw_buf,
            &mut comp_enc,
            &mut w,
            &mut cursor_off,
            &mut metas,
        )?;
    }

    let trigram_offset = cursor_off;
    let (tri_comp, tri_raw_len) = encode_trigram_idf_frame(trigram_idf, &mut comp_enc)?;
    let tri_comp_len = u32::try_from(tri_comp.len())
        .map_err(|_| Error::Format("trigram frame length overflow".into()))?;
    w.write_all(&tri_comp)?;
    w.flush()?;

    // Seek back to offset 0 and write finalized header + directory.
    w.seek(SeekFrom::Start(0))?;
    let hdr = VectorsHeader {
        version: VECTORS_VERSION_BLOCKED,
        num_vecs,
        dim,
        trigram_slots: trigram_idf.len() as u32,
        block_docs,
        num_blocks: num_blocks as u32,
        flags: VEC_FLAG_FIXED_DOC_STRIDE,
        trigram_offset,
        trigram_comp_len: tri_comp_len,
        trigram_raw_len: tri_raw_len,
    };
    let mut hdr_buf = [0u8; VEC_V12_HEADER_LEN];
    write_vec_v12_header(&hdr, &mut hdr_buf);
    w.write_all(&hdr_buf)?;
    let mut ent_buf = [0u8; VEC_V12_DIR_ENTRY_LEN];
    for m in &metas {
        write_vec_v12_dir_entry(m, &mut ent_buf);
        w.write_all(&ent_buf)?;
    }
    w.flush()?;
    Ok(())
}

#[allow(dead_code)]
pub fn encode_vectors(
    num_vecs: u32,
    dim: u32,
    trigram_idf: &[f32],
    vec_doc_ids: &[u32],
    scales: &[f32],
    vectors_i4: &[u8],
) -> Result<Vec<u8>> {
    if default_vectors_v12() {
        encode_vectors_blocked(
            num_vecs,
            dim,
            trigram_idf,
            vec_doc_ids,
            scales,
            vectors_i4,
            default_vec_block_docs(),
        )
    } else {
        encode_vectors_v11(num_vecs, dim, trigram_idf, vec_doc_ids, scales, vectors_i4)
    }
}

/// Inspect the magic and format version of a `vectors.bin` buffer or prefix (`>= 8` bytes).
pub fn decode_vectors_version(bytes: &[u8]) -> Result<u32> {
    let mut r = Reader::new(bytes);
    r.check_header_version(MAGIC_VECTORS, FORMAT_VERSION_V9, VECTORS_VERSION_BLOCKED)
}

/// Parse and validate the 48-byte `TSPV` v12 header.
pub fn decode_vectors_v12_header(bytes: &[u8]) -> Result<VectorsHeader> {
    let mut r = Reader::new(bytes);
    let ver = r.check_header_version(
        MAGIC_VECTORS,
        VECTORS_VERSION_BLOCKED,
        VECTORS_VERSION_BLOCKED,
    )?;
    let num_vecs = r.read_u32()?;
    let dim = r.read_u32()?;
    let trigram_slots = r.read_u32()?;
    let block_docs = r.read_u32()?;
    let num_blocks = r.read_u32()?;
    let flags = r.read_u32()?;
    let trigram_offset = r.read_u64()?;
    let trigram_comp_len = r.read_u32()?;
    let trigram_raw_len = r.read_u32()?;

    if dim == 0 || dim % 2 != 0 {
        return Err(Error::Format(format!("invalid v12 vector dim {dim}")));
    }
    if block_docs == 0 {
        return Err(Error::Format("invalid v12 vector block_docs 0".into()));
    }
    if num_blocks > VEC_V12_MAX_DIR_BLOCKS {
        return Err(Error::Format(format!(
            "v12 vector num_blocks {num_blocks} exceeds limit {VEC_V12_MAX_DIR_BLOCKS}"
        )));
    }
    let expected_tri_raw = trigram_slots
        .checked_mul(4)
        .ok_or_else(|| Error::Format("v12 trigram_raw_len overflow".into()))?;
    if trigram_raw_len != expected_tri_raw {
        return Err(Error::Format(format!(
            "v12 trigram_raw_len mismatch: got {trigram_raw_len}, expected {expected_tri_raw}"
        )));
    }
    let dir_bytes = (num_blocks as u64)
        .checked_mul(VEC_V12_DIR_ENTRY_LEN as u64)
        .ok_or_else(|| Error::Format("v12 directory byte size overflow".into()))?;
    let dir_end = (VEC_V12_HEADER_LEN as u64)
        .checked_add(dir_bytes)
        .ok_or_else(|| Error::Format("v12 directory end overflow".into()))?;
    if trigram_offset < dir_end {
        return Err(Error::Format("v12 trigram_offset overlaps directory".into()));
    }
    let _ = trigram_offset
        .checked_add(trigram_comp_len as u64)
        .ok_or_else(|| Error::Format("v12 trigram range overflow".into()))?;

    Ok(VectorsHeader {
        version: ver,
        num_vecs,
        dim,
        trigram_slots,
        block_docs,
        num_blocks,
        flags,
        trigram_offset,
        trigram_comp_len,
        trigram_raw_len,
    })
}

/// Parse and validate the `TSPV` v12 header and full fixed-record offset directory.
pub fn decode_vectors_dir(prefix: &[u8]) -> Result<(VectorsHeader, Vec<VecBlockMeta>)> {
    let hdr = decode_vectors_v12_header(prefix)?;
    let dir_bytes = (hdr.num_blocks as usize)
        .checked_mul(VEC_V12_DIR_ENTRY_LEN)
        .ok_or_else(|| Error::Format("v12 directory size overflow".into()))?;
    let dir_end = VEC_V12_HEADER_LEN
        .checked_add(dir_bytes)
        .ok_or_else(|| Error::Format("v12 directory end overflow".into()))?;
    if prefix.len() < dir_end {
        return Err(Error::Format(format!(
            "truncated v12 vector directory: have {} bytes, need {dir_end}",
            prefix.len()
        )));
    }
    let dir_end_u64 = dir_end as u64;
    let fixed_stride = (hdr.flags & VEC_FLAG_FIXED_DOC_STRIDE) != 0;
    let mut r = Reader::new(&prefix[VEC_V12_HEADER_LEN..dir_end]);
    let mut dir = Vec::with_capacity(hdr.num_blocks as usize);
    let mut prev_end = dir_end_u64;
    let mut prev_last_doc: Option<u32> = None;

    for _ in 0..hdr.num_blocks {
        let first_doc_id = r.read_u32()?;
        let last_doc_id = r.read_u32()?;
        let offset = r.read_u64()?;
        let comp_len = r.read_u32()?;
        let raw_len = r.read_u32()?;
        if comp_len == 0 {
            if raw_len != 0 {
                return Err(Error::Format(
                    "v12 empty vector block has non-zero raw_len".into(),
                ));
            }
        } else {
            if first_doc_id > last_doc_id {
                return Err(Error::Format(
                    "v12 vector block has first_doc_id > last_doc_id".into(),
                ));
            }
            if offset < dir_end_u64 || offset < prev_end {
                return Err(Error::Format(
                    "v12 vector block offset is non-monotonic or overlaps prior data".into(),
                ));
            }
            let end = offset
                .checked_add(comp_len as u64)
                .ok_or_else(|| Error::Format("v12 vector block end overflow".into()))?;
            if end > hdr.trigram_offset {
                return Err(Error::Format(
                    "v12 vector block extends past trigram_offset".into(),
                ));
            }
            if !fixed_stride {
                if let Some(pl) = prev_last_doc {
                    if first_doc_id <= pl {
                        return Err(Error::Format(
                            "v12 sparse vector directory doc ranges overlap".into(),
                        ));
                    }
                }
            }
            prev_end = end;
            prev_last_doc = Some(last_doc_id);
        }
        dir.push(VecBlockMeta {
            first_doc_id,
            last_doc_id,
            offset,
            comp_len,
            raw_len,
        });
    }
    Ok((hdr, dir))
}

/// Locate the non-empty block index containing `doc_id` in a `TSPV` v12 directory.
#[inline]
pub fn find_vector_block(hdr: &VectorsHeader, dir: &[VecBlockMeta], doc_id: u32) -> Option<usize> {
    if (hdr.flags & VEC_FLAG_FIXED_DOC_STRIDE) != 0 {
        let bi = (doc_id / hdr.block_docs) as usize;
        if bi < dir.len() && dir[bi].comp_len > 0 {
            Some(bi)
        } else {
            None
        }
    } else {
        let bi = dir.partition_point(|m| m.last_doc_id < doc_id);
        if bi < dir.len()
            && dir[bi].comp_len > 0
            && doc_id >= dir[bi].first_doc_id
            && doc_id <= dir[bi].last_doc_id
        {
            Some(bi)
        } else {
            None
        }
    }
}

/// Decompress and validate one `TSPV` v12 vector block payload.
pub fn decode_vector_block(
    comp: &[u8],
    meta: &VecBlockMeta,
    expected_dim: u32,
) -> Result<(Vec<u32>, Vec<f32>, Vec<u8>)> {
    if expected_dim == 0 || expected_dim % 2 != 0 {
        return Err(Error::Format(format!(
            "invalid expected vector dim {expected_dim}"
        )));
    }
    if comp.len() != meta.comp_len as usize {
        return Err(Error::Format(format!(
            "v12 vector block comp_len mismatch: got {}, expected {}",
            comp.len(),
            meta.comp_len
        )));
    }
    if meta.comp_len == 0 && meta.raw_len == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let raw = codec::decompress(comp, meta.raw_len as usize)?;
    if raw.len() != meta.raw_len as usize {
        return Err(Error::Format(format!(
            "v12 vector block raw_len mismatch: got {}, expected {}",
            raw.len(),
            meta.raw_len
        )));
    }
    let mut pr = Reader::new(&raw);
    let blk_num_vecs = pr.read_u32()? as usize;
    let stride = (expected_dim as usize) / 2;
    let expected_raw = 4usize
        .checked_add(
            blk_num_vecs
                .checked_mul(8usize.saturating_add(stride))
                .ok_or_else(|| Error::Format("v12 vector block payload overflow".into()))?,
        )
        .ok_or_else(|| Error::Format("v12 vector block payload overflow".into()))?;
    if raw.len() != expected_raw {
        return Err(Error::Format(format!(
            "v12 vector block decoded size mismatch: got {}, expected {expected_raw}",
            raw.len()
        )));
    }
    let mut doc_ids = Vec::with_capacity(blk_num_vecs);
    for _ in 0..blk_num_vecs {
        doc_ids.push(pr.read_u32()?);
    }
    let mut scales = Vec::with_capacity(blk_num_vecs);
    for _ in 0..blk_num_vecs {
        scales.push(pr.read_f32()?);
    }
    let vectors_i4 = pr.take(blk_num_vecs * stride)?.to_vec();
    Ok((doc_ids, scales, vectors_i4))
}

/// Returns `true` when `bytes` begins with a legacy flat `TSPV` v12 header (written by
/// `FORMAT_VERSION = 12` stores prior to blocked `TSPV` v12): a 24-byte header followed
/// immediately by a zstd frame (`0xFD2FB528`) whose uncompressed size matches the flat vector
/// payload length. Unambiguous against blocked `TSPV` v12 because `0xFD2FB528` far exceeds
/// `VEC_V12_MAX_DIR_BLOCKS`.
pub fn is_legacy_flat_vectors_v12(bytes: &[u8]) -> bool {
    const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
    if bytes.len() < 28 || &bytes[0..4] != MAGIC_VECTORS {
        return false;
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != VECTORS_VERSION_BLOCKED || bytes[24..28] != ZSTD_FRAME_MAGIC {
        return false;
    }
    let num_vecs = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as u64;
    let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as u64;
    let slots = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as u64;
    let raw_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as u64;
    if dim == 0 || dim % 2 != 0 {
        return false;
    }
    let expected = slots
        .checked_mul(4)
        .and_then(|a| num_vecs.checked_mul(8 + dim / 2).and_then(|b| a.checked_add(b)));
    expected == Some(raw_len)
}

pub fn decode_vectors(bytes: &[u8]) -> Result<VectorsData> {
    let ver = decode_vectors_version(bytes)?;
    if ver <= FORMAT_VERSION_V11 || is_legacy_flat_vectors_v12(bytes) {
        let mut r = Reader::new(bytes);
        r.check_header_version(MAGIC_VECTORS, FORMAT_VERSION_V9, VECTORS_VERSION_BLOCKED)?;
        let num_vecs = r.read_u32()?;
        let dim = r.read_u32()?;
        let slots = r.read_u32()? as usize;
        let raw_len = r.read_u32()? as usize;
        let payload = codec::decompress(&bytes[24..], raw_len)?;
        let mut pr = Reader::new(&payload);
        let mut trigram_idf = Vec::with_capacity(slots);
        for _ in 0..slots {
            trigram_idf.push(pr.read_f32()?);
        }
        let mut vec_doc_ids = Vec::with_capacity(num_vecs as usize);
        for _ in 0..num_vecs {
            vec_doc_ids.push(pr.read_u32()?);
        }
        let mut scales = Vec::with_capacity(num_vecs as usize);
        for _ in 0..num_vecs {
            scales.push(pr.read_f32()?);
        }
        let total = (num_vecs as usize) * ((dim as usize) / 2);
        let vectors_i4 = pr.take(total)?.to_vec();
        return Ok(VectorsData {
            num_vecs,
            dim,
            trigram_idf,
            vec_doc_ids,
            scales,
            vectors_i4,
        });
    }

    let (hdr, dir) = decode_vectors_dir(bytes)?;
    let tri_end = hdr
        .trigram_offset
        .checked_add(hdr.trigram_comp_len as u64)
        .ok_or_else(|| Error::Format("v12 trigram range overflow".into()))?;
    if tri_end > bytes.len() as u64 {
        return Err(Error::Format("v12 trigram frame extends past EOF".into()));
    }
    let tri_raw = codec::decompress(
        &bytes[hdr.trigram_offset as usize..tri_end as usize],
        hdr.trigram_raw_len as usize,
    )?;
    if tri_raw.len() != hdr.trigram_raw_len as usize {
        return Err(Error::Format("v12 trigram raw_len mismatch".into()));
    }
    let mut tr = Reader::new(&tri_raw);
    let mut trigram_idf = Vec::with_capacity(hdr.trigram_slots as usize);
    for _ in 0..hdr.trigram_slots {
        trigram_idf.push(tr.read_f32()?);
    }

    let non_empty: Vec<&VecBlockMeta> = dir.iter().filter(|m| m.comp_len > 0).collect();
    #[cfg(feature = "parallel")]
    let decoded_blocks: Vec<(Vec<u32>, Vec<f32>, Vec<u8>)> = if non_empty.len() >= 4 {
        non_empty
            .par_iter()
            .map(|m| {
                let off = m.offset as usize;
                let end = off + m.comp_len as usize;
                decode_vector_block(&bytes[off..end], m, hdr.dim)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        non_empty
            .iter()
            .map(|m| {
                let off = m.offset as usize;
                let end = off + m.comp_len as usize;
                decode_vector_block(&bytes[off..end], m, hdr.dim)
            })
            .collect::<Result<Vec<_>>>()?
    };
    #[cfg(not(feature = "parallel"))]
    let decoded_blocks: Vec<(Vec<u32>, Vec<f32>, Vec<u8>)> = non_empty
        .iter()
        .map(|m| {
            let off = m.offset as usize;
            let end = off + m.comp_len as usize;
            decode_vector_block(&bytes[off..end], m, hdr.dim)
        })
        .collect::<Result<Vec<_>>>()?;

    let stride = (hdr.dim as usize) / 2;
    let total_vecs: usize = decoded_blocks.iter().map(|b| b.0.len()).sum();
    if total_vecs != hdr.num_vecs as usize {
        return Err(Error::Format(format!(
            "v12 vector count mismatch: decoded {total_vecs}, header {}",
            hdr.num_vecs
        )));
    }
    let mut vec_doc_ids = Vec::with_capacity(total_vecs);
    let mut scales = Vec::with_capacity(total_vecs);
    let mut vectors_i4 = Vec::with_capacity(total_vecs * stride);
    for (ids, scs, vs) in decoded_blocks {
        vec_doc_ids.extend(ids);
        scales.extend(scs);
        vectors_i4.extend(vs);
    }
    Ok(VectorsData {
        num_vecs: hdr.num_vecs,
        dim: hdr.dim,
        trigram_idf,
        vec_doc_ids,
        scales,
        vectors_i4,
    })
}

/// Find the dictionary block index that could contain `term`.
/// Returns `None` if `term` sorts before the very first dictionary term or dict is empty.
pub fn find_dict_block(blocks: &[DictBlockMeta], term: &str) -> Option<usize> {
    if blocks.is_empty() {
        return None;
    }
    let idx = blocks.partition_point(|b| b.first_term.as_bytes() <= term.as_bytes());
    if idx == 0 {
        None
    } else {
        Some(idx - 1)
    }
}

/// Aggregated per-shard dictionary anchors, near-universal term list (`df > 85%`),
/// and Bloom filters stored in `DIR/routing.bin` so cold sharded keyword queries
/// execute in 3 total round trips while skipping near-universal stopwords and absent shards.
#[derive(Debug, Clone)]
pub struct RoutingData {
    pub dict_blocks: Vec<Vec<DictBlockMeta>>,
    pub near_universal: Vec<String>,
    pub blooms: Vec<BloomFilter>,
}

fn encode_dict_blocks_into(blocks: &[DictBlockMeta], raw: &mut Vec<u8>) {
    write_varint_u32(blocks.len() as u32, raw);
    let mut prev_term: &[u8] = b"";
    let mut prev_off: u64 = 0;
    for blk in blocks {
        let b = blk.first_term.as_bytes();
        let lcp = prev_term
            .iter()
            .zip(b.iter())
            .take_while(|(a, c)| a == c)
            .count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, raw);
        write_varint_u32(suf.len() as u32, raw);
        raw.extend_from_slice(suf);
        write_varint_u64(blk.offset - prev_off, raw);
        write_varint_u32(blk.len, raw);
        prev_term = b;
        prev_off = blk.offset;
    }
}

fn decode_dict_blocks_from(raw: &[u8], pos: &mut usize) -> Result<Vec<DictBlockMeta>> {
    let num_blocks = read_varint_u32_checked(raw, pos)? as usize;
    // Each entry encodes at least 4 single-byte varints (lcp, slen, offset_delta, len).
    let max_possible = raw.len().saturating_sub(*pos) / 4;
    if num_blocks > max_possible {
        return Err(Error::Format("corrupt dict_blocks count".into()));
    }
    let mut dict_blocks = Vec::with_capacity(num_blocks);
    let mut term_buf: Vec<u8> = Vec::with_capacity(128);
    let mut prev_off: u64 = 0;
    for _ in 0..num_blocks {
        let lcp = read_varint_u32_checked(raw, pos)? as usize;
        let slen = read_varint_u32_checked(raw, pos)? as usize;
        if lcp > term_buf.len() {
            return Err(Error::Format("corrupt dict block lcp".into()));
        }
        if slen > raw.len().saturating_sub(*pos) {
            return Err(Error::Format("truncated dict block anchor".into()));
        }
        term_buf.truncate(lcp);
        term_buf.extend_from_slice(&raw[*pos..*pos + slen]);
        *pos += slen;
        let first_term = std::str::from_utf8(&term_buf)
            .map_err(|e| Error::Format(e.to_string()))?
            .to_owned();
        let off_delta = read_varint_u64_checked(raw, pos)?;
        let offset = prev_off
            .checked_add(off_delta)
            .ok_or_else(|| Error::Format("dict block offset overflow".into()))?;
        let len = read_varint_u32_checked(raw, pos)?;
        prev_off = offset;
        dict_blocks.push(DictBlockMeta {
            first_term,
            offset,
            len,
        });
    }
    Ok(dict_blocks)
}

pub fn encode_routing(data: &RoutingData) -> Result<Vec<u8>> {
    let num_shards = data.dict_blocks.len();
    let mut raw_blocks = Vec::with_capacity(num_shards * 2048 + data.near_universal.len() * 12);
    for blocks in &data.dict_blocks {
        encode_dict_blocks_into(blocks, &mut raw_blocks);
    }
    write_varint_u32(data.near_universal.len() as u32, &mut raw_blocks);
    let mut prev: &[u8] = b"";
    for term in &data.near_universal {
        let b = term.as_bytes();
        let lcp = prev.iter().zip(b.iter()).take_while(|(a, c)| a == c).count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw_blocks);
        write_varint_u32(suf.len() as u32, &mut raw_blocks);
        raw_blocks.extend_from_slice(suf);
        prev = b;
    }
    let comp_blocks = codec::compress(&raw_blocks, 6)?;

    let bloom_bytes_est: usize = data.blooms.iter().map(|b| 9 + b.bits.len()).sum();
    let mut out = Vec::with_capacity(20 + comp_blocks.len() + bloom_bytes_est);
    out.extend_from_slice(MAGIC_ROUTING);
    out.extend_from_slice(&ROUTING_VERSION.to_le_bytes());
    out.extend_from_slice(&(num_shards as u32).to_le_bytes());
    out.extend_from_slice(&(raw_blocks.len() as u32).to_le_bytes());
    out.extend_from_slice(&(comp_blocks.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp_blocks);
    for bf in &data.blooms {
        bf.encode_raw(&mut out);
    }
    Ok(out)
}

pub fn decode_routing(bytes: &[u8]) -> Result<RoutingData> {
    const MAX_ROUTING_RAW_BYTES: usize = 128 * 1024 * 1024;
    if bytes.len() < 20 {
        return Err(Error::Format("truncated routing.bin header".into()));
    }
    if &bytes[0..4] != MAGIC_ROUTING {
        return Err(Error::Format("bad routing.bin magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != ROUTING_VERSION && ver != 1 {
        return Err(Error::Format(format!("unsupported routing version {ver}")));
    }
    let num_shards = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let raw_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let comp_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    if raw_len > MAX_ROUTING_RAW_BYTES {
        return Err(Error::Format("routing.bin raw_len exceeds limit".into()));
    }
    if comp_len > bytes.len().saturating_sub(20) {
        return Err(Error::Format("truncated routing.bin dict_blocks".into()));
    }
    let raw_blocks = codec::decompress(&bytes[20..20 + comp_len], raw_len)?;
    if num_shards > raw_blocks.len() {
        return Err(Error::Format("corrupt routing.bin shard count".into()));
    }
    let mut pos = 0usize;
    let mut dict_blocks = Vec::with_capacity(num_shards);
    for _ in 0..num_shards {
        dict_blocks.push(decode_dict_blocks_from(&raw_blocks, &mut pos)?);
    }

    let mut near_universal = Vec::new();
    if ver >= 2 && pos < raw_blocks.len() {
        let n_uni = read_varint_u32_checked(&raw_blocks, &mut pos)? as usize;
        if n_uni > raw_blocks.len().saturating_sub(pos) / 2 {
            return Err(Error::Format("corrupt routing near_universal count".into()));
        }
        near_universal.reserve(n_uni);
        let mut tbuf: Vec<u8> = Vec::with_capacity(64);
        for _ in 0..n_uni {
            let lcp = read_varint_u32_checked(&raw_blocks, &mut pos)? as usize;
            let slen = read_varint_u32_checked(&raw_blocks, &mut pos)? as usize;
            if lcp > tbuf.len() {
                return Err(Error::Format("corrupt near_universal lcp".into()));
            }
            if slen > raw_blocks.len().saturating_sub(pos) {
                return Err(Error::Format("truncated near_universal term".into()));
            }
            tbuf.truncate(lcp);
            tbuf.extend_from_slice(&raw_blocks[pos..pos + slen]);
            pos += slen;
            let s = std::str::from_utf8(&tbuf)
                .map_err(|e| Error::Format(e.to_string()))?
                .to_owned();
            near_universal.push(s);
        }
    }

    let mut bpos = 20 + comp_len;
    let mut blooms = Vec::with_capacity(num_shards);
    for _ in 0..num_shards {
        blooms.push(BloomFilter::decode_raw(bytes, &mut bpos)?);
    }
    Ok(RoutingData {
        dict_blocks,
        near_universal,
        blooms,
    })
}

pub fn encode_trigrams(trigram_idf: &[f32]) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(trigram_idf.len() * 4);
    for &x in trigram_idf {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    let comp = codec::compress(&raw, 3)?;
    let mut out = Vec::with_capacity(12 + comp.len());
    out.extend_from_slice(MAGIC_TRIGRAMS);
    out.extend_from_slice(&ROUTING_VERSION.to_le_bytes());
    out.extend_from_slice(&(trigram_idf.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_trigrams(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 12 {
        return Err(Error::Format("truncated trigrams.bin header".into()));
    }
    if &bytes[0..4] != MAGIC_TRIGRAMS {
        return Err(Error::Format("bad trigrams.bin magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != ROUTING_VERSION {
        return Err(Error::Format(format!("unsupported trigrams version {ver}")));
    }
    let slots = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let raw = codec::decompress(&bytes[12..], slots * 4)?;
    if raw.len() != slots * 4 {
        return Err(Error::Format("trigrams.bin length mismatch".into()));
    }
    let mut out = Vec::with_capacity(slots);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

pub const MAGIC_SIDECAR: &[u8; 4] = b"TSSC";
pub const SIDECAR_VERSION_V1: u32 = 1;
pub const SIDECAR_VERSION_V2: u32 = 2;
pub const SIDECAR_VERSION: u32 = 3;

/// Compact per-shard metadata sidecar persisted when streaming shards one at a time, so local
/// shard directories can be deleted after upload while retaining everything needed to build the
/// global `manifest.json`, `routing.bin`, and `trigrams.bin`.
#[derive(Debug, Clone)]
pub struct ShardSidecar {
    pub name: String,
    pub docs: u32,
    pub total_weighted_dl: u64,
    pub avg_weighted_doc_len: f32,
    pub total_user_dl: u64,
    pub user_docs: u32,
    pub total_key_dl: u64,
    pub key_docs: u32,
    pub store_bytes: u64,
    pub input_bytes: u64,
    pub unique_terms: usize,
    pub bloom_bytes: u64,
    pub dict_blocks: Vec<DictBlockMeta>,
    pub bloom: BloomFilter,
    pub high_df_terms: Vec<(String, u32)>,
    pub trigram_df: Vec<u32>,
}

pub fn encode_shard_sidecar(sc: &ShardSidecar) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(64 * 1024);
    let name_b = sc.name.as_bytes();
    write_varint_u32(name_b.len() as u32, &mut raw);
    raw.extend_from_slice(name_b);
    raw.extend_from_slice(&sc.docs.to_le_bytes());
    raw.extend_from_slice(&sc.total_weighted_dl.to_le_bytes());
    raw.extend_from_slice(&sc.avg_weighted_doc_len.to_le_bytes());
    raw.extend_from_slice(&sc.total_user_dl.to_le_bytes());
    raw.extend_from_slice(&sc.user_docs.to_le_bytes());
    raw.extend_from_slice(&sc.total_key_dl.to_le_bytes());
    raw.extend_from_slice(&sc.key_docs.to_le_bytes());
    raw.extend_from_slice(&sc.store_bytes.to_le_bytes());
    raw.extend_from_slice(&sc.input_bytes.to_le_bytes());
    raw.extend_from_slice(&(sc.unique_terms as u64).to_le_bytes());
    raw.extend_from_slice(&sc.bloom_bytes.to_le_bytes());
    encode_dict_blocks_into(&sc.dict_blocks, &mut raw);
    write_varint_u32(sc.high_df_terms.len() as u32, &mut raw);
    let mut prev: &[u8] = b"";
    for (term, df) in &sc.high_df_terms {
        let b = term.as_bytes();
        let lcp = prev.iter().zip(b.iter()).take_while(|(a, c)| a == c).count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw);
        write_varint_u32(suf.len() as u32, &mut raw);
        raw.extend_from_slice(suf);
        write_varint_u32(*df, &mut raw);
        prev = b;
    }
    write_varint_u32(sc.trigram_df.len() as u32, &mut raw);
    for &df in &sc.trigram_df {
        write_varint_u32(df, &mut raw);
    }
    let comp = codec::compress(&raw, 6)?;

    let mut out = Vec::with_capacity(16 + comp.len() + 9 + sc.bloom.bits.len());
    out.extend_from_slice(MAGIC_SIDECAR);
    out.extend_from_slice(&SIDECAR_VERSION.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    sc.bloom.encode_raw(&mut out);
    Ok(out)
}

pub fn decode_shard_sidecar(bytes: &[u8]) -> Result<ShardSidecar> {
    const MAX_SIDECAR_RAW_BYTES: usize = 64 * 1024 * 1024;
    if bytes.len() < 16 {
        return Err(Error::Format("truncated shard sidecar header".into()));
    }
    if &bytes[0..4] != MAGIC_SIDECAR {
        return Err(Error::Format("bad shard sidecar magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != SIDECAR_VERSION && ver != SIDECAR_VERSION_V2 && ver != SIDECAR_VERSION_V1 {
        return Err(Error::Format(format!(
            "unsupported shard sidecar version {ver}"
        )));
    }
    let has_user_stats = ver >= SIDECAR_VERSION_V2;
    let has_key_stats = ver >= SIDECAR_VERSION;
    let raw_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let comp_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    if raw_len > MAX_SIDECAR_RAW_BYTES {
        return Err(Error::Format("shard sidecar raw_len exceeds limit".into()));
    }
    if comp_len > bytes.len().saturating_sub(16) {
        return Err(Error::Format("truncated shard sidecar payload".into()));
    }
    let raw = codec::decompress(&bytes[16..16 + comp_len], raw_len)?;
    if raw.len() != raw_len {
        return Err(Error::Format(
            "shard sidecar decompressed length mismatch".into(),
        ));
    }
    let mut pos = 0usize;
    let name_len = read_varint_u32_checked(&raw, &mut pos)? as usize;
    // Fixed scalar fields after name:
    //   v1: docs(4) + total_weighted_dl(8) + avg_weighted_doc_len(4)
    //       + store_bytes(8) + input_bytes(8) + unique_terms(8) + bloom_bytes(8) = 48 bytes
    //   v2: v1 (48) + total_user_dl(8) + user_docs(4) = 60 bytes
    //   v3: v2 (60) + total_key_dl(8) + key_docs(4) = 72 bytes
    let fixed_bytes: usize = if has_key_stats {
        72
    } else if has_user_stats {
        60
    } else {
        48
    };
    let fields_end = pos
        .checked_add(name_len)
        .and_then(|x| x.checked_add(fixed_bytes))
        .ok_or_else(|| Error::Format("shard sidecar field length overflow".into()))?;
    if fields_end > raw.len() {
        return Err(Error::Format("truncated shard sidecar fields".into()));
    }
    let name = std::str::from_utf8(&raw[pos..pos + name_len])
        .map_err(|e| Error::Format(e.to_string()))?
        .to_owned();
    pos += name_len;
    let docs = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
    pos += 4;
    let total_weighted_dl = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
    pos += 8;
    let avg_weighted_doc_len = f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
    pos += 4;
    let (total_user_dl, user_docs) = if has_user_stats {
        let tud = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let ud = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        pos += 4;
        (tud, ud)
    } else {
        (0u64, 0u32)
    };
    let (total_key_dl, key_docs) = if has_key_stats {
        let tkd = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let kd = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        pos += 4;
        (tkd, kd)
    } else {
        (0u64, 0u32)
    };
    let store_bytes = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
    pos += 8;
    let input_bytes = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
    pos += 8;
    let unique_terms = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap()) as usize;
    pos += 8;
    let bloom_bytes = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
    pos += 8;

    let dict_blocks = decode_dict_blocks_from(&raw, &mut pos)?;

    let n_high = read_varint_u32_checked(&raw, &mut pos)? as usize;
    // Each entry encodes at least 3 single-byte varints (lcp, slen, df).
    if n_high > raw.len().saturating_sub(pos) / 3 {
        return Err(Error::Format("corrupt sidecar high_df count".into()));
    }
    let mut high_df_terms = Vec::with_capacity(n_high);
    let mut tbuf = Vec::with_capacity(64);
    for _ in 0..n_high {
        let lcp = read_varint_u32_checked(&raw, &mut pos)? as usize;
        let slen = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if lcp > tbuf.len() {
            return Err(Error::Format("corrupt sidecar high_df lcp".into()));
        }
        if slen > raw.len().saturating_sub(pos) {
            return Err(Error::Format("truncated sidecar high_df term".into()));
        }
        tbuf.truncate(lcp);
        tbuf.extend_from_slice(&raw[pos..pos + slen]);
        pos += slen;
        let term = std::str::from_utf8(&tbuf)
            .map_err(|e| Error::Format(e.to_string()))?
            .to_owned();
        let df = read_varint_u32_checked(&raw, &mut pos)?;
        high_df_terms.push((term, df));
    }

    let n_tri = read_varint_u32_checked(&raw, &mut pos)? as usize;
    // Each entry encodes at least 1 byte (varint u32).
    if n_tri > raw.len().saturating_sub(pos) {
        return Err(Error::Format("corrupt sidecar trigram_df count".into()));
    }
    let mut trigram_df = Vec::with_capacity(n_tri);
    for _ in 0..n_tri {
        trigram_df.push(read_varint_u32_checked(&raw, &mut pos)?);
    }

    let mut bpos = 16 + comp_len;
    let bloom = BloomFilter::decode_raw(bytes, &mut bpos)?;

    Ok(ShardSidecar {
        name,
        docs,
        total_weighted_dl,
        avg_weighted_doc_len,
        total_user_dl,
        user_docs,
        total_key_dl,
        key_docs,
        store_bytes,
        input_bytes,
        unique_terms,
        bloom_bytes,
        dict_blocks,
        bloom,
        high_df_terms,
        trigram_df,
    })
}

/// Compact root-level table of global boilerplate user-turn shingle hashes (`boilerplate.bin`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoilerplateData {
    pub shingle_k: u32,
    pub total_user_docs: u32,
    pub min_df: u32,
    pub sorted_shingles: Vec<u64>,
}

pub fn encode_boilerplate(bp: &BoilerplateData) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(16 + bp.sorted_shingles.len() * 8);
    raw.extend_from_slice(&bp.shingle_k.to_le_bytes());
    raw.extend_from_slice(&bp.total_user_docs.to_le_bytes());
    raw.extend_from_slice(&bp.min_df.to_le_bytes());
    raw.extend_from_slice(&(bp.sorted_shingles.len() as u32).to_le_bytes());
    let mut prev = 0u64;
    for (i, &h) in bp.sorted_shingles.iter().enumerate() {
        let delta = if i == 0 { h } else { h.wrapping_sub(prev) };
        prev = h;
        write_varint_u64(delta, &mut raw);
    }
    let comp = codec::compress(&raw, 6)?;
    let mut out = Vec::with_capacity(12 + comp.len());
    out.extend_from_slice(MAGIC_BOILERPLATE);
    out.extend_from_slice(&BOILERPLATE_VERSION.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_boilerplate(bytes: &[u8]) -> Result<BoilerplateData> {
    const MAX_BOILERPLATE_RAW_BYTES: usize = 128 * 1024 * 1024;
    if bytes.len() < 12 {
        return Err(Error::Format("truncated boilerplate header".into()));
    }
    if &bytes[0..4] != MAGIC_BOILERPLATE {
        return Err(Error::Format("bad boilerplate magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != BOILERPLATE_VERSION {
        return Err(Error::Format(format!(
            "unsupported boilerplate version {ver}"
        )));
    }
    let raw_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if raw_len > MAX_BOILERPLATE_RAW_BYTES {
        return Err(Error::Format("boilerplate raw_len exceeds limit".into()));
    }
    let raw = codec::decompress(&bytes[12..], raw_len)?;
    if raw.len() < 16 {
        return Err(Error::Format("truncated boilerplate payload".into()));
    }
    let shingle_k = u32::from_le_bytes(raw[0..4].try_into().unwrap());
    let total_user_docs = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let min_df = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let count = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    let mut pos = 16usize;
    if count > raw.len().saturating_sub(pos) {
        return Err(Error::Format("corrupt boilerplate shingle count".into()));
    }
    let mut sorted_shingles = Vec::with_capacity(count);
    let mut prev = 0u64;
    for i in 0..count {
        let delta = read_varint_u64_checked(&raw, &mut pos)?;
        let h = if i == 0 { delta } else { prev.wrapping_add(delta) };
        prev = h;
        sorted_shingles.push(h);
    }
    Ok(BoilerplateData {
        shingle_k,
        total_user_docs,
        min_df,
        sorted_shingles,
    })
}

/// Optional lightweight tombstone sidecar (`tombstones.bin`) for sealed immutable shards or
/// sharded store roots.
///
/// Stores sorted, deduplicated local `u32` document indices and/or UTF-8 trace/document IDs so
/// sealed shards can hide forgotten documents in `O(1)` / `O(log N)` without rebuilding shards.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TombstoneSet {
    doc_indices: Vec<u32>,
    doc_ids: Vec<String>,
}

impl TombstoneSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_indices(mut doc_indices: Vec<u32>) -> Self {
        doc_indices.sort_unstable();
        doc_indices.dedup();
        Self {
            doc_indices,
            doc_ids: Vec::new(),
        }
    }

    pub fn from_ids<I, S>(ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut doc_ids: Vec<String> = ids.into_iter().map(Into::into).collect();
        doc_ids.sort_unstable();
        doc_ids.dedup();
        Self {
            doc_indices: Vec::new(),
            doc_ids,
        }
    }

    pub fn from_parts(mut doc_indices: Vec<u32>, mut doc_ids: Vec<String>) -> Self {
        doc_indices.sort_unstable();
        doc_indices.dedup();
        doc_ids.sort_unstable();
        doc_ids.dedup();
        Self {
            doc_indices,
            doc_ids,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.doc_indices.is_empty() && self.doc_ids.is_empty()
    }

    /// Total number of raw entries (indices + string IDs) stored in this tombstone set.
    #[inline]
    pub fn len(&self) -> usize {
        self.doc_indices.len() + self.doc_ids.len()
    }

    #[inline]
    pub fn doc_indices(&self) -> &[u32] {
        &self.doc_indices
    }

    #[inline]
    pub fn doc_ids(&self) -> &[String] {
        &self.doc_ids
    }

    /// Insert a local `u32` doc index. Returns `true` if newly added.
    pub fn insert_index(&mut self, doc_idx: u32) -> bool {
        match self.doc_indices.binary_search(&doc_idx) {
            Ok(_) => false,
            Err(pos) => {
                self.doc_indices.insert(pos, doc_idx);
                true
            }
        }
    }

    /// Insert a string trace/document ID. Returns `true` if newly added.
    pub fn insert_id(&mut self, id: impl Into<String>) -> bool {
        let id = id.into();
        match self.doc_ids.binary_search(&id) {
            Ok(_) => false,
            Err(pos) => {
                self.doc_ids.insert(pos, id);
                true
            }
        }
    }

    pub fn remove_index(&mut self, doc_idx: u32) -> bool {
        match self.doc_indices.binary_search(&doc_idx) {
            Ok(pos) => {
                self.doc_indices.remove(pos);
                true
            }
            Err(_) => false,
        }
    }

    pub fn remove_id(&mut self, id: &str) -> bool {
        match self.doc_ids.binary_search_by(|s| s.as_str().cmp(id)) {
            Ok(pos) => {
                self.doc_ids.remove(pos);
                true
            }
            Err(_) => false,
        }
    }

    pub fn merge(&mut self, other: &TombstoneSet) {
        if !other.doc_indices.is_empty() {
            self.doc_indices.extend_from_slice(&other.doc_indices);
            self.doc_indices.sort_unstable();
            self.doc_indices.dedup();
        }
        if !other.doc_ids.is_empty() {
            self.doc_ids.extend(other.doc_ids.iter().cloned());
            self.doc_ids.sort_unstable();
            self.doc_ids.dedup();
        }
    }

    #[inline]
    pub fn contains_index(&self, doc_idx: u32) -> bool {
        self.doc_indices.binary_search(&doc_idx).is_ok()
    }

    #[inline]
    pub fn contains_id(&self, id: &str) -> bool {
        self.doc_ids
            .binary_search_by(|s| s.as_str().cmp(id))
            .is_ok()
    }

    #[inline]
    pub fn is_tombstoned(&self, doc_idx: Option<u32>, id: &str) -> bool {
        doc_idx.is_some_and(|di| self.contains_index(di)) || self.contains_id(id)
    }

    pub fn encode(&self) -> Vec<u8> {
        encode_tombstones(self)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        decode_tombstones(bytes)
    }

    /// Atomically persist this tombstone set to `path` via a sibling `.tmp` file + fsync + rename.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<u64> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let bytes = self.encode();
        let mut tmp_name = path
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_else(|| std::ffi::OsString::from(TOMBSTONES_FILE));
        tmp_name.push(format!(".{}.tmp", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let mut f = File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(bytes.len() as u64)
    }

    /// Load a `tombstones.bin` file if it exists, returning `Ok(None)` when absent.
    pub fn load(path: impl AsRef<Path>) -> Result<Option<Self>> {
        match std::fs::read(path.as_ref()) {
            Ok(bytes) => Ok(Some(Self::decode(&bytes)?)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Error::Io(e)),
        }
    }
}

pub fn encode_tombstones(set: &TombstoneSet) -> Vec<u8> {
    let id_bytes: usize = set.doc_ids.iter().map(|s| 4 + s.len()).sum();
    let mut out = Vec::with_capacity(20 + set.doc_indices.len() * 4 + id_bytes);
    out.extend_from_slice(MAGIC_TOMBSTONES);
    out.extend_from_slice(&TOMBSTONES_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&(set.doc_indices.len() as u32).to_le_bytes());
    for &di in &set.doc_indices {
        out.extend_from_slice(&di.to_le_bytes());
    }
    out.extend_from_slice(&(set.doc_ids.len() as u32).to_le_bytes());
    for id in &set.doc_ids {
        out.extend_from_slice(&(id.len() as u32).to_le_bytes());
        out.extend_from_slice(id.as_bytes());
    }
    out
}

pub fn decode_tombstones(bytes: &[u8]) -> Result<TombstoneSet> {
    const MAX_TOMBSTONE_ENTRIES: usize = 16_000_000;
    let mut r = Reader::new(bytes);
    let _ver = r.check_header_version(MAGIC_TOMBSTONES, TOMBSTONES_VERSION, TOMBSTONES_VERSION)?;
    let _flags = r.read_u32()?;
    let num_indices = r.read_u32()? as usize;
    if num_indices > MAX_TOMBSTONE_ENTRIES || num_indices.saturating_mul(4) > bytes.len().saturating_sub(r.pos) {
        return Err(Error::Format("corrupt tombstones doc_indices count".into()));
    }
    let mut doc_indices = Vec::with_capacity(num_indices);
    for _ in 0..num_indices {
        doc_indices.push(r.read_u32()?);
    }
    let num_ids = r.read_u32()? as usize;
    if num_ids > MAX_TOMBSTONE_ENTRIES || num_ids.saturating_mul(4) > bytes.len().saturating_sub(r.pos) {
        return Err(Error::Format("corrupt tombstones doc_ids count".into()));
    }
    let mut doc_ids = Vec::with_capacity(num_ids);
    for _ in 0..num_ids {
        let len = r.read_u32()? as usize;
        let raw = r.take(len)?;
        let s = std::str::from_utf8(raw)
            .map_err(|_| Error::Format("non-UTF-8 doc_id in tombstones.bin".into()))?;
        doc_ids.push(s.to_owned());
    }
    if r.pos != bytes.len() {
        return Err(Error::Format("trailing bytes in tombstones.bin".into()));
    }
    Ok(TombstoneSet::from_parts(doc_indices, doc_ids))
}

/// Exact or prefix repo matcher shared by `LogStore`, `Store`, and `MultiStore`.
///
/// - `org/repo` matches `"org/repo"` or `"org/repo/..."`
/// - `org` or `org/` matches `"org"` or `"org/..."`
/// - `org*` matches any repo starting with `"org"`
#[inline]
pub fn matches_repo_filter(actual: &str, filter: &str) -> bool {
    let f = filter.trim();
    if f.is_empty() {
        return true;
    }
    if actual.is_empty() {
        return false;
    }
    if let Some(prefix) = f.strip_suffix('*') {
        return actual.starts_with(prefix);
    }
    if f.ends_with('/') {
        return actual.starts_with(f);
    }
    actual == f || (actual.len() > f.len() && actual.starts_with(f) && actual.as_bytes()[f.len()] == b'/')
}

/// Optional dictionary-coded per-document repository metadata sidecar (`repos.bin`).
///
/// Only loaded on demand when a query specifies a `--repo` filter or inspects doc repo metadata;
/// unfiltered searches pay zero I/O and zero RAM overhead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoIndex {
    unique_repos: Vec<String>,
    doc_repo_ids: Vec<u32>,
}

impl RepoIndex {
    pub fn from_indexed(unique_repos: Vec<String>, doc_repo_ids: Vec<u32>) -> Result<Self> {
        let max_id = unique_repos.len();
        if doc_repo_ids.iter().any(|&id| (id as usize) >= max_id) {
            return Err(Error::Format("repos.bin doc repo id out of range".into()));
        }
        Ok(Self {
            unique_repos,
            doc_repo_ids,
        })
    }

    #[inline]
    pub fn num_docs(&self) -> usize {
        self.doc_repo_ids.len()
    }

    #[inline]
    pub fn unique_repos(&self) -> &[String] {
        &self.unique_repos
    }

    #[inline]
    pub fn repo_at(&self, doc_idx: u32) -> Option<&str> {
        let &rid = self.doc_repo_ids.get(doc_idx as usize)?;
        self.unique_repos.get(rid as usize).map(String::as_str)
    }

    /// Return `true` if at least one unique repository in this shard matches `filter`.
    pub fn any_matches(&self, filter: &str) -> bool {
        self.unique_repos
            .iter()
            .any(|r| matches_repo_filter(r, filter))
    }

    #[inline]
    pub fn doc_matches(&self, doc_idx: u32, filter: &str) -> bool {
        self.repo_at(doc_idx)
            .is_some_and(|r| matches_repo_filter(r, filter))
    }
}

/// Encode dictionary-coded `repos.bin` from pre-interned `(unique_repos, doc_repo_ids)`.
pub fn encode_repos_indexed(unique_repos: &[String], doc_repo_ids: &[u32]) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(
        unique_repos.iter().map(|s| 4 + s.len()).sum::<usize>() + doc_repo_ids.len() * 2,
    );
    write_varint_u32(unique_repos.len() as u32, &mut raw);
    for r in unique_repos {
        write_varint_u32(r.len() as u32, &mut raw);
        raw.extend_from_slice(r.as_bytes());
    }
    write_varint_u32(doc_repo_ids.len() as u32, &mut raw);
    for &id in doc_repo_ids {
        write_varint_u32(id, &mut raw);
    }
    let comp = codec::compress(&raw, 6)?;
    let mut out = Vec::with_capacity(16 + comp.len());
    out.extend_from_slice(MAGIC_REPOS);
    out.extend_from_slice(&REPOS_VERSION.to_le_bytes());
    out.extend_from_slice(&(doc_repo_ids.len() as u32).to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Encode `repos.bin` from per-document repo strings.
pub fn encode_repos(doc_repos: &[String]) -> Result<Vec<u8>> {
    let mut map: HashMap<&str, u32> = HashMap::new();
    let mut unique: Vec<String> = Vec::new();
    let mut ids: Vec<u32> = Vec::with_capacity(doc_repos.len());
    for r in doc_repos {
        let id = if let Some(&existing) = map.get(r.as_str()) {
            existing
        } else {
            let next = unique.len() as u32;
            unique.push(r.clone());
            map.insert(r.as_str(), next);
            next
        };
        ids.push(id);
    }
    encode_repos_indexed(&unique, &ids)
}

/// Decode a `repos.bin` sidecar payload.
pub fn decode_repos(bytes: &[u8]) -> Result<RepoIndex> {
    const MAX_DOCS: usize = 32_000_000;
    let mut r = Reader::new(bytes);
    let _ver = r.check_header_version(MAGIC_REPOS, REPOS_VERSION, REPOS_VERSION)?;
    let expected_docs = r.read_u32()? as usize;
    let raw_len = r.read_u32()? as usize;
    if expected_docs > MAX_DOCS {
        return Err(Error::Format("corrupt repos.bin doc count".into()));
    }
    let comp = &bytes[r.pos..];
    let raw = codec::decompress(comp, raw_len)?;
    let mut pos = 0usize;
    let num_unique = read_varint_u32_checked(&raw, &mut pos)? as usize;
    if num_unique > MAX_DOCS {
        return Err(Error::Format("corrupt repos.bin unique repo count".into()));
    }
    let mut unique_repos = Vec::with_capacity(num_unique);
    for _ in 0..num_unique {
        let slen = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if pos.saturating_add(slen) > raw.len() {
            return Err(Error::Format("truncated string in repos.bin".into()));
        }
        let s = std::str::from_utf8(&raw[pos..pos + slen])
            .map_err(|_| Error::Format("non-UTF-8 string in repos.bin".into()))?;
        pos += slen;
        unique_repos.push(s.to_owned());
    }
    let num_docs = read_varint_u32_checked(&raw, &mut pos)? as usize;
    if num_docs != expected_docs {
        return Err(Error::Format("repos.bin doc count mismatch".into()));
    }
    let mut doc_repo_ids = Vec::with_capacity(num_docs);
    for _ in 0..num_docs {
        let rid = read_varint_u32_checked(&raw, &mut pos)?;
        if (rid as usize) >= num_unique {
            return Err(Error::Format("repos.bin repo index out of bounds".into()));
        }
        doc_repo_ids.push(rid);
    }
    if pos != raw.len() {
        return Err(Error::Format("trailing bytes in repos.bin".into()));
    }
    RepoIndex::from_indexed(unique_repos, doc_repo_ids)
}

/// Encode a v9 `meta.bin` payload (used by compatibility tests).
#[doc(hidden)]
pub fn encode_meta_v9(meta: &StoreMeta) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(meta.doc_lens.len() * 16 + meta.dict_blocks.len() * 20);
    raw.extend_from_slice(&meta.num_docs.to_le_bytes());
    raw.extend_from_slice(&meta.avg_dl.to_le_bytes());
    for &dl in &meta.doc_lens {
        write_varint_u32(dl, &mut raw);
    }
    let mut prev_id: &[u8] = b"";
    for id in &meta.doc_ids {
        let b = id.as_bytes();
        let lcp = prev_id
            .iter()
            .zip(b.iter())
            .take_while(|(a, c)| a == c)
            .count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw);
        write_varint_u32(suf.len() as u32, &mut raw);
        raw.extend_from_slice(suf);
        prev_id = b;
    }
    write_varint_u32(meta.dict_blocks.len() as u32, &mut raw);
    let mut prev_term: &[u8] = b"";
    let mut prev_off: u64 = 0;
    for blk in &meta.dict_blocks {
        let b = blk.first_term.as_bytes();
        let lcp = prev_term
            .iter()
            .zip(b.iter())
            .take_while(|(a, c)| a == c)
            .count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw);
        write_varint_u32(suf.len() as u32, &mut raw);
        raw.extend_from_slice(suf);
        write_varint_u64(blk.offset - prev_off, &mut raw);
        write_varint_u32(blk.len, &mut raw);
        prev_term = b;
        prev_off = blk.offset;
    }
    let comp = codec::compress(&raw, 6)?;
    let mut out = Vec::with_capacity(12 + comp.len());
    out.extend_from_slice(MAGIC_META);
    out.extend_from_slice(&FORMAT_VERSION_V9.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Encode a v1 `ShardSidecar` payload (used by compatibility tests).
#[doc(hidden)]
pub fn encode_shard_sidecar_v1(sc: &ShardSidecar) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(64 * 1024);
    let name_b = sc.name.as_bytes();
    write_varint_u32(name_b.len() as u32, &mut raw);
    raw.extend_from_slice(name_b);
    raw.extend_from_slice(&sc.docs.to_le_bytes());
    raw.extend_from_slice(&sc.total_weighted_dl.to_le_bytes());
    raw.extend_from_slice(&sc.avg_weighted_doc_len.to_le_bytes());
    raw.extend_from_slice(&sc.store_bytes.to_le_bytes());
    raw.extend_from_slice(&sc.input_bytes.to_le_bytes());
    raw.extend_from_slice(&(sc.unique_terms as u64).to_le_bytes());
    raw.extend_from_slice(&sc.bloom_bytes.to_le_bytes());
    encode_dict_blocks_into(&sc.dict_blocks, &mut raw);
    write_varint_u32(sc.high_df_terms.len() as u32, &mut raw);
    let mut prev: &[u8] = b"";
    for (term, df) in &sc.high_df_terms {
        let b = term.as_bytes();
        let lcp = prev.iter().zip(b.iter()).take_while(|(a, c)| a == c).count();
        let suf = &b[lcp..];
        write_varint_u32(lcp as u32, &mut raw);
        write_varint_u32(suf.len() as u32, &mut raw);
        raw.extend_from_slice(suf);
        write_varint_u32(*df, &mut raw);
        prev = b;
    }
    write_varint_u32(sc.trigram_df.len() as u32, &mut raw);
    for &df in &sc.trigram_df {
        write_varint_u32(df, &mut raw);
    }
    let comp = codec::compress(&raw, 6)?;
    let mut out = Vec::with_capacity(16 + comp.len() + 9 + sc.bloom.bits.len());
    out.extend_from_slice(MAGIC_SIDECAR);
    out.extend_from_slice(&SIDECAR_VERSION_V1.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    sc.bloom.encode_raw(&mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_sidecar() -> ShardSidecar {
        let mut bloom = BloomFilter::optimal(16, 8, 1024);
        bloom.insert(b"alpha");
        ShardSidecar {
            name: "shard-0001".into(),
            docs: 10,
            total_weighted_dl: 500,
            avg_weighted_doc_len: 50.0,
            total_user_dl: 120,
            user_docs: 8,
            total_key_dl: 80,
            key_docs: 10,
            store_bytes: 4096,
            input_bytes: 8192,
            unique_terms: 42,
            bloom_bytes: 128,
            dict_blocks: vec![DictBlockMeta {
                first_term: "alpha".into(),
                offset: 12,
                len: 64,
            }],
            bloom,
            high_df_terms: vec![("alpha".into(), 9)],
            trigram_df: vec![1, 2, 3, 4],
        }
    }

    fn wrap_sidecar_raw(ver: u32, raw: &[u8], fake_raw_len: Option<u32>, bloom: &BloomFilter) -> Vec<u8> {
        let comp = codec::compress(raw, 3).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_SIDECAR);
        out.extend_from_slice(&ver.to_le_bytes());
        out.extend_from_slice(&fake_raw_len.unwrap_or(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp);
        bloom.encode_raw(&mut out);
        out
    }

    #[test]
    fn sidecar_v1_and_v2_roundtrip() {
        let sc = sample_sidecar();
        let b2 = encode_shard_sidecar(&sc).unwrap();
        let d2 = decode_shard_sidecar(&b2).unwrap();
        assert_eq!(d2.name, sc.name);
        assert_eq!(d2.total_user_dl, 120);
        assert_eq!(d2.user_docs, 8);
        assert_eq!(d2.high_df_terms, sc.high_df_terms);
        assert_eq!(d2.trigram_df, sc.trigram_df);

        let b1 = encode_shard_sidecar_v1(&sc).unwrap();
        let d1 = decode_shard_sidecar(&b1).unwrap();
        assert_eq!(d1.name, sc.name);
        assert_eq!(d1.total_user_dl, 0);
        assert_eq!(d1.user_docs, 0);
        assert_eq!(d1.high_df_terms, sc.high_df_terms);
        assert_eq!(d1.trigram_df, sc.trigram_df);
    }

    #[test]
    fn sidecar_decode_rejects_truncated_and_corrupt_inputs_without_panicking() {
        let sc = sample_sidecar();
        let valid_v2 = encode_shard_sidecar(&sc).unwrap();
        let valid_v1 = encode_shard_sidecar_v1(&sc).unwrap();

        // 1. Every byte prefix of valid v1 and v2 must fail cleanly with Err, never panic.
        for cut in 0..valid_v2.len() {
            assert!(
                decode_shard_sidecar(&valid_v2[..cut]).is_err(),
                "expected Err for v2 prefix cut={cut}"
            );
        }
        for cut in 0..valid_v1.len() {
            assert!(
                decode_shard_sidecar(&valid_v1[..cut]).is_err(),
                "expected Err for v1 prefix cut={cut}"
            );
        }

        // 2. Exact fixed_bytes boundary truncation: name="a" (1+1=2 bytes) + 59 bytes (<60) for v2
        //    and + 47 bytes (<48) for v1. Previously 56/44 let 56..59 and 44..47 panic!
        let empty_bloom = BloomFilter::optimal(0, 0, 0);
        for (ver, min_fixed) in [
            (SIDECAR_VERSION, 72usize),
            (SIDECAR_VERSION_V2, 60usize),
            (SIDECAR_VERSION_V1, 48usize),
        ] {
            for len in 0..min_fixed {
                let mut raw = Vec::new();
                write_varint_u32(1, &mut raw);
                raw.push(b'a');
                raw.extend(std::iter::repeat_n(0u8, len));
                let encoded = wrap_sidecar_raw(ver, &raw, None, &empty_bloom);
                assert!(
                    decode_shard_sidecar(&encoded).is_err(),
                    "v{ver} fixed_bytes len={len} (<{min_fixed}) must return Err"
                );
            }
        }

        // 3. Malicious huge raw_len in header (must reject before allocating).
        let mut huge_raw = valid_v2.clone();
        huge_raw[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_shard_sidecar(&huge_raw).is_err());

        // 4. Malicious huge comp_len in header (overflow / out-of-bounds).
        let mut huge_comp = valid_v2.clone();
        huge_comp[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_shard_sidecar(&huge_comp).is_err());

        // 5. Malicious huge name_len inside decompressed raw payload.
        let mut raw_huge_name = Vec::new();
        write_varint_u32(u32::MAX, &mut raw_huge_name);
        raw_huge_name.extend(std::iter::repeat_n(0u8, 64));
        let enc = wrap_sidecar_raw(SIDECAR_VERSION, &raw_huge_name, None, &empty_bloom);
        assert!(decode_shard_sidecar(&enc).is_err());

        // 6. Malicious huge num_blocks (dict_blocks), n_high (high_df_terms), and n_tri (trigram_df).
        let make_header_raw = || {
            let mut raw = Vec::new();
            write_varint_u32(1, &mut raw);
            raw.push(b's');
            raw.extend(std::iter::repeat_n(0u8, 72));
            raw
        };

        // 6a: huge num_blocks
        let mut raw_blocks = make_header_raw();
        write_varint_u32(u32::MAX, &mut raw_blocks);
        assert!(decode_shard_sidecar(&wrap_sidecar_raw(
            SIDECAR_VERSION,
            &raw_blocks,
            None,
            &empty_bloom
        ))
        .is_err());

        // 6b: huge n_high (Vec::with_capacity(n_high) attack)
        let mut raw_high = make_header_raw();
        write_varint_u32(0, &mut raw_high); // 0 dict blocks
        write_varint_u32(u32::MAX, &mut raw_high); // huge n_high
        assert!(decode_shard_sidecar(&wrap_sidecar_raw(
            SIDECAR_VERSION,
            &raw_high,
            None,
            &empty_bloom
        ))
        .is_err());

        // 6c: huge n_tri (Vec::with_capacity(n_tri) attack)
        let mut raw_tri = make_header_raw();
        write_varint_u32(0, &mut raw_tri); // 0 dict blocks
        write_varint_u32(0, &mut raw_tri); // 0 high_df
        write_varint_u32(u32::MAX, &mut raw_tri); // huge n_tri
        assert!(decode_shard_sidecar(&wrap_sidecar_raw(
            SIDECAR_VERSION,
            &raw_tri,
            None,
            &empty_bloom
        ))
        .is_err());

        // 7. Unterminated / truncated varint at end of payload.
        let mut raw_bad_varint = make_header_raw();
        raw_bad_varint.extend_from_slice(&[0x80, 0x80, 0x80]);
        assert!(decode_shard_sidecar(&wrap_sidecar_raw(
            SIDECAR_VERSION,
            &raw_bad_varint,
            None,
            &empty_bloom
        ))
        .is_err());

        // 8. Corrupt lcp > prev term length in high_df_terms.
        let mut raw_bad_lcp = make_header_raw();
        write_varint_u32(0, &mut raw_bad_lcp); // 0 dict blocks
        write_varint_u32(1, &mut raw_bad_lcp); // 1 high_df
        write_varint_u32(5, &mut raw_bad_lcp); // lcp=5 when tbuf is empty
        write_varint_u32(1, &mut raw_bad_lcp);
        raw_bad_lcp.push(b'x');
        write_varint_u32(1, &mut raw_bad_lcp);
        write_varint_u32(0, &mut raw_bad_lcp); // 0 trigram_df
        assert!(decode_shard_sidecar(&wrap_sidecar_raw(
            SIDECAR_VERSION,
            &raw_bad_lcp,
            None,
            &empty_bloom
        ))
        .is_err());
    }

    fn wrap_meta_raw(ver: u32, raw: &[u8], fake_raw_len: Option<u32>) -> Vec<u8> {
        let comp = codec::compress(raw, 3).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC_META);
        out.extend_from_slice(&ver.to_le_bytes());
        out.extend_from_slice(&fake_raw_len.unwrap_or(raw.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp);
        out
    }

    #[test]
    fn meta_decode_rejects_truncated_corrupt_and_fuzzed_inputs() {
        let sample = StoreMeta {
            num_docs: 3,
            avg_dl: 42.5,
            avg_user_dl: 12.0,
            avg_key_dl: 9.0,
            avg_passage_dl: 20.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: true,
            doc_ids: vec!["doc-001".into(), "doc-002".into(), "doc-010".into()],
            doc_lens: vec![30, 40, 57],
            user_doc_lens: vec![10, 12, 14],
            key_doc_lens: vec![8, 9, 10],
            passage_counts: vec![2, 1, 3],
            passage_talk_masks: vec![0b01, 0b1, 0b101],
            passage_lens_q: vec![4, 5, 6, 4, 4, 5],
            dict_blocks: vec![
                DictBlockMeta {
                    first_term: "alpha".into(),
                    offset: 12,
                    len: 64,
                },
                DictBlockMeta {
                    first_term: "alpine".into(),
                    offset: 76,
                    len: 128,
                },
            ],
        };
        let valid_v11 = encode_meta(&sample).unwrap();
        let valid_v9 = encode_meta_v9(&sample).unwrap();

        // Roundtrip sanity check.
        let d11 = decode_meta(&valid_v11).unwrap();
        assert_eq!(d11.doc_ids, sample.doc_ids);
        assert_eq!(d11.dict_blocks.len(), 2);
        let d9 = decode_meta(&valid_v9).unwrap();
        assert_eq!(d9.doc_ids, sample.doc_ids);
        assert!(!d9.has_user_field && !d9.has_key_field);

        // 1. Every outer prefix truncation of v11 and v9 returns Err without panicking.
        for cut in 0..valid_v11.len() {
            assert!(
                decode_meta(&valid_v11[..cut]).is_err(),
                "expected Err for v11 prefix cut={cut}"
            );
        }
        for cut in 0..valid_v9.len() {
            assert!(
                decode_meta(&valid_v9[..cut]).is_err(),
                "expected Err for v9 prefix cut={cut}"
            );
        }

        // 2. Every inner raw payload prefix truncation returns Err without panicking.
        let raw_len = u32::from_le_bytes(valid_v11[8..12].try_into().unwrap()) as usize;
        let valid_raw = codec::decompress(&valid_v11[12..], raw_len).unwrap();
        for cut in 0..valid_raw.len() {
            let enc = wrap_meta_raw(FORMAT_VERSION, &valid_raw[..cut], None);
            assert!(
                decode_meta(&enc).is_err(),
                "expected Err for inner raw prefix cut={cut}"
            );
        }

        // 3. Huge raw_len header attack (must fail before decompress allocation).
        let mut huge_raw_len = valid_v11.clone();
        huge_raw_len[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_meta(&huge_raw_len).is_err());

        // 4. Huge num_docs attack (capacity must not OOM/panic).
        let mut raw_huge_docs = Vec::new();
        raw_huge_docs.extend_from_slice(&u32::MAX.to_le_bytes());
        raw_huge_docs.extend_from_slice(&10.0f32.to_le_bytes());
        raw_huge_docs.extend_from_slice(&5.0f32.to_le_bytes());
        raw_huge_docs.extend_from_slice(&5.0f32.to_le_bytes());
        raw_huge_docs.extend_from_slice(&20.0f32.to_le_bytes());
        raw_huge_docs.extend_from_slice(&[1, 2, 3, 4]);
        assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_huge_docs, None)).is_err());

        // 5. Non-finite avg_dl (NaN / Inf).
        for bad_f in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut raw_nan = valid_raw.clone();
            raw_nan[4..8].copy_from_slice(&bad_f.to_le_bytes());
            assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_nan, None)).is_err());
        }

        // 6. Corrupt doc_id slen past end and lcp > prev.
        let mut raw_bad_slen = Vec::new();
        raw_bad_slen.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_slen.extend_from_slice(&10.0f32.to_le_bytes());
        raw_bad_slen.extend_from_slice(&5.0f32.to_le_bytes());
        raw_bad_slen.extend_from_slice(&5.0f32.to_le_bytes());
        raw_bad_slen.extend_from_slice(&20.0f32.to_le_bytes());
        write_varint_u32(10, &mut raw_bad_slen); // doc_len
        write_varint_u32(5, &mut raw_bad_slen); // user_doc_len
        write_varint_u32(5, &mut raw_bad_slen); // key_doc_len
        write_varint_u32(0, &mut raw_bad_slen); // lcp
        write_varint_u32(999_999, &mut raw_bad_slen); // slen past end
        assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_bad_slen, None)).is_err());

        let mut raw_bad_lcp = Vec::new();
        raw_bad_lcp.extend_from_slice(&1u32.to_le_bytes());
        raw_bad_lcp.extend_from_slice(&10.0f32.to_le_bytes());
        raw_bad_lcp.extend_from_slice(&5.0f32.to_le_bytes());
        raw_bad_lcp.extend_from_slice(&5.0f32.to_le_bytes());
        raw_bad_lcp.extend_from_slice(&20.0f32.to_le_bytes());
        write_varint_u32(10, &mut raw_bad_lcp);
        write_varint_u32(5, &mut raw_bad_lcp);
        write_varint_u32(5, &mut raw_bad_lcp);
        write_varint_u32(7, &mut raw_bad_lcp); // lcp=7 > empty id_buf
        write_varint_u32(1, &mut raw_bad_lcp);
        raw_bad_lcp.push(b'a');
        write_varint_u32(0, &mut raw_bad_lcp);
        assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_bad_lcp, None)).is_err());

        // 7. Huge num_blocks & offset overflow & unterminated varint.
        let mut raw_huge_blocks = Vec::new();
        raw_huge_blocks.extend_from_slice(&0u32.to_le_bytes());
        raw_huge_blocks.extend_from_slice(&1.0f32.to_le_bytes());
        raw_huge_blocks.extend_from_slice(&1.0f32.to_le_bytes());
        raw_huge_blocks.extend_from_slice(&1.0f32.to_le_bytes());
        raw_huge_blocks.extend_from_slice(&20.0f32.to_le_bytes());
        write_varint_u32(u32::MAX, &mut raw_huge_blocks);
        assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_huge_blocks, None)).is_err());

        let mut raw_off_ovf = Vec::new();
        raw_off_ovf.extend_from_slice(&0u32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&1.0f32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&1.0f32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&1.0f32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&20.0f32.to_le_bytes());
        write_varint_u32(2, &mut raw_off_ovf);
        write_varint_u32(0, &mut raw_off_ovf);
        write_varint_u32(1, &mut raw_off_ovf);
        raw_off_ovf.push(b'a');
        write_varint_u64(u64::MAX - 1, &mut raw_off_ovf);
        write_varint_u32(10, &mut raw_off_ovf);
        write_varint_u32(0, &mut raw_off_ovf);
        write_varint_u32(1, &mut raw_off_ovf);
        raw_off_ovf.push(b'b');
        write_varint_u64(10, &mut raw_off_ovf); // overflows prev_off
        write_varint_u32(10, &mut raw_off_ovf);
        assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_off_ovf, None)).is_err());

        // 8. Deterministic fuzz loop: 2,000 mutated raw payloads + random byte slices must never panic.
        let mut seed: u64 = 0x5453_504d_4655_5a5a;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for iter in 0..2000 {
            let mut mutated = valid_raw.clone();
            let n_flips = (next_u64() % 6) as usize + 1;
            for _ in 0..n_flips {
                let idx = (next_u64() as usize) % mutated.len();
                mutated[idx] ^= (next_u64() & 0xff) as u8;
            }
            if iter % 4 == 0 {
                let new_len = (next_u64() as usize) % mutated.len().max(1);
                mutated.truncate(new_len);
            }
            let ver = match iter % 4 {
                0 => FORMAT_VERSION_V9,
                1 => FORMAT_VERSION_V10,
                2 => FORMAT_VERSION_V11,
                _ => FORMAT_VERSION,
            };
            let wrapped = wrap_meta_raw(ver, &mutated, None);
            let _ = decode_meta(&wrapped);
        }
    }

    fn make_synthetic_vectors(doc_ids: &[u32], dim: u32) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
        let stride = (dim as usize) / 2;
        let trigram_idf: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.05).collect();
        let scales: Vec<f32> = doc_ids
            .iter()
            .enumerate()
            .map(|(i, &d)| 0.1 + ((d as f32) * 0.01) + (i as f32) * 0.001)
            .collect();
        let mut vectors_i4 = Vec::with_capacity(doc_ids.len() * stride);
        for (i, &d) in doc_ids.iter().enumerate() {
            for j in 0..stride {
                vectors_i4.push(((d as usize * 17 + i * 3 + j * 11) & 0xff) as u8);
            }
        }
        (trigram_idf, scales, vectors_i4)
    }

    #[test]
    fn vectors_v12_roundtrip_matches_v11_bit_exact() {
        let dim = 32u32;

        // 1. Empty vectors
        let tri_empty = vec![0.5f32; 16];
        let v11_e = encode_vectors_v11(0, dim, &tri_empty, &[], &[], &[]).unwrap();
        let v12_e = encode_vectors_blocked(0, dim, &tri_empty, &[], &[], &[], 32).unwrap();
        assert_eq!(decode_vectors_version(&v12_e).unwrap(), VECTORS_VERSION_BLOCKED);
        let de11 = decode_vectors(&v11_e).unwrap();
        let de12 = decode_vectors(&v12_e).unwrap();
        assert_eq!(de12.num_vecs, de11.num_vecs);
        assert_eq!(de12.dim, de11.dim);
        assert_eq!(de12.trigram_idf, de11.trigram_idf);
        assert!(de12.vec_doc_ids.is_empty());

        // 2. Single doc, multi-block with empty holes (fixed stride)
        let mut doc_ids = Vec::new();
        for d in 0u32..140 {
            if (32..64).contains(&d) {
                continue; // empty block hole
            }
            for _ in 0..((d % 4) + 1) {
                doc_ids.push(d);
            }
        }
        let (tri, scs, vi4) = make_synthetic_vectors(&doc_ids, dim);
        let v11 = encode_vectors_v11(doc_ids.len() as u32, dim, &tri, &doc_ids, &scs, &vi4).unwrap();
        let v12 = encode_vectors_blocked(doc_ids.len() as u32, dim, &tri, &doc_ids, &scs, &vi4, 32).unwrap();
        let (hdr, dir) = decode_vectors_dir(&v12).unwrap();
        assert_ne!(hdr.flags & VEC_FLAG_FIXED_DOC_STRIDE, 0);
        assert_eq!(dir[1].comp_len, 0); // hole block [32..64)
        assert_eq!(find_vector_block(&hdr, &dir, 40), None);
        assert_eq!(find_vector_block(&hdr, &dir, 0), Some(0));
        assert_eq!(find_vector_block(&hdr, &dir, 139), Some(4));

        let d11 = decode_vectors(&v11).unwrap();
        let d12 = decode_vectors(&v12).unwrap();
        assert_eq!(d12.num_vecs, d11.num_vecs);
        assert_eq!(d12.dim, d11.dim);
        assert_eq!(d12.trigram_idf, d11.trigram_idf);
        assert_eq!(d12.vec_doc_ids, d11.vec_doc_ids);
        assert_eq!(d12.scales, d11.scales);
        assert_eq!(d12.vectors_i4, d11.vectors_i4);

        // 3. Sparse non-fixed-stride doc IDs
        let sparse_ids = vec![10u32, 10, 50_000, 120_000, 120_000, 500_000];
        let (stri, sscs, svi4) = make_synthetic_vectors(&sparse_ids, dim);
        let sv12 = encode_vectors_blocked(sparse_ids.len() as u32, dim, &stri, &sparse_ids, &sscs, &svi4, 2).unwrap();
        let (shdr, sdir) = decode_vectors_dir(&sv12).unwrap();
        assert_eq!(shdr.flags & VEC_FLAG_FIXED_DOC_STRIDE, 0);
        assert_eq!(find_vector_block(&shdr, &sdir, 10), Some(0));
        assert_eq!(find_vector_block(&shdr, &sdir, 50_000), Some(0));
        assert_eq!(find_vector_block(&shdr, &sdir, 120_000), Some(1));
        assert_eq!(find_vector_block(&shdr, &sdir, 500_000), Some(1));
        assert_eq!(find_vector_block(&shdr, &sdir, 9), None);
        assert_eq!(find_vector_block(&shdr, &sdir, 60_000), None);
        assert_eq!(find_vector_block(&shdr, &sdir, 500_001), None);
        assert_eq!(find_vector_block(&shdr, &sdir, 999), Some(0));
        let sd = decode_vectors(&sv12).unwrap();
        assert_eq!(sd.vec_doc_ids, sparse_ids);
        assert_eq!(sd.scales, sscs);
        assert_eq!(sd.vectors_i4, svi4);
    }

    #[test]
    fn vectors_v12_streaming_matches_in_memory_byte_exact() {
        let dim = 32u32;
        let stride = (dim as usize) / 2;
        let mut all_ids = Vec::new();
        for d in 0u32..105 {
            if (32..64).contains(&d) {
                continue;
            }
            for _ in 0..3 {
                all_ids.push(d);
            }
        }
        let (tri, scs, vi4) = make_synthetic_vectors(&all_ids, dim);
        let in_mem = encode_vectors_blocked(all_ids.len() as u32, dim, &tri, &all_ids, &scs, &vi4, 32).unwrap();

        let mut stripes = Vec::new();
        let mut pos = 0usize;
        while pos < all_ids.len() {
            let end = (pos + 29).min(all_ids.len());
            stripes.push((
                all_ids[pos..end].to_vec(),
                scs[pos..end].to_vec(),
                vi4[pos * stride..end * stride].to_vec(),
            ));
            pos = end;
        }
        let tmp_path = std::env::temp_dir().join(format!("tsp_v12_stream_{}.bin", std::process::id()));
        write_vectors_blocked_streaming(&tmp_path, dim, &tri, stripes, 32).unwrap();
        let streamed = std::fs::read(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(streamed, in_mem);
    }

    #[test]
    fn vectors_v12_corruption_and_bounds_rejected() {
        let dim = 32u32;
        let doc_ids: Vec<u32> = (0u32..40).collect();
        let (tri, scs, vi4) = make_synthetic_vectors(&doc_ids, dim);
        let valid = encode_vectors_blocked(doc_ids.len() as u32, dim, &tri, &doc_ids, &scs, &vi4, 16).unwrap();

        // Truncated header
        assert!(decode_vectors_version(&valid[..4]).is_err());
        assert!(decode_vectors_v12_header(&valid[..20]).is_err());

        // Bad magic
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(decode_vectors_version(&bad_magic).is_err());

        // Bad version 13
        let mut bad_ver = valid.clone();
        bad_ver[4..8].copy_from_slice(&13u32.to_le_bytes());
        assert!(decode_vectors_version(&bad_ver).is_err());

        // block_docs == 0
        let mut bad_bd = valid.clone();
        bad_bd[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(decode_vectors_v12_header(&bad_bd).is_err());

        // num_blocks > VEC_V12_MAX_DIR_BLOCKS
        let mut huge_nb = valid.clone();
        huge_nb[24..28].copy_from_slice(&(VEC_V12_MAX_DIR_BLOCKS + 1).to_le_bytes());
        assert!(decode_vectors_v12_header(&huge_nb).is_err());

        // Truncated directory
        assert!(decode_vectors_dir(&valid[..VEC_V12_HEADER_LEN + 8]).is_err());

        // Out-of-bounds block offset + comp_len > trigram_offset
        let mut oob = valid.clone();
        oob[VEC_V12_HEADER_LEN + 16..VEC_V12_HEADER_LEN + 20].copy_from_slice(&(u32::MAX / 2).to_le_bytes());
        assert!(decode_vectors_dir(&oob).is_err());

        // raw_len mismatch
        let mut bad_raw = valid.clone();
        let (hdr, dir) = decode_vectors_dir(&valid).unwrap();
        let bad_rl = dir[0].raw_len + 16;
        bad_raw[VEC_V12_HEADER_LEN + 20..VEC_V12_HEADER_LEN + 24].copy_from_slice(&bad_rl.to_le_bytes());
        assert!(decode_vectors(&bad_raw).is_err());

        // Corrupted zstd payload bytes
        let mut corrupt_zstd = valid.clone();
        let off = dir[0].offset as usize;
        corrupt_zstd[off] ^= 0xff;
        corrupt_zstd[off + 1] ^= 0xaa;
        let bad_meta = VecBlockMeta {
            comp_len: dir[0].comp_len,
            ..dir[0]
        };
        assert!(decode_vector_block(&corrupt_zstd[off..off + dir[0].comp_len as usize], &bad_meta, hdr.dim).is_err());
    }

    #[test]
    fn legacy_flat_vectors_v12_decodes_cleanly() {
        let dim = 32u32;
        let doc_ids: Vec<u32> = (0u32..24).collect();
        let (tri, scs, vi4) = make_synthetic_vectors(&doc_ids, dim);
        let mut flat_v12 = encode_vectors_v11(doc_ids.len() as u32, dim, &tri, &doc_ids, &scs, &vi4).unwrap();
        flat_v12[4..8].copy_from_slice(&VECTORS_VERSION_BLOCKED.to_le_bytes());
        assert!(is_legacy_flat_vectors_v12(&flat_v12));
        let d = decode_vectors(&flat_v12).unwrap();
        assert_eq!(d.num_vecs, doc_ids.len() as u32);
        assert_eq!(d.dim, dim);
        assert_eq!(d.trigram_idf, tri);
        assert_eq!(d.vec_doc_ids, doc_ids);
        assert_eq!(d.scales, scs);
        assert_eq!(d.vectors_i4, vi4);

        let blocked = encode_vectors_blocked(doc_ids.len() as u32, dim, &tri, &doc_ids, &scs, &vi4, 8).unwrap();
        assert!(!is_legacy_flat_vectors_v12(&blocked));
    }

    #[test]
    fn tombstones_roundtrip_dedup_and_corruption_rejected() {
        let mut ts = TombstoneSet::from_parts(
            vec![9, 2, 9, 0, 5],
            vec!["z-doc".into(), "a-doc".into(), "z-doc".into()],
        );
        assert_eq!(ts.doc_indices(), &[0, 2, 5, 9]);
        assert_eq!(ts.doc_ids(), &["a-doc", "z-doc"]);
        assert!(ts.insert_index(3));
        assert!(!ts.insert_index(3));
        assert!(ts.insert_id("m-doc"));
        assert!(!ts.insert_id("m-doc"));
        assert!(ts.is_tombstoned(Some(5), "other"));
        assert!(ts.is_tombstoned(None, "m-doc"));
        assert!(!ts.is_tombstoned(Some(1), "other"));

        let enc = ts.encode();
        let dec = TombstoneSet::decode(&enc).unwrap();
        assert_eq!(dec, ts);

        // Corruption / truncation / trailing bytes checks
        assert!(TombstoneSet::decode(&enc[..3]).is_err());
        assert!(TombstoneSet::decode(&enc[..enc.len() - 1]).is_err());
        let mut trailing = enc.clone();
        trailing.push(0);
        assert!(TombstoneSet::decode(&trailing).is_err());
        let mut bad_magic = enc.clone();
        bad_magic[0] = b'X';
        assert!(TombstoneSet::decode(&bad_magic).is_err());
    }
}

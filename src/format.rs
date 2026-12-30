// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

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
pub const FORMAT_VERSION_V9: u32 = 9;
pub const FORMAT_VERSION_V10: u32 = 10;
pub const FORMAT_VERSION: u32 = 11;
pub const ROUTING_VERSION: u32 = 2;
pub const BOILERPLATE_VERSION: u32 = 1;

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

/// Encode sorted `(doc_idx, tf, user_tf, key_tf)` postings using baseline 1-bit delta+varint
/// encoding for the body stream, followed (only when any posting has `user_tf > 0 || key_tf > 0`)
/// by a compact delta+varint distinct-user stream `(doc_idx, user_tf)` and (only when any posting
/// has `key_tf > 0`) a compact delta+varint session-key stream `(doc_idx, key_tf)`.
/// Keeps the hot body posting loop 100% branchless and adds 0 bytes when `user_tf == 0 && key_tf == 0`.
pub fn encode_postings(postings: &[(u32, u32, u32, u32)], out: &mut Vec<u8>) {
    let df = postings.len();
    if df == 0 {
        return;
    }
    if df <= POSTING_SKIP_BLOCK {
        let mut prev = 0u32;
        for (i, &(doc_idx, tf, _, _)) in postings.iter().enumerate() {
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
            for (i, &(doc_idx, tf, _, _)) in chunk.iter().enumerate() {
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

    // Append optional distinct-user and session-key sub-streams.
    let udf = postings.iter().filter(|&&(_, _, u, _)| u > 0).count() as u32;
    let kdf = postings.iter().filter(|&&(_, _, _, kf)| kf > 0).count() as u32;
    if udf > 0 || kdf > 0 {
        write_varint_u32(udf, out);
        let mut prev = 0u32;
        let mut first = true;
        for &(doc_idx, _, utf, _) in postings {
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
        if kdf > 0 {
            write_varint_u32(kdf, out);
            let mut kprev = 0u32;
            let mut kfirst = true;
            for &(doc_idx, _, _, ktf) in postings {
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

/// Iterate the optional session-key sub-stream `(doc_idx, key_tf)` returned by `for_each_user_posting`.
#[inline(always)]
pub fn for_each_key_posting(tail: &[u8], mut on_key: impl FnMut(u32, u32)) {
    if tail.is_empty() {
        return;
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
    pub has_user_field: bool,
    pub has_key_field: bool,
    pub doc_ids: Vec<String>,
    pub doc_lens: Vec<u32>,
    pub user_doc_lens: Vec<u32>,
    pub key_doc_lens: Vec<u32>,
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

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

pub fn encode_meta(meta: &StoreMeta) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(meta.doc_lens.len() * 20 + meta.dict_blocks.len() * 20);
    raw.extend_from_slice(&meta.num_docs.to_le_bytes());
    raw.extend_from_slice(&meta.avg_dl.to_le_bytes());
    raw.extend_from_slice(&meta.avg_user_dl.to_le_bytes());
    raw.extend_from_slice(&meta.avg_key_dl.to_le_bytes());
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
    let has_key_field = ver >= FORMAT_VERSION;
    let min_hdr = if has_key_field {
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
    let (avg_user_dl, avg_key_dl, mut pos) = if has_key_field {
        (
            f32::from_le_bytes(raw[8..12].try_into().unwrap()),
            f32::from_le_bytes(raw[12..16].try_into().unwrap()),
            16usize,
        )
    } else if has_user_field {
        (
            f32::from_le_bytes(raw[8..12].try_into().unwrap()),
            1.0f32,
            12usize,
        )
    } else {
        (1.0f32, 1.0f32, 8usize)
    };
    if !avg_dl.is_finite() || !avg_user_dl.is_finite() || !avg_key_dl.is_finite() {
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
    Ok(StoreMeta {
        num_docs,
        avg_dl,
        avg_user_dl,
        avg_key_dl,
        has_user_field,
        has_key_field,
        doc_ids,
        doc_lens,
        user_doc_lens,
        key_doc_lens,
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

pub fn encode_vectors(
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
    let comp = codec::compress(&payload, 3)?;

    let mut out = Vec::with_capacity(24 + comp.len());
    out.extend_from_slice(MAGIC_VECTORS);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&num_vecs.to_le_bytes());
    out.extend_from_slice(&dim.to_le_bytes());
    out.extend_from_slice(&(trigram_idf.len() as u32).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_vectors(bytes: &[u8]) -> Result<VectorsData> {
    let mut r = Reader::new(bytes);
    r.check_header_version(MAGIC_VECTORS, FORMAT_VERSION_V9, FORMAT_VERSION)?;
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
    Ok(VectorsData {
        num_vecs,
        dim,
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
            has_user_field: true,
            has_key_field: true,
            doc_ids: vec!["doc-001".into(), "doc-002".into(), "doc-010".into()],
            doc_lens: vec![30, 40, 57],
            user_doc_lens: vec![10, 12, 14],
            key_doc_lens: vec![8, 9, 10],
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
        write_varint_u32(u32::MAX, &mut raw_huge_blocks);
        assert!(decode_meta(&wrap_meta_raw(FORMAT_VERSION, &raw_huge_blocks, None)).is_err());

        let mut raw_off_ovf = Vec::new();
        raw_off_ovf.extend_from_slice(&0u32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&1.0f32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&1.0f32.to_le_bytes());
        raw_off_ovf.extend_from_slice(&1.0f32.to_le_bytes());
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
            let ver = match iter % 3 {
                0 => FORMAT_VERSION_V9,
                1 => FORMAT_VERSION_V10,
                _ => FORMAT_VERSION,
            };
            let wrapped = wrap_meta_raw(ver, &mutated, None);
            let _ = decode_meta(&wrapped);
        }
    }
}

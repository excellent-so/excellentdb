// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;
use std::collections::HashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::codec;
use crate::error::{Error, Result};
use crate::format::{
    read_varint_u32, read_varint_u32_checked, write_varint_u32, DENSE_IVF_VERSION, MAGIC_DENSE_IVF,
};
use crate::text::{l2_normalize_slice, quantize_i8, VEC_DIM};

pub const MAGIC_IVF: &[u8; 4] = b"TSPI";
pub const IVF_VERSION: u32 = 1;
const BITPLANE_WORDS: usize = VEC_DIM / 64;
const COARSE_TOP_M: usize = 384;

#[derive(Debug, Clone, Copy)]
pub struct ClusterMeta {
    pub offset: u64,
    pub comp_len: u32,
    pub raw_len: u32,
    pub count: u32,
}

#[derive(Debug, Clone)]
pub struct IvfHeader {
    pub num_vecs: u32,
    pub dim: u32,
    pub num_clusters: u32,
    pub trigram_idf: Vec<f32>,
    pub centroid_scales: Vec<f32>,
    pub centroids_i8: Vec<i8>,
    pub clusters: Vec<ClusterMeta>,
}

#[derive(Debug, Clone)]
pub struct IvfCluster {
    pub doc_ids: Vec<u32>,
    pub scales: Vec<f32>,
    /// `count * (dim / 2)` packed signed 4-bit vectors.
    pub vectors_i4: Vec<u8>,
    /// Interleaved `(pos_u64, neg_u64)` ternary bitplanes: `count * BITPLANE_WORDS * 2`.
    pub bits_pn: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct IvfIndex {
    pub header: IvfHeader,
    pub clusters: Vec<IvfCluster>,
}

#[inline(always)]
pub fn dot_q8_d4(q_lo: &[i8; VEC_DIM / 2], q_hi: &[i8; VEC_DIM / 2], d_packed: &[u8]) -> i32 {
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
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = 0i32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i32) * (y as i32);
    }
    acc
}

#[inline]
fn split_q(q: &[i8; VEC_DIM]) -> ([i8; VEC_DIM / 2], [i8; VEC_DIM / 2]) {
    let mut lo = [0i8; VEC_DIM / 2];
    let mut hi = [0i8; VEC_DIM / 2];
    for i in 0..(VEC_DIM / 2) {
        lo[i] = q[2 * i];
        hi[i] = q[2 * i + 1];
    }
    (lo, hi)
}

#[inline]
fn unpack_i4_add(packed: &[u8], scale: f32, acc: &mut [f32; VEC_DIM]) {
    let len = VEC_DIM / 2;
    for i in 0..len {
        let b = packed[i];
        let lo = (((b << 4) as i8) >> 4) as f32;
        let hi = ((b as i8) >> 4) as f32;
        acc[2 * i] += lo * scale;
        acc[2 * i + 1] += hi * scale;
    }
}

fn build_interleaved_bitplanes(vectors_i4: &[u8], count: usize) -> Vec<u64> {
    let stride = VEC_DIM / 2;
    let row_words = BITPLANE_WORDS * 2;
    let mut bits_pn = vec![0u64; count * row_words];
    for vi in 0..count {
        let src = &vectors_i4[vi * stride..(vi + 1) * stride];
        let dst = &mut bits_pn[vi * row_words..(vi + 1) * row_words];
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
            dst[2 * w] = pb;
            dst[2 * w + 1] = nb;
        }
    }
    bits_pn
}

fn compile_query_bitplanes(qvec: &[i8; VEC_DIM]) -> Vec<(usize, u64, u64, i32)> {
    let mut planes = Vec::with_capacity(64);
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
                if v > 0 { p_hi |= mask; } else { n_hi |= mask; }
            } else if av >= 16 {
                if v > 0 { p_md |= mask; } else { n_md |= mask; }
            } else {
                if v > 0 { p_lo |= mask; } else { n_lo |= mask; }
            }
        }
        if (p_hi | n_hi) != 0 {
            planes.push((w * 2, p_hi, n_hi, 4));
        }
        if (p_md | n_md) != 0 {
            planes.push((w * 2, p_md, n_md, 2));
        }
        if (p_lo | n_lo) != 0 {
            planes.push((w * 2, p_lo, n_lo, 1));
        }
    }
    planes
}

/// Choose number of IVF clusters scaling cleanly as ~sqrt(N/4) up to 2048 for 1M+ traces.
pub fn choose_num_clusters(num_vecs: usize) -> usize {
    if num_vecs <= 128 {
        return 1;
    }
    let approx = ((num_vecs as f64) / 4.0).sqrt().round() as usize;
    approx.clamp(16, 2048).min(num_vecs)
}

/// Number of IVF clusters probed per query: ~50% at small scale, capped at 64 (~3% at 1M traces).
pub fn choose_nprobe(num_clusters: usize) -> usize {
    if num_clusters <= 16 {
        num_clusters
    } else {
        (num_clusters / 2).clamp(16, 64).min(num_clusters)
    }
}

/// Build a deterministic spherical k-means IVF index over packed 4-bit chunk vectors.
pub fn build_and_encode_ivf(
    trigram_idf: &[f32],
    vec_doc_ids: &[u32],
    scales: &[f32],
    vectors_i4: &[u8],
) -> Result<Vec<u8>> {
    let n = vec_doc_ids.len();
    let stride = VEC_DIM / 2;
    let k = choose_num_clusters(n);

    if n == 0 {
        return encode_ivf_empty(trigram_idf);
    }

    let mut centroids_f32: Vec<[f32; VEC_DIM]> = vec![[0.0f32; VEC_DIM]; k];
    for c in 0..k {
        let idx = (c * n) / k;
        let dv = &vectors_i4[idx * stride..(idx + 1) * stride];
        unpack_i4_add(dv, scales[idx], &mut centroids_f32[c]);
        l2_normalize_slice(&mut centroids_f32[c]);
    }

    let sample_step = (n / 10000).max(1);
    let sample_indices: Vec<usize> = (0..n).step_by(sample_step).collect();

    let mut centroids_lo = vec![[0i8; VEC_DIM / 2]; k];
    let mut centroids_hi = vec![[0i8; VEC_DIM / 2]; k];
    let mut centroid_scales = vec![0.0f32; k];
    let mut centroids_i8 = vec![0i8; k * VEC_DIM];

    let quantize_centroids = |cf: &[[f32; VEC_DIM]],
                              c_lo: &mut [[i8; VEC_DIM / 2]],
                              c_hi: &mut [[i8; VEC_DIM / 2]],
                              c_sc: &mut [f32],
                              c_i8: &mut [i8]| {
        let mut tmp = [0i8; VEC_DIM];
        for c in 0..cf.len() {
            c_sc[c] = quantize_i8(&cf[c], &mut tmp);
            c_i8[c * VEC_DIM..(c + 1) * VEC_DIM].copy_from_slice(&tmp);
            let (lo, hi) = split_q(&tmp);
            c_lo[c] = lo;
            c_hi[c] = hi;
        }
    };

    quantize_centroids(
        &centroids_f32,
        &mut centroids_lo,
        &mut centroids_hi,
        &mut centroid_scales,
        &mut centroids_i8,
    );

    if k > 1 {
        let iters = 6;
        for _ in 0..iters {
            let assign_one = |&vi: &usize| -> usize {
                let dv = &vectors_i4[vi * stride..(vi + 1) * stride];
                let mut best_c = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for c in 0..k {
                    let s = (dot_q8_d4(&centroids_lo[c], &centroids_hi[c], dv) as f32)
                        * centroid_scales[c];
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                }
                best_c
            };
            #[cfg(feature = "parallel")]
            let assignments: Vec<usize> = sample_indices.par_iter().map(assign_one).collect();
            #[cfg(not(feature = "parallel"))]
            let assignments: Vec<usize> = sample_indices.iter().map(assign_one).collect();

            let mut sums = vec![[0.0f32; VEC_DIM]; k];
            let mut counts = vec![0u32; k];
            for (&vi, &c) in sample_indices.iter().zip(assignments.iter()) {
                let dv = &vectors_i4[vi * stride..(vi + 1) * stride];
                unpack_i4_add(dv, scales[vi], &mut sums[c]);
                counts[c] += 1;
            }
            for c in 0..k {
                if counts[c] > 0 {
                    l2_normalize_slice(&mut sums[c]);
                    centroids_f32[c] = sums[c];
                }
            }
            quantize_centroids(
                &centroids_f32,
                &mut centroids_lo,
                &mut centroids_hi,
                &mut centroid_scales,
                &mut centroids_i8,
            );
        }
    }

    let all_assign: Vec<usize> = if k == 1 {
        vec![0usize; n]
    } else {
        let assign_vi = |vi: usize| -> usize {
            let dv = &vectors_i4[vi * stride..(vi + 1) * stride];
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for c in 0..k {
                let s = (dot_q8_d4(&centroids_lo[c], &centroids_hi[c], dv) as f32)
                    * centroid_scales[c];
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            best_c
        };
        #[cfg(feature = "parallel")]
        {
            (0..n).into_par_iter().map(assign_vi).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..n).map(assign_vi).collect()
        }
    };

    let mut cluster_members: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (vi, &c) in all_assign.iter().enumerate() {
        cluster_members[c].push(vi);
    }

    let compress_cluster = |members: &Vec<usize>| -> Result<(u32, u32, Vec<u8>)> {
        let count = members.len() as u32;
        let mut raw = Vec::with_capacity(members.len() * (8 + stride));
        for &vi in members {
            raw.extend_from_slice(&vec_doc_ids[vi].to_le_bytes());
        }
        for &vi in members {
            raw.extend_from_slice(&scales[vi].to_le_bytes());
        }
        for &vi in members {
            let base = vi * stride;
            raw.extend_from_slice(&vectors_i4[base..base + stride]);
        }
        let raw_len = raw.len() as u32;
        let comp = if raw.is_empty() {
            Vec::new()
        } else {
            codec::compress(&raw, 3)?
        };
        Ok((count, raw_len, comp))
    };

    #[cfg(feature = "parallel")]
    let comp_clusters: Vec<Result<(u32, u32, Vec<u8>)>> =
        cluster_members.par_iter().map(compress_cluster).collect();
    #[cfg(not(feature = "parallel"))]
    let comp_clusters: Vec<Result<(u32, u32, Vec<u8>)>> =
        cluster_members.iter().map(compress_cluster).collect();

    let mut cluster_payloads: Vec<Vec<u8>> = Vec::with_capacity(k);
    let mut cluster_metas: Vec<ClusterMeta> = Vec::with_capacity(k);
    let mut rel_offset: u64 = 0;
    for item in comp_clusters {
        let (count, raw_len, comp) = item?;
        let comp_len = comp.len() as u32;
        cluster_metas.push(ClusterMeta {
            offset: rel_offset,
            comp_len,
            raw_len,
            count,
        });
        rel_offset += comp_len as u64;
        cluster_payloads.push(comp);
    }

    let mut hdr_raw = Vec::with_capacity(trigram_idf.len() * 4 + k * (4 + VEC_DIM + 16));
    for &x in trigram_idf {
        hdr_raw.extend_from_slice(&x.to_le_bytes());
    }
    for &s in &centroid_scales {
        hdr_raw.extend_from_slice(&s.to_le_bytes());
    }
    hdr_raw.extend(centroids_i8.iter().map(|&v| v as u8));
    for cm in &cluster_metas {
        write_varint_u32(cm.count, &mut hdr_raw);
        write_varint_u32(cm.raw_len, &mut hdr_raw);
        write_varint_u32(cm.comp_len, &mut hdr_raw);
    }
    let hdr_comp = codec::compress(&hdr_raw, 3)?;

    let total_payload_bytes: usize = cluster_payloads.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(32 + hdr_comp.len() + total_payload_bytes);
    out.extend_from_slice(MAGIC_IVF);
    out.extend_from_slice(&IVF_VERSION.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(VEC_DIM as u32).to_le_bytes());
    out.extend_from_slice(&(k as u32).to_le_bytes());
    out.extend_from_slice(&(trigram_idf.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_comp);
    for p in cluster_payloads {
        out.extend_from_slice(&p);
    }
    Ok(out)
}

fn encode_ivf_empty(trigram_idf: &[f32]) -> Result<Vec<u8>> {
    let mut hdr_raw = Vec::with_capacity(trigram_idf.len() * 4);
    for &x in trigram_idf {
        hdr_raw.extend_from_slice(&x.to_le_bytes());
    }
    let hdr_comp = codec::compress(&hdr_raw, 3)?;
    let mut out = Vec::with_capacity(32 + hdr_comp.len());
    out.extend_from_slice(MAGIC_IVF);
    out.extend_from_slice(&IVF_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(VEC_DIM as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(trigram_idf.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_comp);
    Ok(out)
}

pub fn decode_ivf_header(bytes: &[u8]) -> Result<(IvfHeader, usize)> {
    if bytes.len() < 32 {
        return Err(Error::Format("truncated ivf header".into()));
    }
    if &bytes[0..4] != MAGIC_IVF {
        return Err(Error::Format("bad ivf magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != IVF_VERSION {
        return Err(Error::Format(format!("unsupported ivf version {ver}")));
    }
    let num_vecs = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let num_clusters = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let slots = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
    let hdr_raw_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    let hdr_comp_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
    let data_start = 32 + hdr_comp_len;
    if data_start > bytes.len() {
        return Err(Error::Format("truncated ivf header payload".into()));
    }

    let hdr_raw = codec::decompress(&bytes[32..data_start], hdr_raw_len)?;
    let mut pos = 0usize;
    let mut trigram_idf = Vec::with_capacity(slots);
    for _ in 0..slots {
        trigram_idf.push(f32::from_le_bytes(hdr_raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let k = num_clusters as usize;
    let mut centroid_scales = Vec::with_capacity(k);
    for _ in 0..k {
        centroid_scales.push(f32::from_le_bytes(hdr_raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let c_bytes = k * (dim as usize);
    let centroids_i8: Vec<i8> = hdr_raw[pos..pos + c_bytes].iter().map(|&b| b as i8).collect();
    pos += c_bytes;

    let mut clusters = Vec::with_capacity(k);
    let mut cur_off = data_start as u64;
    for _ in 0..k {
        let count = read_varint_u32(&hdr_raw, &mut pos);
        let raw_len = read_varint_u32(&hdr_raw, &mut pos);
        let comp_len = read_varint_u32(&hdr_raw, &mut pos);
        clusters.push(ClusterMeta {
            offset: cur_off,
            comp_len,
            raw_len,
            count,
        });
        cur_off += comp_len as u64;
    }

    Ok((
        IvfHeader {
            num_vecs,
            dim,
            num_clusters,
            trigram_idf,
            centroid_scales,
            centroids_i8,
            clusters,
        },
        data_start,
    ))
}

pub fn decode_ivf_cluster(comp: &[u8], meta: ClusterMeta, dim: usize) -> Result<IvfCluster> {
    let count = meta.count as usize;
    if count == 0 {
        return Ok(IvfCluster {
            doc_ids: Vec::new(),
            scales: Vec::new(),
            vectors_i4: Vec::new(),
            bits_pn: Vec::new(),
        });
    }
    let raw = codec::decompress(comp, meta.raw_len as usize)?;
    let mut pos = 0usize;
    let mut doc_ids = Vec::with_capacity(count);
    for _ in 0..count {
        doc_ids.push(u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let mut scales = Vec::with_capacity(count);
    for _ in 0..count {
        scales.push(f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let vbytes = count * (dim / 2);
    let vectors_i4 = raw[pos..pos + vbytes].to_vec();
    let bits_pn = build_interleaved_bitplanes(&vectors_i4, count);
    Ok(IvfCluster {
        doc_ids,
        scales,
        vectors_i4,
        bits_pn,
    })
}

pub fn decode_ivf_full(bytes: &[u8]) -> Result<IvfIndex> {
    let (header, _) = decode_ivf_header(bytes)?;
    let dim = header.dim as usize;
    let decode_one = |&cm: &ClusterMeta| -> Result<IvfCluster> {
        let s = cm.offset as usize;
        let e = s + cm.comp_len as usize;
        if e > bytes.len() {
            return Err(Error::Format("ivf cluster out of bounds".into()));
        }
        decode_ivf_cluster(&bytes[s..e], cm, dim)
    };
    #[cfg(feature = "parallel")]
    let clusters: Vec<Result<IvfCluster>> = header.clusters.par_iter().map(decode_one).collect();
    #[cfg(not(feature = "parallel"))]
    let clusters: Vec<Result<IvfCluster>> = header.clusters.iter().map(decode_one).collect();
    let mut decoded = Vec::with_capacity(clusters.len());
    for c in clusters {
        decoded.push(c?);
    }
    Ok(IvfIndex {
        header,
        clusters: decoded,
    })
}

/// Select the top `nprobe` cluster indices for query `qvec`.
pub fn select_probe_clusters(header: &IvfHeader, qvec: &[i8; VEC_DIM], nprobe: usize) -> Vec<usize> {
    let k = header.num_clusters as usize;
    if k == 0 {
        return Vec::new();
    }
    let dim = header.dim as usize;
    let np = nprobe.min(k);
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(k);
    for c in 0..k {
        let cv = &header.centroids_i8[c * dim..(c + 1) * dim];
        let s = (dot_i8(qvec, cv) as f32) * header.centroid_scales[c];
        scored.push((c, s));
    }
    let cmp = |a: &(usize, f32), b: &(usize, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if scored.len() > np {
        scored.select_nth_unstable_by(np, cmp);
        scored.truncate(np);
    }
    scored.sort_unstable_by(cmp);
    scored.into_iter().map(|(c, _)| c).collect()
}

/// Two-stage search over selected IVF clusters:
/// Stage 1: fast interleaved 2-bit ternary bitplane popcnt coarse screen -> top-M candidates.
/// Stage 2: exact 4-bit rescore + blended ternary overlap score, max-sim aggregated per doc.
pub fn search_ivf_clusters(
    num_docs: usize,
    clusters: &[&IvfCluster],
    qvec: &[i8; VEC_DIM],
    k: usize,
) -> Vec<(u32, f32)> {
    if k == 0 || num_docs == 0 || clusters.is_empty() {
        return Vec::new();
    }
    let q_planes = compile_query_bitplanes(qvec);
    if q_planes.is_empty() {
        return Vec::new();
    }
    let row_words = BITPLANE_WORDS * 2;
    let mut coarse: Vec<(u32, u32, i32)> = Vec::with_capacity(4096);

    for (ci, cl) in clusters.iter().enumerate() {
        let m = cl.doc_ids.len();
        for vi in 0..m {
            let row = &cl.bits_pn[vi * row_words..(vi + 1) * row_words];
            let mut s = 0i32;
            for &(w2, qp, qn, wt) in &q_planes {
                let dp = row[w2];
                let dn = row[w2 + 1];
                let p = (qp & dp).count_ones() as i32 + (qn & dn).count_ones() as i32;
                let n = (qp & dn).count_ones() as i32 + (qn & dp).count_ones() as i32;
                s += (p - n) * wt;
            }
            if s > 0 {
                coarse.push((ci as u32, vi as u32, s));
            }
        }
    }
    if coarse.is_empty() {
        return Vec::new();
    }

    let top_m = COARSE_TOP_M.max(k * 16);
    let cmp_c = |a: &(u32, u32, i32), b: &(u32, u32, i32)| -> Ordering {
        b.2.cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    };
    if coarse.len() > top_m {
        coarse.select_nth_unstable_by(top_m, cmp_c);
        coarse.truncate(top_m);
    }

    let (q_lo, q_hi) = split_q(qvec);
    let stride = VEC_DIM / 2;
    let max_coarse = coarse.iter().map(|x| x.2).max().unwrap_or(1).max(1) as f32;
    let mut doc_best: HashMap<u32, f32> = HashMap::with_capacity(top_m);

    for &(ci_u32, vi_u32, cs) in &coarse {
        let cl = clusters[ci_u32 as usize];
        let vi = vi_u32 as usize;
        let base = vi * stride;
        let dv = &cl.vectors_i4[base..base + stride];
        let cos = (dot_q8_d4(&q_lo, &q_hi, dv) as f32) * cl.scales[vi];
        let blended = cos + 0.15 * (cs as f32 / max_coarse);
        let di = cl.doc_ids[vi];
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{quantize_i4_packed, TRIGRAM_SLOTS};

    #[test]
    fn ivf_roundtrip_and_search() {
        let n = 40usize;
        let trigram_idf = vec![1.0f32; TRIGRAM_SLOTS];
        let mut doc_ids = Vec::with_capacity(n);
        let mut scales = Vec::with_capacity(n);
        let mut vecs_i4 = Vec::with_capacity(n * (VEC_DIM / 2));
        for i in 0..n {
            let mut v = [0.0f32; VEC_DIM];
            v[i * 10] = 1.0;
            v[i * 10 + 1] = 0.5;
            l2_normalize_slice(&mut v);
            let mut packed = [0u8; VEC_DIM / 2];
            let sc = quantize_i4_packed(&v, &mut packed);
            doc_ids.push(i as u32);
            scales.push(sc);
            vecs_i4.extend_from_slice(&packed);
        }
        let blob = build_and_encode_ivf(&trigram_idf, &doc_ids, &scales, &vecs_i4).unwrap();
        let idx = decode_ivf_full(&blob).unwrap();
        assert_eq!(idx.header.num_vecs as usize, n);

        let mut qf = [0.0f32; VEC_DIM];
        qf[70] = 1.0;
        qf[71] = 0.5;
        l2_normalize_slice(&mut qf);
        let mut q = [0i8; VEC_DIM];
        quantize_i8(&qf, &mut q);
        let probes = select_probe_clusters(&idx.header, &q, choose_nprobe(idx.clusters.len()));
        let refs: Vec<&IvfCluster> = probes.iter().map(|&c| &idx.clusters[c]).collect();
        let hits = search_ivf_clusters(n, &refs, &q, 3);
        assert_eq!(hits[0].0, 7);
    }
}

// ============================================================================
// TSDQ v1: Ultra-compact quantized dense IVF (RaBitQ-2bit Lloyd-Max FastScan)
// ============================================================================

pub const DEFAULT_DENSE_ROTATION_SEED: u64 = 0x5453_4451_524F_5401;
pub const DEFAULT_FASTSCAN_TOP_M: usize = 256;
pub const FASTSCAN_BLOCK: usize = 16;

/// 4-level optimal Lloyd-Max codebook for standard normal N(0, 1) and decision thresholds.
const LM2_LEVELS: [f32; 4] = [-1.510_417_6, -0.452_780_04, 0.452_780_04, 1.510_417_6];
const LM2_THRESH: f32 = 0.981_598_8;

/// 3-bit bitplane-separated Extended RaBitQ half-integer magnitude levels (`±{0.5, 1.5, 2.5, 3.5}`).
/// `delta = 1.15 * sigma` achieves `cos(r',u) = 0.9491` and `100.9%` float32 R@10 at `184 B/chunk` (16.7x).
const EXT3_DELTA: f32 = 1.15;
const EXT3_LEVELS: [f32; 4] = [0.5, 1.5, 2.5, 3.5];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DenseQuantMode {
    /// 2-bit Lloyd-Max Gaussian quantization on FWHT-rotated Euclidean centroid residuals
    /// with unbiased per-vector RaBitQ scale `alpha = ||r'||^2 / <r', u>` in IEEE-754 f16.
    RaBitQ2Lm = 0,
    /// Bitplane-separated 3-bit Extended RaBitQ (`sign_fs` 1-bit FastScan blocks + separate
    /// `mag_b0`, `mag_b1` bitplanes, `±{0.5, 1.5, 2.5, 3.5}` at `delta = 1.15 * sigma`) with
    /// unbiased f16 scale and zstd level 6 per cluster.
    ExtRaBitQ3 = 1,
}

impl DenseQuantMode {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::RaBitQ2Lm),
            1 => Ok(Self::ExtRaBitQ3),
            other => Err(Error::Format(format!("unsupported dense quant mode {other}"))),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DenseIvfBuildOptions {
    /// Override cluster count (`None` uses [`choose_dense_num_clusters`]).
    pub num_clusters: Option<usize>,
    /// Number of Euclidean k-means iterations after k-means++ seeding.
    pub kmeans_iters: usize,
    /// Deterministic seed for the 3-round block-FWHT + Householder orthogonal rotation.
    pub rotation_seed: u64,
    /// Quantization codebook mode.
    pub mode: DenseQuantMode,
    /// Candidate pool size rescored with exact f32 LUTs.
    pub fastscan_top_m: usize,
}

impl Default for DenseIvfBuildOptions {
    fn default() -> Self {
        Self {
            num_clusters: None,
            kmeans_iters: 12,
            rotation_seed: DEFAULT_DENSE_ROTATION_SEED,
            mode: DenseQuantMode::ExtRaBitQ3,
            fastscan_top_m: DEFAULT_FASTSCAN_TOP_M,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DenseIvfHeader {
    pub num_vecs: u32,
    pub num_chunks: u32,
    pub dim: u32,
    pub padded_dim: u32,
    pub num_clusters: u32,
    pub mode: DenseQuantMode,
    pub rotation_seed: u64,
    pub global_mean: Vec<f32>,
    pub centroid_scales: Vec<f32>,
    pub centroids_i8: Vec<i8>,
    /// Pre-reconstructed exact centroids (`global_mean + i8 * scale`), `K * dim` floats.
    pub centroids_f32: Vec<f32>,
    pub clusters: Vec<ClusterMeta>,
}

#[derive(Debug, Clone)]
pub struct DenseIvfCluster {
    /// Primary `doc_idx` for each unique vector (`len == count`).
    pub doc_ids: Vec<u32>,
    /// Extra `(vec_idx, doc_idx)` mappings when multiple docs share an identical unique vector.
    pub dup_pairs: Vec<(u32, u32)>,
    /// IEEE-754 f16 unbiased RaBitQ per-vector residual scale `||r'||^2 / <r', u>`.
    pub alphas_f16: Vec<u16>,
    /// Pre-decoded f32 copies of `alphas_f16` (0 extra disk bytes; removes f16->f32 from hot loop).
    pub alphas_f32: Vec<f32>,
    /// 16-vector transposed FastScan code blocks:
    /// - For `RaBitQ2Lm`: `count.div_ceil(16) * (padded_dim / 4) * 16` bytes (2-bit interleaved nibbles).
    /// - For `ExtRaBitQ3`: `count.div_ceil(16) * (padded_dim / 8) * 16` bytes (1-bit sign nibbles).
    pub codes_fs: Vec<u8>,
    /// Bit-0 magnitude bitplane for `ExtRaBitQ3` (`count * (padded_dim / 8)` bytes; empty otherwise).
    pub mag_b0: Vec<u8>,
    /// Bit-1 magnitude bitplane for `ExtRaBitQ3` (`count * (padded_dim / 8)` bytes; empty otherwise).
    pub mag_b1: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct DenseIvfIndex {
    pub header: DenseIvfHeader,
    pub rotor: FwhtRotor,
    pub clusters: Vec<DenseIvfCluster>,
}

/// Zero-storage exact orthogonal rotation: 3 rounds of deterministic Rademacher sign flips,
/// normalized power-of-2 block FWHT, and cross-block Householder mix `I - (2/M) 1 1^T`.
#[derive(Debug, Clone)]
pub struct FwhtRotor {
    padded_dim: usize,
    block_size: usize,
    num_blocks: usize,
    inv_sqrt_bs: f32,
    signs: [Vec<f32>; 3],
}

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Compute the FastScan-padded dimension (exact identity for `dim == 768 = 3 * 256`).
#[inline]
pub fn dense_padded_dim(dim: usize) -> usize {
    if dim <= 64 {
        64
    } else if dim <= 128 {
        128
    } else {
        dim.div_ceil(256) * 256
    }
}

impl FwhtRotor {
    pub fn new(seed: u64, padded_dim: usize) -> Self {
        let block_size = if padded_dim >= 256 {
            256
        } else if padded_dim >= 128 {
            128
        } else {
            64
        };
        assert_eq!(padded_dim % block_size, 0, "padded_dim must be a multiple of block_size");
        let num_blocks = padded_dim / block_size;
        let inv_sqrt_bs = 1.0 / (block_size as f32).sqrt();
        let mut st = seed;
        let mut make_signs = || {
            let mut v = Vec::with_capacity(padded_dim);
            for _ in 0..padded_dim {
                v.push(if (splitmix64(&mut st) & 1) == 0 {
                    1.0f32
                } else {
                    -1.0f32
                });
            }
            v
        };
        let s0 = make_signs();
        let s1 = make_signs();
        let s2 = make_signs();
        Self {
            padded_dim,
            block_size,
            num_blocks,
            inv_sqrt_bs,
            signs: [s0, s1, s2],
        }
    }

    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }

    /// Apply exact orthogonal rotation in place over `buf[..self.padded_dim]`.
    pub fn rotate_inplace(&self, buf: &mut [f32]) {
        debug_assert_eq!(buf.len(), self.padded_dim);
        let bs = self.block_size;
        let nb = self.num_blocks;
        let inv = self.inv_sqrt_bs;
        let householder_c = 2.0 / (nb as f32);

        for r in 0..3 {
            let s = &self.signs[r];
            for d in 0..self.padded_dim {
                buf[d] *= s[d];
            }
            for blk in 0..nb {
                let sl = &mut buf[blk * bs..(blk + 1) * bs];
                let mut h = 1usize;
                while h < bs {
                    let step = h << 1;
                    let mut i = 0usize;
                    while i < bs {
                        for j in i..i + h {
                            let a = sl[j];
                            let b = sl[j + h];
                            sl[j] = a + b;
                            sl[j + h] = a - b;
                        }
                        i += step;
                    }
                    h = step;
                }
                for x in sl.iter_mut() {
                    *x *= inv;
                }
            }
            if nb > 1 {
                for i in 0..bs {
                    let mut sum = 0.0f32;
                    for blk in 0..nb {
                        sum += buf[blk * bs + i];
                    }
                    let t = householder_c * sum;
                    for blk in 0..nb {
                        buf[blk * bs + i] -= t;
                    }
                }
            }
        }
    }
}

#[inline(always)]
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 31) as u16) << 15;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 0xff {
        return s | 0x7c00 | if m != 0 { 1 } else { 0 };
    }
    let he = e - 112;
    if he >= 31 {
        return s | 0x7bff;
    }
    if he <= 0 {
        if he < -10 {
            return s;
        }
        let mm = (m | 0x80_0000) >> (1 - he);
        return s | (((mm + 0x1000) >> 13) as u16);
    }
    let hm = (m + 0x1000) >> 13;
    if hm >= 0x400 {
        if he + 1 >= 31 {
            s | 0x7bff
        } else {
            s | (((he + 1) as u16) << 10)
        }
    } else {
        s | ((he as u16) << 10) | (hm as u16)
    }
}

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut mm = m;
        let mut ee = 113u32;
        while (mm & 0x400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        mm &= 0x3ff;
        f32::from_bits(s | (ee << 23) | (mm << 13))
    } else if e == 31 {
        f32::from_bits(s | (0xff << 23) | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline(always)]
fn norm2_f32(a: &[f32]) -> f32 {
    dot_f32(a, a)
}

/// Choose dense IVF cluster count so residuals shrink cleanly across scales.
pub fn choose_dense_num_clusters(num_unique_vecs: usize) -> usize {
    if num_unique_vecs <= 64 {
        1
    } else if num_unique_vecs <= 2_000 {
        16
    } else if num_unique_vecs <= 40_000 {
        64
    } else {
        ((num_unique_vecs as f64 / 400.0).sqrt().round() as usize)
            .clamp(64, 2048)
            .min(num_unique_vecs)
    }
}

/// Default probe count: exact over all K<=128 clusters (>=98.6% recall@10 retention at <0.5 ms
/// warm via NEON FastScan), capped at 128 for sublinear probing at 1M+ scale.
pub fn choose_dense_nprobe(num_clusters: usize) -> usize {
    num_clusters.min(128)
}

/// Convenience wrapper when every chunk is already unique (`doc_ids.len() * dim == vecs.len()`).
pub fn build_dense_ivf(
    dim: usize,
    vecs: &[f32],
    doc_ids: &[u32],
    opts: &DenseIvfBuildOptions,
) -> Result<Vec<u8>> {
    let uids: Vec<u32> = (0..doc_ids.len() as u32).collect();
    build_dense_ivf_deduped(dim, vecs, doc_ids, &uids, opts)
}

/// Build and encode a deterministic `TSDQ` v1 dense quantized IVF blob from deduplicated embeddings.
pub fn build_dense_ivf_deduped(
    dim: usize,
    unique_vecs: &[f32],
    chunk_doc_ids: &[u32],
    chunk_uids: &[u32],
    opts: &DenseIvfBuildOptions,
) -> Result<Vec<u8>> {
    if dim == 0 {
        return Err(Error::Format("dense ivf dim must be > 0".into()));
    }
    if unique_vecs.len() % dim != 0 {
        return Err(Error::Format("unique_vecs length not divisible by dim".into()));
    }
    if chunk_doc_ids.len() != chunk_uids.len() {
        return Err(Error::Format("chunk_doc_ids/chunk_uids length mismatch".into()));
    }
    let n_uniq = unique_vecs.len() / dim;
    let n_chunks = chunk_doc_ids.len();
    let padded_dim = dense_padded_dim(dim);

    if n_uniq == 0 || n_chunks == 0 {
        return encode_dense_ivf_empty(dim, padded_dim, opts.mode, opts.rotation_seed);
    }

    for &uid in chunk_uids {
        if uid as usize >= n_uniq {
            return Err(Error::Format(format!(
                "chunk_uid {uid} out of bounds for {n_uniq} unique vectors"
            )));
        }
    }

    // Group chunk doc_ids per unique vector and deduplicate repeated (uid, doc_id) pairs.
    let mut uniq_docs: Vec<Vec<u32>> = vec![Vec::new(); n_uniq];
    for (&di, &ui) in chunk_doc_ids.iter().zip(chunk_uids.iter()) {
        uniq_docs[ui as usize].push(di);
    }
    for docs in &mut uniq_docs {
        docs.sort_unstable();
        docs.dedup();
    }

    let k = opts
        .num_clusters
        .unwrap_or_else(|| choose_dense_num_clusters(n_uniq))
        .clamp(1, n_uniq);

    // 1. Global mean across all unique vectors (captures Nomic/BERT anisotropy).
    let mut global_mean = vec![0.0f32; dim];
    for ui in 0..n_uniq {
        let v = &unique_vecs[ui * dim..(ui + 1) * dim];
        for d in 0..dim {
            global_mean[d] += v[d];
        }
    }
    let inv_n = 1.0f32 / (n_uniq as f32);
    for x in &mut global_mean {
        *x *= inv_n;
    }

    // 2. Deterministic Euclidean k-means++ over a bounded sample using ||x||^2 + ||c||^2 - 2<x,c>.
    let mut centroids_f32 = vec![0.0f32; k * dim];
    if k == 1 {
        centroids_f32.copy_from_slice(&global_mean);
    } else {
        let vec_norms2: Vec<f32> = (0..n_uniq)
            .map(|ui| norm2_f32(&unique_vecs[ui * dim..(ui + 1) * dim]))
            .collect();
        let step = (n_uniq / 12_000).max(1);
        let sample: Vec<usize> = (0..n_uniq).step_by(step).collect();
        let ns = sample.len();
        let mut st = 0xCAFE_BABE_1234_5678u64 ^ (dim as u64);
        let first = sample[(splitmix64(&mut st) as usize) % ns];
        centroids_f32[0..dim].copy_from_slice(&unique_vecs[first * dim..(first + 1) * dim]);

        let mut min_d = vec![f32::INFINITY; ns];
        for c in 1..k {
            let prev = &centroids_f32[(c - 1) * dim..c * dim];
            let prev_n2 = norm2_f32(prev);
            let mut sum_d = 0.0f64;
            for (si, &ui) in sample.iter().enumerate() {
                let v = &unique_vecs[ui * dim..(ui + 1) * dim];
                let d2 = (vec_norms2[ui] + prev_n2 - 2.0 * dot_f32(v, prev)).max(0.0);
                if d2 < min_d[si] {
                    min_d[si] = d2;
                }
                sum_d += min_d[si] as f64;
            }
            let target = ((splitmix64(&mut st) as f64) / (u64::MAX as f64)) * sum_d;
            let mut acc = 0.0f64;
            let mut pick = sample[ns - 1];
            for (si, &ui) in sample.iter().enumerate() {
                acc += min_d[si] as f64;
                if acc >= target {
                    pick = ui;
                    break;
                }
            }
            centroids_f32[c * dim..(c + 1) * dim]
                .copy_from_slice(&unique_vecs[pick * dim..(pick + 1) * dim]);
        }

        let mut c_norms2 = vec![0.0f32; k];
        for _ in 0..opts.kmeans_iters.max(1) {
            for c in 0..k {
                c_norms2[c] = norm2_f32(&centroids_f32[c * dim..(c + 1) * dim]);
            }
            let find_nearest = |&ui: &usize| -> usize {
                let v = &unique_vecs[ui * dim..(ui + 1) * dim];
                let mut best_c = 0usize;
                let mut best_score = f32::INFINITY;
                for c in 0..k {
                    let s = c_norms2[c] - 2.0 * dot_f32(v, &centroids_f32[c * dim..(c + 1) * dim]);
                    if s < best_score {
                        best_score = s;
                        best_c = c;
                    }
                }
                best_c
            };
            #[cfg(feature = "parallel")]
            let assigns: Vec<usize> = sample.par_iter().map(find_nearest).collect();
            #[cfg(not(feature = "parallel"))]
            let assigns: Vec<usize> = sample.iter().map(find_nearest).collect();

            let mut sums = vec![0.0f32; k * dim];
            let mut cnts = vec![0u32; k];
            for (&ui, &c) in sample.iter().zip(assigns.iter()) {
                let v = &unique_vecs[ui * dim..(ui + 1) * dim];
                let dst = &mut sums[c * dim..(c + 1) * dim];
                for d in 0..dim {
                    dst[d] += v[d];
                }
                cnts[c] += 1;
            }
            for c in 0..k {
                if cnts[c] > 0 {
                    let inv = 1.0f32 / (cnts[c] as f32);
                    let src = &sums[c * dim..(c + 1) * dim];
                    let dst = &mut centroids_f32[c * dim..(c + 1) * dim];
                    for d in 0..dim {
                        dst[d] = src[d] * inv;
                    }
                }
            }
        }
    }

    // 3. Quantize centroids as global_mean + i8 delta * scale, and reconstruct exact f32 copies
    //    so build residuals and query centroid dots are bit-identical.
    let mut centroid_scales = vec![0.0f32; k];
    let mut centroids_i8 = vec![0i8; k * dim];
    let mut q_centroids = vec![0.0f32; k * dim];
    for c in 0..k {
        let src = &centroids_f32[c * dim..(c + 1) * dim];
        let mut max_abs = 0.0f32;
        for d in 0..dim {
            let a = (src[d] - global_mean[d]).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 1e-12 { max_abs / 127.0 } else { 0.0 };
        centroid_scales[c] = scale;
        let dst_i8 = &mut centroids_i8[c * dim..(c + 1) * dim];
        let dst_f = &mut q_centroids[c * dim..(c + 1) * dim];
        if scale > 0.0 {
            let inv = 1.0 / scale;
            for d in 0..dim {
                let q = ((src[d] - global_mean[d]) * inv).round().clamp(-127.0, 127.0) as i8;
                dst_i8[d] = q;
                dst_f[d] = global_mean[d] + (q as f32) * scale;
            }
        } else {
            dst_f.copy_from_slice(&global_mean);
        }
    }

    // 4. Assign all unique vectors to reconstructed quantized centroids.
    let qc_norms2: Vec<f32> = (0..k)
        .map(|c| norm2_f32(&q_centroids[c * dim..(c + 1) * dim]))
        .collect();
    let all_assign: Vec<usize> = if k == 1 {
        vec![0usize; n_uniq]
    } else {
        let assign_one = |ui: usize| -> usize {
            let v = &unique_vecs[ui * dim..(ui + 1) * dim];
            let mut best_c = 0usize;
            let mut best_score = f32::INFINITY;
            for c in 0..k {
                let s = qc_norms2[c] - 2.0 * dot_f32(v, &q_centroids[c * dim..(c + 1) * dim]);
                if s < best_score {
                    best_score = s;
                    best_c = c;
                }
            }
            best_c
        };
        #[cfg(feature = "parallel")]
        {
            (0..n_uniq).into_par_iter().map(assign_one).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            (0..n_uniq).map(assign_one).collect()
        }
    };

    let mut members_by_cluster: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (ui, &c) in all_assign.iter().enumerate() {
        if !uniq_docs[ui].is_empty() {
            members_by_cluster[c].push(ui);
        }
    }

    // 5. Sort each cluster by primary doc_id, rotate residuals, quantize,
    //    pack into 16-vector FastScan blocks, and compress per cluster with zstd.
    let rotor = FwhtRotor::new(opts.rotation_seed, padded_dim);
    let num_byte_rows_2b = padded_dim / 4; // 4 dims (2 nibbles) per byte-row (RaBitQ2Lm)
    let bytes_per_plane = padded_dim / 8; // 8 dims per byte-row (ExtRaBitQ3 sign & mag planes)
    let mode = opts.mode;

    let encode_cluster = |(ci, members): (usize, &Vec<usize>)| -> Result<(u32, u32, Vec<u8>)> {
        if members.is_empty() {
            return Ok((0, 0, Vec::new()));
        }
        let mut sorted: Vec<usize> = members.clone();
        sorted.sort_unstable_by_key(|&ui| (uniq_docs[ui][0], ui));

        let count = sorted.len();
        let n_blocks = count.div_ceil(FASTSCAN_BLOCK);
        let mut doc_ids = Vec::with_capacity(count);
        let mut dup_pairs: Vec<(u32, u32)> = Vec::new();
        let mut alphas_f16 = Vec::with_capacity(count);

        let cent = &q_centroids[ci * dim..(ci + 1) * dim];
        let mut rot_buf = vec![0.0f32; padded_dim];

        let (codes_fs, mag_b0, mag_b1, zlvl) = match mode {
            DenseQuantMode::RaBitQ2Lm => {
                let mut codes_fs = vec![0u8; n_blocks * num_byte_rows_2b * FASTSCAN_BLOCK];
                let mut q_idx = vec![0u8; padded_dim];
                for (vi, &ui) in sorted.iter().enumerate() {
                    let docs = &uniq_docs[ui];
                    doc_ids.push(docs[0]);
                    for &dup_d in &docs[1..] {
                        dup_pairs.push((vi as u32, dup_d));
                    }

                    let v = &unique_vecs[ui * dim..(ui + 1) * dim];
                    for d in 0..dim {
                        rot_buf[d] = v[d] - cent[d];
                    }
                    for x in &mut rot_buf[dim..padded_dim] {
                        *x = 0.0;
                    }
                    rotor.rotate_inplace(&mut rot_buf);

                    let norm2 = norm2_f32(&rot_buf);
                    let sigma = (norm2 / (padded_dim as f32)).sqrt().max(1e-12);
                    let th = LM2_THRESH * sigma;
                    let mut ru = 0.0f32;
                    for d in 0..padded_dim {
                        let x = rot_buf[d];
                        let code = if x < -th {
                            0u8
                        } else if x < 0.0 {
                            1
                        } else if x < th {
                            2
                        } else {
                            3
                        };
                        q_idx[d] = code;
                        ru += x * LM2_LEVELS[code as usize];
                    }
                    let alpha_unb = if ru > 1e-12 { norm2 / ru } else { 0.0 };
                    alphas_f16.push(f32_to_f16(alpha_unb));

                    // Pack into 16-vector FastScan block layout.
                    let blk = vi / FASTSCAN_BLOCK;
                    let lane = vi % FASTSCAN_BLOCK;
                    let blk_base = blk * num_byte_rows_2b * FASTSCAN_BLOCK;
                    for br in 0..num_byte_rows_2b {
                        let d0 = br * 4;
                        let nib_lo = q_idx[d0] | (q_idx[d0 + 1] << 2);
                        let nib_hi = q_idx[d0 + 2] | (q_idx[d0 + 3] << 2);
                        codes_fs[blk_base + br * FASTSCAN_BLOCK + lane] = nib_lo | (nib_hi << 4);
                    }
                }
                (codes_fs, Vec::new(), Vec::new(), 3)
            }
            DenseQuantMode::ExtRaBitQ3 => {
                let mut sign_fs = vec![0u8; n_blocks * bytes_per_plane * FASTSCAN_BLOCK];
                let mut mag_b0 = vec![0u8; count * bytes_per_plane];
                let mut mag_b1 = vec![0u8; count * bytes_per_plane];
                for (vi, &ui) in sorted.iter().enumerate() {
                    let docs = &uniq_docs[ui];
                    doc_ids.push(docs[0]);
                    for &dup_d in &docs[1..] {
                        dup_pairs.push((vi as u32, dup_d));
                    }

                    let v = &unique_vecs[ui * dim..(ui + 1) * dim];
                    for d in 0..dim {
                        rot_buf[d] = v[d] - cent[d];
                    }
                    for x in &mut rot_buf[dim..padded_dim] {
                        *x = 0.0;
                    }
                    rotor.rotate_inplace(&mut rot_buf);

                    let norm2 = norm2_f32(&rot_buf);
                    let sigma = (norm2 / (padded_dim as f32)).sqrt().max(1e-12);
                    let inv = 1.0 / (EXT3_DELTA * sigma);
                    let mut ru = 0.0f32;

                    let blk = vi / FASTSCAN_BLOCK;
                    let lane = vi % FASTSCAN_BLOCK;
                    let blk_base = blk * bytes_per_plane * FASTSCAN_BLOCK;
                    let m_base = vi * bytes_per_plane;

                    for br in 0..bytes_per_plane {
                        let d0 = br * 8;
                        let mut sb = 0u8;
                        let mut b0 = 0u8;
                        let mut b1 = 0u8;
                        for bit in 0..8 {
                            let x = rot_buf[d0 + bit];
                            let pos = x >= 0.0;
                            let m = ((x.abs() * inv).floor() as i32).clamp(0, 3) as u8;
                            let lv = EXT3_LEVELS[m as usize];
                            ru += if pos { x * lv } else { -x * lv };
                            if pos {
                                sb |= 1u8 << bit;
                            }
                            b0 |= (m & 1) << bit;
                            b1 |= ((m >> 1) & 1) << bit;
                        }
                        sign_fs[blk_base + br * FASTSCAN_BLOCK + lane] = sb;
                        mag_b0[m_base + br] = b0;
                        mag_b1[m_base + br] = b1;
                    }

                    let alpha_unb = if ru > 1e-12 { norm2 / ru } else { 0.0 };
                    alphas_f16.push(f32_to_f16(alpha_unb));
                }
                (sign_fs, mag_b0, mag_b1, 6)
            }
        };

        let mut raw = Vec::with_capacity(
            8 + count * 4 + dup_pairs.len() * 4 + codes_fs.len() + mag_b0.len() + mag_b1.len(),
        );
        write_varint_u32(dup_pairs.len() as u32, &mut raw);
        let mut prev_d = 0u32;
        for &d in &doc_ids {
            write_varint_u32(d - prev_d, &mut raw);
            prev_d = d;
        }
        let mut prev_v = 0u32;
        for &(vi, d) in &dup_pairs {
            write_varint_u32(vi - prev_v, &mut raw);
            write_varint_u32(d, &mut raw);
            prev_v = vi;
        }
        for &af in &alphas_f16 {
            raw.extend_from_slice(&af.to_le_bytes());
        }
        raw.extend_from_slice(&codes_fs);
        if !mag_b0.is_empty() {
            raw.extend_from_slice(&mag_b0);
            raw.extend_from_slice(&mag_b1);
        }
        let raw_len = raw.len() as u32;
        let comp = codec::compress(&raw, zlvl)?;
        Ok((count as u32, raw_len, comp))
    };

    #[cfg(feature = "parallel")]
    let comp_clusters: Vec<Result<(u32, u32, Vec<u8>)>> = members_by_cluster
        .par_iter()
        .enumerate()
        .map(encode_cluster)
        .collect();
    #[cfg(not(feature = "parallel"))]
    let comp_clusters: Vec<Result<(u32, u32, Vec<u8>)>> = members_by_cluster
        .iter()
        .enumerate()
        .map(encode_cluster)
        .collect();

    let mut cluster_payloads = Vec::with_capacity(k);
    let mut cluster_metas = Vec::with_capacity(k);
    let mut rel_offset = 0u64;
    for item in comp_clusters {
        let (count, raw_len, comp) = item?;
        let comp_len = comp.len() as u32;
        cluster_metas.push(ClusterMeta {
            offset: rel_offset,
            comp_len,
            raw_len,
            count,
        });
        rel_offset += comp_len as u64;
        cluster_payloads.push(comp);
    }

    let mut hdr_raw = Vec::with_capacity(8 + dim * 4 + k * (4 + dim + 12));
    hdr_raw.extend_from_slice(&opts.rotation_seed.to_le_bytes());
    for &x in &global_mean {
        hdr_raw.extend_from_slice(&x.to_le_bytes());
    }
    for &s in &centroid_scales {
        hdr_raw.extend_from_slice(&s.to_le_bytes());
    }
    hdr_raw.extend(centroids_i8.iter().map(|&v| v as u8));
    for cm in &cluster_metas {
        write_varint_u32(cm.count, &mut hdr_raw);
        write_varint_u32(cm.raw_len, &mut hdr_raw);
        write_varint_u32(cm.comp_len, &mut hdr_raw);
    }
    let hdr_comp = codec::compress(&hdr_raw, 3)?;

    let mode_and_flags = opts.mode as u32;
    let total_payload: usize = cluster_payloads.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(40 + hdr_comp.len() + total_payload);
    out.extend_from_slice(MAGIC_DENSE_IVF);
    out.extend_from_slice(&DENSE_IVF_VERSION.to_le_bytes());
    out.extend_from_slice(&(n_uniq as u32).to_le_bytes());
    out.extend_from_slice(&(n_chunks as u32).to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&(padded_dim as u32).to_le_bytes());
    out.extend_from_slice(&(k as u32).to_le_bytes());
    out.extend_from_slice(&mode_and_flags.to_le_bytes());
    out.extend_from_slice(&(hdr_raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_comp.len() as u32).to_le_bytes());
    debug_assert_eq!(out.len(), 40);
    out.extend_from_slice(&hdr_comp);
    for p in cluster_payloads {
        out.extend_from_slice(&p);
    }
    Ok(out)
}

fn encode_dense_ivf_empty(
    dim: usize,
    padded_dim: usize,
    mode: DenseQuantMode,
    rotation_seed: u64,
) -> Result<Vec<u8>> {
    let mut hdr_raw = Vec::with_capacity(8 + dim * 4);
    hdr_raw.extend_from_slice(&rotation_seed.to_le_bytes());
    for _ in 0..dim {
        hdr_raw.extend_from_slice(&0.0f32.to_le_bytes());
    }
    let hdr_comp = codec::compress(&hdr_raw, 3)?;
    let mut out = Vec::with_capacity(40 + hdr_comp.len());
    out.extend_from_slice(MAGIC_DENSE_IVF);
    out.extend_from_slice(&DENSE_IVF_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    out.extend_from_slice(&(padded_dim as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(mode as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&(hdr_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&hdr_comp);
    Ok(out)
}

pub fn decode_dense_ivf_header(bytes: &[u8]) -> Result<(DenseIvfHeader, usize)> {
    if bytes.len() < 40 {
        return Err(Error::Format("truncated dense ivf header".into()));
    }
    if &bytes[0..4] != MAGIC_DENSE_IVF {
        return Err(Error::Format("bad dense ivf magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver != DENSE_IVF_VERSION {
        return Err(Error::Format(format!("unsupported dense ivf version {ver}")));
    }
    let num_vecs = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let num_chunks = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let dim = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let padded_dim = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let num_clusters = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let mode_u32 = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let mode = DenseQuantMode::from_u8((mode_u32 & 0xff) as u8)?;
    let hdr_raw_len = u32::from_le_bytes(bytes[32..36].try_into().unwrap()) as usize;
    let hdr_comp_len = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize;
    let data_start = 40 + hdr_comp_len;
    if data_start > bytes.len() {
        return Err(Error::Format("truncated dense ivf header payload".into()));
    }
    let hdr_raw = codec::decompress(&bytes[40..data_start], hdr_raw_len)?;
    let mut pos = 0usize;
    if hdr_raw.len() < 8 {
        return Err(Error::Format("truncated dense ivf seed".into()));
    }
    let rotation_seed = u64::from_le_bytes(hdr_raw[pos..pos + 8].try_into().unwrap());
    pos += 8;

    let dim_u = dim as usize;
    let k = num_clusters as usize;
    let need_floats = dim_u * 4 + k * 4;
    if pos + need_floats + k * dim_u > hdr_raw.len() {
        return Err(Error::Format("truncated dense ivf centroids".into()));
    }
    let mut global_mean = Vec::with_capacity(dim_u);
    for _ in 0..dim_u {
        global_mean.push(f32::from_le_bytes(hdr_raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let mut centroid_scales = Vec::with_capacity(k);
    for _ in 0..k {
        centroid_scales.push(f32::from_le_bytes(hdr_raw[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let c_bytes = k * dim_u;
    let centroids_i8: Vec<i8> = hdr_raw[pos..pos + c_bytes].iter().map(|&b| b as i8).collect();
    pos += c_bytes;

    let mut centroids_f32 = vec![0.0f32; k * dim_u];
    for c in 0..k {
        let sc = centroid_scales[c];
        let ci = &centroids_i8[c * dim_u..(c + 1) * dim_u];
        let cf = &mut centroids_f32[c * dim_u..(c + 1) * dim_u];
        for d in 0..dim_u {
            cf[d] = global_mean[d] + (ci[d] as f32) * sc;
        }
    }

    let mut clusters = Vec::with_capacity(k);
    let mut cur_off = data_start as u64;
    for _ in 0..k {
        let count = read_varint_u32_checked(&hdr_raw, &mut pos)?;
        let raw_len = read_varint_u32_checked(&hdr_raw, &mut pos)?;
        let comp_len = read_varint_u32_checked(&hdr_raw, &mut pos)?;
        clusters.push(ClusterMeta {
            offset: cur_off,
            comp_len,
            raw_len,
            count,
        });
        cur_off += comp_len as u64;
    }

    Ok((
        DenseIvfHeader {
            num_vecs,
            num_chunks,
            dim,
            padded_dim,
            num_clusters,
            mode,
            rotation_seed,
            global_mean,
            centroid_scales,
            centroids_i8,
            centroids_f32,
            clusters,
        },
        data_start,
    ))
}

pub fn decode_dense_ivf_cluster(
    comp: &[u8],
    meta: ClusterMeta,
    padded_dim: usize,
) -> Result<DenseIvfCluster> {
    decode_dense_ivf_cluster_with_mode(comp, meta, padded_dim, DenseQuantMode::RaBitQ2Lm)
}

pub fn decode_dense_ivf_cluster_with_mode(
    comp: &[u8],
    meta: ClusterMeta,
    padded_dim: usize,
    mode: DenseQuantMode,
) -> Result<DenseIvfCluster> {
    let count = meta.count as usize;
    if count == 0 {
        return Ok(DenseIvfCluster {
            doc_ids: Vec::new(),
            dup_pairs: Vec::new(),
            alphas_f16: Vec::new(),
            alphas_f32: Vec::new(),
            codes_fs: Vec::new(),
            mag_b0: Vec::new(),
            mag_b1: Vec::new(),
        });
    }
    let raw = codec::decompress(comp, meta.raw_len as usize)?;
    let mut pos = 0usize;
    let num_dups = read_varint_u32_checked(&raw, &mut pos)? as usize;

    let mut doc_ids = Vec::with_capacity(count);
    let mut prev_d = 0u32;
    for _ in 0..count {
        let delta = read_varint_u32_checked(&raw, &mut pos)?;
        let d = prev_d.checked_add(delta).ok_or_else(|| Error::Format("doc_id overflow".into()))?;
        prev_d = d;
        doc_ids.push(d);
    }

    let mut dup_pairs = Vec::with_capacity(num_dups);
    let mut prev_v = 0u32;
    for _ in 0..num_dups {
        let vdelta = read_varint_u32_checked(&raw, &mut pos)?;
        let vi = prev_v.checked_add(vdelta).ok_or_else(|| Error::Format("dup vec_idx overflow".into()))?;
        prev_v = vi;
        let d = read_varint_u32_checked(&raw, &mut pos)?;
        if vi as usize >= count {
            return Err(Error::Format("dup vec_idx out of bounds".into()));
        }
        dup_pairs.push((vi, d));
    }

    let alpha_bytes = count * 2;
    let n_blocks = count.div_ceil(FASTSCAN_BLOCK);
    let (fs_bytes, plane_bytes) = match mode {
        DenseQuantMode::RaBitQ2Lm => (n_blocks * (padded_dim / 4) * FASTSCAN_BLOCK, 0usize),
        DenseQuantMode::ExtRaBitQ3 => (
            n_blocks * (padded_dim / 8) * FASTSCAN_BLOCK,
            count * (padded_dim / 8),
        ),
    };
    if pos + alpha_bytes + fs_bytes + plane_bytes * 2 > raw.len() {
        return Err(Error::Format("truncated dense ivf cluster payload".into()));
    }
    let mut alphas_f16 = Vec::with_capacity(count);
    let mut alphas_f32 = Vec::with_capacity(count);
    for _ in 0..count {
        let h = u16::from_le_bytes(raw[pos..pos + 2].try_into().unwrap());
        alphas_f16.push(h);
        alphas_f32.push(f16_to_f32(h));
        pos += 2;
    }
    let codes_fs = raw[pos..pos + fs_bytes].to_vec();
    pos += fs_bytes;
    let (mag_b0, mag_b1) = if plane_bytes > 0 {
        let m0 = raw[pos..pos + plane_bytes].to_vec();
        pos += plane_bytes;
        let m1 = raw[pos..pos + plane_bytes].to_vec();
        (m0, m1)
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(DenseIvfCluster {
        doc_ids,
        dup_pairs,
        alphas_f16,
        alphas_f32,
        codes_fs,
        mag_b0,
        mag_b1,
    })
}

pub fn decode_dense_ivf_full(bytes: &[u8]) -> Result<DenseIvfIndex> {
    let (header, _) = decode_dense_ivf_header(bytes)?;
    let padded_dim = header.padded_dim as usize;
    let mode = header.mode;
    let decode_one = |&cm: &ClusterMeta| -> Result<DenseIvfCluster> {
        let s = cm.offset as usize;
        let e = s + cm.comp_len as usize;
        if e > bytes.len() {
            return Err(Error::Format("dense ivf cluster out of bounds".into()));
        }
        decode_dense_ivf_cluster_with_mode(&bytes[s..e], cm, padded_dim, mode)
    };
    #[cfg(feature = "parallel")]
    let res: Vec<Result<DenseIvfCluster>> = header.clusters.par_iter().map(decode_one).collect();
    #[cfg(not(feature = "parallel"))]
    let res: Vec<Result<DenseIvfCluster>> = header.clusters.iter().map(decode_one).collect();
    let mut clusters = Vec::with_capacity(res.len());
    for c in res {
        clusters.push(c?);
    }
    let rotor = FwhtRotor::new(header.rotation_seed, padded_dim);
    Ok(DenseIvfIndex {
        header,
        rotor,
        clusters,
    })
}

/// Select the top `nprobe` clusters for `qvec`, returning `(cluster_idx, centroid_dot_q)`.
pub fn select_dense_probe_clusters(
    header: &DenseIvfHeader,
    qvec: &[f32],
    nprobe: usize,
) -> Result<Vec<(usize, f32)>> {
    let dim = header.dim as usize;
    if qvec.len() != dim {
        return Err(Error::Format(format!(
            "query vec dim ({}) != dense ivf dim ({dim})",
            qvec.len()
        )));
    }
    let k = header.num_clusters as usize;
    if k == 0 {
        return Ok(Vec::new());
    }
    let np = nprobe.clamp(1, k);
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(k);
    for c in 0..k {
        let cv = &header.centroids_f32[c * dim..(c + 1) * dim];
        scored.push((c, dot_f32(qvec, cv)));
    }
    let cmp = |a: &(usize, f32), b: &(usize, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if scored.len() > np {
        scored.select_nth_unstable_by(np, cmp);
        scored.truncate(np);
    }
    scored.sort_unstable_by(cmp);
    Ok(scored)
}

#[inline]
fn build_pair_luts(q_rot: &[f32]) -> (Vec<[f32; 16]>, Vec<[u8; 16]>, f32, f32) {
    let num_pairs = q_rot.len() / 2;
    let mut lut_f32 = Vec::with_capacity(num_pairs);
    let mut min_sum = 0.0f32;
    let mut max_span = 0.0f32;
    let mut mins = Vec::with_capacity(num_pairs);

    for p in 0..num_pairs {
        let q0 = q_rot[2 * p];
        let q1 = q_rot[2 * p + 1];
        let mut row = [0.0f32; 16];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for c in 0..16usize {
            let v = q0 * LM2_LEVELS[c & 3] + q1 * LM2_LEVELS[c >> 2];
            row[c] = v;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        lut_f32.push(row);
        mins.push(mn);
        min_sum += mn;
        let span = mx - mn;
        if span > max_span {
            max_span = span;
        }
    }

    let step = if max_span > 1e-12 {
        max_span / 255.0
    } else {
        1.0
    };
    let inv_step = if max_span > 1e-12 {
        255.0 / max_span
    } else {
        0.0
    };
    let mut lut_u8 = Vec::with_capacity(num_pairs);
    for p in 0..num_pairs {
        let mn = mins[p];
        let row_f = &lut_f32[p];
        let mut row_u = [0u8; 16];
        for c in 0..16 {
            row_u[c] = ((row_f[c] - mn) * inv_step).round().clamp(0.0, 255.0) as u8;
        }
        lut_u8.push(row_u);
    }
    (lut_f32, lut_u8, min_sum, step)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fastscan_block16_neon(
    blk_codes: &[u8],
    lut_u8: &[[u8; 16]],
    out: &mut [u32; FASTSCAN_BLOCK],
) {
    use core::arch::aarch64::*;
    let num_byte_rows = lut_u8.len() / 2;
    let mask_lo = vdupq_n_u8(0x0f);
    let mut sum0 = vdupq_n_u32(0);
    let mut sum1 = vdupq_n_u32(0);
    let mut sum2 = vdupq_n_u32(0);
    let mut sum3 = vdupq_n_u32(0);

    let mut br = 0usize;
    while br < num_byte_rows {
        // Flush every 64 byte-rows (= 128 pairs): max 128 * 255 = 32,640 < u16::MAX.
        let end = (br + 64).min(num_byte_rows);
        let mut acc_lo = vdupq_n_u16(0);
        let mut acc_hi = vdupq_n_u16(0);
        let ptr = blk_codes.as_ptr();
        for r in br..end {
            let packed = vld1q_u8(ptr.add(r * 16));
            let nib_lo = vandq_u8(packed, mask_lo);
            let nib_hi = vshrq_n_u8::<4>(packed);
            let tbl_lo = vld1q_u8(lut_u8[2 * r].as_ptr());
            let tbl_hi = vld1q_u8(lut_u8[2 * r + 1].as_ptr());
            let v0 = vqtbl1q_u8(tbl_lo, nib_lo);
            let v1 = vqtbl1q_u8(tbl_hi, nib_hi);
            acc_lo = vaddw_u8(acc_lo, vget_low_u8(v0));
            acc_hi = vaddw_high_u8(acc_hi, v0);
            acc_lo = vaddw_u8(acc_lo, vget_low_u8(v1));
            acc_hi = vaddw_high_u8(acc_hi, v1);
        }
        sum0 = vaddw_u16(sum0, vget_low_u16(acc_lo));
        sum1 = vaddw_high_u16(sum1, acc_lo);
        sum2 = vaddw_u16(sum2, vget_low_u16(acc_hi));
        sum3 = vaddw_high_u16(sum3, acc_hi);
        br = end;
    }

    vst1q_u32(out.as_mut_ptr(), sum0);
    vst1q_u32(out.as_mut_ptr().add(4), sum1);
    vst1q_u32(out.as_mut_ptr().add(8), sum2);
    vst1q_u32(out.as_mut_ptr().add(12), sum3);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn fastscan_block16_scalar(
    blk_codes: &[u8],
    lut_u8: &[[u8; 16]],
    out: &mut [u32; FASTSCAN_BLOCK],
) {
    *out = [0u32; FASTSCAN_BLOCK];
    let num_byte_rows = lut_u8.len() / 2;
    for r in 0..num_byte_rows {
        let base = r * FASTSCAN_BLOCK;
        let t0 = &lut_u8[2 * r];
        let t1 = &lut_u8[2 * r + 1];
        for lane in 0..FASTSCAN_BLOCK {
            let b = blk_codes[base + lane];
            out[lane] += (t0[(b & 0x0f) as usize] as u32) + (t1[(b >> 4) as usize] as u32);
        }
    }
}

#[inline]
fn build_sign_quad_luts_into(q_rot: &[f32], lut_u8: &mut [[u8; 16]]) -> (f32, f32) {
    let num_quads = q_rot.len() / 4;
    let mut min_sum = 0.0f32;
    let mut max_span = 0.0f32;
    for g in 0..num_quads {
        let b = g * 4;
        let span_half = q_rot[b].abs() + q_rot[b + 1].abs() + q_rot[b + 2].abs() + q_rot[b + 3].abs();
        min_sum -= span_half;
        let span = span_half * 2.0;
        if span > max_span {
            max_span = span;
        }
    }
    let step = if max_span > 1e-12 {
        max_span / 255.0
    } else {
        1.0
    };
    let inv_step = if max_span > 1e-12 {
        255.0 / max_span
    } else {
        0.0
    };
    for g in 0..num_quads {
        let b = g * 4;
        let q0 = q_rot[b];
        let q1 = q_rot[b + 1];
        let q2 = q_rot[b + 2];
        let q3 = q_rot[b + 3];
        let mn = -(q0.abs() + q1.abs() + q2.abs() + q3.abs());
        let row = &mut lut_u8[g];
        for c in 0..16usize {
            let v = (if (c & 1) != 0 { q0 } else { -q0 })
                + (if (c & 2) != 0 { q1 } else { -q1 })
                + (if (c & 4) != 0 { q2 } else { -q2 })
                + (if (c & 8) != 0 { q3 } else { -q3 });
            row[c] = ((v - mn) * inv_step).round().clamp(0.0, 255.0) as u8;
        }
    }
    (min_sum, step)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fastscan_1bit_2blocks_neon(
    blk0: &[u8],
    blk1: &[u8],
    lut_u8: &[[u8; 16]],
    out0: &mut [u32; FASTSCAN_BLOCK],
    out1: &mut [u32; FASTSCAN_BLOCK],
) {
    use core::arch::aarch64::*;
    let num_byte_rows = lut_u8.len() / 2;
    let mask_lo = vdupq_n_u8(0x0f);
    let mut sum00 = vdupq_n_u32(0);
    let mut sum01 = vdupq_n_u32(0);
    let mut sum02 = vdupq_n_u32(0);
    let mut sum03 = vdupq_n_u32(0);
    let mut sum10 = vdupq_n_u32(0);
    let mut sum11 = vdupq_n_u32(0);
    let mut sum12 = vdupq_n_u32(0);
    let mut sum13 = vdupq_n_u32(0);

    let p0 = blk0.as_ptr();
    let p1 = blk1.as_ptr();
    let mut br = 0usize;
    while br < num_byte_rows {
        // Chunk at 128 byte-rows (= 256 nibbles): max 256 * 255 = 65,280 <= u16::MAX.
        // For dim == 768, num_byte_rows == 96, so this executes in a single un-flushed pass!
        let end = (br + 128).min(num_byte_rows);
        let mut a0_lo = vdupq_n_u16(0);
        let mut a0_hi = vdupq_n_u16(0);
        let mut a1_lo = vdupq_n_u16(0);
        let mut a1_hi = vdupq_n_u16(0);
        for r in br..end {
            let tbl_lo = vld1q_u8(lut_u8[2 * r].as_ptr());
            let tbl_hi = vld1q_u8(lut_u8[2 * r + 1].as_ptr());

            let pk0 = vld1q_u8(p0.add(r * 16));
            let v00 = vqtbl1q_u8(tbl_lo, vandq_u8(pk0, mask_lo));
            let v01 = vqtbl1q_u8(tbl_hi, vshrq_n_u8::<4>(pk0));
            a0_lo = vaddw_u8(a0_lo, vget_low_u8(v00));
            a0_hi = vaddw_high_u8(a0_hi, v00);
            a0_lo = vaddw_u8(a0_lo, vget_low_u8(v01));
            a0_hi = vaddw_high_u8(a0_hi, v01);

            let pk1 = vld1q_u8(p1.add(r * 16));
            let v10 = vqtbl1q_u8(tbl_lo, vandq_u8(pk1, mask_lo));
            let v11 = vqtbl1q_u8(tbl_hi, vshrq_n_u8::<4>(pk1));
            a1_lo = vaddw_u8(a1_lo, vget_low_u8(v10));
            a1_hi = vaddw_high_u8(a1_hi, v10);
            a1_lo = vaddw_u8(a1_lo, vget_low_u8(v11));
            a1_hi = vaddw_high_u8(a1_hi, v11);
        }
        sum00 = vaddw_u16(sum00, vget_low_u16(a0_lo));
        sum01 = vaddw_high_u16(sum01, a0_lo);
        sum02 = vaddw_u16(sum02, vget_low_u16(a0_hi));
        sum03 = vaddw_high_u16(sum03, a0_hi);
        sum10 = vaddw_u16(sum10, vget_low_u16(a1_lo));
        sum11 = vaddw_high_u16(sum11, a1_lo);
        sum12 = vaddw_u16(sum12, vget_low_u16(a1_hi));
        sum13 = vaddw_high_u16(sum13, a1_hi);
        br = end;
    }

    vst1q_u32(out0.as_mut_ptr(), sum00);
    vst1q_u32(out0.as_mut_ptr().add(4), sum01);
    vst1q_u32(out0.as_mut_ptr().add(8), sum02);
    vst1q_u32(out0.as_mut_ptr().add(12), sum03);
    vst1q_u32(out1.as_mut_ptr(), sum10);
    vst1q_u32(out1.as_mut_ptr().add(4), sum11);
    vst1q_u32(out1.as_mut_ptr().add(8), sum12);
    vst1q_u32(out1.as_mut_ptr().add(12), sum13);
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn fastscan_1bit_block16_neon(
    blk_codes: &[u8],
    lut_u8: &[[u8; 16]],
    out: &mut [u32; FASTSCAN_BLOCK],
) {
    use core::arch::aarch64::*;
    let num_byte_rows = lut_u8.len() / 2;
    let mask_lo = vdupq_n_u8(0x0f);
    let mut sum0 = vdupq_n_u32(0);
    let mut sum1 = vdupq_n_u32(0);
    let mut sum2 = vdupq_n_u32(0);
    let mut sum3 = vdupq_n_u32(0);

    let ptr = blk_codes.as_ptr();
    let mut br = 0usize;
    while br < num_byte_rows {
        let end = (br + 128).min(num_byte_rows);
        let mut acc_lo = vdupq_n_u16(0);
        let mut acc_hi = vdupq_n_u16(0);
        for r in br..end {
            let packed = vld1q_u8(ptr.add(r * 16));
            let tbl_lo = vld1q_u8(lut_u8[2 * r].as_ptr());
            let tbl_hi = vld1q_u8(lut_u8[2 * r + 1].as_ptr());
            let v0 = vqtbl1q_u8(tbl_lo, vandq_u8(packed, mask_lo));
            let v1 = vqtbl1q_u8(tbl_hi, vshrq_n_u8::<4>(packed));
            acc_lo = vaddw_u8(acc_lo, vget_low_u8(v0));
            acc_hi = vaddw_high_u8(acc_hi, v0);
            acc_lo = vaddw_u8(acc_lo, vget_low_u8(v1));
            acc_hi = vaddw_high_u8(acc_hi, v1);
        }
        sum0 = vaddw_u16(sum0, vget_low_u16(acc_lo));
        sum1 = vaddw_high_u16(sum1, acc_lo);
        sum2 = vaddw_u16(sum2, vget_low_u16(acc_hi));
        sum3 = vaddw_high_u16(sum3, acc_hi);
        br = end;
    }

    vst1q_u32(out.as_mut_ptr(), sum0);
    vst1q_u32(out.as_mut_ptr().add(4), sum1);
    vst1q_u32(out.as_mut_ptr().add(8), sum2);
    vst1q_u32(out.as_mut_ptr().add(12), sum3);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn fastscan_1bit_block16_scalar(
    blk_codes: &[u8],
    lut_u8: &[[u8; 16]],
    out: &mut [u32; FASTSCAN_BLOCK],
) {
    fastscan_block16_scalar(blk_codes, lut_u8, out);
}

#[inline]
fn rescore_exact_f32(
    cl: &DenseIvfCluster,
    vi: usize,
    cq: f32,
    lut_f32: &[[f32; 16]],
) -> f32 {
    let num_byte_rows = lut_f32.len() / 2;
    let blk = vi / FASTSCAN_BLOCK;
    let lane = vi % FASTSCAN_BLOCK;
    let blk_base = blk * num_byte_rows * FASTSCAN_BLOCK;
    let mut s = 0.0f32;
    for r in 0..num_byte_rows {
        let b = cl.codes_fs[blk_base + r * FASTSCAN_BLOCK + lane];
        s += lut_f32[2 * r][(b & 0x0f) as usize] + lut_f32[2 * r + 1][(b >> 4) as usize];
    }
    cq + cl.alphas_f32[vi] * s
}

#[inline]
fn rescore_ext3_f32(
    cl: &DenseIvfCluster,
    vi: usize,
    cq: f32,
    q_rot: &[f32],
) -> f32 {
    let bpp = q_rot.len() / 8;
    let blk = vi / FASTSCAN_BLOCK;
    let lane = vi % FASTSCAN_BLOCK;
    let blk_base = blk * bpp * FASTSCAN_BLOCK;
    let m_base = vi * bpp;
    let mut s = 0.0f32;
    for br in 0..bpp {
        let sb = cl.codes_fs[blk_base + br * FASTSCAN_BLOCK + lane];
        let b0 = cl.mag_b0[m_base + br];
        let b1 = cl.mag_b1[m_base + br];
        let d0 = br * 8;
        let qr = &q_rot[d0..d0 + 8];
        for bit in 0..8 {
            let m = (((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1)) as usize;
            let lv = EXT3_LEVELS[m];
            let qv = qr[bit] * lv;
            s += if ((sb >> bit) & 1) != 0 { qv } else { -qv };
        }
    }
    cq + cl.alphas_f32[vi] * s
}

/// Two-stage search over pre-selected dense IVF clusters:
/// - `ExtRaBitQ3` (default): 2-block-unrolled ARM NEON 1-bit FastScan (96 byte-rows, zero inner
///   u16->u32 widening for dim==768) -> top-M exact 3-bit `f32` rescore.
/// - `RaBitQ2Lm` (legacy): ARM NEON 2-bit FastScan (192 byte-rows) -> top-M exact `f32` LUT rescore.
pub fn search_dense_ivf_clusters(
    header: &DenseIvfHeader,
    rotor: &FwhtRotor,
    num_docs: usize,
    clusters: &[(usize, f32, &DenseIvfCluster)],
    qvec: &[f32],
    k: usize,
    fastscan_top_m: usize,
) -> Result<Vec<(u32, f32)>> {
    let dim = header.dim as usize;
    let padded_dim = header.padded_dim as usize;
    if qvec.len() != dim {
        return Err(Error::Format(format!(
            "query vec dim ({}) != dense ivf dim ({dim})",
            qvec.len()
        )));
    }
    if k == 0 || num_docs == 0 || clusters.is_empty() {
        return Ok(Vec::new());
    }

    let top_m = fastscan_top_m.max(k * 16).max(64);
    let compact_limit = (top_m * 4).max(512);
    let cmp_c = |a: &(u32, u32, f32), b: &(u32, u32, f32)| -> Ordering {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    };

    let mut q_rot_stack = [0.0f32; 768];
    let mut q_rot_heap: Vec<f32>;
    let q_rot: &mut [f32] = if padded_dim == 768 {
        q_rot_stack[..dim].copy_from_slice(qvec);
        &mut q_rot_stack[..]
    } else {
        q_rot_heap = vec![0.0f32; padded_dim];
        q_rot_heap[..dim].copy_from_slice(qvec);
        &mut q_rot_heap[..]
    };
    rotor.rotate_inplace(q_rot);

    let mut cands: Vec<(u32, u32, f32)> = Vec::with_capacity(compact_limit);
    let mut min_thresh = f32::NEG_INFINITY;
    let mut lut_f32_opt: Option<Vec<[f32; 16]>> = None;

    match header.mode {
        DenseQuantMode::ExtRaBitQ3 => {
            let num_quads = padded_dim / 4;
            let mut lut_stack = [[0u8; 16]; 192];
            let mut lut_heap: Vec<[u8; 16]>;
            let lut_u8: &mut [[u8; 16]] = if num_quads == 192 {
                &mut lut_stack[..]
            } else {
                lut_heap = vec![[0u8; 16]; num_quads];
                &mut lut_heap[..]
            };
            let (min_sum, step) = build_sign_quad_luts_into(q_rot, lut_u8);
            let num_byte_rows = padded_dim / 8;
            let blk_stride = num_byte_rows * FASTSCAN_BLOCK;
            let mut sums0 = [0u32; FASTSCAN_BLOCK];
            let mut sums1 = [0u32; FASTSCAN_BLOCK];

            for (pi, &(_ci, cq, cl)) in clusters.iter().enumerate() {
                let count = cl.doc_ids.len();
                if count == 0 {
                    continue;
                }
                let n_blocks = count.div_ceil(FASTSCAN_BLOCK);
                let mut blk = 0usize;
                while blk + 1 < n_blocks {
                    let b0 = &cl.codes_fs[blk * blk_stride..(blk + 1) * blk_stride];
                    let b1 = &cl.codes_fs[(blk + 1) * blk_stride..(blk + 2) * blk_stride];
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        fastscan_1bit_2blocks_neon(b0, b1, lut_u8, &mut sums0, &mut sums1);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        fastscan_1bit_block16_scalar(b0, lut_u8, &mut sums0);
                        fastscan_1bit_block16_scalar(b1, lut_u8, &mut sums1);
                    }
                    let base0 = blk * FASTSCAN_BLOCK;
                    for lane in 0..FASTSCAN_BLOCK {
                        let vi = base0 + lane;
                        let approx = cq + cl.alphas_f32[vi] * (min_sum + step * (sums0[lane] as f32));
                        if approx < min_thresh {
                            continue;
                        }
                        cands.push((pi as u32, vi as u32, approx));
                        if cands.len() == compact_limit {
                            cands.select_nth_unstable_by(top_m, cmp_c);
                            cands.truncate(top_m);
                            min_thresh = cands.iter().map(|x| x.2).fold(f32::INFINITY, f32::min);
                        }
                    }
                    let base1 = (blk + 1) * FASTSCAN_BLOCK;
                    let valid1 = (count - base1).min(FASTSCAN_BLOCK);
                    for lane in 0..valid1 {
                        let vi = base1 + lane;
                        let approx = cq + cl.alphas_f32[vi] * (min_sum + step * (sums1[lane] as f32));
                        if approx < min_thresh {
                            continue;
                        }
                        cands.push((pi as u32, vi as u32, approx));
                        if cands.len() == compact_limit {
                            cands.select_nth_unstable_by(top_m, cmp_c);
                            cands.truncate(top_m);
                            min_thresh = cands.iter().map(|x| x.2).fold(f32::INFINITY, f32::min);
                        }
                    }
                    blk += 2;
                }
                if blk < n_blocks {
                    let b0 = &cl.codes_fs[blk * blk_stride..(blk + 1) * blk_stride];
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        fastscan_1bit_block16_neon(b0, lut_u8, &mut sums0);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        fastscan_1bit_block16_scalar(b0, lut_u8, &mut sums0);
                    }
                    let base0 = blk * FASTSCAN_BLOCK;
                    let valid = (count - base0).min(FASTSCAN_BLOCK);
                    for lane in 0..valid {
                        let vi = base0 + lane;
                        let approx = cq + cl.alphas_f32[vi] * (min_sum + step * (sums0[lane] as f32));
                        if approx < min_thresh {
                            continue;
                        }
                        cands.push((pi as u32, vi as u32, approx));
                        if cands.len() == compact_limit {
                            cands.select_nth_unstable_by(top_m, cmp_c);
                            cands.truncate(top_m);
                            min_thresh = cands.iter().map(|x| x.2).fold(f32::INFINITY, f32::min);
                        }
                    }
                }
            }
        }
        DenseQuantMode::RaBitQ2Lm => {
            let (lut_f32, lut_u8, min_sum, step) = build_pair_luts(q_rot);
            let num_byte_rows = padded_dim / 4;
            let blk_stride = num_byte_rows * FASTSCAN_BLOCK;
            let mut sums = [0u32; FASTSCAN_BLOCK];

            for (pi, &(_ci, cq, cl)) in clusters.iter().enumerate() {
                let count = cl.doc_ids.len();
                if count == 0 {
                    continue;
                }
                let n_blocks = count.div_ceil(FASTSCAN_BLOCK);
                for blk in 0..n_blocks {
                    let blk_codes = &cl.codes_fs[blk * blk_stride..(blk + 1) * blk_stride];
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        fastscan_block16_neon(blk_codes, &lut_u8, &mut sums);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        fastscan_block16_scalar(blk_codes, &lut_u8, &mut sums);
                    }
                    let base_vi = blk * FASTSCAN_BLOCK;
                    let valid = (count - base_vi).min(FASTSCAN_BLOCK);
                    for lane in 0..valid {
                        let vi = base_vi + lane;
                        let approx = cq + cl.alphas_f32[vi] * (min_sum + step * (sums[lane] as f32));
                        if approx < min_thresh {
                            continue;
                        }
                        cands.push((pi as u32, vi as u32, approx));
                        if cands.len() == compact_limit {
                            cands.select_nth_unstable_by(top_m, cmp_c);
                            cands.truncate(top_m);
                            min_thresh = cands.iter().map(|x| x.2).fold(f32::INFINITY, f32::min);
                        }
                    }
                }
            }
            lut_f32_opt = Some(lut_f32);
        }
    }

    if cands.is_empty() {
        return Ok(Vec::new());
    }
    if cands.len() > top_m {
        cands.select_nth_unstable_by(top_m, cmp_c);
        cands.truncate(top_m);
    }

    // Build dup lookup per probed cluster only if needed (usually ~10% of vectors).
    let mut dup_maps: Vec<Option<HashMap<u32, Vec<u32>>>> = vec![None; clusters.len()];
    let mut doc_best: HashMap<u32, f32> = HashMap::with_capacity(top_m);

    for &(pi_u32, vi_u32, _) in &cands {
        let pi = pi_u32 as usize;
        let vi = vi_u32 as usize;
        let (_, cq, cl) = clusters[pi];
        let exact_s = match header.mode {
            DenseQuantMode::ExtRaBitQ3 => rescore_ext3_f32(cl, vi, cq, q_rot),
            DenseQuantMode::RaBitQ2Lm => rescore_exact_f32(cl, vi, cq, lut_f32_opt.as_ref().unwrap()),
        };
        let d0 = cl.doc_ids[vi];
        if (d0 as usize) < num_docs {
            doc_best
                .entry(d0)
                .and_modify(|cur| {
                    if exact_s > *cur {
                        *cur = exact_s;
                    }
                })
                .or_insert(exact_s);
        }
        if !cl.dup_pairs.is_empty() {
            let dm = dup_maps[pi].get_or_insert_with(|| {
                let mut m: HashMap<u32, Vec<u32>> = HashMap::new();
                for &(dvi, dd) in &cl.dup_pairs {
                    m.entry(dvi).or_default().push(dd);
                }
                m
            });
            if let Some(extra_docs) = dm.get(&vi_u32) {
                for &dd in extra_docs {
                    if (dd as usize) < num_docs {
                        doc_best
                            .entry(dd)
                            .and_modify(|cur| {
                                if exact_s > *cur {
                                    *cur = exact_s;
                                }
                            })
                            .or_insert(exact_s);
                    }
                }
            }
        }
    }

    let mut ranked: Vec<(u32, f32)> = doc_best.into_iter().collect();
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    if ranked.len() > k {
        ranked.select_nth_unstable_by(k, cmp);
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(cmp);
    Ok(ranked)
}

/// Full warm search convenience wrapper over a decoded [`DenseIvfIndex`].
pub fn search_dense_ivf(
    idx: &DenseIvfIndex,
    num_docs: usize,
    qvec: &[f32],
    k: usize,
    nprobe: Option<usize>,
    fastscan_top_m: usize,
) -> Result<Vec<(u32, f32)>> {
    let np = nprobe
        .unwrap_or_else(|| choose_dense_nprobe(idx.header.num_clusters as usize))
        .clamp(1, (idx.header.num_clusters as usize).max(1));
    let probes = select_dense_probe_clusters(&idx.header, qvec, np)?;
    let refs: Vec<(usize, f32, &DenseIvfCluster)> = probes
        .iter()
        .map(|&(ci, cq)| (ci, cq, &idx.clusters[ci]))
        .collect();
    search_dense_ivf_clusters(
        &idx.header,
        &idx.rotor,
        num_docs,
        &refs,
        qvec,
        k,
        fastscan_top_m,
    )
}

#[cfg(test)]
mod dense_tests {
    use super::*;

    fn rand_unit_vec(st: &mut u64, dim: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(dim);
        let mut n2 = 0.0f32;
        for _ in 0..dim {
            let x = (((splitmix64(st) as f64) / (u64::MAX as f64)) * 2.0 - 1.0) as f32;
            v.push(x);
            n2 += x * x;
        }
        let inv = 1.0 / n2.sqrt().max(1e-12);
        for x in &mut v {
            *x *= inv;
        }
        v
    }

    #[test]
    fn fwht_rotation_is_exact_isometry() {
        let mut st = 0xABCD_EF01_2345_6789u64;
        for dim in [64usize, 128, 256, 768] {
            let rotor = FwhtRotor::new(DEFAULT_DENSE_ROTATION_SEED, dim);
            let x = rand_unit_vec(&mut st, dim);
            let y = rand_unit_vec(&mut st, dim);
            let orig_dot = dot_f32(&x, &y);
            let mut rx = x.clone();
            let mut ry = y.clone();
            rotor.rotate_inplace(&mut rx);
            rotor.rotate_inplace(&mut ry);
            let nx = norm2_f32(&rx).sqrt();
            let rdot = dot_f32(&rx, &ry);
            assert!((nx - 1.0).abs() < 1e-4, "dim={dim} norm={nx}");
            assert!((rdot - orig_dot).abs() < 1e-4, "dim={dim} rdot={rdot} orig={orig_dot}");
        }
    }

    #[test]
    fn dense_ivf_roundtrip_dedup_and_high_recall() {
        let dim = 768usize;
        let mut st = 0x1357_9BDF_2468_ACE0u64;
        // Build anisotropic clustered vectors (mirroring Nomic embeddings).
        let mean = rand_unit_vec(&mut st, dim);
        let n_topics = 12usize;
        let topics: Vec<Vec<f32>> = (0..n_topics).map(|_| rand_unit_vec(&mut st, dim)).collect();
        let n_uniq = 240usize;
        let mut uvecs = Vec::with_capacity(n_uniq * dim);
        for i in 0..n_uniq {
            let t = &topics[i % n_topics];
            let noise = rand_unit_vec(&mut st, dim);
            let mut v = vec![0.0f32; dim];
            let mut n2 = 0.0f32;
            for d in 0..dim {
                let val = 0.8 * mean[d] + 0.45 * t[d] + 0.25 * noise[d];
                v[d] = val;
                n2 += val * val;
            }
            let inv = 1.0 / n2.sqrt();
            for x in &mut v {
                *x *= inv;
            }
            uvecs.extend_from_slice(&v);
        }
        // Add duplicate chunk mappings so doc 300 shares vector 5 with doc 5.
        let mut chunk_docs: Vec<u32> = (0..n_uniq as u32).collect();
        let mut chunk_uids: Vec<u32> = (0..n_uniq as u32).collect();
        chunk_docs.push(300);
        chunk_uids.push(5);
        let num_docs = 301usize;

        let opts = DenseIvfBuildOptions {
            num_clusters: Some(8),
            kmeans_iters: 10,
            ..Default::default()
        };
        let blob1 = build_dense_ivf_deduped(dim, &uvecs, &chunk_docs, &chunk_uids, &opts).unwrap();
        let blob2 = build_dense_ivf_deduped(dim, &uvecs, &chunk_docs, &chunk_uids, &opts).unwrap();
        assert_eq!(blob1, blob2, "TSDQ build must be deterministic");

        let idx = decode_dense_ivf_full(&blob1).unwrap();
        assert_eq!(idx.header.num_vecs as usize, n_uniq);
        assert_eq!(idx.header.num_chunks as usize, n_uniq + 1);

        // Query with vector 5: both doc 5 and duplicate doc 300 must tie at top.
        let q5 = &uvecs[5 * dim..6 * dim];
        let hits = search_dense_ivf(&idx, num_docs, q5, 5, Some(8), 256).unwrap();
        assert_eq!(hits[0].0, 5);
        assert_eq!(hits[1].0, 300);
        assert!((hits[0].1 - hits[1].1).abs() < 1e-6);

        // Verify >= 98% top-10 self-retrieval across all 240 vectors (actually ~100%).
        let mut top1_ok = 0usize;
        for i in 0..n_uniq {
            let qi = &uvecs[i * dim..(i + 1) * dim];
            let h = search_dense_ivf(&idx, num_docs, qi, 10, Some(8), 256).unwrap();
            if h.iter().any(|&(d, _)| d == i as u32) {
                top1_ok += 1;
            }
        }
        assert!(top1_ok >= 238, "expected >=238/240 hits, got {top1_ok}");
    }

    #[test]
    fn dense_ivf_rabitq2_backward_compat() {
        let dim = 768usize;
        let mut st = 0x2468_ACE0_1357_9BDFu64;
        let n_uniq = 160usize;
        let mut uvecs = Vec::with_capacity(n_uniq * dim);
        for _ in 0..n_uniq {
            uvecs.extend_from_slice(&rand_unit_vec(&mut st, dim));
        }
        let docs: Vec<u32> = (0..n_uniq as u32).collect();
        let uids: Vec<u32> = (0..n_uniq as u32).collect();
        let opts = DenseIvfBuildOptions {
            num_clusters: Some(8),
            kmeans_iters: 8,
            mode: DenseQuantMode::RaBitQ2Lm,
            ..Default::default()
        };
        let blob = build_dense_ivf_deduped(dim, &uvecs, &docs, &uids, &opts).unwrap();
        let idx = decode_dense_ivf_full(&blob).unwrap();
        assert_eq!(idx.header.mode, DenseQuantMode::RaBitQ2Lm);
        let q = &uvecs[12 * dim..13 * dim];
        let hits = search_dense_ivf(&idx, n_uniq, q, 5, Some(8), 256).unwrap();
        assert_eq!(hits[0].0, 12);
    }

    #[test]
    fn dense_ivf_neon_scalar_parity() {
        let mut st = 0x5555_AAAA_1111_EEEEu64;
        let padded_dim = 768usize;
        let num_byte_rows = padded_dim / 4;
        let mut blk = vec![0u8; num_byte_rows * FASTSCAN_BLOCK];
        for b in &mut blk {
            *b = splitmix64(&mut st) as u8;
        }
        let q = rand_unit_vec(&mut st, padded_dim);
        let (_, lut_u8, _, _) = build_pair_luts(&q);
        let mut scalar_out = [0u32; FASTSCAN_BLOCK];
        fastscan_block16_scalar(&blk, &lut_u8, &mut scalar_out);
        #[cfg(target_arch = "aarch64")]
        {
            let mut neon_out = [0u32; FASTSCAN_BLOCK];
            unsafe {
                fastscan_block16_neon(&blk, &lut_u8, &mut neon_out);
            }
            assert_eq!(neon_out, scalar_out, "NEON and scalar FastScan must be bit-identical");
        }
    }

    #[test]
    fn dense_ivf_1bit_neon_scalar_parity() {
        let mut st = 0x7777_8888_9999_AAAAu64;
        for padded_dim in [768usize, 1280usize] {
            let num_byte_rows = padded_dim / 8;
            let num_quads = padded_dim / 4;
            let mut blk0 = vec![0u8; num_byte_rows * FASTSCAN_BLOCK];
            let mut blk1 = vec![0u8; num_byte_rows * FASTSCAN_BLOCK];
            for b in &mut blk0 {
                *b = splitmix64(&mut st) as u8;
            }
            for b in &mut blk1 {
                *b = splitmix64(&mut st) as u8;
            }
            let q = rand_unit_vec(&mut st, padded_dim);
            let mut lut_u8 = vec![[0u8; 16]; num_quads];
            build_sign_quad_luts_into(&q, &mut lut_u8);
            let mut sc0 = [0u32; FASTSCAN_BLOCK];
            let mut sc1 = [0u32; FASTSCAN_BLOCK];
            fastscan_1bit_block16_scalar(&blk0, &lut_u8, &mut sc0);
            fastscan_1bit_block16_scalar(&blk1, &lut_u8, &mut sc1);
            #[cfg(target_arch = "aarch64")]
            {
                let mut n0 = [0u32; FASTSCAN_BLOCK];
                let mut n1 = [0u32; FASTSCAN_BLOCK];
                let mut n_single = [0u32; FASTSCAN_BLOCK];
                unsafe {
                    fastscan_1bit_2blocks_neon(&blk0, &blk1, &lut_u8, &mut n0, &mut n1);
                    fastscan_1bit_block16_neon(&blk0, &lut_u8, &mut n_single);
                }
                assert_eq!(n0, sc0, "1-bit 2-block NEON blk0 mismatch dim={padded_dim}");
                assert_eq!(n1, sc1, "1-bit 2-block NEON blk1 mismatch dim={padded_dim}");
                assert_eq!(n_single, sc0, "1-bit single-block NEON mismatch dim={padded_dim}");
            }
        }
    }
}

// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;
use std::collections::HashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::codec;
use crate::error::{Error, Result};
use crate::format::{read_varint_u32, write_varint_u32};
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

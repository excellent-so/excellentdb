// SPDX-License-Identifier: Apache-2.0

//! Global `ExtRaBitQ3` IVF vector index (`g/vec_ivf.bin` + `g/vec_ivf.json`).
//!
//! Designed for 1M+ trace corpora over both local filesystems and remote object storage (R2/S3),
//! with optional client-side per-block AEAD sealing (`TSB1` via [`crate::seal::SealedBlob`]):
//!
//! - **Compact size (~100–220 MB at 1.14M traces):** 3-bit bitplane-separated Extended RaBitQ
//!   (`sign_fs` 1-bit FastScan blocks + `mag_b0`/`mag_b1` bitplanes + `f16` unbiased residual
//!   scale + delta-varint global `doc_id`, zstd-6 compressed per cluster).
//! - **Warm VEC `< 3.0 ms` p50 at 1.14M:** loads ONLY `g/vec_ivf.bin` (never touches the 5–10 GB
//!   global keyword index or multi-GB per-shard `vectors.bin`), runs 4-way NEON `i8` coarse
//!   centroid selection + exact `f32` refinement, 2-block-unrolled NEON 1-bit FastScan, and
//!   branchless 4-dim LUT exact 3-bit `f32` rescoring.
//! - **Cold VEC `1` round / `< 500 KB` at 1.14M:** immutable centroid header + fixed `16 B * K`
//!   cluster directory are cached once in `--global-cache` (ciphertext-only when sealed); every
//!   steady-state cold query issues ONE `Blob::read_ranges` batch GET for the top `nprobe`
//!   clusters (physically ordered along a greedy nearest-neighbor centroid tour for range
//!   coalescing and cache locality).

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::blob::{
    part_object_name, Blob, BlobStats, LocalBlob, ReadRange, ReadReq, DEFAULT_PART_SIZE,
};
use crate::codec;
use crate::error::{Error, Result};
use crate::format::{
    decode_meta, decode_routing, decode_trigrams, decode_vectors, read_varint_u32_checked,
    write_varint_u32, MANIFEST_FILE, META_FILE, ROUTING_FILE, TRIGRAMS_FILE, VECTORS_FILE,
};
use crate::global::{
    load_global_ids, peak_rss_bytes, BlobSink, GlobalIds, LocalDirSink, DEFAULT_MAX_LOCAL_BYTES,
    GLOBAL_IDS_FILE, MAX_GLOBAL_BUILD_CONCURRENCY,
};
use crate::ivf::{f16_to_f32, f32_to_f16, FASTSCAN_BLOCK};
use crate::query::Hit;
#[cfg(feature = "seal")]
use crate::seal::{
    derive_key_id, format_store_id_hex, generate_store_id, seal_bytes, SealMeta, StoreKey,
    StreamBlockSealer, SEAL_META_FILE, SEAL_VERSION,
};
use crate::shard::Manifest;
use crate::text::{
    for_each_trigram, hash64, hash_trigram_bucket, hash_trigram_slot, hash_word_bucket, idf,
    l2_normalize_slice, quantize_i8, tokenize, TRIGRAM_SLOTS, VEC_DIM, VEC_WORD_DIM,
};

/// Relative blob path for the global `ExtRaBitQ3` IVF binary index.
pub const GLOBAL_VEC_IVF_FILE: &str = "g/vec_ivf.bin";
/// Relative blob path for the compact JSON manifest describing `g/vec_ivf.bin`.
pub const GLOBAL_VEC_IVF_META_FILE: &str = "g/vec_ivf.json";

/// Magic bytes prefixing `g/vec_ivf.bin`.
pub const MAGIC_GLOBAL_VEC: &[u8; 4] = b"TSGV";
/// Current `TSGV` format version.
pub const GLOBAL_VEC_VERSION: u32 = 1;
/// Fixed 64-byte preamble size at offset 0 of `g/vec_ivf.bin`.
pub const GLOBAL_VEC_PREAMBLE_LEN: usize = 64;
/// Fixed cluster directory entry size (`offset: u64 | comp_len: u32 | count: u32`).
pub const GLOBAL_VEC_DIR_ENTRY_LEN: usize = 16;
/// Byte alignment of the cluster payload region (`data_start`) so header+dir occupies an exact
/// integer number of sealed blocks (`2 KiB` / `4 KiB`) with zero overlap against Cluster 0.
pub const GLOBAL_VEC_DATA_ALIGN: usize = 4096;
/// Default plaintext AEAD block size for `g/vec_ivf.bin` (2 KiB keeps sealed boundary over-read
/// at ~2 KiB/cluster so 16-probe cold queries stay `< 500 KB` even under XChaCha20-Poly1305).
pub const DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE: usize = 2 * 1024;
/// Default SRHT projection dimension when indexing `VEC_DIM = 2048` hash vectors into `g/vec_ivf.bin`.
/// `384 = 3 * 128` has zero FastScan padding, ~113 MB total at 1.14M, and < 450 KB cold transfer.
pub const DEFAULT_GLOBAL_VEC_HASH_PROJ_DIM: usize = 384;
/// Default Stage-1 candidate shortlist rescored with exact 3-bit `f32` LUTs.
pub const DEFAULT_GLOBAL_VEC_TOP_M: usize = 384;
/// Deterministic orthogonal rotation seed for `ExtRaBitQ3` residuals.
pub const DEFAULT_GLOBAL_VEC_ROTATION_SEED: u64 = 0x5453_4756_524F_5401;
/// Deterministic SRHT projection seed when projecting `VEC_DIM = 2048 -> dim`.
pub const DEFAULT_GLOBAL_VEC_PROJ_SEED: u64 = 0x5453_4756_5052_4A01;

/// Flag: index was built from `VEC_DIM`-dim hash vectors (`trigram_idf` + `common_dfs` in header).
pub const FLAG_GLOBAL_VEC_HASH: u32 = 1 << 0;
/// Flag: source vectors of `src_dim` were SRHT-projected via `proj_seed` to `dim`.
pub const FLAG_GLOBAL_VEC_PROJECTED: u32 = 1 << 1;
/// Flag: multiple chunk vectors per doc were pooled into 1 L2-normalized doc vector.
pub const FLAG_GLOBAL_VEC_POOLED_DOCS: u32 = 1 << 2;

/// 3-bit Extended RaBitQ half-integer magnitude step (`delta = 1.15 * sigma`, levels `±{0.5,1.5,2.5,3.5}`).
/// Matches `src/ivf.rs`'s verified `16.7x` compression constant: `mag_b1` is ~84% zero so zstd-6
/// achieves `~100 B/vec` (`~110 MiB` at 1.14M, `< 460 KiB` sealed 16-probe cold transfer) at high recall.
const EXT3_DELTA: f32 = 1.15;
const EXT3_LEVELS: [f32; 4] = [0.5, 1.5, 2.5, 3.5];
/// Maximum header+dir bytes cached on local disk by [`GlobalVecCacheBlob`].
const MAX_CACHED_HDR_BYTES: usize = 32 * 1024 * 1024;
/// Initial clamped header probe size when `g/vec_ivf.json` is absent.
const FALLBACK_HDR_PROBE_BYTES: usize = 4 * 1024 * 1024;
/// Extra coarse centroid candidates refined with exact `f32` dot products after `i8` screen.
const CENTROID_REFINE_EXTRA: usize = 24;
/// Exact Gaussian ratio `E[<r', u_ext3>] / E[<r', sign(r')>]` for `EXT3_DELTA = 1.15` (`1.0891`)
/// so Stage-1 1-bit FastScan scores are unbiased relative to `cq` (zero extra inner-loop FLOPs).
const EXT3_SIGN_UNBIASED_SCALE: f32 = 1.0891;

// ============================================================================
// Deterministic PRNG & Generalized Exact Orthogonal FWHT Rotor
// ============================================================================

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn hex_encode_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// FastScan-padded dimension (exact identity for all multiples of 64: 64, 128, 256, 384, 512, 768, 2048).
#[inline]
pub fn global_vec_padded_dim(dim: usize) -> usize {
    dim.max(1).div_ceil(64) * 64
}

/// Choose coarse IVF cluster count `K` for `num_vecs`, targeting ~180–400 vectors/cluster at scale
/// (`K = 6144` at 1.14M -> ~185 vecs/cluster -> `~350–400 KiB` sealed cold transfer for 16 probes,
/// `~2.2 MiB` cached header+dir, and `< 0.3 ms` warm VEC latency).
pub fn choose_global_vec_clusters(num_vecs: usize) -> usize {
    if num_vecs <= 128 {
        1
    } else if num_vecs <= 4_096 {
        16
    } else if num_vecs <= 32_768 {
        64
    } else if num_vecs <= 131_072 {
        256
    } else if num_vecs <= 350_000 {
        1024
    } else if num_vecs <= 700_000 {
        2048
    } else if num_vecs <= 950_000 {
        4096
    } else {
        6144
    }
    .min(num_vecs.max(1))
}

/// Choose default `nprobe` for `num_clusters`: probes `16` clusters at `K >= 1024` (sub-500 KB cold
/// transfer, `< 1 ms` warm latency, high recall), scaling cleanly down for small stores.
pub fn choose_global_vec_nprobe(num_clusters: usize) -> usize {
    if num_clusters <= 16 {
        num_clusters.max(1)
    } else if num_clusters <= 64 {
        (num_clusters / 2).max(16)
    } else {
        16.min(num_clusters)
    }
}

/// Zero-storage exact orthogonal rotation over any multiple of 64 dimensions:
/// 3 rounds of deterministic Rademacher sign flips, normalized power-of-2 block FWHT
/// (`block_size ∈ {256, 128, 64}`), and cross-block Householder mix `I - (2/M) 1 1^T`.
#[derive(Debug, Clone)]
pub struct GlobalFwhtRotor {
    padded_dim: usize,
    block_size: usize,
    num_blocks: usize,
    inv_sqrt_bs: f32,
    signs: [Vec<f32>; 3],
}

impl GlobalFwhtRotor {
    pub fn new(seed: u64, padded_dim: usize) -> Self {
        assert!(
            padded_dim >= 64 && padded_dim % 64 == 0,
            "padded_dim must be a positive multiple of 64 (got {padded_dim})"
        );
        let block_size = if padded_dim % 256 == 0 {
            256
        } else if padded_dim % 128 == 0 {
            128
        } else {
            64
        };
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

    #[inline]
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

    /// Project `src` (length `<= self.padded_dim`) into `dst` (length `<= self.padded_dim`)
    /// via SRHT and L2-normalize `dst`. Returns the pre-normalization norm.
    pub fn project_l2(&self, src: &[f32], scratch: &mut [f32], dst: &mut [f32]) -> f32 {
        debug_assert!(src.len() <= self.padded_dim);
        debug_assert_eq!(scratch.len(), self.padded_dim);
        debug_assert!(dst.len() <= self.padded_dim);
        scratch[..src.len()].copy_from_slice(src);
        for x in &mut scratch[src.len()..] {
            *x = 0.0;
        }
        self.rotate_inplace(scratch);
        dst.copy_from_slice(&scratch[..dst.len()]);
        l2_normalize_slice(dst)
    }
}

// ============================================================================
// Core SIMD / Scalar Dot-Product & FastScan Kernels
// ============================================================================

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

#[inline(always)]
fn dot_f32_i8(a: &[f32], b: &[i8]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += a[i] * (b[i] as f32);
        s1 += a[i + 1] * (b[i + 1] as f32);
        s2 += a[i + 2] * (b[i + 2] as f32);
        s3 += a[i + 3] * (b[i + 3] as f32);
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * (b[i] as f32);
        i += 1;
    }
    s
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len();
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut i = 0usize;
    while i + 4 <= n {
        s0 += (a[i] as i32) * (b[i] as i32);
        s1 += (a[i + 1] as i32) * (b[i + 1] as i32);
        s2 += (a[i + 2] as i32) * (b[i + 2] as i32);
        s3 += (a[i + 3] as i32) * (b[i + 3] as i32);
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    s
}

/// Baseline ARMv8.0 NEON 4-row-unrolled `i8 × i8` dot product (requires NO `+dotprod` flag;
/// safe for all inputs in `[-127, 127]` since `2 * 127 * 127 = 32,258 <= i16::MAX`).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_i8_4rows_neon(
    q: &[i8],
    r0: &[i8],
    r1: &[i8],
    r2: &[i8],
    r3: &[i8],
) -> [i32; 4] {
    use core::arch::aarch64::*;
    let n = q.len();
    let qp = q.as_ptr();
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();

    let mut a0 = vdupq_n_s32(0);
    let mut a1 = vdupq_n_s32(0);
    let mut a2 = vdupq_n_s32(0);
    let mut a3 = vdupq_n_s32(0);

    let mut i = 0usize;
    while i + 16 <= n {
        let qv = vld1q_s8(qp.add(i));
        let qlo = vget_low_s8(qv);

        let b0 = vld1q_s8(p0.add(i));
        let pr0 = vmlal_high_s8(vmull_s8(qlo, vget_low_s8(b0)), qv, b0);
        a0 = vpadalq_s16(a0, pr0);

        let b1 = vld1q_s8(p1.add(i));
        let pr1 = vmlal_high_s8(vmull_s8(qlo, vget_low_s8(b1)), qv, b1);
        a1 = vpadalq_s16(a1, pr1);

        let b2 = vld1q_s8(p2.add(i));
        let pr2 = vmlal_high_s8(vmull_s8(qlo, vget_low_s8(b2)), qv, b2);
        a2 = vpadalq_s16(a2, pr2);

        let b3 = vld1q_s8(p3.add(i));
        let pr3 = vmlal_high_s8(vmull_s8(qlo, vget_low_s8(b3)), qv, b3);
        a3 = vpadalq_s16(a3, pr3);

        i += 16;
    }

    let mut s0 = vaddvq_s32(a0);
    let mut s1 = vaddvq_s32(a1);
    let mut s2 = vaddvq_s32(a2);
    let mut s3 = vaddvq_s32(a3);
    while i < n {
        let qx = *qp.add(i) as i32;
        s0 += qx * (*p0.add(i) as i32);
        s1 += qx * (*p1.add(i) as i32);
        s2 += qx * (*p2.add(i) as i32);
        s3 += qx * (*p3.add(i) as i32);
        i += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_i8_1row_neon(q: &[i8], r: &[i8]) -> i32 {
    use core::arch::aarch64::*;
    let n = q.len();
    let qp = q.as_ptr();
    let rp = r.as_ptr();
    let mut acc = vdupq_n_s32(0);
    let mut i = 0usize;
    while i + 16 <= n {
        let qv = vld1q_s8(qp.add(i));
        let rv = vld1q_s8(rp.add(i));
        let pr = vmlal_high_s8(vmull_s8(vget_low_s8(qv), vget_low_s8(rv)), qv, rv);
        acc = vpadalq_s16(acc, pr);
        i += 16;
    }
    let mut s = vaddvq_s32(acc);
    while i < n {
        s += (*qp.add(i) as i32) * (*rp.add(i) as i32);
        i += 1;
    }
    s
}

#[inline]
fn build_sign_quad_luts_into(q_rot: &[f32], lut_u8: &mut [[u8; 16]]) -> (f32, f32) {
    let num_quads = q_rot.len() / 4;
    let mut min_sum = 0.0f32;
    let mut max_span = 0.0f32;
    for g in 0..num_quads {
        let b = g * 4;
        let span_half =
            q_rot[b].abs() + q_rot[b + 1].abs() + q_rot[b + 2].abs() + q_rot[b + 3].abs();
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
        // 128 byte-rows = 256 nibbles: max 256 * 255 = 65,280 <= u16::MAX (single pass up to dim=1024!).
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

/// Build branchless 4-dim additive LUTs for exact 3-bit `ExtRaBitQ3` rescoring:
/// `lut_add[g][mask] = sum_{j in mask} q_rot[4*g + j]`. Returns `0.5 * sum(q_rot)`.
#[inline]
fn build_ext3_rescore_luts(q_rot: &[f32], lut_add: &mut Vec<[f32; 16]>) -> f32 {
    let num_quads = q_rot.len() / 4;
    lut_add.clear();
    lut_add.reserve(num_quads);
    let mut sum_q = 0.0f32;
    for g in 0..num_quads {
        let b = g * 4;
        let q0 = q_rot[b];
        let q1 = q_rot[b + 1];
        let q2 = q_rot[b + 2];
        let q3 = q_rot[b + 3];
        sum_q += q0 + q1 + q2 + q3;
        let q01 = q0 + q1;
        let q23 = q2 + q3;
        lut_add.push([
            0.0,
            q0,
            q1,
            q01,
            q2,
            q0 + q2,
            q1 + q2,
            q01 + q2,
            q3,
            q0 + q3,
            q1 + q3,
            q01 + q3,
            q23,
            q0 + q23,
            q1 + q23,
            q01 + q23,
        ]);
    }
    0.5 * sum_q
}

/// Exact branchless 3-bit `ExtRaBitQ3` rescore via algebraic bitplane decomposition:
/// `s_i * (0.5 + b0_i + 2*b1_i) = (0.5 * s_i) + (s_i * b0_i) + 2*(s_i * b1_i)`.
#[inline]
fn rescore_ext3_lut(
    cl: &GlobalVecCluster,
    vi: usize,
    cq: f32,
    lut_add: &[[f32; 16]],
    half_sum_q: f32,
) -> f32 {
    let bpp = lut_add.len() / 2;
    let blk = vi / FASTSCAN_BLOCK;
    let lane = vi % FASTSCAN_BLOCK;
    let blk_base = blk * bpp * FASTSCAN_BLOCK;
    let m_base = vi * bpp;

    let mut s_sign = 0.0f32;
    let mut s_b0 = 0.0f32;
    let mut s_b1 = 0.0f32;

    for br in 0..bpp {
        // SAFETY: `blk_base + br * 16 + lane < cl.codes_fs.len()`, `m_base + br < cl.mag_b*.len()`,
        // and `2 * br + 1 < lut_add.len()`.
        let sb = unsafe { *cl.codes_fs.get_unchecked(blk_base + br * FASTSCAN_BLOCK + lane) };
        let b0 = unsafe { *cl.mag_b0.get_unchecked(m_base + br) };
        let b1 = unsafe { *cl.mag_b1.get_unchecked(m_base + br) };
        let nsb = !sb;

        let lo_sb = (sb & 0x0f) as usize;
        let lo_nsb = (nsb & 0x0f) as usize;
        let lo_b0 = (b0 & 0x0f) as usize;
        let t_lo = unsafe { lut_add.get_unchecked(2 * br) };
        s_sign += t_lo[lo_sb];
        s_b0 += t_lo[lo_sb & lo_b0] - t_lo[lo_nsb & lo_b0];

        let hi_sb = (sb >> 4) as usize;
        let hi_nsb = (nsb >> 4) as usize;
        let hi_b0 = (b0 >> 4) as usize;
        let t_hi = unsafe { lut_add.get_unchecked(2 * br + 1) };
        s_sign += t_hi[hi_sb];
        s_b0 += t_hi[hi_sb & hi_b0] - t_hi[hi_nsb & hi_b0];

        // ~84% of `mag_b1` bytes are 0; skip those 4 lookups cheaply when zero.
        if b1 != 0 {
            let lo_b1 = (b1 & 0x0f) as usize;
            let hi_b1 = (b1 >> 4) as usize;
            s_b1 += (t_lo[lo_sb & lo_b1] - t_lo[lo_nsb & lo_b1])
                + (t_hi[hi_sb & hi_b1] - t_hi[hi_nsb & hi_b1]);
        }
    }

    let s = (s_sign - half_sum_q) + s_b0 + 2.0 * s_b1;
    cq + cl.alphas_f32[vi] * s
}

#[cfg(test)]
fn rescore_ext3_scalar_ref(cl: &GlobalVecCluster, vi: usize, cq: f32, q_rot: &[f32]) -> f32 {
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
        for bit in 0..8 {
            let m = (((b0 >> bit) & 1) | (((b1 >> bit) & 1) << 1)) as usize;
            let qv = q_rot[d0 + bit] * EXT3_LEVELS[m];
            s += if ((sb >> bit) & 1) != 0 { qv } else { -qv };
        }
    }
    cq + cl.alphas_f32[vi] * s
}

// ============================================================================
// Index Types & Binary/JSON Serialization
// ============================================================================

/// Fixed 16-byte directory record per cluster in `g/vec_ivf.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalVecClusterMeta {
    pub offset: u64,
    pub comp_len: u32,
    pub count: u32,
}

/// Decoded `g/vec_ivf.bin` header, coarse centroids, optional hash-vec query metadata, and
/// fixed cluster directory (`16 B * K`).
#[derive(Debug, Clone)]
pub struct GlobalVecHeader {
    pub version: u32,
    pub flags: u32,
    pub total_docs: u32,
    pub num_vecs: u32,
    pub src_dim: u32,
    pub dim: u32,
    pub padded_dim: u32,
    pub num_clusters: u32,
    pub default_nprobe: u32,
    pub store_id: [u8; 16],
    pub rotation_seed: u64,
    pub proj_seed: u64,
    pub dir_offset: u64,
    pub data_start: u64,
    pub global_mean: Vec<f32>,
    pub centroid_scales: Vec<f32>,
    pub centroids_i8: Vec<i8>,
    /// Precomputed `0.5 * ||global_mean + centroid_scales[c] * centroids_i8[c]||^2` (0 disk bytes)
    /// for exact Euclidean Voronoi centroid routing matching build-time k-means assignment.
    pub half_centroid_norms2: Vec<f32>,
    /// Optional 16,384-slot trigram IDF table when `FLAG_GLOBAL_VEC_HASH` is set.
    pub trigram_idf: Vec<f32>,
    /// Optional sorted `(hash64(term), df)` table for stopwords / common terms.
    pub common_dfs: Vec<(u64, u32)>,
    pub clusters: Vec<GlobalVecClusterMeta>,
}

impl GlobalVecHeader {
    #[inline]
    pub fn is_hash_vec(&self) -> bool {
        (self.flags & FLAG_GLOBAL_VEC_HASH) != 0
    }

    #[inline]
    pub fn is_projected(&self) -> bool {
        (self.flags & FLAG_GLOBAL_VEC_PROJECTED) != 0
    }

    pub fn store_id_hex(&self) -> String {
        hex_encode_bytes(&self.store_id)
    }

    /// Look up a term's recorded DF from `common_dfs` (returns `0` if absent, i.e., rare term).
    #[inline]
    pub fn common_term_df(&self, term: &str) -> u32 {
        if self.common_dfs.is_empty() {
            return 0;
        }
        let h = hash64(0x6c62_272e_07bb_0142, term.as_bytes());
        match self.common_dfs.binary_search_by_key(&h, |&(k, _)| k) {
            Ok(idx) => self.common_dfs[idx].1,
            Err(_) => 0,
        }
    }

    /// Embed a text query `q` into an L2-normalized `dim`-dimensional vector matching
    /// `FLAG_GLOBAL_VEC_HASH` (applying SRHT projection if `FLAG_GLOBAL_VEC_PROJECTED` is set).
    pub fn embed_text_query(
        &self,
        q: &str,
        proj_rotor: Option<&GlobalFwhtRotor>,
    ) -> Result<Option<Vec<f32>>> {
        if !self.is_hash_vec() {
            return Err(Error::InvalidInput(
                "g/vec_ivf.bin was built for dense vectors; pass --dense-qvec or use search_vec"
                    .into(),
            ));
        }
        let src_dim = self.src_dim as usize;
        if src_dim != VEC_DIM || self.trigram_idf.len() != TRIGRAM_SLOTS {
            return Err(Error::Format(
                "g/vec_ivf.bin hash-vec header missing 2048-dim trigram table".into(),
            ));
        }
        let mut tf_map: BTreeMap<String, u32> = BTreeMap::new();
        tokenize(q, |tok| {
            *tf_map.entry(tok.to_owned()).or_insert(0) += 1;
        });
        if tf_map.is_empty() {
            return Ok(None);
        }

        let num_docs = self.total_docs.max(1);
        let max_vec_df = (num_docs / 2).max(1);
        let mut vec = vec![0.0f32; VEC_DIM];
        let mut tri_contribs: Vec<(usize, f32)> = Vec::with_capacity(64);

        for (term, tf) in &tf_map {
            let df = self.common_term_df(term);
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
                let t_idf = self.trigram_idf[slot];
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
            return Ok(None);
        }

        let dim = self.dim as usize;
        if self.is_projected() && dim < src_dim {
            let owned_rotor;
            let rotor = match proj_rotor {
                Some(r) => r,
                None => {
                    owned_rotor = GlobalFwhtRotor::new(self.proj_seed, global_vec_padded_dim(src_dim));
                    &owned_rotor
                }
            };
            let mut scratch = vec![0.0f32; rotor.padded_dim()];
            let mut out = vec![0.0f32; dim];
            if rotor.project_l2(&vec, &mut scratch, &mut out) == 0.0 {
                return Ok(None);
            }
            Ok(Some(out))
        } else {
            vec.truncate(dim);
            Ok(Some(vec))
        }
    }
}

/// Decoded single IVF cluster payload in memory.
#[derive(Debug, Clone)]
pub struct GlobalVecCluster {
    pub doc_ids: Vec<u32>,
    pub alphas_f32: Vec<f32>,
    /// 16-vector transposed 1-bit sign FastScan blocks (`n_blocks * (padded_dim / 8) * 16`).
    pub codes_fs: Vec<u8>,
    /// Bit-0 magnitude bitplane (`count * (padded_dim / 8)`).
    pub mag_b0: Vec<u8>,
    /// Bit-1 magnitude bitplane (`count * (padded_dim / 8)`).
    pub mag_b1: Vec<u8>,
}

/// Compact JSON manifest stored at `g/vec_ivf.json`.
#[derive(Debug, Clone)]
pub struct GlobalVecManifest {
    pub version: u32,
    pub store_id: String,
    pub total_docs: u32,
    pub num_vecs: u32,
    pub src_dim: u32,
    pub dim: u32,
    pub padded_dim: u32,
    pub num_clusters: u32,
    pub default_nprobe: u32,
    pub flags: u32,
    pub header_bytes: u64,
    pub dir_offset: u64,
    pub dir_bytes: u64,
    pub plain_bytes: u64,
    pub sealed: bool,
    pub seal_block_size: usize,
    pub sealed_bytes: u64,
    pub part_size: u64,
    pub parts: u32,
}

impl GlobalVecManifest {
    pub fn to_json_pretty(&self) -> Result<String> {
        let v = serde_json::json!({
            "version": self.version,
            "magic": "TSGV",
            "store_id": self.store_id,
            "total_docs": self.total_docs,
            "num_vecs": self.num_vecs,
            "src_dim": self.src_dim,
            "dim": self.dim,
            "padded_dim": self.padded_dim,
            "num_clusters": self.num_clusters,
            "default_nprobe": self.default_nprobe,
            "flags": self.flags,
            "header_bytes": self.header_bytes,
            "dir_offset": self.dir_offset,
            "dir_bytes": self.dir_bytes,
            "plain_bytes": self.plain_bytes,
            "sealed": self.sealed,
            "seal_block_size": self.seal_block_size,
            "sealed_bytes": self.sealed_bytes,
            "part_size": self.part_size,
            "parts": self.parts,
        });
        Ok(serde_json::to_string_pretty(&v)?)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)?;
        let get_u64 = |k: &str| -> Result<u64> {
            v.get(k)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| Error::Format(format!("g/vec_ivf.json missing `{k}`")))
        };
        let version = get_u64("version")? as u32;
        if version != GLOBAL_VEC_VERSION {
            return Err(Error::Format(format!(
                "unsupported g/vec_ivf.json version {version}"
            )));
        }
        let store_id = v
            .get("store_id")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_owned();
        Ok(Self {
            version,
            store_id,
            total_docs: get_u64("total_docs")? as u32,
            num_vecs: get_u64("num_vecs")? as u32,
            src_dim: get_u64("src_dim")? as u32,
            dim: get_u64("dim")? as u32,
            padded_dim: get_u64("padded_dim")? as u32,
            num_clusters: get_u64("num_clusters")? as u32,
            default_nprobe: get_u64("default_nprobe")? as u32,
            flags: get_u64("flags")? as u32,
            header_bytes: get_u64("header_bytes")?,
            dir_offset: get_u64("dir_offset")?,
            dir_bytes: get_u64("dir_bytes")?,
            plain_bytes: get_u64("plain_bytes")?,
            sealed: v.get("sealed").and_then(|x| x.as_bool()).unwrap_or(false),
            seal_block_size: v
                .get("seal_block_size")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize,
            sealed_bytes: v.get("sealed_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
            part_size: v.get("part_size").and_then(|x| x.as_u64()).unwrap_or(0),
            parts: v.get("parts").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
        })
    }
}

/// Options controlling [`build_global_vec_from_f32`] and [`build_global_vec_streaming`].
#[derive(Debug, Clone)]
pub struct GlobalVecBuildOptions {
    /// Override coarse cluster count `K` (`None` uses [`choose_global_vec_clusters`]).
    pub num_clusters: Option<usize>,
    /// Override default `nprobe` recorded in header (`None` uses [`choose_global_vec_nprobe`]).
    pub default_nprobe: Option<usize>,
    /// Number of Lloyd's k-means iterations after k-means++ seeding.
    pub kmeans_iters: usize,
    /// Reservoir sample size for k-means training (`0` = automatic `min(N, (16*K).clamp(32k, 64k))`).
    pub sample_size: usize,
    /// Target SRHT projection dim when indexing `VEC_DIM = 2048` hash vectors
    /// (`Some(0)` disables projection and indexes full 2048 dims; `None` defaults to `384`).
    pub proj_dim: Option<usize>,
    /// When `true` (default), pool each document's chunk vectors in `vectors.bin` into 1 unit doc
    /// vector (`N = total_docs`). When `false`, index every chunk vector separately.
    pub pool_docs: bool,
    /// Deterministic `ExtRaBitQ3` FWHT rotation seed.
    pub rotation_seed: u64,
    /// Deterministic SRHT projection seed.
    pub proj_seed: u64,
    /// Fixed part size for remote/sealed uploads (`None` -> 32 MiB when sealed/remote, 0 local plain).
    pub part_size: Option<u64>,
    /// Plaintext AEAD block size for sealing `g/vec_ivf.bin` (default 2 KiB).
    pub seal_block_size: usize,
    /// Hard local disk budget in bytes (default 3 GiB).
    pub max_local_bytes: u64,
    /// Max parallel shard fetch / upload connections (default 8, hard cap 8).
    pub max_concurrency: usize,
    /// Skip uploading parts whose remote HEAD size already matches.
    pub resume: bool,
    /// Optional explicit 16-byte `store_id`.
    pub store_id: Option<[u8; 16]>,
    /// Optional staging directory (defaults to system temp dir).
    pub stage_dir: Option<PathBuf>,
}

impl Default for GlobalVecBuildOptions {
    fn default() -> Self {
        Self {
            num_clusters: None,
            default_nprobe: None,
            kmeans_iters: 8,
            sample_size: 0,
            proj_dim: None,
            pool_docs: true,
            rotation_seed: DEFAULT_GLOBAL_VEC_ROTATION_SEED,
            proj_seed: DEFAULT_GLOBAL_VEC_PROJ_SEED,
            part_size: None,
            seal_block_size: DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE,
            max_local_bytes: DEFAULT_MAX_LOCAL_BYTES,
            max_concurrency: MAX_GLOBAL_BUILD_CONCURRENCY,
            resume: true,
            store_id: None,
            stage_dir: None,
        }
    }
}

/// Build telemetry returned by [`build_global_vec_streaming`] / [`build_global_vec_local`].
#[derive(Debug, Clone)]
pub struct GlobalVecBuildStats {
    pub docs: u32,
    pub shards: usize,
    pub num_vecs: u32,
    pub src_dim: u32,
    pub dim: u32,
    pub padded_dim: u32,
    pub num_clusters: u32,
    pub default_nprobe: u32,
    pub header_bytes: u64,
    pub dir_bytes: u64,
    pub plain_bytes: u64,
    pub sealed: bool,
    pub sealed_bytes: u64,
    pub store_id_hex: String,
    pub bytes_downloaded: u64,
    pub bytes_uploaded: u64,
    pub parts_total: u64,
    pub parts_uploaded: u64,
    pub parts_skipped: u64,
    pub peak_local_disk_bytes: u64,
    pub peak_rss_bytes: u64,
    pub secs: f64,
}

// ============================================================================
// Core Search Engine (`GlobalVecIndex`)
// ============================================================================

struct WarmSearchScratch {
    q_i8: Vec<i8>,
    c_scores: Vec<(usize, f32)>,
    q_rot: Vec<f32>,
    lut_u8: Vec<[u8; 16]>,
    lut_add: Vec<[f32; 16]>,
    cands: Vec<(u32, u32, f32)>,
    doc_best: HashMap<u32, f32>,
}

impl WarmSearchScratch {
    fn new() -> Self {
        Self {
            q_i8: Vec::with_capacity(768),
            c_scores: Vec::with_capacity(4096),
            q_rot: Vec::with_capacity(768),
            lut_u8: Vec::with_capacity(192),
            lut_add: Vec::with_capacity(192),
            cands: Vec::with_capacity(1024),
            doc_best: HashMap::with_capacity(512),
        }
    }
}

thread_local! {
    static WARM_VEC_SCRATCH: RefCell<WarmSearchScratch> = RefCell::new(WarmSearchScratch::new());
}

/// Select the top `nprobe` clusters using NEON 4-row `i8` coarse scan over ALL `K` centroids,
/// followed by exact `f32` refinement of the top `nprobe + 16` candidates.
pub fn select_global_vec_probe_clusters(
    header: &GlobalVecHeader,
    qvec: &[f32],
    nprobe: usize,
) -> Result<Vec<(usize, f32)>> {
    let dim = header.dim as usize;
    if qvec.len() != dim {
        return Err(Error::Format(format!(
            "query vec dim ({}) != g/vec_ivf.bin dim ({dim})",
            qvec.len()
        )));
    }
    let k = header.num_clusters as usize;
    if k == 0 {
        return Ok(Vec::new());
    }
    let np = nprobe.clamp(1, k);
    let mean_dot = dot_f32(qvec, &header.global_mean);

    WARM_VEC_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let WarmSearchScratch { q_i8, c_scores, .. } = &mut *sc_guard;
        q_i8.resize(dim, 0);
        let q_scale = quantize_i8(qvec, q_i8);
        c_scores.clear();
        c_scores.reserve(k);

        let ci8 = header.centroids_i8.as_slice();
        let scales = header.centroid_scales.as_slice();
        let hcn2 = header.half_centroid_norms2.as_slice();

        if q_scale > 0.0 && k > np + CENTROID_REFINE_EXTRA {
            let inv_qs = 1.0f32 / q_scale;
            let mut c = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                let q_sl = q_i8.as_slice();
                while c + 4 <= k {
                    let b0 = &ci8[c * dim..(c + 1) * dim];
                    let b1 = &ci8[(c + 1) * dim..(c + 2) * dim];
                    let b2 = &ci8[(c + 2) * dim..(c + 3) * dim];
                    let b3 = &ci8[(c + 3) * dim..(c + 4) * dim];
                    let dots = unsafe { dot_i8_4rows_neon(q_sl, b0, b1, b2, b3) };
                    c_scores.push((c, (dots[0] as f32) * scales[c] - hcn2[c] * inv_qs));
                    c_scores.push((c + 1, (dots[1] as f32) * scales[c + 1] - hcn2[c + 1] * inv_qs));
                    c_scores.push((c + 2, (dots[2] as f32) * scales[c + 2] - hcn2[c + 2] * inv_qs));
                    c_scores.push((c + 3, (dots[3] as f32) * scales[c + 3] - hcn2[c + 3] * inv_qs));
                    c += 4;
                }
                while c < k {
                    let b = &ci8[c * dim..(c + 1) * dim];
                    let d = unsafe { dot_i8_1row_neon(q_sl, b) };
                    c_scores.push((c, (d as f32) * scales[c] - hcn2[c] * inv_qs));
                    c += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let q_sl = q_i8.as_slice();
                while c < k {
                    let b = &ci8[c * dim..(c + 1) * dim];
                    let d = dot_i8_scalar(q_sl, b);
                    c_scores.push((c, (d as f32) * scales[c] - hcn2[c] * inv_qs));
                    c += 1;
                }
            }

            let refine_m = (np + CENTROID_REFINE_EXTRA).min(k);
            let cmp = |a: &(usize, f32), b: &(usize, f32)| -> Ordering {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            };
            if c_scores.len() > refine_m {
                c_scores.select_nth_unstable_by(refine_m, cmp);
                c_scores.truncate(refine_m);
            }
            // Refine top candidates by exact Euclidean Voronoi distance (`<q, c> - 0.5*||c||^2`),
            // then return exact inner product `cq = <q, c>` for unbiased residual scoring!
            let mut refined: Vec<(usize, f32, f32)> = Vec::with_capacity(c_scores.len());
            for &(ci, _) in c_scores.iter() {
                let cv = &ci8[ci * dim..(ci + 1) * dim];
                let cq = mean_dot + scales[ci] * dot_f32_i8(qvec, cv);
                let voronoi = cq - hcn2[ci];
                refined.push((ci, voronoi, cq));
            }
            let cmp_ref = |a: &(usize, f32, f32), b: &(usize, f32, f32)| -> Ordering {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            };
            if refined.len() > np {
                refined.select_nth_unstable_by(np, cmp_ref);
                refined.truncate(np);
            }
            refined.sort_unstable_by(cmp_ref);
            Ok(refined.into_iter().map(|(ci, _, cq)| (ci, cq)).collect())
        } else {
            let mut refined: Vec<(usize, f32, f32)> = Vec::with_capacity(k);
            for c in 0..k {
                let cv = &ci8[c * dim..(c + 1) * dim];
                let cq = mean_dot + scales[c] * dot_f32_i8(qvec, cv);
                refined.push((c, cq - hcn2[c], cq));
            }
            let cmp_ref = |a: &(usize, f32, f32), b: &(usize, f32, f32)| -> Ordering {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            };
            if refined.len() > np {
                refined.select_nth_unstable_by(np, cmp_ref);
                refined.truncate(np);
            }
            refined.sort_unstable_by(cmp_ref);
            Ok(refined.into_iter().map(|(ci, _, cq)| (ci, cq)).collect())
        }
    })
}

/// Two-stage `ExtRaBitQ3` search over pre-selected clusters:
/// 1. 2-block-unrolled NEON 1-bit sign FastScan over all probed clusters -> top-M shortlist.
/// 2. Branchless 4-dim LUT exact 3-bit `f32` rescore -> max-sim per global `doc_id` -> top-`k`.
pub fn search_global_vec_clusters(
    header: &GlobalVecHeader,
    rotor: &GlobalFwhtRotor,
    clusters: &[(usize, f32, &GlobalVecCluster)],
    qvec: &[f32],
    k: usize,
    fastscan_top_m: usize,
) -> Result<Vec<(u32, f32)>> {
    let dim = header.dim as usize;
    let padded_dim = header.padded_dim as usize;
    if qvec.len() != dim {
        return Err(Error::Format(format!(
            "query vec dim ({}) != g/vec_ivf.bin dim ({dim})",
            qvec.len()
        )));
    }
    if k == 0 || clusters.is_empty() {
        return Ok(Vec::new());
    }

    let top_m = fastscan_top_m.max(k * 20).max(128);
    let compact_limit = (top_m * 4).max(512);
    let cmp_c = |a: &(u32, u32, f32), b: &(u32, u32, f32)| -> Ordering {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    };

    WARM_VEC_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let WarmSearchScratch {
            q_rot,
            lut_u8,
            lut_add,
            cands,
            doc_best,
            ..
        } = &mut *sc_guard;
        q_rot.resize(padded_dim, 0.0);
        q_rot[..dim].copy_from_slice(qvec);
        for x in &mut q_rot[dim..padded_dim] {
            *x = 0.0;
        }
        rotor.rotate_inplace(q_rot);

        let num_quads = padded_dim / 4;
        lut_u8.resize(num_quads, [0u8; 16]);
        let (raw_min_sum, raw_step) = build_sign_quad_luts_into(q_rot, lut_u8);
        let min_sum = raw_min_sum * EXT3_SIGN_UNBIASED_SCALE;
        let step = raw_step * EXT3_SIGN_UNBIASED_SCALE;
        let num_byte_rows = padded_dim / 8;
        let blk_stride = num_byte_rows * FASTSCAN_BLOCK;

        cands.clear();
        let mut min_thresh = f32::NEG_INFINITY;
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

        if cands.is_empty() {
            return Ok(Vec::new());
        }
        if cands.len() > top_m {
            cands.select_nth_unstable_by(top_m, cmp_c);
            cands.truncate(top_m);
        }

        let half_sum_q = build_ext3_rescore_luts(q_rot, lut_add);
        doc_best.clear();
        for &(pi_u32, vi_u32, _) in cands.iter() {
            let (_, cq, cl) = clusters[pi_u32 as usize];
            let vi = vi_u32 as usize;
            let exact_s = rescore_ext3_lut(cl, vi, cq, lut_add, half_sum_q);
            let doc_id = cl.doc_ids[vi];
            doc_best
                .entry(doc_id)
                .and_modify(|cur| {
                    if exact_s > *cur {
                        *cur = exact_s;
                    }
                })
                .or_insert(exact_s);
        }

        let mut ranked: Vec<(u32, f32)> = doc_best.drain().collect();
        let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if ranked.len() > k {
            ranked.select_nth_unstable_by(k, cmp);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(cmp);
        Ok(ranked)
    })
}

/// Full in-memory warm Global `ExtRaBitQ3` IVF index (~113 MB on disk / ~173 MB RAM at 1.14M, `dim=384`).
#[derive(Debug, Clone)]
pub struct GlobalVecIndex {
    pub header: GlobalVecHeader,
    pub rotor: GlobalFwhtRotor,
    pub proj_rotor: Option<GlobalFwhtRotor>,
    pub clusters: Vec<GlobalVecCluster>,
}

impl GlobalVecIndex {
    /// Decode a full `g/vec_ivf.bin` buffer into memory for `< 3 ms` warm queries.
    pub fn decode_full(bytes: &[u8]) -> Result<Self> {
        let header = decode_global_vec_header(bytes)?;
        let padded_dim = header.padded_dim as usize;
        let decode_one = |&cm: &GlobalVecClusterMeta| -> Result<GlobalVecCluster> {
            if cm.count == 0 || cm.comp_len == 0 {
                return Ok(GlobalVecCluster {
                    doc_ids: Vec::new(),
                    alphas_f32: Vec::new(),
                    codes_fs: Vec::new(),
                    mag_b0: Vec::new(),
                    mag_b1: Vec::new(),
                });
            }
            let s = cm.offset as usize;
            let e = s
                .checked_add(cm.comp_len as usize)
                .ok_or_else(|| Error::Format("global vec cluster end overflow".into()))?;
            if e > bytes.len() {
                return Err(Error::Format("global vec cluster out of bounds".into()));
            }
            decode_global_vec_cluster(&bytes[s..e], cm.count as usize, padded_dim)
        };
        #[cfg(feature = "parallel")]
        let decoded: Vec<Result<GlobalVecCluster>> =
            header.clusters.par_iter().map(decode_one).collect();
        #[cfg(not(feature = "parallel"))]
        let decoded: Vec<Result<GlobalVecCluster>> =
            header.clusters.iter().map(decode_one).collect();

        let mut clusters = Vec::with_capacity(decoded.len());
        for c in decoded {
            clusters.push(c?);
        }
        let rotor = GlobalFwhtRotor::new(header.rotation_seed, padded_dim);
        let proj_rotor = if header.is_projected() && header.dim < header.src_dim {
            Some(GlobalFwhtRotor::new(
                header.proj_seed,
                global_vec_padded_dim(header.src_dim as usize),
            ))
        } else {
            None
        };
        Ok(Self {
            header,
            rotor,
            proj_rotor,
            clusters,
        })
    }

    /// Warm vector search given a precomputed `dim`-dimensional query vector.
    pub fn search_vec(
        &self,
        qvec: &[f32],
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<Vec<(u32, f32)>> {
        if k == 0 || self.header.num_vecs == 0 {
            return Ok(Vec::new());
        }
        let np = nprobe
            .unwrap_or(self.header.default_nprobe as usize)
            .clamp(1, (self.header.num_clusters as usize).max(1));
        let probes = select_global_vec_probe_clusters(&self.header, qvec, np)?;
        let refs: Vec<(usize, f32, &GlobalVecCluster)> = probes
            .iter()
            .map(|&(ci, cq)| (ci, cq, &self.clusters[ci]))
            .collect();
        search_global_vec_clusters(
            &self.header,
            &self.rotor,
            &refs,
            qvec,
            k,
            DEFAULT_GLOBAL_VEC_TOP_M,
        )
    }

    /// Warm text-query vector search (requires `FLAG_GLOBAL_VEC_HASH`).
    pub fn search_text(
        &self,
        q: &str,
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<Vec<(u32, f32)>> {
        if k == 0 || self.header.num_vecs == 0 {
            return Ok(Vec::new());
        }
        let Some(qvec) = self.header.embed_text_query(q, self.proj_rotor.as_ref())? else {
            return Ok(Vec::new());
        };
        self.search_vec(&qvec, k, nprobe)
    }
}

// ============================================================================
// Binary Encoding & Decoding (`TSGV` v1)
// ============================================================================

/// Parse the 64-byte `TSGV` preamble and return `(dir_offset, num_clusters, header_end_bytes)`.
pub fn parse_global_vec_preamble(bytes: &[u8]) -> Result<(u64, u32, u64)> {
    if bytes.len() < GLOBAL_VEC_PREAMBLE_LEN {
        return Err(Error::Format("truncated g/vec_ivf.bin preamble".into()));
    }
    if &bytes[0..4] != MAGIC_GLOBAL_VEC {
        return Err(Error::Format("bad g/vec_ivf.bin magic".into()));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != GLOBAL_VEC_VERSION {
        return Err(Error::Format(format!(
            "unsupported g/vec_ivf.bin version {version}"
        )));
    }
    let num_clusters = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
    let dir_offset = u64::from_le_bytes(bytes[56..64].try_into().unwrap());
    let dir_bytes = (num_clusters as u64)
        .checked_mul(GLOBAL_VEC_DIR_ENTRY_LEN as u64)
        .ok_or_else(|| Error::Format("g/vec_ivf.bin directory size overflow".into()))?;
    let header_end = dir_offset
        .checked_add(dir_bytes)
        .ok_or_else(|| Error::Format("g/vec_ivf.bin header end overflow".into()))?;
    Ok((dir_offset, num_clusters, header_end))
}

/// Decode the header, coarse centroids, optional hash-vec metadata, and `16 B * K` cluster
/// directory from a prefix buffer covering `[0..dir_offset + K * 16]`.
pub fn decode_global_vec_header(bytes: &[u8]) -> Result<GlobalVecHeader> {
    let (dir_offset, num_clusters, header_end) = parse_global_vec_preamble(bytes)?;
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let total_docs = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let num_vecs = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let src_dim = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let dim = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let padded_dim = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let default_nprobe = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
    let header_comp_len = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    let header_raw_len = u64::from_le_bytes(bytes[48..56].try_into().unwrap());

    if dim == 0 || padded_dim < dim || padded_dim % 64 != 0 {
        return Err(Error::Format(format!(
            "invalid g/vec_ivf.bin dimensions dim={dim} padded_dim={padded_dim}"
        )));
    }
    let expected_dir_off = (GLOBAL_VEC_PREAMBLE_LEN as u64)
        .checked_add(header_comp_len)
        .ok_or_else(|| Error::Format("g/vec_ivf.bin header_comp_len overflow".into()))?;
    if dir_offset != expected_dir_off {
        return Err(Error::Format("g/vec_ivf.bin dir_offset mismatch".into()));
    }
    if (header_end as usize) > bytes.len() {
        return Err(Error::Format(format!(
            "truncated g/vec_ivf.bin header+dir: have {}, need {header_end}",
            bytes.len()
        )));
    }

    let hdr_raw = codec::decompress(
        &bytes[GLOBAL_VEC_PREAMBLE_LEN..dir_offset as usize],
        header_raw_len as usize,
    )?;
    if hdr_raw.len() != header_raw_len as usize {
        return Err(Error::Format("g/vec_ivf.bin header raw_len mismatch".into()));
    }

    let mut pos = 0usize;
    fn take<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
        let end = pos
            .checked_add(n)
            .ok_or_else(|| Error::Format("g/vec_ivf.bin header cursor overflow".into()))?;
        if end > buf.len() {
            return Err(Error::Format("truncated g/vec_ivf.bin header payload".into()));
        }
        let s = &buf[*pos..end];
        *pos = end;
        Ok(s)
    }

    let mut store_id = [0u8; 16];
    store_id.copy_from_slice(take(&hdr_raw, &mut pos, 16)?);
    let rotation_seed = u64::from_le_bytes(take(&hdr_raw, &mut pos, 8)?.try_into().unwrap());
    let proj_seed = u64::from_le_bytes(take(&hdr_raw, &mut pos, 8)?.try_into().unwrap());

    let dim_u = dim as usize;
    let k = num_clusters as usize;
    let mut global_mean = Vec::with_capacity(dim_u);
    for ch in take(&hdr_raw, &mut pos, dim_u * 4)?.chunks_exact(4) {
        global_mean.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    let mut centroid_scales = Vec::with_capacity(k);
    for ch in take(&hdr_raw, &mut pos, k * 4)?.chunks_exact(4) {
        centroid_scales.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    let c_bytes = k
        .checked_mul(dim_u)
        .ok_or_else(|| Error::Format("g/vec_ivf.bin centroid bytes overflow".into()))?;
    let centroids_i8: Vec<i8> = take(&hdr_raw, &mut pos, c_bytes)?
        .iter()
        .map(|&b| b as i8)
        .collect();
    let mut half_centroid_norms2 = Vec::with_capacity(k);
    for c in 0..k {
        let sc = centroid_scales[c];
        let ci = &centroids_i8[c * dim_u..(c + 1) * dim_u];
        let mut n2 = 0.0f32;
        for d in 0..dim_u {
            let v = global_mean[d] + (ci[d] as f32) * sc;
            n2 += v * v;
        }
        half_centroid_norms2.push(0.5 * n2);
    }

    let mut trigram_idf = Vec::new();
    let mut common_dfs = Vec::new();
    if (flags & FLAG_GLOBAL_VEC_HASH) != 0 {
        let tri_slots = u32::from_le_bytes(take(&hdr_raw, &mut pos, 4)?.try_into().unwrap()) as usize;
        trigram_idf.reserve(tri_slots);
        for ch in take(&hdr_raw, &mut pos, tri_slots * 4)?.chunks_exact(4) {
            trigram_idf.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        let n_common =
            u32::from_le_bytes(take(&hdr_raw, &mut pos, 4)?.try_into().unwrap()) as usize;
        common_dfs.reserve(n_common);
        for ch in take(&hdr_raw, &mut pos, n_common * 12)?.chunks_exact(12) {
            let h = u64::from_le_bytes(ch[0..8].try_into().unwrap());
            let df = u32::from_le_bytes(ch[8..12].try_into().unwrap());
            common_dfs.push((h, df));
        }
    }

    let mut clusters = Vec::with_capacity(k);
    let dir_slice = &bytes[dir_offset as usize..header_end as usize];
    for ch in dir_slice.chunks_exact(GLOBAL_VEC_DIR_ENTRY_LEN) {
        let offset = u64::from_le_bytes(ch[0..8].try_into().unwrap());
        let comp_len = u32::from_le_bytes(ch[8..12].try_into().unwrap());
        let count = u32::from_le_bytes(ch[12..16].try_into().unwrap());
        clusters.push(GlobalVecClusterMeta {
            offset,
            comp_len,
            count,
        });
    }

    let align = GLOBAL_VEC_DATA_ALIGN as u64;
    let data_start = header_end.div_ceil(align) * align;

    Ok(GlobalVecHeader {
        version,
        flags,
        total_docs,
        num_vecs,
        src_dim,
        dim,
        padded_dim,
        num_clusters,
        default_nprobe,
        store_id,
        rotation_seed,
        proj_seed,
        dir_offset,
        data_start,
        global_mean,
        centroid_scales,
        centroids_i8,
        half_centroid_norms2,
        trigram_idf,
        common_dfs,
        clusters,
    })
}

/// Decompress and decode one cluster payload (`[raw_len: u32][zstd-6 frame]`).
pub fn decode_global_vec_cluster(
    buf: &[u8],
    count: usize,
    padded_dim: usize,
) -> Result<GlobalVecCluster> {
    if count == 0 {
        return Ok(GlobalVecCluster {
            doc_ids: Vec::new(),
            alphas_f32: Vec::new(),
            codes_fs: Vec::new(),
            mag_b0: Vec::new(),
            mag_b1: Vec::new(),
        });
    }
    if buf.len() < 4 {
        return Err(Error::Format("truncated global vec cluster payload".into()));
    }
    let raw_len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let raw = codec::decompress(&buf[4..], raw_len)?;
    if raw.len() != raw_len {
        return Err(Error::Format("global vec cluster raw_len mismatch".into()));
    }

    let mut pos = 0usize;
    let mut doc_ids = Vec::with_capacity(count);
    let mut prev = 0u32;
    for _ in 0..count {
        let delta = read_varint_u32_checked(&raw, &mut pos)?;
        let d = prev
            .checked_add(delta)
            .ok_or_else(|| Error::Format("global vec doc_id overflow".into()))?;
        prev = d;
        doc_ids.push(d);
    }

    let alpha_bytes = count * 2;
    let bpp = padded_dim / 8;
    let n_blocks = count.div_ceil(FASTSCAN_BLOCK);
    let fs_bytes = n_blocks * bpp * FASTSCAN_BLOCK;
    let plane_bytes = count * bpp;
    let need = pos + alpha_bytes + fs_bytes + 2 * plane_bytes;
    if need > raw.len() {
        return Err(Error::Format("truncated global vec cluster body".into()));
    }

    let mut alphas_f32 = Vec::with_capacity(count);
    for ch in raw[pos..pos + alpha_bytes].chunks_exact(2) {
        let h = u16::from_le_bytes([ch[0], ch[1]]);
        alphas_f32.push(f16_to_f32(h));
    }
    pos += alpha_bytes;
    let codes_fs = raw[pos..pos + fs_bytes].to_vec();
    pos += fs_bytes;
    let mag_b0 = raw[pos..pos + plane_bytes].to_vec();
    pos += plane_bytes;
    let mag_b1 = raw[pos..pos + plane_bytes].to_vec();

    Ok(GlobalVecCluster {
        doc_ids,
        alphas_f32,
        codes_fs,
        mag_b0,
        mag_b1,
    })
}

/// Encode one cluster's vectors with `ExtRaBitQ3` + zstd-6 (prepended by 4-byte LE `raw_len`).
fn encode_global_vec_cluster(
    dim: usize,
    padded_dim: usize,
    centroid_f32: &[f32],
    rotor: &GlobalFwhtRotor,
    mut members: Vec<(u32, Vec<f32>)>,
) -> Result<(u32, Vec<u8>)> {
    if members.is_empty() {
        return Ok((0, Vec::new()));
    }
    members.sort_unstable_by_key(|(d, _)| *d);
    let count = members.len();
    let bpp = padded_dim / 8;
    let n_blocks = count.div_ceil(FASTSCAN_BLOCK);

    let mut alphas_f16 = Vec::with_capacity(count);
    let mut sign_fs = vec![0u8; n_blocks * bpp * FASTSCAN_BLOCK];
    let mut mag_b0 = vec![0u8; count * bpp];
    let mut mag_b1 = vec![0u8; count * bpp];
    let mut rot_buf = vec![0.0f32; padded_dim];

    for (vi, (_, v)) in members.iter().enumerate() {
        for d in 0..dim {
            rot_buf[d] = v[d] - centroid_f32[d];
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
        let blk_base = blk * bpp * FASTSCAN_BLOCK;
        let m_base = vi * bpp;

        for br in 0..bpp {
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

    let mut raw = Vec::with_capacity(
        count * 4 + sign_fs.len() + mag_b0.len() + mag_b1.len() + count * 2,
    );
    let mut prev_d = 0u32;
    for (d, _) in &members {
        write_varint_u32(*d - prev_d, &mut raw);
        prev_d = *d;
    }
    for &af in &alphas_f16 {
        raw.extend_from_slice(&af.to_le_bytes());
    }
    raw.extend_from_slice(&sign_fs);
    raw.extend_from_slice(&mag_b0);
    raw.extend_from_slice(&mag_b1);

    let raw_len = u32::try_from(raw.len())
        .map_err(|_| Error::Format("global vec cluster raw_len overflow".into()))?;
    let comp = codec::compress(&raw, 6)?;
    let mut payload = Vec::with_capacity(4 + comp.len());
    payload.extend_from_slice(&raw_len.to_le_bytes());
    payload.extend_from_slice(&comp);
    Ok((count as u32, payload))
}

/// Same encoder operating directly on slices of `(doc_id, &[f32])` without cloning vectors.
fn encode_global_vec_cluster_refs(
    dim: usize,
    padded_dim: usize,
    centroid_f32: &[f32],
    rotor: &GlobalFwhtRotor,
    vecs: &[f32],
    doc_ids: &[u32],
    indices: &[usize],
) -> Result<(u32, Vec<u8>)> {
    if indices.is_empty() {
        return Ok((0, Vec::new()));
    }
    let mut sorted: Vec<usize> = indices.to_vec();
    sorted.sort_unstable_by_key(|&vi| (doc_ids[vi], vi));

    let count = sorted.len();
    let bpp = padded_dim / 8;
    let n_blocks = count.div_ceil(FASTSCAN_BLOCK);

    let mut alphas_f16 = Vec::with_capacity(count);
    let mut sign_fs = vec![0u8; n_blocks * bpp * FASTSCAN_BLOCK];
    let mut mag_b0 = vec![0u8; count * bpp];
    let mut mag_b1 = vec![0u8; count * bpp];
    let mut rot_buf = vec![0.0f32; padded_dim];

    for (pos_i, &vi) in sorted.iter().enumerate() {
        let v = &vecs[vi * dim..(vi + 1) * dim];
        for d in 0..dim {
            rot_buf[d] = v[d] - centroid_f32[d];
        }
        for x in &mut rot_buf[dim..padded_dim] {
            *x = 0.0;
        }
        rotor.rotate_inplace(&mut rot_buf);

        let norm2 = norm2_f32(&rot_buf);
        let sigma = (norm2 / (padded_dim as f32)).sqrt().max(1e-12);
        let inv = 1.0 / (EXT3_DELTA * sigma);
        let mut ru = 0.0f32;

        let blk = pos_i / FASTSCAN_BLOCK;
        let lane = pos_i % FASTSCAN_BLOCK;
        let blk_base = blk * bpp * FASTSCAN_BLOCK;
        let m_base = pos_i * bpp;

        for br in 0..bpp {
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

    let mut raw = Vec::with_capacity(
        count * 4 + sign_fs.len() + mag_b0.len() + mag_b1.len() + count * 2,
    );
    let mut prev_d = 0u32;
    for &vi in &sorted {
        let d = doc_ids[vi];
        write_varint_u32(d - prev_d, &mut raw);
        prev_d = d;
    }
    for &af in &alphas_f16 {
        raw.extend_from_slice(&af.to_le_bytes());
    }
    raw.extend_from_slice(&sign_fs);
    raw.extend_from_slice(&mag_b0);
    raw.extend_from_slice(&mag_b1);

    let raw_len = u32::try_from(raw.len())
        .map_err(|_| Error::Format("global vec cluster raw_len overflow".into()))?;
    let comp = codec::compress(&raw, 6)?;
    let mut payload = Vec::with_capacity(4 + comp.len());
    payload.extend_from_slice(&raw_len.to_le_bytes());
    payload.extend_from_slice(&comp);
    Ok((count as u32, payload))
}

// ============================================================================
// Fast K-Means++ Training, Quantized Centroids & Nearest-Neighbor Tour Ordering
// ============================================================================

struct TrainedCodebook {
    global_mean: Vec<f32>,
    centroid_scales: Vec<f32>,
    centroids_i8: Vec<i8>,
    centroids_f32: Vec<f32>,
    /// `0.5 * ||c_k - global_mean||^2` per centroid for exact centered `i8` Voronoi assignment.
    half_delta_norms2: Vec<f32>,
}

/// Quantize a centered vector `x - global_mean` to `i8` and assign to the exact nearest centroid
/// minimizing `||x' - d_k||^2 = ||x'||^2 + ||d_k||^2 - 2 <x', d_k>` via 4-row NEON `i8` dot.
#[inline]
fn assign_nearest_centroid_i8(
    v: &[f32],
    cb: &TrainedCodebook,
    dim: usize,
    k: usize,
    tmp_centered: &mut [f32],
    tmp_i8: &mut [i8],
) -> usize {
    if k <= 1 {
        return 0;
    }
    for d in 0..dim {
        tmp_centered[d] = v[d] - cb.global_mean[d];
    }
    let sx = quantize_i8(tmp_centered, tmp_i8);
    if sx <= 1e-12 {
        // Vector equals global_mean: pick centroid with smallest `||c_k - mean||^2`.
        let mut best_c = 0usize;
        let mut best_n = f32::INFINITY;
        for c in 0..k {
            if cb.half_delta_norms2[c] < best_n {
                best_n = cb.half_delta_norms2[c];
                best_c = c;
            }
        }
        return best_c;
    }

    let inv_sx = 1.0f32 / sx;
    let ci8 = cb.centroids_i8.as_slice();
    let scales = cb.centroid_scales.as_slice();
    let hdn2 = cb.half_delta_norms2.as_slice();

    let mut best_c = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut c = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        while c + 4 <= k {
            let b0 = &ci8[c * dim..(c + 1) * dim];
            let b1 = &ci8[(c + 1) * dim..(c + 2) * dim];
            let b2 = &ci8[(c + 2) * dim..(c + 3) * dim];
            let b3 = &ci8[(c + 3) * dim..(c + 4) * dim];
            let dots = unsafe { dot_i8_4rows_neon(tmp_i8, b0, b1, b2, b3) };
            for j in 0..4 {
                let ci = c + j;
                let s = (dots[j] as f32) * scales[ci] - hdn2[ci] * inv_sx;
                if s > best_score {
                    best_score = s;
                    best_c = ci;
                }
            }
            c += 4;
        }
        while c < k {
            let b = &ci8[c * dim..(c + 1) * dim];
            let d = unsafe { dot_i8_1row_neon(tmp_i8, b) };
            let s = (d as f32) * scales[c] - hdn2[c] * inv_sx;
            if s > best_score {
                best_score = s;
                best_c = c;
            }
            c += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        while c < k {
            let b = &ci8[c * dim..(c + 1) * dim];
            let d = dot_i8_scalar(tmp_i8, b);
            let s = (d as f32) * scales[c] - hdn2[c] * inv_sx;
            if s > best_score {
                best_score = s;
                best_c = c;
            }
            c += 1;
        }
    }
    best_c
}

fn build_codebook_from_centroids(
    dim: usize,
    k: usize,
    global_mean: Vec<f32>,
    centroids_f32: &[f32],
) -> TrainedCodebook {
    let mut centroid_scales = vec![0.0f32; k];
    let mut centroids_i8 = vec![0i8; k * dim];
    let mut q_centroids = vec![0.0f32; k * dim];
    let mut half_delta_norms2 = vec![0.0f32; k];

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
        let mut dn2 = 0.0f32;
        if scale > 0.0 {
            let inv = 1.0 / scale;
            for d in 0..dim {
                let q = ((src[d] - global_mean[d]) * inv)
                    .round()
                    .clamp(-127.0, 127.0) as i8;
                dst_i8[d] = q;
                let delta = (q as f32) * scale;
                dn2 += delta * delta;
                dst_f[d] = global_mean[d] + delta;
            }
        } else {
            dst_f.copy_from_slice(&global_mean);
        }
        half_delta_norms2[c] = 0.5 * dn2;
    }

    TrainedCodebook {
        global_mean,
        centroid_scales,
        centroids_i8,
        centroids_f32: q_centroids,
        half_delta_norms2,
    }
}

/// Two-level coarse-to-fine centroid index used ONLY during build-time Lloyd's & full-corpus
/// Voronoi assignment when `K >= 512`, giving a ~5-8x build speedup with >99.9% exact Voronoi
/// assignment parity.
struct SuperCentroidIndex {
    super_k: usize,
    /// `super_k * dim` quantized `i8` super-centroids (centered around `global_mean`).
    super_i8: Vec<i8>,
    super_scales: Vec<f32>,
    super_half_dn2: Vec<f32>,
    /// Member fine centroid indices `0..K` per super-cluster.
    buckets: Vec<Vec<usize>>,
}

impl SuperCentroidIndex {
    fn build(cb: &TrainedCodebook, dim: usize) -> Option<Self> {
        let k = cb.centroid_scales.len();
        if k < 512 {
            return None;
        }
        let super_k = ((k as f64).sqrt().round() as usize).clamp(32, 96).min(k);
        // Seed super-centroids evenly across NN-ordered / initial centroids.
        let mut s_f32 = vec![0.0f32; super_k * dim];
        for sc in 0..super_k {
            let src_c = (sc * k) / super_k;
            s_f32[sc * dim..(sc + 1) * dim]
                .copy_from_slice(&cb.centroids_f32[src_c * dim..(src_c + 1) * dim]);
        }

        // 3 fast Lloyd iterations over the K fine centroids to balance super-buckets.
        let mut assigns = vec![0usize; k];
        for _ in 0..3 {
            let mut s_norms2 = vec![0.0f32; super_k];
            for sc in 0..super_k {
                s_norms2[sc] = norm2_f32(&s_f32[sc * dim..(sc + 1) * dim]);
            }
            for c in 0..k {
                let cv = &cb.centroids_f32[c * dim..(c + 1) * dim];
                let mut best_sc = 0usize;
                let mut best_d = f32::INFINITY;
                for sc in 0..super_k {
                    let d = s_norms2[sc] - 2.0 * dot_f32(cv, &s_f32[sc * dim..(sc + 1) * dim]);
                    if d < best_d {
                        best_d = d;
                        best_sc = sc;
                    }
                }
                assigns[c] = best_sc;
            }
            let mut sums = vec![0.0f32; super_k * dim];
            let mut cnts = vec![0u32; super_k];
            for c in 0..k {
                let sc = assigns[c];
                let cv = &cb.centroids_f32[c * dim..(c + 1) * dim];
                let dst = &mut sums[sc * dim..(sc + 1) * dim];
                for d in 0..dim {
                    dst[d] += cv[d];
                }
                cnts[sc] += 1;
            }
            for sc in 0..super_k {
                if cnts[sc] > 0 {
                    let inv = 1.0f32 / (cnts[sc] as f32);
                    let src = &sums[sc * dim..(sc + 1) * dim];
                    let dst = &mut s_f32[sc * dim..(sc + 1) * dim];
                    for d in 0..dim {
                        dst[d] = src[d] * inv;
                    }
                }
            }
        }

        let scb = build_codebook_from_centroids(dim, super_k, cb.global_mean.clone(), &s_f32);
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); super_k];
        for c in 0..k {
            let cv = &cb.centroids_f32[c * dim..(c + 1) * dim];
            let mut best_sc = 0usize;
            let mut best_d = f32::INFINITY;
            for sc in 0..super_k {
                let sv = &scb.centroids_f32[sc * dim..(sc + 1) * dim];
                let d = norm2_f32(sv) - 2.0 * dot_f32(cv, sv);
                if d < best_d {
                    best_d = d;
                    best_sc = sc;
                }
            }
            buckets[best_sc].push(c);
        }
        Some(Self {
            super_k,
            super_i8: scb.centroids_i8,
            super_scales: scb.centroid_scales,
            super_half_dn2: scb.half_delta_norms2,
            buckets,
        })
    }

    #[inline]
    fn assign_i8(&self, q_i8: &[i8], sx: f32, cb: &TrainedCodebook, dim: usize, probe_super: usize) -> usize {
        if sx <= 1e-12 {
            return 0;
        }
        let inv_sx = 1.0f32 / sx;
        let sk = self.super_k;
        let mut top_s: [(usize, f32); 96] = [(0, f32::NEG_INFINITY); 96];
        debug_assert!(sk <= 96);

        let si8 = self.super_i8.as_slice();
        let sscales = self.super_scales.as_slice();
        let shdn2 = self.super_half_dn2.as_slice();
        let mut sc = 0usize;
        #[cfg(target_arch = "aarch64")]
        {
            while sc + 4 <= sk {
                let dots = unsafe {
                    dot_i8_4rows_neon(
                        q_i8,
                        &si8[sc * dim..(sc + 1) * dim],
                        &si8[(sc + 1) * dim..(sc + 2) * dim],
                        &si8[(sc + 2) * dim..(sc + 3) * dim],
                        &si8[(sc + 3) * dim..(sc + 4) * dim],
                    )
                };
                for j in 0..4 {
                    let idx = sc + j;
                    top_s[idx] = (idx, (dots[j] as f32) * sscales[idx] - shdn2[idx] * inv_sx);
                }
                sc += 4;
            }
            while sc < sk {
                let d = unsafe { dot_i8_1row_neon(q_i8, &si8[sc * dim..(sc + 1) * dim]) };
                top_s[sc] = (sc, (d as f32) * sscales[sc] - shdn2[sc] * inv_sx);
                sc += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            while sc < sk {
                let d = dot_i8_scalar(q_i8, &si8[sc * dim..(sc + 1) * dim]);
                top_s[sc] = (sc, (d as f32) * sscales[sc] - shdn2[sc] * inv_sx);
                sc += 1;
            }
        }

        let ps = probe_super.min(sk);
        let slice = &mut top_s[..sk];
        if sk > ps {
            slice.select_nth_unstable_by(ps, |a, b| b.1.total_cmp(&a.1));
        }

        let ci8 = cb.centroids_i8.as_slice();
        let scales = cb.centroid_scales.as_slice();
        let hdn2 = cb.half_delta_norms2.as_slice();
        let mut best_c = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        for &(sbi, _) in &slice[..ps] {
            let members = &self.buckets[sbi];
            let m = members.len();
            let mut mi = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                while mi + 4 <= m {
                    let c0 = members[mi];
                    let c1 = members[mi + 1];
                    let c2 = members[mi + 2];
                    let c3 = members[mi + 3];
                    let dots = unsafe {
                        dot_i8_4rows_neon(
                            q_i8,
                            &ci8[c0 * dim..(c0 + 1) * dim],
                            &ci8[c1 * dim..(c1 + 1) * dim],
                            &ci8[c2 * dim..(c2 + 1) * dim],
                            &ci8[c3 * dim..(c3 + 1) * dim],
                        )
                    };
                    let cs = [c0, c1, c2, c3];
                    for j in 0..4 {
                        let ci = cs[j];
                        let s = (dots[j] as f32) * scales[ci] - hdn2[ci] * inv_sx;
                        if s > best_score {
                            best_score = s;
                            best_c = ci;
                        }
                    }
                    mi += 4;
                }
                while mi < m {
                    let ci = members[mi];
                    let d = unsafe { dot_i8_1row_neon(q_i8, &ci8[ci * dim..(ci + 1) * dim]) };
                    let s = (d as f32) * scales[ci] - hdn2[ci] * inv_sx;
                    if s > best_score {
                        best_score = s;
                        best_c = ci;
                    }
                    mi += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                while mi < m {
                    let ci = members[mi];
                    let d = dot_i8_scalar(q_i8, &ci8[ci * dim..(ci + 1) * dim]);
                    let s = (d as f32) * scales[ci] - hdn2[ci] * inv_sx;
                    if s > best_score {
                        best_score = s;
                        best_c = ci;
                    }
                    mi += 1;
                }
            }
        }
        best_c
    }
}

/// Reorder centroids along a greedy nearest-neighbor tour so spatially adjacent clusters are stored
/// contiguously in `g/vec_ivf.bin` (improves range coalescing on cold GETs and L2 locality on warm).
fn reorder_centroids_nn_tour(dim: usize, k: usize, centroids: &mut [f32]) {
    if k <= 2 {
        return;
    }
    // Quantize centroids to i8 for 4x faster tour construction.
    let mut c_i8 = vec![0i8; k * dim];
    let mut c_sc = vec![0.0f32; k];
    for c in 0..k {
        c_sc[c] = quantize_i8(
            &centroids[c * dim..(c + 1) * dim],
            &mut c_i8[c * dim..(c + 1) * dim],
        );
    }
    let mut remaining: Vec<usize> = (1..k).collect();
    let mut order = Vec::with_capacity(k);
    let mut cur = 0usize;
    order.push(0);
    while !remaining.is_empty() {
        let q = &c_i8[cur * dim..(cur + 1) * dim];
        let mut best_pos = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (pos, &j) in remaining.iter().enumerate() {
            #[cfg(target_arch = "aarch64")]
            let d = unsafe { dot_i8_1row_neon(q, &c_i8[j * dim..(j + 1) * dim]) };
            #[cfg(not(target_arch = "aarch64"))]
            let d = dot_i8_scalar(q, &c_i8[j * dim..(j + 1) * dim]);
            let s = (d as f32) * c_sc[j];
            if s > best_s {
                best_s = s;
                best_pos = pos;
            }
        }
        cur = remaining.swap_remove(best_pos);
        order.push(cur);
    }
    let mut reordered = vec![0.0f32; k * dim];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        reordered[new_idx * dim..(new_idx + 1) * dim]
            .copy_from_slice(&centroids[old_idx * dim..(old_idx + 1) * dim]);
    }
    centroids.copy_from_slice(&reordered);
}

/// Train `K` coarse centroids from a flat `sample` matrix (`ns * dim` floats) using parallel
/// k-means++ seeding + NEON-accelerated `i8` Lloyd's iterations, then apply NN tour ordering.
fn train_codebook_from_sample(
    dim: usize,
    k: usize,
    global_mean: Vec<f32>,
    sample: &[f32],
    kmeans_iters: usize,
) -> TrainedCodebook {
    let ns = sample.len() / dim;
    if k <= 1 || ns == 0 {
        let mut c = vec![0.0f32; dim];
        c.copy_from_slice(&global_mean);
        return build_codebook_from_centroids(dim, 1, global_mean, &c);
    }

    let eff_k = k.min(ns);
    let mut centroids_f32 = vec![0.0f32; eff_k * dim];

    // 1. Fast k-means++ seeding over a bounded seed subset (up to 16k points; for large K
    //    this keeps seeding ~1-2s while still sampling well-separated seeds across all clusters).
    let seed_cap = (eff_k * 4).clamp(4_096, 16_384);
    let seed_step = (ns / seed_cap).max(1);
    let seed_ids: Vec<usize> = (0..ns).step_by(seed_step).collect();
    let n_seed = seed_ids.len();
    let seed_norms2: Vec<f32> = seed_ids
        .iter()
        .map(|&si| norm2_f32(&sample[si * dim..(si + 1) * dim]))
        .collect();

    let mut st = 0xCAFE_BABE_1234_5678u64 ^ (dim as u64) ^ ((eff_k as u64) << 16);
    let first = seed_ids[(splitmix64(&mut st) as usize) % n_seed];
    centroids_f32[0..dim].copy_from_slice(&sample[first * dim..(first + 1) * dim]);

    let mut min_d = vec![f32::INFINITY; n_seed];
    for c in 1..eff_k {
        let prev = &centroids_f32[(c - 1) * dim..c * dim];
        let prev_n2 = norm2_f32(prev);
        #[cfg(feature = "parallel")]
        let sum_d: f64 = if n_seed >= 4096 {
            min_d
                .par_iter_mut()
                .enumerate()
                .map(|(idx, md)| {
                    let si = seed_ids[idx];
                    let v = &sample[si * dim..(si + 1) * dim];
                    let d2 = (seed_norms2[idx] + prev_n2 - 2.0 * dot_f32(v, prev)).max(0.0);
                    if d2 < *md {
                        *md = d2;
                    }
                    *md as f64
                })
                .sum()
        } else {
            let mut s = 0.0f64;
            for (idx, md) in min_d.iter_mut().enumerate() {
                let si = seed_ids[idx];
                let v = &sample[si * dim..(si + 1) * dim];
                let d2 = (seed_norms2[idx] + prev_n2 - 2.0 * dot_f32(v, prev)).max(0.0);
                if d2 < *md {
                    *md = d2;
                }
                s += *md as f64;
            }
            s
        };
        #[cfg(not(feature = "parallel"))]
        let sum_d: f64 = {
            let mut s = 0.0f64;
            for (idx, md) in min_d.iter_mut().enumerate() {
                let si = seed_ids[idx];
                let v = &sample[si * dim..(si + 1) * dim];
                let d2 = (seed_norms2[idx] + prev_n2 - 2.0 * dot_f32(v, prev)).max(0.0);
                if d2 < *md {
                    *md = d2;
                }
                s += *md as f64;
            }
            s
        };

        let target = ((splitmix64(&mut st) as f64) / (u64::MAX as f64)) * sum_d;
        let mut acc = 0.0f64;
        let mut pick = seed_ids[n_seed - 1];
        for (idx, &md) in min_d.iter().enumerate() {
            acc += md as f64;
            if acc >= target {
                pick = seed_ids[idx];
                break;
            }
        }
        centroids_f32[c * dim..(c + 1) * dim]
            .copy_from_slice(&sample[pick * dim..(pick + 1) * dim]);
    }

    // 2. Pre-center and quantize sample once for ultra-fast parallel NEON `i8` Lloyd's iterations.
    let mut sample_i8 = vec![0i8; ns * dim];
    let mut sample_scales = vec![0.0f32; ns];
    {
        let mut tmp = vec![0.0f32; dim];
        for si in 0..ns {
            let v = &sample[si * dim..(si + 1) * dim];
            for d in 0..dim {
                tmp[d] = v[d] - global_mean[d];
            }
            sample_scales[si] = quantize_i8(&tmp, &mut sample_i8[si * dim..(si + 1) * dim]);
        }
    }

    for _ in 0..kmeans_iters.max(1) {
        let cb = build_codebook_from_centroids(dim, eff_k, global_mean.clone(), &centroids_f32);
        let super_idx = SuperCentroidIndex::build(&cb, dim);
        let assign_sample = |si: usize| -> usize {
            let sx = sample_scales[si];
            if sx <= 1e-12 {
                return 0;
            }
            let q_sl = &sample_i8[si * dim..(si + 1) * dim];
            if let Some(ref sidx) = super_idx {
                return sidx.assign_i8(q_sl, sx, &cb, dim, 12);
            }
            let inv_sx = 1.0f32 / sx;
            let ci8 = cb.centroids_i8.as_slice();
            let scales = cb.centroid_scales.as_slice();
            let hdn2 = cb.half_delta_norms2.as_slice();
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            let mut c = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                while c + 4 <= eff_k {
                    let dots = unsafe {
                        dot_i8_4rows_neon(
                            q_sl,
                            &ci8[c * dim..(c + 1) * dim],
                            &ci8[(c + 1) * dim..(c + 2) * dim],
                            &ci8[(c + 2) * dim..(c + 3) * dim],
                            &ci8[(c + 3) * dim..(c + 4) * dim],
                        )
                    };
                    for j in 0..4 {
                        let ci = c + j;
                        let s = (dots[j] as f32) * scales[ci] - hdn2[ci] * inv_sx;
                        if s > best_s {
                            best_s = s;
                            best_c = ci;
                        }
                    }
                    c += 4;
                }
                while c < eff_k {
                    let d = unsafe { dot_i8_1row_neon(q_sl, &ci8[c * dim..(c + 1) * dim]) };
                    let s = (d as f32) * scales[c] - hdn2[c] * inv_sx;
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                    c += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                while c < eff_k {
                    let d = dot_i8_scalar(q_sl, &ci8[c * dim..(c + 1) * dim]);
                    let s = (d as f32) * scales[c] - hdn2[c] * inv_sx;
                    if s > best_s {
                        best_s = s;
                        best_c = c;
                    }
                    c += 1;
                }
            }
            best_c
        };

        #[cfg(feature = "parallel")]
        let assigns: Vec<usize> = (0..ns).into_par_iter().map(assign_sample).collect();
        #[cfg(not(feature = "parallel"))]
        let assigns: Vec<usize> = (0..ns).map(assign_sample).collect();

        let mut sums = vec![0.0f32; eff_k * dim];
        let mut cnts = vec![0u32; eff_k];
        for (si, &c) in assigns.iter().enumerate() {
            let v = &sample[si * dim..(si + 1) * dim];
            let dst = &mut sums[c * dim..(c + 1) * dim];
            for d in 0..dim {
                dst[d] += v[d];
            }
            cnts[c] += 1;
        }
        for c in 0..eff_k {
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

    // 3. Order centroids along a greedy NN tour for cold range coalescing & warm L2 locality.
    reorder_centroids_nn_tour(dim, eff_k, &mut centroids_f32);
    build_codebook_from_centroids(dim, eff_k, global_mean, &centroids_f32)
}

#[allow(clippy::too_many_arguments)]
fn assemble_global_vec_bytes(
    flags: u32,
    total_docs: u32,
    num_vecs: u32,
    src_dim: u32,
    dim: u32,
    padded_dim: u32,
    default_nprobe: u32,
    store_id: [u8; 16],
    rotation_seed: u64,
    proj_seed: u64,
    cb: &TrainedCodebook,
    trigram_idf: &[f32],
    common_dfs: &[(u64, u32)],
    cluster_payloads: Vec<(u32, Vec<u8>)>,
) -> Result<(Vec<u8>, u64, u64, u64)> {
    let k = cb.centroid_scales.len();
    let dim_u = dim as usize;

    let mut hdr_raw = Vec::with_capacity(
        32 + dim_u * 4 + k * (4 + dim_u) + trigram_idf.len() * 4 + common_dfs.len() * 12 + 16,
    );
    hdr_raw.extend_from_slice(&store_id);
    hdr_raw.extend_from_slice(&rotation_seed.to_le_bytes());
    hdr_raw.extend_from_slice(&proj_seed.to_le_bytes());
    for &x in &cb.global_mean {
        hdr_raw.extend_from_slice(&x.to_le_bytes());
    }
    for &s in &cb.centroid_scales {
        hdr_raw.extend_from_slice(&s.to_le_bytes());
    }
    hdr_raw.extend(cb.centroids_i8.iter().map(|&v| v as u8));
    if (flags & FLAG_GLOBAL_VEC_HASH) != 0 {
        hdr_raw.extend_from_slice(&(trigram_idf.len() as u32).to_le_bytes());
        for &x in trigram_idf {
            hdr_raw.extend_from_slice(&x.to_le_bytes());
        }
        hdr_raw.extend_from_slice(&(common_dfs.len() as u32).to_le_bytes());
        for &(h, df) in common_dfs {
            hdr_raw.extend_from_slice(&h.to_le_bytes());
            hdr_raw.extend_from_slice(&df.to_le_bytes());
        }
    }
    let hdr_comp = codec::compress(&hdr_raw, 3)?;

    let dir_offset = (GLOBAL_VEC_PREAMBLE_LEN + hdr_comp.len()) as u64;
    let dir_bytes = (k as u64) * (GLOBAL_VEC_DIR_ENTRY_LEN as u64);
    let header_end = dir_offset + dir_bytes;
    let align = GLOBAL_VEC_DATA_ALIGN as u64;
    let data_start = header_end.div_ceil(align) * align;
    let pad_bytes = (data_start - header_end) as usize;

    let total_payload: usize = cluster_payloads.iter().map(|(_, p)| p.len()).sum();
    let mut out = Vec::with_capacity((data_start as usize) + total_payload);
    out.extend_from_slice(MAGIC_GLOBAL_VEC);
    out.extend_from_slice(&GLOBAL_VEC_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&total_docs.to_le_bytes());
    out.extend_from_slice(&num_vecs.to_le_bytes());
    out.extend_from_slice(&src_dim.to_le_bytes());
    out.extend_from_slice(&dim.to_le_bytes());
    out.extend_from_slice(&padded_dim.to_le_bytes());
    out.extend_from_slice(&(k as u32).to_le_bytes());
    out.extend_from_slice(&default_nprobe.to_le_bytes());
    out.extend_from_slice(&(hdr_comp.len() as u64).to_le_bytes());
    out.extend_from_slice(&(hdr_raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&dir_offset.to_le_bytes());
    debug_assert_eq!(out.len(), GLOBAL_VEC_PREAMBLE_LEN);

    out.extend_from_slice(&hdr_comp);
    let mut cur_off = data_start;
    for (count, p) in &cluster_payloads {
        let clen = u32::try_from(p.len())
            .map_err(|_| Error::Format("global vec cluster comp_len overflow".into()))?;
        out.extend_from_slice(&cur_off.to_le_bytes());
        out.extend_from_slice(&clen.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        cur_off += clen as u64;
    }
    if pad_bytes > 0 {
        out.resize(out.len() + pad_bytes, 0u8);
    }
    debug_assert_eq!(out.len() as u64, data_start);
    for (_, p) in cluster_payloads {
        out.extend_from_slice(&p);
    }
    Ok((out, dir_offset, dir_bytes, data_start))
}

/// Build an encoded `g/vec_ivf.bin` byte buffer directly from an in-memory `f32` embedding matrix
/// (`vecs.len() == doc_ids.len() * dim`). Ideal for dense embeddings and large-scale benchmarks.
pub fn build_global_vec_from_f32(
    dim: usize,
    vecs: &[f32],
    doc_ids: &[u32],
    opts: &GlobalVecBuildOptions,
) -> Result<Vec<u8>> {
    if dim == 0 {
        return Err(Error::InvalidInput("dim must be > 0".into()));
    }
    let n = doc_ids.len();
    if vecs.len() != n * dim {
        return Err(Error::InvalidInput(format!(
            "vecs length {} != doc_ids.len() ({n}) * dim ({dim})",
            vecs.len()
        )));
    }
    let padded_dim = global_vec_padded_dim(dim);
    let store_id = opts.store_id.unwrap_or([0x47u8; 16]);
    let total_docs = doc_ids.iter().copied().max().map(|m| m + 1).unwrap_or(0);

    if n == 0 {
        let cb = TrainedCodebook {
            global_mean: vec![0.0f32; dim],
            centroid_scales: Vec::new(),
            centroids_i8: Vec::new(),
            centroids_f32: Vec::new(),
            half_delta_norms2: Vec::new(),
        };
        let (bytes, _, _, _) = assemble_global_vec_bytes(
            0,
            0,
            0,
            dim as u32,
            dim as u32,
            padded_dim as u32,
            1,
            store_id,
            opts.rotation_seed,
            opts.proj_seed,
            &cb,
            &[],
            &[],
            Vec::new(),
        )?;
        return Ok(bytes);
    }

    let k = opts
        .num_clusters
        .unwrap_or_else(|| choose_global_vec_clusters(n))
        .clamp(1, n);
    let default_nprobe = opts
        .default_nprobe
        .unwrap_or_else(|| choose_global_vec_nprobe(k))
        .clamp(1, k);

    // 1. Global mean (parallel chunked reduction).
    let global_mean = {
        #[cfg(feature = "parallel")]
        let sum: Vec<f64> = vecs
            .par_chunks(dim * 2048)
            .map(|chunk| {
                let mut local = vec![0.0f64; dim];
                for v in chunk.chunks_exact(dim) {
                    for d in 0..dim {
                        local[d] += v[d] as f64;
                    }
                }
                local
            })
            .reduce(
                || vec![0.0f64; dim],
                |mut a, b| {
                    for d in 0..dim {
                        a[d] += b[d];
                    }
                    a
                },
            );
        #[cfg(not(feature = "parallel"))]
        let sum: Vec<f64> = {
            let mut local = vec![0.0f64; dim];
            for v in vecs.chunks_exact(dim) {
                for d in 0..dim {
                    local[d] += v[d] as f64;
                }
            }
            local
        };
        let inv_n = 1.0 / (n as f64);
        sum.into_iter().map(|x| (x * inv_n) as f32).collect::<Vec<f32>>()
    };

    // 2. Deterministic reservoir sample for k-means training.
    let target_sample = if opts.sample_size > 0 {
        opts.sample_size.min(n)
    } else {
        (k * 16).clamp(32_768, 65_536).min(n)
    };
    let sample_step = (n / target_sample.max(1)).max(1);
    let mut sample = Vec::with_capacity((n / sample_step + 1).min(target_sample) * dim);
    for vi in (0..n).step_by(sample_step).take(target_sample) {
        sample.extend_from_slice(&vecs[vi * dim..(vi + 1) * dim]);
    }

    // 3. Train coarse codebook.
    let cb = train_codebook_from_sample(dim, k, global_mean, &sample, opts.kmeans_iters);
    drop(sample);
    let eff_k = cb.centroid_scales.len();

    // 4. Assign all N vectors to nearest centroid in parallel using 2-level NEON `i8` dot.
    let super_idx = SuperCentroidIndex::build(&cb, dim);
    let assign_chunk = |chunk_idx: usize, chunk: &[f32]| -> Vec<u32> {
        let _ = chunk_idx;
        let m = chunk.len() / dim;
        let mut out = Vec::with_capacity(m);
        let mut tmp_c = vec![0.0f32; dim];
        let mut tmp_i8 = vec![0i8; dim];
        for i in 0..m {
            let v = &chunk[i * dim..(i + 1) * dim];
            let c = if let Some(ref sidx) = super_idx {
                for d in 0..dim {
                    tmp_c[d] = v[d] - cb.global_mean[d];
                }
                let sx = quantize_i8(&tmp_c, &mut tmp_i8);
                sidx.assign_i8(&tmp_i8, sx, &cb, dim, 12)
            } else {
                assign_nearest_centroid_i8(v, &cb, dim, eff_k, &mut tmp_c, &mut tmp_i8)
            };
            out.push(c as u32);
        }
        out
    };
    #[cfg(feature = "parallel")]
    let assigns: Vec<u32> = vecs
        .par_chunks(dim * 2048)
        .enumerate()
        .flat_map_iter(|(ci, ch)| assign_chunk(ci, ch))
        .collect();
    #[cfg(not(feature = "parallel"))]
    let assigns: Vec<u32> = vecs
        .chunks(dim * 2048)
        .enumerate()
        .flat_map(|(ci, ch)| assign_chunk(ci, ch))
        .collect();

    let mut members_by_cluster: Vec<Vec<usize>> = vec![Vec::new(); eff_k];
    for (vi, &c) in assigns.iter().enumerate() {
        members_by_cluster[c as usize].push(vi);
    }
    drop(assigns);

    // 5. Parallel `ExtRaBitQ3` encode + zstd-6 compress per cluster.
    let rotor = GlobalFwhtRotor::new(opts.rotation_seed, padded_dim);
    let enc_one = |(ci, members): (usize, &Vec<usize>)| -> Result<(u32, Vec<u8>)> {
        let cent = &cb.centroids_f32[ci * dim..(ci + 1) * dim];
        encode_global_vec_cluster_refs(dim, padded_dim, cent, &rotor, vecs, doc_ids, members)
    };
    #[cfg(feature = "parallel")]
    let cluster_payloads: Vec<(u32, Vec<u8>)> = members_by_cluster
        .par_iter()
        .enumerate()
        .map(enc_one)
        .collect::<Result<Vec<_>>>()?;
    #[cfg(not(feature = "parallel"))]
    let cluster_payloads: Vec<(u32, Vec<u8>)> = members_by_cluster
        .iter()
        .enumerate()
        .map(enc_one)
        .collect::<Result<Vec<_>>>()?;

    let (bytes, _, _, _) = assemble_global_vec_bytes(
        0,
        total_docs,
        n as u32,
        dim as u32,
        dim as u32,
        padded_dim as u32,
        default_nprobe as u32,
        store_id,
        opts.rotation_seed,
        opts.proj_seed,
        &cb,
        &[],
        &[],
        cluster_payloads,
    )?;
    Ok(bytes)
}

// ============================================================================
// Streaming Builder (`tsp build-global-vec`): Local or Remote R2 -> Local or Remote R2
// ============================================================================

struct StageDiskBudget {
    max_bytes: u64,
    cur_bytes: AtomicU64,
    peak_bytes: AtomicU64,
}

impl StageDiskBudget {
    fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            cur_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
        }
    }

    fn reserve(&self, add: u64) -> Result<()> {
        if add == 0 {
            return Ok(());
        }
        let next = self.cur_bytes.fetch_add(add, AtomicOrdering::SeqCst) + add;
        if next > self.max_bytes {
            self.cur_bytes.fetch_sub(add, AtomicOrdering::SeqCst);
            return Err(Error::InvalidInput(format!(
                "local disk budget exceeded ({next} > {} bytes); raise --max-local-gib",
                self.max_bytes
            )));
        }
        self.peak_bytes.fetch_max(next, AtomicOrdering::SeqCst);
        Ok(())
    }

    fn release(&self, sub: u64) {
        if sub > 0 {
            self.cur_bytes.fetch_sub(sub, AtomicOrdering::SeqCst);
        }
    }

    fn peak(&self) -> u64 {
        self.peak_bytes.load(AtomicOrdering::SeqCst)
    }
}

/// Unpack a single shard's `vectors.bin` into `(global_doc_id, vec_f32)` records, either pooled
/// per doc (`pool_docs = true`) or per chunk (`pool_docs = false`), applying optional SRHT
/// projection `src_dim -> target_dim`.
fn unpack_shard_vectors(
    vec_bytes: &[u8],
    doc_base: u32,
    shard_docs: u32,
    target_dim: usize,
    pool_docs: bool,
    proj_rotor: Option<&GlobalFwhtRotor>,
) -> Result<(Vec<f32>, Vec<(u32, Vec<f32>)>)> {
    let vd = decode_vectors(vec_bytes)?;
    let src_dim = vd.dim as usize;
    let stride = src_dim / 2;
    let max_vi = (vd.vectors_i4.len() / stride).min(vd.scales.len()).min(vd.vec_doc_ids.len());
    let mut scratch = proj_rotor.map(|r| vec![0.0f32; r.padded_dim()]);

    let mut project_and_norm = |v: &mut [f32]| -> Option<Vec<f32>> {
        if l2_normalize_slice(v) == 0.0 {
            return None;
        }
        if let (Some(rotor), Some(ref mut sc)) = (proj_rotor, scratch.as_mut()) {
            let mut out = vec![0.0f32; target_dim];
            if rotor.project_l2(v, sc, &mut out) == 0.0 {
                return None;
            }
            Some(out)
        } else {
            Some(v[..target_dim].to_vec())
        }
    };

    let mut out_vecs: Vec<(u32, Vec<f32>)> = Vec::new();
    if pool_docs {
        let mut by_doc: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        for vi in 0..max_vi {
            let ldid = vd.vec_doc_ids[vi];
            if ldid >= shard_docs {
                continue;
            }
            let sc = vd.scales[vi];
            let packed = &vd.vectors_i4[vi * stride..(vi + 1) * stride];
            let acc = by_doc.entry(ldid).or_insert_with(|| vec![0.0f32; src_dim]);
            for i in 0..stride {
                let b = packed[i];
                let lo = (((b << 4) as i8) >> 4) as f32;
                let hi = ((b as i8) >> 4) as f32;
                acc[2 * i] += lo * sc;
                acc[2 * i + 1] += hi * sc;
            }
        }
        out_vecs.reserve(by_doc.len());
        for (ldid, mut v) in by_doc {
            if let Some(proj) = project_and_norm(&mut v) {
                out_vecs.push((doc_base + ldid, proj));
            }
        }
    } else {
        out_vecs.reserve(max_vi);
        let mut tmp = vec![0.0f32; src_dim];
        for vi in 0..max_vi {
            let ldid = vd.vec_doc_ids[vi];
            if ldid >= shard_docs {
                continue;
            }
            let sc = vd.scales[vi];
            let packed = &vd.vectors_i4[vi * stride..(vi + 1) * stride];
            for i in 0..stride {
                let b = packed[i];
                let lo = (((b << 4) as i8) >> 4) as f32;
                let hi = ((b as i8) >> 4) as f32;
                tmp[2 * i] = lo * sc;
                tmp[2 * i + 1] = hi * sc;
            }
            if let Some(proj) = project_and_norm(&mut tmp) {
                out_vecs.push((doc_base + ldid, proj));
            }
        }
    }
    Ok((vd.trigram_idf, out_vecs))
}

/// Write a logical plain or sealed object to `sink`, honoring `part_size` (0 = single file),
/// `resume` (HEAD check), and `StreamBlockSealer` when `seal_key` is `Some`.
/// Returns `(plain_len, written_or_sealed_len, parts_total)`.
#[allow(clippy::too_many_arguments)]
fn write_object_to_sink<S: BlobSink>(
    sink: &S,
    rel_name: &str,
    plain: &[u8],
    part_size: u64,
    resume: bool,
    #[cfg(feature = "seal")] seal_ctx: Option<(&StoreKey, [u8; 16], usize)>,
    #[cfg(not(feature = "seal"))] _seal_ctx: Option<()>,
) -> Result<(u64, u64, u64)> {
    let plain_len = plain.len() as u64;

    #[cfg(feature = "seal")]
    let wire: Vec<u8> = if let Some((key, store_id, bsize)) = seal_ctx {
        if plain.is_empty() {
            Vec::new()
        } else {
            let mut sealer = StreamBlockSealer::new(key, store_id, bsize, rel_name)?;
            let n_blks = plain.len().div_ceil(bsize);
            let mut out = Vec::with_capacity(plain.len() + n_blks * crate::seal::SEAL_BLOCK_OVERHEAD);
            for chunk in plain.chunks(bsize) {
                sealer.seal_next_block(chunk, &mut out)?;
            }
            out
        }
    } else {
        plain.to_vec()
    };
    #[cfg(not(feature = "seal"))]
    let wire: &[u8] = plain;

    let total_wire = wire.len() as u64;
    if part_size == 0 {
        if resume && sink.head_len(rel_name)? == Some(total_wire) {
            sink.record_skipped();
        } else {
            sink.put_object(rel_name, &wire)?;
        }
        return Ok((plain_len, total_wire, 1));
    }

    let psize_usize = part_size as usize;
    let n_parts = if wire.is_empty() {
        1usize
    } else {
        wire.len().div_ceil(psize_usize)
    };
    for p in 0..n_parts {
        let start = p * psize_usize;
        let end = ((p + 1) * psize_usize).min(wire.len());
        let slice = &wire[start..end];
        let pname = part_object_name(rel_name, p as u32);
        if resume && sink.head_len(&pname)? == Some(slice.len() as u64) {
            sink.record_skipped();
        } else {
            sink.put_object(&pname, slice)?;
        }
    }
    Ok((plain_len, total_wire, n_parts as u64))
}

/// Build `g/vec_ivf.bin` + `g/vec_ivf.json` by streaming all `shard-NNNN/vectors.bin` from any
/// [`Blob`] source (`LocalBlob`, `HttpBlob`, `SealedBlob<B>`) to any [`BlobSink`] destination
/// (`LocalDirSink` or `HttpBlobSink`) within `--max-local-gib` local disk.
pub fn build_global_vec_streaming<B: Blob + 'static, S: BlobSink>(
    src: Arc<B>,
    #[cfg(feature = "seal")] src_seal_meta: Option<SealMeta>,
    #[cfg(not(feature = "seal"))] _src_seal_meta: Option<()>,
    sink: &S,
    #[cfg(feature = "seal")] seal_key: Option<&StoreKey>,
    #[cfg(not(feature = "seal"))] _seal_key: Option<()>,
    opts: &GlobalVecBuildOptions,
) -> Result<GlobalVecBuildStats> {
    let t0 = Instant::now();
    let dl_before = src.stats().bytes;
    let budget = StageDiskBudget::new(opts.max_local_bytes);
    let concurrency = opts.max_concurrency.clamp(1, MAX_GLOBAL_BUILD_CONCURRENCY);

    // 1. Discover shards (`manifest.json` or single-segment `meta.bin`).
    let (shard_specs, total_docs): (Vec<(String, u32, u32)>, u32) =
        match src.read_all(MANIFEST_FILE) {
            Ok(bytes) => {
                let m = Manifest::from_json_bytes(&bytes)?;
                let mut base = 0u32;
                let mut specs = Vec::with_capacity(m.shards.len());
                for sh in &m.shards {
                    specs.push((sh.name.clone(), base, sh.docs));
                    base = base.saturating_add(sh.docs);
                }
                (specs, m.total_docs)
            }
            Err(Error::NotFound(_)) => {
                let mb = src.read_all(META_FILE)?;
                let meta = decode_meta(&mb)?;
                (vec![(String::new(), 0, meta.num_docs)], meta.num_docs)
            }
            Err(e) => return Err(e),
        };
    let n_shards = shard_specs.len();

    // 2. Load global `trigrams.bin` (if present) and optional `routing.bin` stopwords.
    let mut trigram_idf = match src.read_all(TRIGRAMS_FILE) {
        Ok(b) => decode_trigrams(&b)?,
        Err(Error::NotFound(_)) => Vec::new(),
        Err(e) => return Err(e),
    };
    let mut common_dfs: Vec<(u64, u32)> = Vec::new();
    if let Ok(rb) = src.read_all(ROUTING_FILE) {
        if let Ok(rd) = decode_routing(&rb) {
            for term in &rd.near_universal {
                let h = hash64(0x6c62_272e_07bb_0142, term.as_bytes());
                common_dfs.push((h, total_docs.max(1)));
            }
            common_dfs.sort_unstable_by_key(|&(h, _)| h);
            common_dfs.dedup_by_key(|x| x.0);
        }
    }

    // 3. Determine projection & rotation configuration.
    let src_dim = VEC_DIM;
    let target_dim = match opts.proj_dim {
        Some(0) => src_dim,
        Some(d) => d.clamp(64, src_dim),
        None => DEFAULT_GLOBAL_VEC_HASH_PROJ_DIM.min(src_dim),
    };
    let padded_dim = global_vec_padded_dim(target_dim);
    let projected = target_dim < src_dim;
    let proj_rotor = if projected {
        Some(GlobalFwhtRotor::new(
            opts.proj_seed,
            global_vec_padded_dim(src_dim),
        ))
    } else {
        None
    };

    // 4. Create isolated temp staging dir for bounded-RAM streaming (`f16` projected vectors).
    let stage_root = opts
        .stage_dir
        .clone()
        .unwrap_or_else(std::env::temp_dir)
        .join(format!(
            "tsp_global_vec_stage_{}_{}",
            std::process::id(),
            t0.elapsed().as_nanos()
        ));
    fs::create_dir_all(&stage_root)?;
    struct TempGuard(PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _guard = TempGuard(stage_root.clone());

    let stage_path = stage_root.join("projected_f16.bin");
    let mut stage_writer = BufWriter::with_capacity(256 * 1024, File::create(&stage_path)?);
    let rec_bytes = (4 + target_dim * 2) as u64;

    let sample_cap = if opts.sample_size > 0 {
        opts.sample_size
    } else {
        let est_k = opts
            .num_clusters
            .unwrap_or_else(|| choose_global_vec_clusters(total_docs as usize));
        (est_k * 16).clamp(32_768, 65_536)
    };
    let mut sample: Vec<f32> = Vec::with_capacity(sample_cap.min(65_536) * target_dim);
    let mut mean_acc = vec![0.0f64; target_dim];
    let mut total_vecs: u64 = 0;
    let mut rng_st = 0x9E37_79B9_7F4A_7C15u64 ^ (total_docs as u64);

    // 5. Stream shards in bounded concurrent batches of `concurrency`.
    for batch in shard_specs.chunks(concurrency) {
        let names: Vec<String> = batch
            .iter()
            .map(|(sname, _, _)| {
                if sname.is_empty() {
                    VECTORS_FILE.to_owned()
                } else {
                    format!("{sname}/{VECTORS_FILE}")
                }
            })
            .collect();
        let reqs: Vec<ReadReq<'_>> = names
            .iter()
            .map(|n| ReadReq {
                name: n.as_str(),
                range: ReadRange::All,
            })
            .collect();
        let bufs = src.read_batch(&reqs)?;

        let unpack_one = |(idx, buf): (usize, &Vec<u8>)| -> Result<(Vec<f32>, Vec<(u32, Vec<f32>)>)> {
            let (_, doc_base, shard_docs) = &batch[idx];
            unpack_shard_vectors(
                buf,
                *doc_base,
                *shard_docs,
                target_dim,
                opts.pool_docs,
                proj_rotor.as_ref(),
            )
        };
        #[cfg(feature = "parallel")]
        let unpacked: Vec<(Vec<f32>, Vec<(u32, Vec<f32>)>)> = bufs
            .par_iter()
            .enumerate()
            .map(unpack_one)
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let unpacked: Vec<(Vec<f32>, Vec<(u32, Vec<f32>)>)> = bufs
            .iter()
            .enumerate()
            .map(unpack_one)
            .collect::<Result<Vec<_>>>()?;

        for (tri, vecs) in unpacked {
            if trigram_idf.is_empty() && tri.len() == TRIGRAM_SLOTS {
                trigram_idf = tri;
            }
            let add_bytes = (vecs.len() as u64) * rec_bytes;
            budget.reserve(add_bytes)?;
            for (gid, v) in vecs {
                for d in 0..target_dim {
                    mean_acc[d] += v[d] as f64;
                }
                // Deterministic Algorithm R reservoir sampling for unbiased k-means training.
                let idx_seen = total_vecs as usize;
                if idx_seen < sample_cap {
                    sample.extend_from_slice(&v);
                } else {
                    let r = (splitmix64(&mut rng_st) as usize) % (idx_seen + 1);
                    if r < sample_cap {
                        sample[r * target_dim..(r + 1) * target_dim].copy_from_slice(&v);
                    }
                }
                stage_writer.write_all(&gid.to_le_bytes())?;
                for &x in &v {
                    stage_writer.write_all(&f32_to_f16(x).to_le_bytes())?;
                }
                total_vecs += 1;
            }
        }
    }
    stage_writer.flush()?;
    drop(stage_writer);

    let stage_len = total_vecs * rec_bytes;
    let num_vecs = u32::try_from(total_vecs)
        .map_err(|_| Error::Format("global vec count exceeds u32::MAX".into()))?;
    let global_mean: Vec<f32> = if total_vecs > 0 {
        let inv = 1.0 / (total_vecs as f64);
        mean_acc.into_iter().map(|x| (x * inv) as f32).collect()
    } else {
        vec![0.0f32; target_dim]
    };

    // 6. Train coarse codebook on the reservoir sample.
    let k = if total_vecs == 0 {
        0
    } else {
        opts.num_clusters
            .unwrap_or_else(|| choose_global_vec_clusters(total_vecs as usize))
            .clamp(1, total_vecs as usize)
    };
    let default_nprobe = if k == 0 {
        1
    } else {
        opts.default_nprobe
            .unwrap_or_else(|| choose_global_vec_nprobe(k))
            .clamp(1, k)
    };
    let cb = if k == 0 {
        TrainedCodebook {
            global_mean,
            centroid_scales: Vec::new(),
            centroids_i8: Vec::new(),
            centroids_f32: Vec::new(),
            half_delta_norms2: Vec::new(),
        }
    } else {
        train_codebook_from_sample(target_dim, k, global_mean, &sample, opts.kmeans_iters)
    };
    drop(sample);
    let eff_k = cb.centroid_scales.len();

    // 7. Stream staging file -> assign to centroids -> partition into bounded super-buckets
    //    (each super-bucket holds <= 256 clusters so encoding stays under ~100 MB RAM even at 1.14M).
    const CLUSTERS_PER_BUCKET: usize = 256;
    let num_buckets = if eff_k == 0 {
        0
    } else {
        eff_k.div_ceil(CLUSTERS_PER_BUCKET)
    };
    let mut bucket_paths: Vec<PathBuf> = Vec::with_capacity(num_buckets);
    let mut bucket_sizes: Vec<u64> = vec![0; num_buckets];
    if num_buckets > 0 {
        let mut bucket_writers: Vec<BufWriter<File>> = Vec::with_capacity(num_buckets);
        for bi in 0..num_buckets {
            let p = stage_root.join(format!("bucket_{bi:03}.bin"));
            bucket_writers.push(BufWriter::with_capacity(64 * 1024, File::create(&p)?));
            bucket_paths.push(p);
        }

        let mut reader = BufReader::with_capacity(256 * 1024, File::open(&stage_path)?);
        let chunk_recs = 8192usize;
        let mut raw_chunk = vec![0u8; chunk_recs * (rec_bytes as usize)];
        let mut remaining = total_vecs as usize;
        let bucket_rec_bytes = (2 + 4 + target_dim * 2) as u64;

        let super_idx = SuperCentroidIndex::build(&cb, target_dim);
        while remaining > 0 {
            let take_n = remaining.min(chunk_recs);
            let take_bytes = take_n * (rec_bytes as usize);
            reader.read_exact(&mut raw_chunk[..take_bytes])?;
            remaining -= take_n;

            let assign_one = |i: usize| -> (u16, u32) {
                let base = i * (rec_bytes as usize);
                let gid = u32::from_le_bytes(raw_chunk[base..base + 4].try_into().unwrap());
                let mut v = vec![0.0f32; target_dim];
                for d in 0..target_dim {
                    let h = u16::from_le_bytes([
                        raw_chunk[base + 4 + 2 * d],
                        raw_chunk[base + 4 + 2 * d + 1],
                    ]);
                    v[d] = f16_to_f32(h);
                }
                let mut tmp_c = vec![0.0f32; target_dim];
                let mut tmp_i8 = vec![0i8; target_dim];
                let c = if let Some(ref sidx) = super_idx {
                    for d in 0..target_dim {
                        tmp_c[d] = v[d] - cb.global_mean[d];
                    }
                    let sx = quantize_i8(&tmp_c, &mut tmp_i8);
                    sidx.assign_i8(&tmp_i8, sx, &cb, target_dim, 12)
                } else {
                    assign_nearest_centroid_i8(&v, &cb, target_dim, eff_k, &mut tmp_c, &mut tmp_i8)
                };
                (c as u16, gid)
            };
            #[cfg(feature = "parallel")]
            let assigns: Vec<(u16, u32)> = (0..take_n).into_par_iter().map(assign_one).collect();
            #[cfg(not(feature = "parallel"))]
            let assigns: Vec<(u16, u32)> = (0..take_n).map(assign_one).collect();

            budget.reserve((take_n as u64) * bucket_rec_bytes)?;
            for (i, (c_u16, gid)) in assigns.into_iter().enumerate() {
                let bi = (c_u16 as usize) / CLUSTERS_PER_BUCKET;
                let w = &mut bucket_writers[bi];
                let base = i * (rec_bytes as usize);
                w.write_all(&c_u16.to_le_bytes())?;
                w.write_all(&gid.to_le_bytes())?;
                w.write_all(&raw_chunk[base + 4..base + (rec_bytes as usize)])?;
                bucket_sizes[bi] += bucket_rec_bytes;
            }
        }
        for mut w in bucket_writers {
            w.flush()?;
        }
    }
    let _ = fs::remove_file(&stage_path);
    budget.release(stage_len);

    // 8. Encode clusters bucket-by-bucket in parallel with `ExtRaBitQ3` + zstd-6.
    let rotor = GlobalFwhtRotor::new(opts.rotation_seed, padded_dim);
    let mut cluster_payloads: Vec<(u32, Vec<u8>)> = Vec::with_capacity(eff_k);
    let bucket_rec_bytes = 2 + 4 + target_dim * 2;
    for bi in 0..num_buckets {
        let c_start = bi * CLUSTERS_PER_BUCKET;
        let c_end = (c_start + CLUSTERS_PER_BUCKET).min(eff_k);
        let c_span = c_end - c_start;
        let mut local_members: Vec<Vec<(u32, Vec<f32>)>> = vec![Vec::new(); c_span];

        let raw_b = fs::read(&bucket_paths[bi])?;
        let _ = fs::remove_file(&bucket_paths[bi]);
        budget.release(bucket_sizes[bi]);

        for rec in raw_b.chunks_exact(bucket_rec_bytes) {
            let cid = u16::from_le_bytes([rec[0], rec[1]]) as usize;
            let gid = u32::from_le_bytes(rec[2..6].try_into().unwrap());
            let mut v = Vec::with_capacity(target_dim);
            for ch in rec[6..].chunks_exact(2) {
                v.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            local_members[cid - c_start].push((gid, v));
        }

        let enc_local = |(li, members): (usize, Vec<(u32, Vec<f32>)>)| -> Result<(u32, Vec<u8>)> {
            let ci = c_start + li;
            let cent = &cb.centroids_f32[ci * target_dim..(ci + 1) * target_dim];
            encode_global_vec_cluster(target_dim, padded_dim, cent, &rotor, members)
        };
        #[cfg(feature = "parallel")]
        let encoded: Vec<(u32, Vec<u8>)> = local_members
            .into_par_iter()
            .enumerate()
            .map(enc_local)
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(feature = "parallel"))]
        let encoded: Vec<(u32, Vec<u8>)> = local_members
            .into_iter()
            .enumerate()
            .map(enc_local)
            .collect::<Result<Vec<_>>>()?;

        cluster_payloads.extend(encoded);
    }

    // 9. Determine `store_id` & assemble final `g/vec_ivf.bin`.
    let mut flags = FLAG_GLOBAL_VEC_HASH;
    if projected {
        flags |= FLAG_GLOBAL_VEC_PROJECTED;
    }
    if opts.pool_docs {
        flags |= FLAG_GLOBAL_VEC_POOLED_DOCS;
    }

    #[cfg(feature = "seal")]
    let mut existing_seal_meta: Option<SealMeta> = match sink.read_optional(SEAL_META_FILE)? {
        Some(b) => Some(SealMeta::from_json_bytes(&b)?),
        None => src_seal_meta,
    };

    #[cfg(feature = "seal")]
    let store_id: [u8; 16] = if let Some(sid) = opts.store_id {
        sid
    } else if let Some(ref sm) = existing_seal_meta {
        sm.store_id
    } else if let Ok(ids_b) = src.read_all(GLOBAL_IDS_FILE) {
        GlobalIds::decode(&ids_b)
            .map(|g| g.store_id)
            .unwrap_or_else(|_| generate_store_id().unwrap_or([0x56u8; 16]))
    } else {
        generate_store_id()?
    };
    #[cfg(not(feature = "seal"))]
    let store_id: [u8; 16] = if let Some(sid) = opts.store_id {
        sid
    } else if let Ok(ids_b) = src.read_all(GLOBAL_IDS_FILE) {
        GlobalIds::decode(&ids_b)
            .map(|g| g.store_id)
            .unwrap_or([0x56u8; 16])
    } else {
        [0x56u8; 16]
    };

    let (bin_bytes, dir_offset, dir_bytes, data_start) = assemble_global_vec_bytes(
        flags,
        total_docs,
        num_vecs,
        src_dim as u32,
        target_dim as u32,
        padded_dim as u32,
        default_nprobe as u32,
        store_id,
        opts.rotation_seed,
        opts.proj_seed,
        &cb,
        &trigram_idf,
        &common_dfs,
        cluster_payloads,
    )?;

    #[cfg(feature = "seal")]
    let is_sealed = seal_key.is_some();
    #[cfg(not(feature = "seal"))]
    let is_sealed = false;

    let eff_part_size = opts.part_size.unwrap_or_else(|| {
        if is_sealed || !sink.is_local_fs() {
            DEFAULT_PART_SIZE
        } else {
            0
        }
    });

    // 10. Upload/write `g/vec_ivf.bin`, `g/vec_ivf.json`, and update `seal.json` if sealed.
    #[cfg(feature = "seal")]
    let (plain_bin_len, sealed_bin_len, bin_parts) = write_object_to_sink(
        sink,
        GLOBAL_VEC_IVF_FILE,
        &bin_bytes,
        eff_part_size,
        opts.resume,
        seal_key.map(|k| (k, store_id, opts.seal_block_size)),
    )?;
    #[cfg(not(feature = "seal"))]
    let (plain_bin_len, sealed_bin_len, bin_parts) = write_object_to_sink(
        sink,
        GLOBAL_VEC_IVF_FILE,
        &bin_bytes,
        eff_part_size,
        opts.resume,
        None,
    )?;

    let store_id_hex = hex_encode_bytes(&store_id);
    let manifest = GlobalVecManifest {
        version: GLOBAL_VEC_VERSION,
        store_id: store_id_hex.clone(),
        total_docs,
        num_vecs,
        src_dim: src_dim as u32,
        dim: target_dim as u32,
        padded_dim: padded_dim as u32,
        num_clusters: eff_k as u32,
        default_nprobe: default_nprobe as u32,
        flags,
        header_bytes: data_start,
        dir_offset,
        dir_bytes,
        plain_bytes: plain_bin_len,
        sealed: is_sealed,
        seal_block_size: if is_sealed { opts.seal_block_size } else { 0 },
        sealed_bytes: if is_sealed { sealed_bin_len } else { 0 },
        part_size: eff_part_size,
        parts: bin_parts as u32,
    };
    let manifest_json = manifest.to_json_pretty()?;

    #[cfg(feature = "seal")]
    let (_, sealed_json_len, json_parts) = write_object_to_sink(
        sink,
        GLOBAL_VEC_IVF_META_FILE,
        manifest_json.as_bytes(),
        eff_part_size,
        opts.resume,
        seal_key.map(|k| (k, store_id, crate::seal::DEFAULT_SEAL_BLOCK_SIZE)),
    )?;
    #[cfg(not(feature = "seal"))]
    let (_, _sealed_json_len, json_parts) = write_object_to_sink(
        sink,
        GLOBAL_VEC_IVF_META_FILE,
        manifest_json.as_bytes(),
        eff_part_size,
        opts.resume,
        None,
    )?;

    #[cfg(feature = "seal")]
    if let Some(key) = seal_key {
        let key_id = derive_key_id(key, &store_id)?;
        let mut sm = existing_seal_meta.take().unwrap_or_else(|| SealMeta {
            version: SEAL_VERSION,
            store_id,
            key_id,
            block_size: crate::seal::DEFAULT_SEAL_BLOCK_SIZE,
            sharded: n_shards > 1,
            part_size: eff_part_size,
            object_block_sizes: BTreeMap::new(),
            object_sizes: BTreeMap::new(),
        });
        sm.part_size = eff_part_size;
        sm.object_block_sizes
            .insert(GLOBAL_VEC_IVF_FILE.to_owned(), opts.seal_block_size);
        sm.object_sizes
            .insert(GLOBAL_VEC_IVF_FILE.to_owned(), sealed_bin_len);
        sm.object_sizes
            .insert(GLOBAL_VEC_IVF_META_FILE.to_owned(), sealed_json_len);
        let sm_json = sm.to_json_pretty()?;
        sink.put_object(SEAL_META_FILE, sm_json.as_bytes())?;
    }

    let dl_after = src.stats().bytes;
    let (parts_uploaded, parts_skipped) = sink.part_counts();

    Ok(GlobalVecBuildStats {
        docs: total_docs,
        shards: n_shards,
        num_vecs,
        src_dim: src_dim as u32,
        dim: target_dim as u32,
        padded_dim: padded_dim as u32,
        num_clusters: eff_k as u32,
        default_nprobe: default_nprobe as u32,
        header_bytes: data_start,
        dir_bytes,
        plain_bytes: plain_bin_len,
        sealed: is_sealed,
        sealed_bytes: if is_sealed { sealed_bin_len } else { 0 },
        store_id_hex,
        bytes_downloaded: dl_after.saturating_sub(dl_before),
        bytes_uploaded: sink.bytes_uploaded(),
        parts_total: bin_parts + json_parts,
        parts_uploaded,
        parts_skipped,
        peak_local_disk_bytes: budget.peak(),
        peak_rss_bytes: peak_rss_bytes(),
        secs: t0.elapsed().as_secs_f64(),
    })
}

/// Convenience local wrapper for building `g/vec_ivf.bin` + `g/vec_ivf.json` into `dst_dir`.
pub fn build_global_vec_local(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
    opts: &GlobalVecBuildOptions,
) -> Result<GlobalVecBuildStats> {
    let src = Arc::new(LocalBlob::open(src_dir));
    let sink = LocalDirSink::new(dst_dir);
    #[cfg(feature = "seal")]
    {
        build_global_vec_streaming(src, None, &sink, None, opts)
    }
    #[cfg(not(feature = "seal"))]
    {
        build_global_vec_streaming(src, None, &sink, None, opts)
    }
}

// ============================================================================
// Ciphertext-Safe Header Cache Blob (`GlobalVecCacheBlob`)
// ============================================================================

/// Client-side disk cache wrapper for `g/vec_ivf.json` and the immutable centroid header prefix
/// (`offset == 0`) of `g/vec_ivf.bin`.
///
/// Placed UNDERNEATH [`crate::seal::SealedBlob`] (wrapping [`crate::global::GlobalCacheBlob`]),
/// only ciphertext bytes ever touch disk for sealed stores, while steady-state cold VEC queries
/// serve the centroid header + directory with 0 remote bytes and fetch ONLY the top `nprobe`
/// clusters in ONE single `read_ranges` batch GET.
pub struct GlobalVecCacheBlob<B: Blob> {
    inner: B,
    cache_dir: PathBuf,
    target_hash: String,
    store_id_hex: RwLock<Option<String>>,
}

impl<B: Blob> GlobalVecCacheBlob<B> {
    pub fn new(inner: B, cache_dir: impl AsRef<Path>, target_key: &str) -> Result<Self> {
        let dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(dir.join("targets"))?;
        let h1 = hash64(0x243f_6a88_85a3_08d3, target_key.as_bytes());
        let h2 = hash64(0x1319_8a2e_0370_7344, target_key.as_bytes());
        let target_hash = format!("{h1:016x}{h2:016x}");
        let ptr_path = dir.join("targets").join(format!("{target_hash}.store_id"));
        let vec_ptr_path = dir.join("targets").join(format!("{target_hash}.vec_sid"));
        let existing_sid = fs::read_to_string(&vec_ptr_path)
            .or_else(|_| fs::read_to_string(&ptr_path))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        Ok(Self {
            inner,
            cache_dir: dir,
            target_hash,
            store_id_hex: RwLock::new(existing_sid),
        })
    }

    pub fn inner(&self) -> &B {
        &self.inner
    }

    fn sid(&self) -> Option<String> {
        self.store_id_hex.read().ok().and_then(|g| g.clone())
    }

    fn record_sid(&self, sid: &str) {
        if sid.len() != 32 || !sid.bytes().all(|b| b.is_ascii_hexdigit()) {
            return;
        }
        if let Ok(mut g) = self.store_id_hex.write() {
            if g.as_deref() == Some(sid) {
                return;
            }
            *g = Some(sid.to_owned());
        }
        let p = self
            .cache_dir
            .join("targets")
            .join(format!("{}.vec_sid", self.target_hash));
        Self::write_atomic(&p, sid.as_bytes());
    }

    fn hdr_cache_path(&self, sid: &str) -> PathBuf {
        self.cache_dir.join(sid).join("g_vec_ivf.hdr")
    }

    fn meta_cache_path(&self, sid: &str) -> PathBuf {
        self.cache_dir.join(sid).join("g_vec_ivf.json")
    }

    fn write_atomic(target: &Path, data: &[u8]) {
        if let Some(parent) = target.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let tmp = target.with_extension(format!("tmp.{}", std::process::id()));
        if fs::write(&tmp, data).is_ok() {
            let _ = fs::rename(&tmp, target);
        }
    }

    fn extract_sid_from_json(bytes: &[u8]) -> Option<String> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        let sid = v.get("store_id")?.as_str()?.trim().to_owned();
        if sid.len() == 32 && sid.bytes().all(|b| b.is_ascii_hexdigit()) {
            Some(sid)
        } else {
            None
        }
    }
}

impl<B: Blob> Blob for GlobalVecCacheBlob<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<Option<Vec<u8>>> = vec![None; reqs.len()];
        let mut miss_indices = Vec::new();
        let mut miss_reqs = Vec::new();
        let cur_sid = self.sid();

        for (i, req) in reqs.iter().enumerate() {
            if let Some(ref sid) = cur_sid {
                if req.name == GLOBAL_VEC_IVF_META_FILE && matches!(req.range, ReadRange::All) {
                    if let Ok(bytes) = fs::read(self.meta_cache_path(sid)) {
                        out[i] = Some(bytes);
                        continue;
                    }
                } else if req.name == GLOBAL_VEC_IVF_FILE {
                    match req.range {
                        ReadRange::Slice { offset: 0, len } if len <= MAX_CACHED_HDR_BYTES => {
                            if let Ok(mut f) = File::open(self.hdr_cache_path(sid)) {
                                if let Ok(meta) = f.metadata() {
                                    if meta.len() >= len as u64 {
                                        let mut buf = vec![0u8; len];
                                        if f.read_exact(&mut buf).is_ok() {
                                            out[i] = Some(buf);
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        ReadRange::Clamped { offset: 0, max_len }
                            if max_len <= MAX_CACHED_HDR_BYTES =>
                        {
                            if let Ok(bytes) = fs::read(self.hdr_cache_path(sid)) {
                                if !bytes.is_empty() {
                                    let take = bytes.len().min(max_len);
                                    out[i] = Some(bytes[..take].to_vec());
                                    continue;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            miss_indices.push(i);
            miss_reqs.push(*req);
        }

        if !miss_reqs.is_empty() {
            let fetched = self.inner.read_batch(&miss_reqs)?;
            let mut discovered = cur_sid;
            for (req, buf) in miss_reqs.iter().zip(fetched.iter()) {
                if req.name == "seal.json" || req.name == GLOBAL_VEC_IVF_META_FILE {
                    if let Some(sid) = Self::extract_sid_from_json(buf) {
                        discovered = Some(sid);
                    }
                }
            }
            if discovered.is_none() {
                // Plain `g/vec_ivf.bin` prefix read: decode store_id if full header present.
                for (req, buf) in miss_reqs.iter().zip(fetched.iter()) {
                    if req.name == GLOBAL_VEC_IVF_FILE {
                        if let Ok(h) = decode_global_vec_header(buf) {
                            discovered = Some(h.store_id_hex());
                        }
                    }
                }
            }
            if let Some(ref sid) = discovered {
                self.record_sid(sid);
            }

            for ((idx, req), buf) in miss_indices
                .into_iter()
                .zip(miss_reqs.into_iter())
                .zip(fetched.into_iter())
            {
                if let Some(ref sid) = discovered {
                    if req.name == GLOBAL_VEC_IVF_META_FILE && matches!(req.range, ReadRange::All) {
                        Self::write_atomic(&self.meta_cache_path(sid), &buf);
                    } else if req.name == GLOBAL_VEC_IVF_FILE {
                        let is_hdr_prefix = matches!(
                            req.range,
                            ReadRange::Slice { offset: 0, .. }
                                | ReadRange::Clamped { offset: 0, .. }
                        );
                        if is_hdr_prefix && !buf.is_empty() && buf.len() <= MAX_CACHED_HDR_BYTES {
                            let p = self.hdr_cache_path(sid);
                            let existing = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                            if (buf.len() as u64) > existing {
                                Self::write_atomic(&p, &buf);
                            }
                        }
                    }
                }
                out[idx] = Some(buf);
            }
        }

        Ok(out.into_iter().map(|o| o.unwrap_or_default()).collect())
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

// ============================================================================
// Warm Store (`GlobalVecStore`) & 1-Round Cold Search (`cold_search_global_vec_ivf*`)
// ============================================================================

/// Standalone ID table for resolving `global_doc_id -> trace_id` without loading `g/post.bin`.
enum DocIdResolver {
    Global(GlobalIds),
    Flat(Vec<String>),
}

impl DocIdResolver {
    fn doc_id(&self, gid: u32) -> String {
        match self {
            Self::Global(ids) => ids.doc_id(gid),
            Self::Flat(v) => v.get(gid as usize).cloned().unwrap_or_default(),
        }
    }

    fn load_from_blob<B: Blob>(blob: &B) -> Result<Self> {
        match blob.read_all(GLOBAL_IDS_FILE) {
            Ok(bytes) => Ok(Self::Global(GlobalIds::decode(&bytes)?)),
            Err(Error::NotFound(_)) => {
                // Standalone fallback without `g/ids.bin`: load `manifest.json` + shard `meta.bin`
                // or single-segment `meta.bin`.
                match blob.read_all(MANIFEST_FILE) {
                    Ok(mbytes) => {
                        let m = Manifest::from_json_bytes(&mbytes)?;
                        let names: Vec<String> = m
                            .shards
                            .iter()
                            .map(|s| format!("{}/{META_FILE}", s.name))
                            .collect();
                        let reqs: Vec<ReadReq<'_>> = names
                            .iter()
                            .map(|n| ReadReq {
                                name: n.as_str(),
                                range: ReadRange::All,
                            })
                            .collect();
                        let bufs = blob.read_batch(&reqs)?;
                        let mut ids = Vec::with_capacity(m.total_docs as usize);
                        for buf in bufs {
                            let meta = decode_meta(&buf)?;
                            ids.extend(meta.doc_ids);
                        }
                        Ok(Self::Flat(ids))
                    }
                    Err(Error::NotFound(_)) => {
                        let meta = decode_meta(&blob.read_all(META_FILE)?)?;
                        Ok(Self::Flat(meta.doc_ids))
                    }
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        }
    }
}

/// Resident warm Global `ExtRaBitQ3` IVF store handle (`g/vec_ivf.bin` + ID map ONLY).
///
/// Never opens `g/post.bin`, `g/slots.bin`, or per-shard `vectors.bin`. At 1.14M traces (`dim=384`),
/// total download/RAM is ~130 MB and warm VEC queries run in `< 1.0 ms` p50.
pub struct GlobalVecStore<B: Blob = LocalBlob> {
    blob: B,
    index: GlobalVecIndex,
    ids: DocIdResolver,
}

impl GlobalVecStore<LocalBlob> {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_blob(LocalBlob::open(dir))
    }
}

impl<B: Blob> GlobalVecStore<B> {
    pub fn open_blob(blob: B) -> Result<Self> {
        let vec_bytes = blob.read_all(GLOBAL_VEC_IVF_FILE)?;
        let index = GlobalVecIndex::decode_full(&vec_bytes)?;
        let ids = DocIdResolver::load_from_blob(&blob)?;
        Ok(Self { blob, index, ids })
    }

    pub fn blob(&self) -> &B {
        &self.blob
    }

    pub fn index(&self) -> &GlobalVecIndex {
        &self.index
    }

    pub fn header(&self) -> &GlobalVecHeader {
        &self.index.header
    }

    pub fn search_text(&self, q: &str, k: usize, nprobe: Option<usize>) -> Result<Vec<Hit>> {
        let ranked = self.index.search_text(q, k, nprobe)?;
        Ok(ranked
            .into_iter()
            .map(|(gid, score)| Hit {
                id: self.ids.doc_id(gid),
                score,
            })
            .collect())
    }

    pub fn search_vec(&self, qvec: &[f32], k: usize, nprobe: Option<usize>) -> Result<Vec<Hit>> {
        let ranked = self.index.search_vec(qvec, k, nprobe)?;
        Ok(ranked
            .into_iter()
            .map(|(gid, score)| Hit {
                id: self.ids.doc_id(gid),
                score,
            })
            .collect())
    }
}

/// Bootstrap/load ONLY the immutable centroid header + cluster directory of `g/vec_ivf.bin`
/// (typically ~1.6 MB at 1.14M, `dim=384`; 0 remote bytes on steady-state cache hit).
pub fn load_global_vec_header<B: Blob>(blob: &B) -> Result<(GlobalVecHeader, BlobStats)> {
    let before = blob.stats();
    let header_bytes_opt = match blob.read_all(GLOBAL_VEC_IVF_META_FILE) {
        Ok(b) => Some(GlobalVecManifest::from_json_bytes(&b)?.header_bytes as usize),
        Err(Error::NotFound(_)) => None,
        Err(e) => return Err(e),
    };

    let prefix = if let Some(hbytes) = header_bytes_opt {
        blob.read_range(GLOBAL_VEC_IVF_FILE, 0, hbytes)?
    } else {
        let mut p = blob
            .read_batch(&[ReadReq {
                name: GLOBAL_VEC_IVF_FILE,
                range: ReadRange::Clamped {
                    offset: 0,
                    max_len: FALLBACK_HDR_PROBE_BYTES,
                },
            }])?
            .pop()
            .unwrap_or_default();
        let (_, _, header_end) = parse_global_vec_preamble(&p)?;
        if (header_end as usize) > p.len() {
            let need = (header_end as usize) - p.len();
            let tail = blob.read_range(GLOBAL_VEC_IVF_FILE, p.len() as u64, need)?;
            p.extend_from_slice(&tail);
        }
        p
    };

    let header = decode_global_vec_header(&prefix)?;
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((header, delta))
}

/// Execute a 1-round cold `ExtRaBitQ3` IVF query given a pre-loaded [`GlobalVecHeader`] and a
/// `dim`-dimensional query vector.
///
/// Issues **at most 1 `blob.read_ranges(...)` batch GET** (coalescing strictly adjacent clusters
/// for zero wasted bytes) and returns `(top_k_(doc_id, score), query_io_stats)`.
pub fn cold_search_global_vec_ivf_by_vec<B: Blob>(
    blob: &B,
    header: &GlobalVecHeader,
    qvec: &[f32],
    k: usize,
    nprobe: Option<usize>,
) -> Result<(Vec<(u32, f32)>, BlobStats)> {
    let before = blob.stats();
    if k == 0 || header.num_vecs == 0 || header.num_clusters == 0 {
        return Ok((Vec::new(), BlobStats::default()));
    }
    let np = nprobe
        .unwrap_or(header.default_nprobe as usize)
        .clamp(1, header.num_clusters as usize);
    let probes = select_global_vec_probe_clusters(header, qvec, np)?;
    if probes.is_empty() {
        return Ok((Vec::new(), BlobStats::default()));
    }

    // Collect non-empty probed clusters and coalesce strictly adjacent byte ranges (zero waste!).
    let mut non_empty: Vec<(usize, u64, u64)> = Vec::with_capacity(probes.len());
    for (pi, &(ci, _)) in probes.iter().enumerate() {
        let cm = header.clusters[ci];
        if cm.count > 0 && cm.comp_len > 0 {
            non_empty.push((pi, cm.offset, cm.comp_len as u64));
        }
    }
    if non_empty.is_empty() {
        return Ok((Vec::new(), BlobStats::default()));
    }

    non_empty.sort_unstable_by_key(|&(_, off, _)| off);
    let mut coalesced_reqs: Vec<(String, u64, u64)> = Vec::with_capacity(non_empty.len());
    let mut slices: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(non_empty.len());
    for (pi, off, len) in non_empty {
        let end = off + len;
        let can_merge = coalesced_reqs
            .last()
            .map(|&(_, prev_off, prev_len)| prev_off + prev_len == off)
            .unwrap_or(false);
        if can_merge {
            let last = coalesced_reqs.last_mut().unwrap();
            let rel_s = last.2 as usize;
            last.2 = end - last.1;
            slices.push((coalesced_reqs.len() - 1, rel_s, rel_s + (len as usize), pi));
        } else {
            let idx = coalesced_reqs.len();
            coalesced_reqs.push((GLOBAL_VEC_IVF_FILE.to_owned(), off, len));
            slices.push((idx, 0, len as usize, pi));
        }
    }

    // ONE single batched range GET for all probed clusters!
    let fetched = blob.read_ranges(&coalesced_reqs)?;

    let padded_dim = header.padded_dim as usize;
    let mut decoded: Vec<Option<GlobalVecCluster>> = vec![None; probes.len()];
    for (req_idx, rel_s, rel_e, pi) in slices {
        let (ci, _) = probes[pi];
        let cm = header.clusters[ci];
        let cl = decode_global_vec_cluster(&fetched[req_idx][rel_s..rel_e], cm.count as usize, padded_dim)?;
        decoded[pi] = Some(cl);
    }

    let rotor = GlobalFwhtRotor::new(header.rotation_seed, padded_dim);
    let refs: Vec<(usize, f32, &GlobalVecCluster)> = probes
        .iter()
        .enumerate()
        .filter_map(|(pi, &(ci, cq))| decoded[pi].as_ref().map(|cl| (ci, cq, cl)))
        .collect();
    let ranked = search_global_vec_clusters(
        header,
        &rotor,
        &refs,
        qvec,
        k,
        DEFAULT_GLOBAL_VEC_TOP_M,
    )?;

    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((ranked, delta))
}

/// Execute a 1-round cold text-query `ExtRaBitQ3` IVF search with pre-loaded header + IDs.
pub fn cold_search_global_vec_ivf_with_header<B: Blob>(
    blob: &B,
    header: &GlobalVecHeader,
    ids: &GlobalIds,
    q: &str,
    k: usize,
    nprobe: Option<usize>,
) -> Result<(Vec<Hit>, BlobStats)> {
    let Some(qvec) = header.embed_text_query(q, None)? else {
        return Ok((Vec::new(), BlobStats::default()));
    };
    let (ranked, stats) = cold_search_global_vec_ivf_by_vec(blob, header, &qvec, k, nprobe)?;
    let hits = ranked
        .into_iter()
        .map(|(gid, score)| Hit {
            id: ids.doc_id(gid),
            score,
        })
        .collect();
    Ok((hits, stats))
}

/// End-to-end cold text-query `ExtRaBitQ3` IVF search through any [`Blob`].
///
/// When wrapped in `GlobalVecCacheBlob(GlobalCacheBlob(...))` (and `SealedBlob` if sealed), the
/// header and `g/ids.bin` hit local cache with 0 remote bytes so each steady-state query executes
/// **1 remote round** fetching only the top `nprobe` clusters (`< 500 KB` at 1.14M).
/// Returns `Err(Error::NotFound(_))` when `g/vec_ivf.bin` is absent so callers can fall back cleanly.
pub fn cold_search_global_vec_ivf<B: Blob>(
    blob: &B,
    q: &str,
    k: usize,
    nprobe: Option<usize>,
) -> Result<(Vec<Hit>, BlobStats)> {
    let before = blob.stats();
    let (header, _) = load_global_vec_header(blob)?;
    let Some(qvec) = header.embed_text_query(q, None)? else {
        let after = blob.stats();
        return Ok((
            Vec::new(),
            BlobStats {
                gets: after.gets.saturating_sub(before.gets),
                rounds: after.rounds.saturating_sub(before.rounds),
                bytes: after.bytes.saturating_sub(before.bytes),
            },
        ));
    };
    let (ranked, _) = cold_search_global_vec_ivf_by_vec(blob, &header, &qvec, k, nprobe)?;
    let ids = DocIdResolver::load_from_blob(blob)?;
    let hits = ranked
        .into_iter()
        .map(|(gid, score)| Hit {
            id: ids.doc_id(gid),
            score,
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

/// Bootstrap `g/ids.bin` + `g/vec_ivf.bin` header into cache once before running cold batches.
pub fn bootstrap_global_vec_cache<B: Blob>(
    blob: &B,
) -> Result<(Option<GlobalVecHeader>, GlobalIds, BlobStats)> {
    let before = blob.stats();
    let (ids, _) = load_global_ids(blob)?;
    let hdr_opt = match load_global_vec_header(blob) {
        Ok((h, _)) => Some(h),
        Err(Error::NotFound(_)) => None,
        Err(e) => return Err(e),
    };
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((hdr_opt, ids, delta))
}

/// Helper to seal an in-memory `g/vec_ivf.bin` buffer + `g/vec_ivf.json` into a sealed directory
/// (used by tests and standalone dense index publishing).
#[cfg(feature = "seal")]
pub fn write_sealed_global_vec_dir(
    dst_dir: impl AsRef<Path>,
    bin_bytes: &[u8],
    key: &StoreKey,
    seal_block_size: usize,
    part_size: u64,
) -> Result<SealMeta> {
    let header = decode_global_vec_header(bin_bytes)?;
    let store_id = header.store_id;
    let key_id = derive_key_id(key, &store_id)?;
    let sink = LocalDirSink::new(dst_dir);
    let (plain_bin_len, sealed_bin_len, bin_parts) = write_object_to_sink(
        &sink,
        GLOBAL_VEC_IVF_FILE,
        bin_bytes,
        part_size,
        false,
        Some((key, store_id, seal_block_size)),
    )?;

    let manifest = GlobalVecManifest {
        version: GLOBAL_VEC_VERSION,
        store_id: format_store_id_hex(&store_id),
        total_docs: header.total_docs,
        num_vecs: header.num_vecs,
        src_dim: header.src_dim,
        dim: header.dim,
        padded_dim: header.padded_dim,
        num_clusters: header.num_clusters,
        default_nprobe: header.default_nprobe,
        flags: header.flags,
        header_bytes: header.data_start,
        dir_offset: header.dir_offset,
        dir_bytes: (header.num_clusters as u64) * (GLOBAL_VEC_DIR_ENTRY_LEN as u64),
        plain_bytes: plain_bin_len,
        sealed: true,
        seal_block_size,
        sealed_bytes: sealed_bin_len,
        part_size,
        parts: bin_parts as u32,
    };
    let m_json = manifest.to_json_pretty()?;
    let (sealed_json, _) = seal_bytes(
        key,
        &store_id,
        crate::seal::DEFAULT_SEAL_BLOCK_SIZE,
        GLOBAL_VEC_IVF_META_FILE,
        m_json.as_bytes(),
    )?;
    let sealed_json_len = sealed_json.len() as u64;
    if part_size > 0 {
        sink.put_object(&part_object_name(GLOBAL_VEC_IVF_META_FILE, 0), &sealed_json)?;
    } else {
        sink.put_object(GLOBAL_VEC_IVF_META_FILE, &sealed_json)?;
    }

    let mut object_block_sizes = BTreeMap::new();
    object_block_sizes.insert(GLOBAL_VEC_IVF_FILE.to_owned(), seal_block_size);
    let mut object_sizes = BTreeMap::new();
    object_sizes.insert(GLOBAL_VEC_IVF_FILE.to_owned(), sealed_bin_len);
    object_sizes.insert(GLOBAL_VEC_IVF_META_FILE.to_owned(), sealed_json_len);

    let meta = SealMeta {
        version: SEAL_VERSION,
        store_id,
        key_id,
        block_size: crate::seal::DEFAULT_SEAL_BLOCK_SIZE,
        sharded: true,
        part_size,
        object_block_sizes,
        object_sizes,
    };
    sink.put_object(SEAL_META_FILE, meta.to_json_pretty()?.as_bytes())?;
    Ok(meta)
}

// ============================================================================
// Tests & 1.14M-Scale Synthetic Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::global::{build_global_index, GlobalBuildOptions, GlobalCacheBlob};
    use crate::ingest::{ingest_sharded, ShardOptions, Step, Trace};
    use crate::shard::{cold_search_global_vec, MultiStore};

    fn rand_unit_vec(st: &mut u64, dim: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            let u1 = (((splitmix64(st) >> 11) as f64) + 1.0) / ((1u64 << 53) as f64 + 1.0);
            let u2 = ((splitmix64(st) >> 11) as f64) / ((1u64 << 53) as f64);
            let g = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            v.push(g as f32);
        }
        l2_normalize_slice(&mut v);
        v
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tsp_gvec_test_{tag}_{}_{}",
            std::process::id(),
            splitmix64(&mut (std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64))
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn fwht_rotor_orthogonality_all_dims() {
        let mut st = 0x1234_5678_9abc_def0u64;
        for &dim in &[64usize, 128, 192, 256, 384, 512, 768, 1024, 2048] {
            let pdim = global_vec_padded_dim(dim);
            assert_eq!(pdim, dim, "expected zero padding for dim={dim}");
            let rotor = GlobalFwhtRotor::new(DEFAULT_GLOBAL_VEC_ROTATION_SEED, pdim);
            let a = rand_unit_vec(&mut st, dim);
            let b = rand_unit_vec(&mut st, dim);
            let dot_before = dot_f32(&a, &b);
            let mut ra = a.clone();
            let mut rb = b.clone();
            rotor.rotate_inplace(&mut ra);
            rotor.rotate_inplace(&mut rb);
            assert!(
                (norm2_f32(&ra) - 1.0).abs() < 1e-4,
                "norm drift at dim={dim}: {}",
                norm2_f32(&ra)
            );
            assert!(
                (dot_f32(&ra, &rb) - dot_before).abs() < 1e-4,
                "dot drift at dim={dim}: before={dot_before} after={}",
                dot_f32(&ra, &rb)
            );
        }
    }

    #[test]
    fn neon_and_lut_kernels_match_scalar() {
        let mut st = 0xfeed_face_cafe_beefu64;
        let dim = 384usize;
        let qf = rand_unit_vec(&mut st, dim);
        let mut qi8 = vec![0i8; dim];
        quantize_i8(&qf, &mut qi8);
        let mut rows = vec![0i8; 4 * dim];
        for r in 0..4 {
            let rf = rand_unit_vec(&mut st, dim);
            quantize_i8(&rf, &mut rows[r * dim..(r + 1) * dim]);
        }
        #[cfg(target_arch = "aarch64")]
        {
            let neon = unsafe {
                dot_i8_4rows_neon(
                    &qi8,
                    &rows[0..dim],
                    &rows[dim..2 * dim],
                    &rows[2 * dim..3 * dim],
                    &rows[3 * dim..4 * dim],
                )
            };
            for r in 0..4 {
                let sc = dot_i8_scalar(&qi8, &rows[r * dim..(r + 1) * dim]);
                assert_eq!(neon[r], sc, "dot_i8_4rows_neon mismatch at row {r}");
                let n1 = unsafe { dot_i8_1row_neon(&qi8, &rows[r * dim..(r + 1) * dim]) };
                assert_eq!(n1, sc, "dot_i8_1row_neon mismatch at row {r}");
            }
        }

        // Verify branchless 4-dim LUT rescore matches bit-by-bit scalar reference exactly.
        let n = 64usize;
        let mut vecs = Vec::with_capacity(n * dim);
        let doc_ids: Vec<u32> = (0..n as u32).collect();
        for _ in 0..n {
            vecs.extend_from_slice(&rand_unit_vec(&mut st, dim));
        }
        let opts = GlobalVecBuildOptions {
            num_clusters: Some(4),
            default_nprobe: Some(4),
            kmeans_iters: 4,
            ..GlobalVecBuildOptions::default()
        };
        let blob = build_global_vec_from_f32(dim, &vecs, &doc_ids, &opts).unwrap();
        let idx = GlobalVecIndex::decode_full(&blob).unwrap();
        let mut q_rot = qf.clone();
        idx.rotor.rotate_inplace(&mut q_rot);

        // Verify NEON 1-bit FastScan matches scalar reference bit-for-bit.
        let mut lut_u8 = vec![[0u8; 16]; dim / 4];
        let _ = build_sign_quad_luts_into(&q_rot, &mut lut_u8);
        let blk_stride = (dim / 8) * FASTSCAN_BLOCK;
        for cl in &idx.clusters {
            if cl.codes_fs.len() >= blk_stride {
                let mut sc_out = [0u32; FASTSCAN_BLOCK];
                fastscan_1bit_block16_scalar(&cl.codes_fs[..blk_stride], &lut_u8, &mut sc_out);
                #[cfg(target_arch = "aarch64")]
                {
                    let mut neon_out = [0u32; FASTSCAN_BLOCK];
                    unsafe {
                        fastscan_1bit_block16_neon(
                            &cl.codes_fs[..blk_stride],
                            &lut_u8,
                            &mut neon_out,
                        );
                    }
                    assert_eq!(neon_out, sc_out, "fastscan 1-bit NEON vs scalar mismatch");
                }
            }
        }

        let mut lut_add = Vec::new();
        let half_sum_q = build_ext3_rescore_luts(&q_rot, &mut lut_add);
        for cl in &idx.clusters {
            for vi in 0..cl.doc_ids.len() {
                let fast = rescore_ext3_lut(cl, vi, 0.25, &lut_add, half_sum_q);
                let ref_s = rescore_ext3_scalar_ref(cl, vi, 0.25, &q_rot);
                assert!(
                    (fast - ref_s).abs() < 1e-4,
                    "LUT rescore drift: fast={fast} ref={ref_s}"
                );
            }
        }
    }

    #[test]
    fn sharded_store_build_warm_cold_and_fallback() {
        let root = temp_test_dir("sharded_e2e");
        let store_dir = root.join("store");
        let cache_dir = root.join("gcache");

        // Build a 3-shard store with distinctive topic clusters.
        let topics = [
            ("alpha_kernel_panic", "memory allocator page fault panic_handler"),
            ("beta_sql_optimizer", "postgres query planner btree vacuum index"),
            ("gamma_tls_handshake", "rustls certificate x509 cipher suite"),
            ("delta_raft_quorum", "consensus leader election heartbeat append_entries"),
            ("epsilon_wasm_jit", "webassembly cranelift bytecode linear memory"),
        ];
        let mut traces = Vec::new();
        for i in 0..120usize {
            let (tname, body) = topics[i % topics.len()];
            traces.push(Trace {
                id: format!("trace-{i:04}"),
                repo: format!("org/{tname}"),
                steps: vec![
                    Step {
                        role: "user".into(),
                        text: format!("Investigate {tname} issue_{i} involving {body}"),
                    },
                    Step {
                        role: "assistant".into(),
                        text: format!("Fixed {tname} root cause in {body} for ticket_{i}"),
                    },
                ],
            });
        }
        let sopts = ShardOptions {
            shard_bytes: 4096,
            ..ShardOptions::default()
        };
        let _ = ingest_sharded(traces.into_iter(), &store_dir, &sopts).unwrap();
        #[cfg(feature = "seal")]
        let _ =
            build_global_index(&store_dir, &store_dir, None, &GlobalBuildOptions::default())
                .unwrap();
        #[cfg(not(feature = "seal"))]
        let _ = build_global_index(&store_dir, &store_dir, &GlobalBuildOptions::default()).unwrap();

        // Fallback path BEFORE g/vec_ivf.bin exists still works cleanly.
        let (fb_hits, _) = cold_search_global_vec(
            &LocalBlob::open(&store_dir),
            "rustls certificate x509",
            5,
        )
        .unwrap();
        assert!(!fb_hits.is_empty());

        // Build g/vec_ivf.bin + g/vec_ivf.json locally.
        let gv_opts = GlobalVecBuildOptions {
            num_clusters: Some(8),
            default_nprobe: Some(4),
            proj_dim: Some(384),
            ..GlobalVecBuildOptions::default()
        };
        let stats = build_global_vec_local(&store_dir, &store_dir, &gv_opts).unwrap();
        assert_eq!(stats.docs, 120);
        assert_eq!(stats.num_vecs, 120);
        assert_eq!(stats.dim, 384);
        assert!(store_dir.join(GLOBAL_VEC_IVF_FILE).exists());
        assert!(store_dir.join(GLOBAL_VEC_IVF_META_FILE).exists());

        // Warm GlobalVecStore vs MultiStore vs Cold 1-round cached search exact parity!
        let warm_store = GlobalVecStore::open(&store_dir).unwrap();
        let q = "rustls certificate x509 cipher suite";
        let warm_hits = warm_store.search_text(q, 5, None).unwrap();
        assert!(!warm_hits.is_empty());
        assert!(
            warm_hits[0].id.starts_with("trace-"),
            "unexpected hit id: {}",
            warm_hits[0].id
        );
        // Verify top hit belongs to the gamma_tls_handshake topic (i % 5 == 2).
        let top_num: usize = warm_hits[0].id["trace-".len()..].parse().unwrap();
        assert_eq!(top_num % 5, 2, "expected TLS topic hit, got {}", warm_hits[0].id);

        // Remove optional `assoc.bin` so `MultiStore::search(Mode::Vector)` exercises pure
        // `GlobalVecIndex` dispatch without RRF-fusing `sem_vecs.bin`, verifying exact parity!
        let _ = fs::remove_file(store_dir.join(crate::assoc::ASSOC_FILE));
        let mstore = MultiStore::open(&store_dir).unwrap();
        assert!(mstore.ensure_global_vec().unwrap().is_some());
        let ms_hits = mstore
            .search(&crate::query::Query {
                text: q.into(),
                mode: crate::query::Mode::Vector,
                k: 5,
            })
            .unwrap();
        assert_eq!(
            ms_hits.iter().map(|h| &h.id).collect::<Vec<_>>(),
            warm_hits.iter().map(|h| &h.id).collect::<Vec<_>>()
        );

        // Bootstrap cache, then run a steady-state cold query -> EXACTLY 1 remote round!
        let tkey = "test:sharded_e2e";
        {
            let boot = GlobalVecCacheBlob::new(
                GlobalCacheBlob::new(LocalBlob::open(&store_dir), &cache_dir, tkey).unwrap(),
                &cache_dir,
                tkey,
            )
            .unwrap();
            let (hdr_opt, _, _) = bootstrap_global_vec_cache(&boot).unwrap();
            assert!(hdr_opt.is_some());
        }
        let cold_blob = GlobalVecCacheBlob::new(
            GlobalCacheBlob::new(LocalBlob::open(&store_dir), &cache_dir, tkey).unwrap(),
            &cache_dir,
            tkey,
        )
        .unwrap();
        let (cold_hits, cold_stats) = cold_search_global_vec(&cold_blob, q, 5).unwrap();
        assert_eq!(cold_stats.rounds, 1, "expected 1 remote round, got {cold_stats:?}");
        assert_eq!(
            cold_hits.iter().map(|h| &h.id).collect::<Vec<_>>(),
            warm_hits.iter().map(|h| &h.id).collect::<Vec<_>>()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(feature = "seal")]
    #[test]
    fn sealed_roundtrip_cold_range_get_and_warm_exact_parity() {
        use crate::seal::SealedBlob;

        let root = temp_test_dir("sealed_parity");
        let sealed_dir = root.join("sealed");
        let cache_dir = root.join("gcache");
        let key = StoreKey::generate().unwrap();

        let dim = 384usize;
        let n = 4_096usize;
        let mut st = 0x55aa_1122_3344_7788u64;
        let centers: Vec<Vec<f32>> = (0..32).map(|_| rand_unit_vec(&mut st, dim)).collect();
        let mut vecs = Vec::with_capacity(n * dim);
        let doc_ids: Vec<u32> = (0..n as u32).collect();
        for i in 0..n {
            let c = &centers[i % centers.len()];
            let noise = rand_unit_vec(&mut st, dim);
            let mut v = vec![0.0f32; dim];
            for d in 0..dim {
                v[d] = c[d] + 0.25 * noise[d];
            }
            l2_normalize_slice(&mut v);
            vecs.extend_from_slice(&v);
        }

        let store_id = generate_store_id().unwrap();
        let opts = GlobalVecBuildOptions {
            num_clusters: Some(32),
            default_nprobe: Some(8),
            kmeans_iters: 6,
            store_id: Some(store_id),
            ..GlobalVecBuildOptions::default()
        };
        let plain_bin = build_global_vec_from_f32(dim, &vecs, &doc_ids, &opts).unwrap();
        let _seal_meta = write_sealed_global_vec_dir(
            &sealed_dir,
            &plain_bin,
            &key,
            DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE,
            256 * 1024, // force multi-part sealed object!
        )
        .unwrap();

        // Warm load through SealedBlob.
        let warm_sb = SealedBlob::new(LocalBlob::open(&sealed_dir), key.clone()).with_coalesce_gap(0);
        let unsealed_bytes = warm_sb.read_all(GLOBAL_VEC_IVF_FILE).unwrap();
        assert_eq!(unsealed_bytes, plain_bin, "sealed roundtrip byte mismatch");
        let warm_idx = GlobalVecIndex::decode_full(&unsealed_bytes).unwrap();

        // Bootstrap ciphertext header into GlobalVecCacheBlob (underneath SealedBlob!).
        let tkey = "test:sealed_parity";
        {
            let cached = GlobalVecCacheBlob::new(
                GlobalCacheBlob::new(LocalBlob::open(&sealed_dir), &cache_dir, tkey).unwrap(),
                &cache_dir,
                tkey,
            )
            .unwrap();
            let sb = SealedBlob::new(cached, key.clone()).with_coalesce_gap(0);
            let (hdr, boot_st) = load_global_vec_header(&sb).unwrap();
            assert_eq!(hdr.num_vecs as usize, n);
            assert!(boot_st.rounds >= 1);
            // Verify zero plaintext magic leaked into disk cache!
            let hdr_disk = fs::read(cache_dir.join(hdr.store_id_hex()).join("g_vec_ivf.hdr")).unwrap();
            assert_ne!(&hdr_disk[0..4], MAGIC_GLOBAL_VEC, "plaintext leaked into sealed cache!");
            assert_eq!(&hdr_disk[0..4], b"TSB1", "expected TSB1 ciphertext in cache");
        }

        // Steady-state sealed cold queries: 1 round, exact bit-identical results vs warm!
        for qi in 0..8 {
            let qv = {
                let c = &centers[qi % centers.len()];
                let noise = rand_unit_vec(&mut st, dim);
                let mut v = vec![0.0f32; dim];
                for d in 0..dim {
                    v[d] = c[d] + 0.18 * noise[d];
                }
                l2_normalize_slice(&mut v);
                v
            };
            let warm_hits = warm_idx.search_vec(&qv, 10, Some(8)).unwrap();

            let cached = GlobalVecCacheBlob::new(
                GlobalCacheBlob::new(LocalBlob::open(&sealed_dir), &cache_dir, tkey).unwrap(),
                &cache_dir,
                tkey,
            )
            .unwrap();
            let sb = SealedBlob::new(cached, key.clone()).with_coalesce_gap(0);
            let (hdr, hdr_st) = load_global_vec_header(&sb).unwrap();
            assert_eq!(hdr_st.rounds, 0, "expected 0 remote rounds for cached sealed header");
            assert_eq!(hdr_st.bytes, 0, "expected 0 remote bytes for cached sealed header");

            let (cold_hits, q_st) =
                cold_search_global_vec_ivf_by_vec(&sb, &hdr, &qv, 10, Some(8)).unwrap();
            assert_eq!(q_st.rounds, 1, "expected 1 remote round for cold cluster batch");
            assert_eq!(cold_hits.len(), warm_hits.len());
            for (ch, wh) in cold_hits.iter().zip(warm_hits.iter()) {
                assert_eq!(ch.0, wh.0, "doc_id mismatch on sealed query {qi}");
                assert!(
                    (ch.1 - wh.1).abs() < 1e-6,
                    "score mismatch on sealed query {qi}: cold={} warm={}",
                    ch.1,
                    wh.1
                );
            }
        }

        // Wrong key must fail cleanly.
        let wrong_key = StoreKey::generate().unwrap();
        let bad_sb = SealedBlob::new(LocalBlob::open(&sealed_dir), wrong_key);
        assert!(load_global_vec_header(&bad_sb).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    /// Full 1.14M-scale synthetic benchmark verifying performance and recall targets:
    /// - Index size: `~100–220 MB` (`~98 B/vec` at `dim=384`)
    /// - Warm VEC latency: p50 & p95 `< 3.0 ms` (target `< 2.0 ms`)
    /// - Cold VEC simulated transfer: `1` round, `< 500 KB` (plain AND sealed!)
    /// - Recall@10 vs exact brute-force `f32`: `>= 92–97%`
    #[test]
    #[ignore = "1.14M-vector release latency benchmark; run with cargo test --release -- --ignored"]
    fn bench_global_vec_1_14m_scale() {
        const N: usize = 1_138_945;
        const DIM: usize = 384;
        const K_CLUSTERS: usize = 6144;
        const N_REPOS: usize = 256;
        const TOPICS_PER_REPO: usize = 16;
        const N_TOPICS: usize = N_REPOS * TOPICS_PER_REPO; // 4,096 topics != K=6,144
        const TRACES_PER_SESSION: usize = 14;
        const SESSIONS_PER_CHUNK: usize = 256;
        const N_QUERIES: usize = 40;
        const TOP_K: usize = 10;

        let t_gen = Instant::now();
        let mut st = 0x2026_1231_1138_9450u64;
        // Realistic dense 384D agent-trace corpus on a rotated power-law semantic manifold:
        // 256 repos -> 3,072 coarse topics -> ~81,354 coding sessions (14 traces/session) where
        // each session blends two topics in its repo (straddling Voronoi boundaries!) and traces
        // evolve along a session trajectory + full-rank 384D per-turn isotropic noise.
        let mut spec_w = vec![0.0f32; DIM];
        for d in 0..DIM {
            spec_w[d] = 1.0 / (1.0 + (d as f32) / 16.0).powf(0.75);
        }
        let manifold_rotor = GlobalFwhtRotor::new(0xDEAD_BEEF_CAFE_0384, DIM);
        let sample_manifold_dir = |st: &mut u64| -> Vec<f32> {
            let mut v = rand_unit_vec(st, DIM);
            for d in 0..DIM {
                v[d] *= spec_w[d];
            }
            l2_normalize_slice(&mut v);
            manifold_rotor.rotate_inplace(&mut v);
            v
        };

        let repos: Vec<Vec<f32>> = (0..N_REPOS).map(|_| sample_manifold_dir(&mut st)).collect();
        let topics: Vec<Vec<f32>> = (0..N_TOPICS)
            .map(|ti| {
                let r = &repos[ti / TOPICS_PER_REPO];
                let d = sample_manifold_dir(&mut st);
                let mut v = vec![0.0f32; DIM];
                for j in 0..DIM {
                    v[j] = 0.50 * r[j] + 0.866 * d[j];
                }
                l2_normalize_slice(&mut v);
                v
            })
            .collect();

        // Generate 1.14M vectors in parallel by coding session (deterministic per-session seed).
        let fast_unit_384 = |s: &mut u64, out: &mut [f32; DIM]| {
            let mut sum2 = 0.0f32;
            for d in 0..DIM {
                let r = splitmix64(s);
                let u = (((r & 0xffff) as i32 - 32768)
                    + (((r >> 16) & 0xffff) as i32 - 32768)
                    + (((r >> 32) & 0xffff) as i32 - 32768)
                    + (((r >> 48) & 0xffff) as i32 - 32768)) as f32
                    * (1.0 / 65536.0);
                out[d] = u;
                sum2 += u * u;
            }
            let inv = 1.0 / sum2.sqrt().max(1e-12);
            for x in out.iter_mut() {
                *x *= inv;
            }
        };

        let gen_chunk = |chunk_id: usize, out_slice: &mut [f32]| {
            let base_sess = chunk_id * SESSIONS_PER_CHUNK;
            let total_vecs = out_slice.len() / DIM;
            let mut sess_off = [0.0f32; DIM];
            let mut sess_center = [0.0f32; DIM];
            let mut sess_drift = [0.0f32; DIM];
            let mut turn_eps = [0.0f32; DIM];

            let mut v_off = 0usize;
            let mut local_sess = 0usize;
            while v_off < total_vecs {
                let sid = base_sess + local_sess;
                let mut s = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul((sid as u64) + 1);
                let repo_id = sid % N_REPOS;
                let t0_rel = (splitmix64(&mut s) as usize) % TOPICS_PER_REPO;
                let t1_rel = (t0_rel + 1 + ((splitmix64(&mut s) as usize) % (TOPICS_PER_REPO - 1)))
                    % TOPICS_PER_REPO;
                let t0 = &topics[repo_id * TOPICS_PER_REPO + t0_rel];
                let t1 = &topics[repo_id * TOPICS_PER_REPO + t1_rel];
                fast_unit_384(&mut s, &mut sess_off);
                fast_unit_384(&mut s, &mut sess_drift);

                let mut c_n2 = 0.0f32;
                for d in 0..DIM {
                    let c = 0.84 * t0[d] + 0.36 * t1[d] + 0.32 * sess_off[d];
                    sess_center[d] = c;
                    c_n2 += c * c;
                }
                let inv_c = 1.0 / c_n2.sqrt().max(1e-12);
                for x in sess_center.iter_mut() {
                    *x *= inv_c;
                }

                let cnt = (total_vecs - v_off).min(TRACES_PER_SESSION);
                for k in 0..cnt {
                    let frac = ((k as f32) / ((TRACES_PER_SESSION - 1) as f32) - 0.5) * 2.0;
                    fast_unit_384(&mut s, &mut turn_eps);
                    let dst = &mut out_slice[(v_off + k) * DIM..(v_off + k + 1) * DIM];
                    let mut sum2 = 0.0f32;
                    for d in 0..DIM {
                        let val = sess_center[d] + 0.32 * frac * sess_drift[d] + 0.13 * turn_eps[d];
                        dst[d] = val;
                        sum2 += val * val;
                    }
                    let inv = 1.0 / sum2.sqrt().max(1e-12);
                    for x in dst.iter_mut() {
                        *x *= inv;
                    }
                }
                v_off += cnt;
                local_sess += 1;
            }
        };

        let mut vecs = vec![0.0f32; N * DIM];
        #[cfg(feature = "parallel")]
        vecs.par_chunks_mut(SESSIONS_PER_CHUNK * TRACES_PER_SESSION * DIM)
            .enumerate()
            .for_each(|(ci, ch)| gen_chunk(ci, ch));
        #[cfg(not(feature = "parallel"))]
        vecs.chunks_mut(SESSIONS_PER_CHUNK * TRACES_PER_SESSION * DIM)
            .enumerate()
            .for_each(|(ci, ch)| gen_chunk(ci, ch));

        let doc_ids: Vec<u32> = (0..N as u32).collect();

        // Generate N_QUERIES realistic queries near trace embeddings + full-rank perturbation.
        let mut queries: Vec<Vec<f32>> = Vec::with_capacity(N_QUERIES);
        for qi in 0..N_QUERIES {
            let anchor = ((qi * 27_917 + 1_337) % N) * DIM;
            let noise = rand_unit_vec(&mut st, DIM);
            let mut qv = vec![0.0f32; DIM];
            for d in 0..DIM {
                qv[d] = vecs[anchor + d] + 0.14 * noise[d];
            }
            l2_normalize_slice(&mut qv);
            queries.push(qv);
        }
        let gen_secs = t_gen.elapsed().as_secs_f64();

        // Exact brute-force f32 top-10 ground truth across ALL 1,138,945 vectors!
        let t_gt = Instant::now();
        let compute_gt = |qv: &Vec<f32>| -> Vec<u32> {
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(TOP_K + 1);
            let mut min_s = f32::NEG_INFINITY;
            for i in 0..N {
                let s = dot_f32(qv, &vecs[i * DIM..(i + 1) * DIM]);
                if s > min_s {
                    top.push((i as u32, s));
                    if top.len() > TOP_K * 4 {
                        top.select_nth_unstable_by(TOP_K, |a, b| b.1.total_cmp(&a.1));
                        top.truncate(TOP_K);
                        min_s = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                    }
                }
            }
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            top.truncate(TOP_K);
            top.into_iter().map(|(d, _)| d).collect()
        };
        #[cfg(feature = "parallel")]
        let gt_top10: Vec<Vec<u32>> = queries.par_iter().map(compute_gt).collect();
        #[cfg(not(feature = "parallel"))]
        let gt_top10: Vec<Vec<u32>> = queries.iter().map(compute_gt).collect();
        let gt_secs = t_gt.elapsed().as_secs_f64();

        // Build Global ExtRaBitQ3 IVF index at N = 1,138,945.
        let t_build = Instant::now();
        let opts = GlobalVecBuildOptions {
            num_clusters: Some(K_CLUSTERS),
            default_nprobe: Some(16),
            kmeans_iters: 8,
            sample_size: 65_536,
            ..GlobalVecBuildOptions::default()
        };
        let bin_bytes = build_global_vec_from_f32(DIM, &vecs, &doc_ids, &opts).unwrap();
        let build_secs = t_build.elapsed().as_secs_f64();
        // Release raw 1.75 GB f32 matrix before warm/cold timing so memory pressure is realistic.
        drop(vecs);

        let size_bytes = bin_bytes.len();
        let size_mb = size_bytes as f64 / (1024.0 * 1024.0);
        let bytes_per_vec = size_bytes as f64 / (N as f64);

        let t_load = Instant::now();
        let warm_idx = GlobalVecIndex::decode_full(&bin_bytes).unwrap();
        let warm_load_ms = t_load.elapsed().as_secs_f64() * 1e3;
        let hdr_mb = warm_idx.header.data_start as f64 / (1024.0 * 1024.0);

        // Warm latency & Recall@10 across nprobe = 16 and 32 (warmup first).
        for qv in queries.iter().take(4) {
            let _ = warm_idx.search_vec(qv, TOP_K, Some(16)).unwrap();
        }
        let measure_nprobe = |nprobe: usize| -> (f64, f64, f64) {
            let mut lats_ms = Vec::with_capacity(N_QUERIES);
            let mut recall_sum = 0.0f64;
            for (qi, qv) in queries.iter().enumerate() {
                let t0 = Instant::now();
                let hits = warm_idx.search_vec(qv, TOP_K, Some(nprobe)).unwrap();
                lats_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                let gt = &gt_top10[qi];
                let mut found = 0usize;
                for &(d, _) in &hits {
                    if gt.contains(&d) {
                        found += 1;
                    }
                }
                recall_sum += (found as f64) / (TOP_K as f64);
            }
            lats_ms.sort_by(|a, b| a.total_cmp(b));
            let p50 = lats_ms[lats_ms.len() / 2];
            let p95 = lats_ms[((lats_ms.len() as f64 * 0.95).ceil() as usize).saturating_sub(1).min(lats_ms.len() - 1)];
            let recall = recall_sum / (N_QUERIES as f64);
            (p50, p95, recall)
        };

        let (p50_8, p95_8, recall_8) = measure_nprobe(8);
        let (p50_16, p95_16, recall_16) = measure_nprobe(16);
        let (p50_32, p95_32, recall_32) = measure_nprobe(32);

        // Simulated Cold VEC transfer (plain LocalBlob + SealedBlob) at N = 1,138,945!
        let root = temp_test_dir("bench_1_14m");
        let plain_dir = root.join("plain");
        fs::create_dir_all(plain_dir.join("g")).unwrap();
        fs::write(plain_dir.join(GLOBAL_VEC_IVF_FILE), &bin_bytes).unwrap();

        let mut cold_rounds = Vec::with_capacity(N_QUERIES);
        let mut cold_gets = Vec::with_capacity(N_QUERIES);
        let mut cold_bytes = Vec::with_capacity(N_QUERIES);
        for qv in &queries {
            let lb = LocalBlob::open(&plain_dir);
            let (hits, st_c) =
                cold_search_global_vec_ivf_by_vec(&lb, &warm_idx.header, qv, TOP_K, Some(16))
                    .unwrap();
            assert_eq!(hits.len(), TOP_K);
            cold_rounds.push(st_c.rounds);
            cold_gets.push(st_c.gets);
            cold_bytes.push(st_c.bytes);
        }
        cold_bytes.sort_unstable();
        cold_gets.sort_unstable();
        let cold_p50_kb = cold_bytes[cold_bytes.len() / 2] as f64 / 1024.0;
        let cold_p95_kb = cold_bytes[((cold_bytes.len() as f64 * 0.95).ceil() as usize - 1).min(cold_bytes.len() - 1)] as f64 / 1024.0;
        let cold_max_rounds = *cold_rounds.iter().max().unwrap();
        let cold_p50_gets = cold_gets[cold_gets.len() / 2];

        #[cfg(feature = "seal")]
        let (sealed_p50_kb, sealed_max_rounds) = {
            use crate::seal::SealedBlob;
            let sdir = root.join("sealed");
            let skey = StoreKey::generate().unwrap();
            let smeta = write_sealed_global_vec_dir(
                &sdir,
                &bin_bytes,
                &skey,
                DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE,
                DEFAULT_PART_SIZE,
            )
            .unwrap();
            let mut sbytes = Vec::with_capacity(12);
            let mut srounds = Vec::with_capacity(12);
            for qv in queries.iter().take(12) {
                let sb = SealedBlob::with_meta(
                    LocalBlob::open(&sdir),
                    skey.clone(),
                    smeta.clone(),
                )
                .unwrap()
                .with_coalesce_gap(0);
                let (hits, st_s) =
                    cold_search_global_vec_ivf_by_vec(&sb, &warm_idx.header, qv, TOP_K, Some(16))
                        .unwrap();
                assert_eq!(hits.len(), TOP_K);
                sbytes.push(st_s.bytes);
                srounds.push(st_s.rounds);
            }
            sbytes.sort_unstable();
            (
                sbytes[sbytes.len() / 2] as f64 / 1024.0,
                *srounds.iter().max().unwrap(),
            )
        };
        #[cfg(not(feature = "seal"))]
        let (sealed_p50_kb, sealed_max_rounds) = (0.0f64, 0u64);

        let _ = fs::remove_dir_all(&root);

        eprintln!(
            "\n=== 1.14M GLOBAL ExtRaBitQ3 IVF BENCHMARK (N={N}, dim={DIM}, K={K_CLUSTERS}) ===\n\
             gen={:.2}s gt={:.2}s build={:.2}s warm_load={:.1}ms\n\
             index_size={:.2} MiB ({:.1} B/vec) | header+dir={:.2} MiB\n\
             nprobe= 8: warm p50={:.3} ms, p95={:.3} ms | Recall@10={:.2}%\n\
             nprobe=16: warm p50={:.3} ms, p95={:.3} ms | Recall@10={:.2}%\n\
             nprobe=32: warm p50={:.3} ms, p95={:.3} ms | Recall@10={:.2}%\n\
             cold plain (nprobe=16): rounds={} | p50_gets={} | p50={:.1} KiB, p95={:.1} KiB\n\
             cold sealed 2KiB (nprobe=16): rounds={} | p50={:.1} KiB\n",
            gen_secs,
            gt_secs,
            build_secs,
            warm_load_ms,
            size_mb,
            bytes_per_vec,
            hdr_mb,
            p50_8,
            p95_8,
            recall_8 * 100.0,
            p50_16,
            p95_16,
            recall_16 * 100.0,
            p50_32,
            p95_32,
            recall_32 * 100.0,
            cold_max_rounds,
            cold_p50_gets,
            cold_p50_kb,
            cold_p95_kb,
            sealed_max_rounds,
            sealed_p50_kb,
        );

        assert!(
            size_mb < 220.0,
            "1.14M index size {size_mb:.2} MiB exceeds 220 MiB target"
        );
        assert!(
            p50_16 < 3.0,
            "1.14M warm VEC p50 {p50_16:.3} ms exceeds 3.0 ms target"
        );
        assert!(
            p95_16 < 3.0,
            "1.14M warm VEC p95 {p95_16:.3} ms exceeds 3.0 ms target"
        );
        assert_eq!(cold_max_rounds, 1, "cold VEC must take exactly 1 round");
        assert!(
            cold_p50_kb < 500.0,
            "cold VEC plain p50 {cold_p50_kb:.1} KiB exceeds 500 KiB target"
        );
        #[cfg(feature = "seal")]
        {
            assert_eq!(sealed_max_rounds, 1, "sealed cold VEC must take 1 round");
            assert!(
                sealed_p50_kb < 500.0,
                "cold VEC sealed p50 {sealed_p50_kb:.1} KiB exceeds 500 KiB target"
            );
        }
        assert!(
            recall_16 >= 0.92,
            "1.14M Recall@10 (nprobe=16) {:.2}% below 92% floor",
            recall_16 * 100.0
        );
        assert!(
            recall_32 >= 0.95,
            "1.14M Recall@10 (nprobe=32) {:.2}% below 95% floor",
            recall_32 * 100.0
        );
    }
}

// SPDX-License-Identifier: Apache-2.0

//! Global keyword index (`g/slots.bin`, `g/post.bin`, `g/ids.bin`) so cold keyword queries
//! execute in 2 batched round trips without fanning out across all shards.
//!
//! Layout (matching `GLOBAL-INDEX.md`):
//! - `g/ids.bin`: global header + shard doc ranges + trace IDs (16-byte raw UUIDs when all IDs
//!   are canonical lowercase UUIDs, otherwise compact UTF-8 table). Fetched once and cached on
//!   local disk under `<cache_dir>/<store_id>/`.
//! - `g/slots.bin`: Robin Hood open-addressing hash table of fixed 16-byte slots
//!   (`tag: u40 | df: u24 | post_offset: u40 | prefix_len: u24`), load factor <= 0.6, with
//!   `probe_window - 1` wrap-around slots appended so every probe window is one contiguous range.
//!   Sealed with 4 KiB blocks.
//! - `g/post.bin`: per-term impact-ordered 128-posting blocks (best impacts first). Each block
//!   stores an admissible `u16` `block_max` upper bound, `u16` `block_min` (omitted for flat
//!   blocks), delta+varint sorted global doc IDs, and per-block `[min, max]` `u8` impacts.
//!   For terms with `nblocks > prefix_blocks`, a compact `tail_dir` follows the prefix blocks
//!   inside `prefix_len`, followed by blocks `prefix_blocks..nblocks`. Sealed with 16 KiB blocks.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::blob::{part_object_name, Blob, BlobStats, LocalBlob, ReadRange, ReadReq, DEFAULT_PART_SIZE};
use crate::error::{Error, Result};
use crate::format::{
    decode_meta, decompress_dict_block, for_each_key_posting, for_each_posting,
    for_each_user_posting, read_varint_u32, read_varint_u32_checked, read_varint_u64,
    write_varint_u32, DictBlockMeta, DICT_FILE, DOCS_FILE, DOCS_IDX_FILE, INLINE_POSTING_MAX_DF,
    MANIFEST_FILE, META_FILE, POSTINGS_FILE,
};
use crate::http_blob::HttpBlob;
use crate::query::{reconstruct_doc_prefixed, Hit, BM25_K3};
#[cfg(feature = "seal")]
use crate::seal::{
    derive_key_id, format_store_id_hex, SealMeta, SealedBlob, StoreKey, StreamBlockSealer,
    DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE, DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
    DEFAULT_SEAL_BLOCK_SIZE, SEAL_META_FILE, SEAL_VERSION,
};
use crate::shard::Manifest;
use crate::text::{hash64, idf, tokenize};

/// Relative blob path for the global slot hash table (unsharded mode).
pub const GLOBAL_SLOTS_FILE: &str = "g/slots.bin";
/// Relative blob path for the global impact-ordered postings file.
pub const GLOBAL_POST_FILE: &str = "g/post.bin";
/// Relative blob path for the global header + doc ID / shard map table.
pub const GLOBAL_IDS_FILE: &str = "g/ids.bin";
/// Relative blob path for the global index manifest recording part sizes and counts.
pub const GLOBAL_MANIFEST_FILE: &str = "g/MANIFEST.json";

/// Format the relative blob path for sharded slot table `shard_idx` (`g/slots.0000.bin`).
pub fn global_slots_shard_file(shard_idx: u32) -> String {
    format!("g/slots.{shard_idx:04}.bin")
}

/// Postings per impact-ordered block in `g/post.bin`.
pub const GLOBAL_POST_BLOCK_SIZE: usize = 128;
/// Default number of top-impact blocks included in Round 2 `prefix_len` (64 blocks = 8,192 postings,
/// ~24 KiB cap at 1.14M scale, giving >=99% top-10 identity in strictly 2 rounds).
pub const DEFAULT_GLOBAL_PREFIX_BLOCKS: u32 = 64;
/// Default hash table load factor percentage (50% keeps Robin Hood probe windows <= 8).
pub const DEFAULT_GLOBAL_LOAD_FACTOR_PCT: u32 = 50;
/// Fixed slot size in `g/slots.bin` (bytes).
pub const GLOBAL_SLOT_BYTES: usize = 16;
/// Default hard local disk budget in GiB for `excellentdb build-global`.
pub const DEFAULT_MAX_LOCAL_GIB: f64 = 3.0;
/// Default hard local disk budget in bytes (3 GiB).
pub const DEFAULT_MAX_LOCAL_BYTES: u64 = 3 * 1024 * 1024 * 1024;
/// Default threshold above which `g/slots.bin` shards into `g/slots.NNNN.bin` (2.5 GiB).
pub const DEFAULT_SLOTS_SHARD_THRESHOLD_BYTES: u64 = 2_684_354_560;
/// Default target slot-table size per sharded `g/slots.NNNN.bin` file (256 MiB).
pub const DEFAULT_SLOTS_SHARD_TARGET_BYTES: u64 = 256 * 1024 * 1024;
/// Hard ceiling on parallel remote connections during `excellentdb build-global`.
pub const MAX_GLOBAL_BUILD_CONCURRENCY: usize = 8;

const MAGIC_GLOBAL_IDS: &[u8; 4] = b"TSGI";
const MAGIC_GLOBAL_POST: &[u8; 4] = b"TSGP";
const GLOBAL_FORMAT_VERSION: u32 = 1;

const FLAG_UUID16: u32 = 1 << 0;
const FLAG_HAS_USER_FIELD: u32 = 1 << 1;
const FLAG_HAS_KEY_FIELD: u32 = 1 << 2;
const BLOCK_FLAT_FLAG: u8 = 0x80;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const BM25F_USER_WEIGHT: f32 = 4.0;
const USER_FIELD_BONUS: f32 = 0.25;
const BM25F_KEY_WEIGHT: f32 = 4.0;
const KEY_FIELD_BONUS: f32 = 0.25;

const SLOT_HOME_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const SLOT_TAG_SEED: u64 = 0xbf58_476d_1ce4_e5b9;

/// Sealed block alignment (16 KiB) for sequential `dict.bin` / `postings.bin` cursor windows.
const WINDOW_ALIGN_BYTES: u64 = 16 * 1024;
/// Maximum slot records kept in RAM before spilling to hash-prefix buckets (~2.0 GiB at 84M terms).
const MAX_INMEM_SLOT_RECORDS: usize = 84_000_000;
/// Number of hash-prefix spill buckets (top 6 bits of `h1`; keeps open FDs <= 64).
const NUM_SPILL_BUCKETS: usize = 64;
/// Fixed wrap-around tail slots appended to each sharded `g/slots.NNNN.bin` (1 KiB per shard).
const SHARDED_SLOTS_MAX_WRAP: usize = 64;
/// Maximum combined bytes requested in one proactive cursor-refill `read_batch` (16 MiB).
const MAX_REFILL_BATCH_BYTES: usize = 16 * 1024 * 1024;
/// Maximum ranges packed into one proactive cursor-refill `read_batch`.
const MAX_REFILL_BATCH_REQS: usize = 32;
/// Number of shard `meta.bin` objects fetched per `read_batch` in Pass 1.
const META_BATCH_SHARDS: usize = 16;

/// This process's peak resident memory in bytes: `getrusage` on Unix, the peak working set on Windows, 0 elsewhere.
pub fn peak_rss_bytes() -> u64 {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct RUsageRaw {
            _utime: [u64; 2],
            _stime: [u64; 2],
            ru_maxrss: i64,
            _rest: [i64; 13],
        }
        extern "C" {
            fn getrusage(who: i32, usage: *mut RUsageRaw) -> i32;
        }
        const RUSAGE_SELF: i32 = 0;
        let mut ru = RUsageRaw {
            _utime: [0; 2],
            _stime: [0; 2],
            ru_maxrss: 0,
            _rest: [0; 13],
        };
        let rc = unsafe { getrusage(RUSAGE_SELF, &mut ru as *mut RUsageRaw) };
        if rc != 0 || ru.ru_maxrss <= 0 {
            return 0;
        }
        #[cfg(target_os = "macos")]
        {
            ru.ru_maxrss as u64
        }
        #[cfg(not(target_os = "macos"))]
        {
            (ru.ru_maxrss as u64).saturating_mul(1024)
        }
    }
    #[cfg(windows)]
    {
        // PROCESS_MEMORY_COUNTERS (psapi.h); the K32 name is exported by kernel32, so nothing extra is linked.
        #[repr(C)]
        struct Counters {
            cb: u32,
            _page_faults: u32,
            peak_working_set: usize,
            _rest: [usize; 7],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                counters: *mut Counters,
                cb: u32,
            ) -> i32;
        }
        let cb = core::mem::size_of::<Counters>() as u32;
        let mut c = Counters {
            cb,
            _page_faults: 0,
            peak_working_set: 0,
            _rest: [0; 7],
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, cb) } == 0 {
            return 0;
        }
        c.peak_working_set as u64
    }
    #[cfg(not(any(unix, windows)))]
    {
        0
    }
}

/// Options controlling [`build_global_index`] and [`build_global_index_streaming`].
#[derive(Debug, Clone)]
pub struct GlobalBuildOptions {
    /// Number of top-impact 128-posting blocks included in Round 2 `prefix_len` (default 64).
    pub prefix_blocks: u32,
    /// Hash table target load factor percentage in `[25..=60]` (default 50).
    pub load_factor_pct: u32,
    /// Fixed part size when writing objects (`None` = inherit `seal.json` or 32 MiB when sealed/remote, 0 when local plain).
    pub part_size: Option<u64>,
    /// Optional explicit 16-byte `store_id`.
    pub store_id: Option<[u8; 16]>,
    /// Hard local disk budget in bytes (default 3 GiB). Builder aborts cleanly before exceeding it.
    pub max_local_bytes: u64,
    /// Size threshold above which `g/slots.bin` shards into `g/slots.NNNN.bin` (default 2.5 GiB).
    pub slots_shard_threshold_bytes: u64,
    /// Target slot-table byte size per sharded `g/slots.NNNN.bin` file (default 256 MiB).
    pub slots_shard_target_bytes: u64,
    /// Maximum parallel remote connections (`1..=8`, default 8).
    pub max_concurrency: usize,
    /// Skip parts already present at the destination with matching exact byte length via HEAD (default true).
    pub resume: bool,
    /// Verify each uploaded part via HEAD size match after PUT (default true).
    pub verify_uploads: bool,
    /// Optional local staging directory for temporary parts and spill buckets.
    pub stage_dir: Option<PathBuf>,
    /// Maximum slot records kept in RAM before spilling to hash-prefix buckets (default 84M).
    pub max_inmem_slot_records: usize,
}

impl Default for GlobalBuildOptions {
    fn default() -> Self {
        Self {
            prefix_blocks: DEFAULT_GLOBAL_PREFIX_BLOCKS,
            load_factor_pct: DEFAULT_GLOBAL_LOAD_FACTOR_PCT,
            part_size: None,
            store_id: None,
            max_local_bytes: DEFAULT_MAX_LOCAL_BYTES,
            slots_shard_threshold_bytes: DEFAULT_SLOTS_SHARD_THRESHOLD_BYTES,
            slots_shard_target_bytes: DEFAULT_SLOTS_SHARD_TARGET_BYTES,
            max_concurrency: MAX_GLOBAL_BUILD_CONCURRENCY,
            resume: true,
            verify_uploads: true,
            stage_dir: None,
            max_inmem_slot_records: MAX_INMEM_SLOT_RECORDS,
        }
    }
}

/// Per-object part size and count metadata recorded in `g/MANIFEST.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalObjectManifest {
    pub plain_bytes: u64,
    pub stored_bytes: u64,
    pub block_size: usize,
    pub part_size: u64,
    pub part_count: u64,
    pub part_sizes: Vec<u64>,
}

/// Top-level `g/MANIFEST.json` recording part sizes, counts, and slot sharding layout.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalManifest {
    pub version: u32,
    pub store_id: String,
    pub docs: u32,
    pub shards: usize,
    pub unique_terms: u64,
    pub load_factor_pct: u32,
    pub probe_window: u32,
    pub prefix_blocks: u32,
    pub sealed: bool,
    pub part_size: u64,
    pub slots_sharded: bool,
    pub slot_shards: u32,
    pub slots_per_shard: u64,
    pub total_plain_bytes: u64,
    pub total_stored_bytes: u64,
    pub total_parts: u64,
    pub objects: BTreeMap<String, GlobalObjectManifest>,
}

impl GlobalManifest {
    pub fn to_json_pretty(&self) -> Result<String> {
        let mut objs = serde_json::Map::new();
        for (name, m) in &self.objects {
            objs.insert(
                name.clone(),
                serde_json::json!({
                    "plain_bytes": m.plain_bytes,
                    "stored_bytes": m.stored_bytes,
                    "block_size": m.block_size,
                    "part_size": m.part_size,
                    "part_count": m.part_count,
                    "part_sizes": m.part_sizes,
                }),
            );
        }
        let val = serde_json::json!({
            "version": self.version,
            "store_id": self.store_id,
            "docs": self.docs,
            "shards": self.shards,
            "unique_terms": self.unique_terms,
            "load_factor_pct": self.load_factor_pct,
            "probe_window": self.probe_window,
            "prefix_blocks": self.prefix_blocks,
            "sealed": self.sealed,
            "part_size": self.part_size,
            "slots_sharded": self.slots_sharded,
            "slot_shards": self.slot_shards,
            "slots_per_shard": self.slots_per_shard,
            "total_plain_bytes": self.total_plain_bytes,
            "total_stored_bytes": self.total_stored_bytes,
            "total_parts": self.total_parts,
            "objects": serde_json::Value::Object(objs),
        });
        Ok(serde_json::to_string_pretty(&val)?)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)?;
        let get_u64 = |obj: &serde_json::Value, key: &str| -> Result<u64> {
            obj.get(key)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| Error::Format(format!("g/MANIFEST.json missing `{key}`")))
        };
        let version = get_u64(&v, "version")? as u32;
        let store_id = v
            .get("store_id")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Error::Format("g/MANIFEST.json missing `store_id`".into()))?
            .to_owned();
        let docs = get_u64(&v, "docs")? as u32;
        let shards = get_u64(&v, "shards")? as usize;
        let unique_terms = get_u64(&v, "unique_terms")?;
        let load_factor_pct = get_u64(&v, "load_factor_pct")? as u32;
        let probe_window = get_u64(&v, "probe_window")? as u32;
        let prefix_blocks = get_u64(&v, "prefix_blocks")? as u32;
        let sealed = v.get("sealed").and_then(|x| x.as_bool()).unwrap_or(false);
        let part_size = get_u64(&v, "part_size")?;
        let slots_sharded = v
            .get("slots_sharded")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let slot_shards = v.get("slot_shards").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let slots_per_shard = get_u64(&v, "slots_per_shard")?;
        let total_plain_bytes = get_u64(&v, "total_plain_bytes")?;
        let total_stored_bytes = get_u64(&v, "total_stored_bytes")?;
        let total_parts = get_u64(&v, "total_parts")?;

        let mut objects = BTreeMap::new();
        let obj_map = v
            .get("objects")
            .and_then(|x| x.as_object())
            .ok_or_else(|| Error::Format("g/MANIFEST.json missing `objects`".into()))?;
        for (name, ov) in obj_map {
            let ps_arr = ov
                .get("part_sizes")
                .and_then(|x| x.as_array())
                .ok_or_else(|| {
                    Error::Format(format!("g/MANIFEST.json object `{name}` missing `part_sizes`"))
                })?;
            let mut part_sizes = Vec::with_capacity(ps_arr.len());
            for item in ps_arr {
                part_sizes.push(item.as_u64().ok_or_else(|| {
                    Error::Format(format!("invalid part_size entry in `{name}`"))
                })?);
            }
            objects.insert(
                name.clone(),
                GlobalObjectManifest {
                    plain_bytes: get_u64(ov, "plain_bytes")?,
                    stored_bytes: get_u64(ov, "stored_bytes")?,
                    block_size: get_u64(ov, "block_size")? as usize,
                    part_size: get_u64(ov, "part_size")?,
                    part_count: get_u64(ov, "part_count")?,
                    part_sizes,
                },
            );
        }

        Ok(Self {
            version,
            store_id,
            docs,
            shards,
            unique_terms,
            load_factor_pct,
            probe_window,
            prefix_blocks,
            sealed,
            part_size,
            slots_sharded,
            slot_shards,
            slots_per_shard,
            total_plain_bytes,
            total_stored_bytes,
            total_parts,
            objects,
        })
    }
}

/// Summary statistics returned by [`build_global_index`] and [`build_global_index_streaming`].
#[derive(Debug, Clone)]
pub struct GlobalBuildStats {
    pub docs: u32,
    pub shards: usize,
    pub unique_terms: u64,
    pub num_slots: u64,
    pub slot_shards: u32,
    pub slots_per_shard: u64,
    pub probe_window: u32,
    pub prefix_blocks: u32,
    pub load_factor: f64,
    pub impact_max_s: f32,
    pub store_id_hex: String,
    pub slots_bytes: u64,
    pub post_bytes: u64,
    pub ids_bytes: u64,
    pub total_global_bytes: u64,
    pub peak_disk_written_bytes: u64,
    pub peak_local_disk_bytes: u64,
    pub peak_rss_bytes: u64,
    pub bytes_downloaded: u64,
    pub bytes_uploaded: u64,
    pub parts_total: u64,
    pub parts_uploaded: u64,
    pub parts_skipped: u64,
    pub manifest_bytes: u64,
    pub sealed: bool,
    pub sealed_bytes: u64,
    pub secs: f64,
}

/// Ranked global keyword hit with shard location for optional text retrieval.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalHit {
    pub global_doc_id: u32,
    pub id: String,
    pub score: f32,
    pub shard_idx: u32,
    pub shard_name: String,
    pub local_doc_id: u32,
}

impl GlobalHit {
    pub fn into_hit(self) -> Hit {
        Hit {
            id: self.id,
            score: self.score,
        }
    }
}

/// Diagnostics for a global keyword query.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlobalQueryDiag {
    pub query_terms: usize,
    pub matched_terms: usize,
    pub scored_terms: usize,
    pub blocks_decoded: usize,
    pub blocks_skipped: usize,
    pub provably_exact: bool,
}

/// Decoded fixed 16-byte slot in `g/slots.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotEntry {
    /// 40-bit non-zero hash tag (0 denotes an empty slot).
    pub tag: u64,
    /// Global document frequency (24-bit, up to 16,777,215).
    pub df: u32,
    /// Byte offset of this term's posting list in `g/post.bin` (40-bit, up to 1 TiB).
    pub post_offset: u64,
    /// Byte length of the Round-2 prefix (first `prefix_blocks` + optional `tail_dir`) (24-bit).
    pub prefix_len: u32,
}

impl SlotEntry {
    #[inline]
    pub fn encode(&self) -> [u8; GLOBAL_SLOT_BYTES] {
        let mut out = [0u8; GLOBAL_SLOT_BYTES];
        let tag_le = self.tag.to_le_bytes();
        out[0..5].copy_from_slice(&tag_le[0..5]);
        let df_le = self.df.to_le_bytes();
        out[5..8].copy_from_slice(&df_le[0..3]);
        let off_le = self.post_offset.to_le_bytes();
        out[8..13].copy_from_slice(&off_le[0..5]);
        let plen_le = self.prefix_len.to_le_bytes();
        out[13..16].copy_from_slice(&plen_le[0..3]);
        out
    }

    #[inline]
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        debug_assert!(bytes.len() >= GLOBAL_SLOT_BYTES);
        let mut tag_b = [0u8; 8];
        tag_b[0..5].copy_from_slice(&bytes[0..5]);
        let tag = u64::from_le_bytes(tag_b);
        if tag == 0 {
            return None;
        }
        let df = (bytes[5] as u32) | ((bytes[6] as u32) << 8) | ((bytes[7] as u32) << 16);
        let mut off_b = [0u8; 8];
        off_b[0..5].copy_from_slice(&bytes[8..13]);
        let post_offset = u64::from_le_bytes(off_b);
        let prefix_len =
            (bytes[13] as u32) | ((bytes[14] as u32) << 8) | ((bytes[15] as u32) << 16);
        Some(Self {
            tag,
            df,
            post_offset,
            prefix_len,
        })
    }
}

#[cfg(test)]
#[inline]
fn slot_is_empty(slot: &[u8; GLOBAL_SLOT_BYTES]) -> bool {
    (slot[0] | slot[1] | slot[2] | slot[3] | slot[4]) == 0
}

#[inline]
pub(crate) fn term_slot_location(
    term: &str,
    num_slots_or_per_shard: u64,
    slot_shards: u32,
) -> (Option<u32>, u64, u64) {
    let h1 = hash64(SLOT_HOME_SEED, term.as_bytes());
    let h2 = hash64(SLOT_TAG_SEED, term.as_bytes());
    let raw_tag = h2 & 0x00ff_ffff_ffff;
    let tag = if raw_tag == 0 { 1 } else { raw_tag };
    if slot_shards <= 1 {
        (None, h1 % num_slots_or_per_shard, tag)
    } else {
        let k = slot_shards.trailing_zeros();
        let shard = (h1 >> (64 - k)) as u32;
        let low_mask = (1u64 << (64 - k)) - 1;
        let home = (h1 & low_mask) % num_slots_or_per_shard;
        (Some(shard), home, tag)
    }
}

#[inline]
fn find_slot_in_window(window: &[u8], target_tag: u64) -> Option<SlotEntry> {
    for chunk in window.chunks_exact(GLOBAL_SLOT_BYTES) {
        let Some(entry) = SlotEntry::decode(chunk) else {
            // Robin Hood invariant: empty slot terminates probe chain.
            return None;
        };
        if entry.tag == target_tag {
            return Some(entry);
        }
    }
    None
}

/// Global header + doc ID table loaded from `g/ids.bin`.
#[derive(Debug, Clone)]
pub struct GlobalIds {
    pub store_id: [u8; 16],
    pub total_docs: u32,
    /// Total slots in `g/slots.bin` when `slot_shards == 0`, or slots per shard when `slot_shards >= 2`.
    pub num_slots: u64,
    /// `0` = single `g/slots.bin`; power-of-two `>= 2` = sharded `g/slots.0000.bin..g/slots.{N-1:04}.bin`.
    pub slot_shards: u32,
    pub probe_window: u32,
    pub prefix_blocks: u32,
    pub impact_max_s: f32,
    pub avg_dl: f32,
    pub avg_user_dl: f32,
    pub avg_key_dl: f32,
    pub flags: u32,
    pub shard_names: Vec<String>,
    /// Starting global doc ID for each shard (`len == num_shards + 1`, last == `total_docs`).
    pub shard_doc_bases: Vec<u32>,
    id_storage: DocIdStorage,
}

#[derive(Debug, Clone)]
enum DocIdStorage {
    Uuid16(Vec<u8>),
    Utf8 { offsets: Vec<u32>, data: Vec<u8> },
}

impl GlobalIds {
    pub fn store_id_hex(&self) -> String {
        hex_encode_bytes(&self.store_id)
    }

    /// Resolve a global doc ID to `(shard_idx, shard_name, local_doc_id)`.
    #[inline]
    pub fn resolve_shard(&self, gid: u32) -> Option<(u32, &str, u32)> {
        if gid >= self.total_docs || self.shard_names.is_empty() {
            return None;
        }
        let idx = self
            .shard_doc_bases
            .partition_point(|&b| b <= gid)
            .checked_sub(1)?;
        let base = self.shard_doc_bases[idx];
        Some((idx as u32, self.shard_names[idx].as_str(), gid - base))
    }

    /// Format or slice the trace ID string for `gid`.
    #[inline]
    pub fn doc_id(&self, gid: u32) -> String {
        let i = gid as usize;
        match &self.id_storage {
            DocIdStorage::Uuid16(raw) => {
                let start = i * 16;
                format_uuid16(&raw[start..start + 16])
            }
            DocIdStorage::Utf8 { offsets, data } => {
                let s = offsets[i] as usize;
                let e = offsets[i + 1] as usize;
                std::str::from_utf8(&data[s..e]).unwrap_or("").to_owned()
            }
        }
    }

    /// Compare two doc IDs lexicographically without allocating for UUID16 mode.
    #[inline]
    pub fn cmp_doc_ids(&self, a: u32, b: u32) -> Ordering {
        let ia = a as usize;
        let ib = b as usize;
        match &self.id_storage {
            // Canonical lowercase UUID strings sort in the exact same order as raw big-endian bytes!
            DocIdStorage::Uuid16(raw) => {
                raw[ia * 16..ia * 16 + 16].cmp(&raw[ib * 16..ib * 16 + 16])
            }
            DocIdStorage::Utf8 { offsets, data } => {
                let sa = &data[offsets[ia] as usize..offsets[ia + 1] as usize];
                let sb = &data[offsets[ib] as usize..offsets[ib + 1] as usize];
                sa.cmp(sb)
            }
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let shards_est: usize = self.shard_names.iter().map(|s| 6 + s.len()).sum();
        let ids_est: usize = match &self.id_storage {
            DocIdStorage::Uuid16(raw) => raw.len(),
            DocIdStorage::Utf8 { offsets, data } => offsets.len() * 4 + data.len(),
        };
        let mut out = Vec::with_capacity(72 + shards_est + ids_est);
        out.extend_from_slice(MAGIC_GLOBAL_IDS);
        out.extend_from_slice(&GLOBAL_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.store_id);
        out.extend_from_slice(&self.total_docs.to_le_bytes());
        out.extend_from_slice(&(self.shard_names.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.num_slots.to_le_bytes());
        out.extend_from_slice(&self.probe_window.to_le_bytes());
        out.extend_from_slice(&self.prefix_blocks.to_le_bytes());
        out.extend_from_slice(&self.impact_max_s.to_le_bytes());
        out.extend_from_slice(&self.avg_dl.to_le_bytes());
        out.extend_from_slice(&self.avg_user_dl.to_le_bytes());
        out.extend_from_slice(&self.avg_key_dl.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.slot_shards.to_le_bytes());

        for (si, name) in self.shard_names.iter().enumerate() {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(nb);
            let count = self.shard_doc_bases[si + 1] - self.shard_doc_bases[si];
            out.extend_from_slice(&count.to_le_bytes());
        }

        match &self.id_storage {
            DocIdStorage::Uuid16(raw) => {
                out.extend_from_slice(raw);
            }
            DocIdStorage::Utf8 { offsets, data } => {
                for &off in offsets {
                    out.extend_from_slice(&off.to_le_bytes());
                }
                out.extend_from_slice(data);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 72 {
            return Err(Error::Format("truncated g/ids.bin header".into()));
        }
        if &bytes[0..4] != MAGIC_GLOBAL_IDS {
            return Err(Error::Format("bad g/ids.bin magic".into()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != GLOBAL_FORMAT_VERSION {
            return Err(Error::Format(format!(
                "unsupported g/ids.bin version {ver}"
            )));
        }
        let mut store_id = [0u8; 16];
        store_id.copy_from_slice(&bytes[8..24]);
        let total_docs = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
        let num_shards = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;
        let num_slots = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let probe_window = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        let prefix_blocks = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
        let impact_max_s = f32::from_le_bytes(bytes[48..52].try_into().unwrap());
        let avg_dl = f32::from_le_bytes(bytes[52..56].try_into().unwrap());
        let avg_user_dl = f32::from_le_bytes(bytes[56..60].try_into().unwrap());
        let avg_key_dl = f32::from_le_bytes(bytes[60..64].try_into().unwrap());
        let flags = u32::from_le_bytes(bytes[64..68].try_into().unwrap());
        let slot_shards = u32::from_le_bytes(bytes[68..72].try_into().unwrap());
        if num_slots == 0
            || probe_window == 0
            || prefix_blocks == 0
            || !impact_max_s.is_finite()
            || impact_max_s <= 0.0
            || (slot_shards != 0 && (slot_shards < 2 || !slot_shards.is_power_of_two()))
        {
            return Err(Error::Format("invalid g/ids.bin header fields".into()));
        }

        let mut pos = 72usize;
        let mut shard_names = Vec::with_capacity(num_shards);
        let mut shard_doc_bases = Vec::with_capacity(num_shards + 1);
        shard_doc_bases.push(0u32);
        let mut acc_docs = 0u32;
        for _ in 0..num_shards {
            if pos + 2 > bytes.len() {
                return Err(Error::Format("truncated g/ids.bin shard name len".into()));
            }
            let nlen = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + nlen + 4 > bytes.len() {
                return Err(Error::Format("truncated g/ids.bin shard entry".into()));
            }
            let name = std::str::from_utf8(&bytes[pos..pos + nlen])
                .map_err(|e| Error::Format(e.to_string()))?
                .to_owned();
            pos += nlen;
            let count = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            pos += 4;
            acc_docs = acc_docs
                .checked_add(count)
                .ok_or_else(|| Error::Format("g/ids.bin shard doc overflow".into()))?;
            shard_names.push(name);
            shard_doc_bases.push(acc_docs);
        }
        if acc_docs != total_docs {
            return Err(Error::Format(format!(
                "g/ids.bin shard doc sum ({acc_docs}) != total_docs ({total_docs})"
            )));
        }

        let id_storage = if (flags & FLAG_UUID16) != 0 {
            let need = (total_docs as usize)
                .checked_mul(16)
                .ok_or_else(|| Error::Format("g/ids.bin uuid table overflow".into()))?;
            if pos + need > bytes.len() {
                return Err(Error::Format("truncated g/ids.bin uuid table".into()));
            }
            DocIdStorage::Uuid16(bytes[pos..pos + need].to_vec())
        } else {
            let off_count = (total_docs as usize) + 1;
            let off_bytes = off_count
                .checked_mul(4)
                .ok_or_else(|| Error::Format("g/ids.bin offset table overflow".into()))?;
            if pos + off_bytes > bytes.len() {
                return Err(Error::Format("truncated g/ids.bin utf8 offsets".into()));
            }
            let mut offsets = Vec::with_capacity(off_count);
            for i in 0..off_count {
                let o = u32::from_le_bytes(bytes[pos + i * 4..pos + (i + 1) * 4].try_into().unwrap());
                offsets.push(o);
            }
            pos += off_bytes;
            let data_len = *offsets.last().unwrap_or(&0) as usize;
            if pos + data_len > bytes.len() {
                return Err(Error::Format("truncated g/ids.bin utf8 data".into()));
            }
            let data = bytes[pos..pos + data_len].to_vec();
            DocIdStorage::Utf8 { offsets, data }
        };

        Ok(Self {
            store_id,
            total_docs,
            num_slots,
            slot_shards,
            probe_window,
            prefix_blocks,
            impact_max_s,
            avg_dl,
            avg_user_dl,
            avg_key_dl,
            flags,
            shard_names,
            shard_doc_bases,
            id_storage,
        })
    }
}

fn parse_canonical_uuid16(s: &str) -> Option<[u8; 16]> {
    let b = s.as_bytes();
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    let hex_nib = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 16];
    let mut oi = 0usize;
    let mut i = 0usize;
    while i < 36 {
        if i == 8 || i == 13 || i == 18 || i == 23 {
            i += 1;
            continue;
        }
        let hi = hex_nib(b[i])?;
        let lo = hex_nib(b[i + 1])?;
        out[oi] = (hi << 4) | lo;
        oi += 1;
        i += 2;
    }
    Some(out)
}

fn format_uuid16(raw: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 36];
    let mut pos = 0usize;
    for (i, &byte) in raw[..16].iter().enumerate() {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            buf[pos] = b'-';
            pos += 1;
        }
        buf[pos] = HEX[(byte >> 4) as usize];
        buf[pos + 1] = HEX[(byte & 0x0f) as usize];
        pos += 2;
    }
    // SAFETY: `buf` contains only lowercase ASCII hex and '-'.
    String::from_utf8(buf.to_vec()).unwrap()
}

fn hex_encode_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Deterministic 16-byte store ID for plain (unsealed) stores, derived from shard layout & docs.
fn derive_plain_store_id(
    shard_names: &[String],
    shard_doc_bases: &[u32],
    total_weighted_dl: u64,
    first_doc_id: &str,
    last_doc_id: &str,
) -> [u8; 16] {
    let mut h1 = hash64(0x1357_9bdf_2468_ace0, b"tsp-global-store-id-v1");
    let mut h2 = hash64(0xfedc_ba98_7654_3210, b"tsp-global-store-id-v1");
    for (name, &base) in shard_names.iter().zip(shard_doc_bases.iter()) {
        h1 = hash64(h1 ^ (base as u64), name.as_bytes());
        h2 = hash64(h2.wrapping_add(base as u64), name.as_bytes());
    }
    h1 = hash64(h1 ^ total_weighted_dl, first_doc_id.as_bytes());
    h2 = hash64(h2 ^ total_weighted_dl.rotate_left(17), last_doc_id.as_bytes());
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&h1.to_le_bytes());
    out[8..16].copy_from_slice(&h2.to_le_bytes());
    out
}

// ============================================================================
// Persistent disk cache for immutable `g/ids.bin` (and `seal.json`), keyed by store_id
// ============================================================================

/// Default local disk cache directory for immutable `g/ids.bin` (and `seal.json`).
pub fn default_global_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("EXCELLENTDB_GLOBAL_CACHE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    std::env::temp_dir().join("excellentdb-global-cache")
}

/// Compute a stable cache-target fingerprint for a local store directory (includes `g/ids.bin`
/// or `seal.json` size+mtime so rebuilding a local store invalidates the target pointer cleanly).
pub fn local_target_cache_key(dir: &Path, sealed: bool) -> String {
    let canon = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let probe_paths = [
        dir.join("seal.json"),
        dir.join(GLOBAL_IDS_FILE),
        dir.join(format!("{GLOBAL_IDS_FILE}.p00000")),
    ];
    let mut sig = format!("local:{}:sealed={sealed}", canon.display());
    for p in probe_paths {
        if let Ok(m) = fs::metadata(&p) {
            let mt = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            sig.push_str(&format!("|{}:{}@{mt}", p.file_name().unwrap_or_default().to_string_lossy(), m.len()));
        }
    }
    sig
}

/// Client-side disk cache wrapper for `g/ids.bin` (and `seal.json` when placed under
/// `SealedBlob`), storing cached objects under `<cache_dir>/<store_id>/`.
///
/// Only whole-object reads (`ReadRange::All`) of `seal.json` and `g/ids.bin` are cached;
/// `g/slots.bin` and `g/post.bin` range reads ALWAYS hit the inner `Blob` untouched.
pub struct GlobalCacheBlob<B: Blob> {
    inner: B,
    cache_dir: PathBuf,
    target_hash: String,
    store_id_hex: RwLock<Option<String>>,
    expected_ids_len: RwLock<Option<u64>>,
}

impl<B: Blob> GlobalCacheBlob<B> {
    pub fn new(inner: B, cache_dir: impl AsRef<Path>, target_key: &str) -> Result<Self> {
        let dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(dir.join("targets"))?;
        let h1 = hash64(0x243f_6a88_85a3_08d3, target_key.as_bytes());
        let h2 = hash64(0x1319_8a2e_0370_7344, target_key.as_bytes());
        let target_hash = format!("{h1:016x}{h2:016x}");
        let ptr_path = dir.join("targets").join(format!("{target_hash}.store_id"));
        let existing_sid = fs::read_to_string(&ptr_path)
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        Ok(Self {
            inner,
            cache_dir: dir,
            target_hash,
            store_id_hex: RwLock::new(existing_sid),
            expected_ids_len: RwLock::new(None),
        })
    }

    pub fn inner(&self) -> &B {
        &self.inner
    }

    pub fn store_id_hex(&self) -> Option<String> {
        self.store_id_hex.read().ok().and_then(|g| g.clone())
    }

    fn is_cacheable(name: &str, range: ReadRange) -> bool {
        matches!(range, ReadRange::All) && matches!(name, "seal.json" | GLOBAL_IDS_FILE)
    }

    fn cache_file_name(name: &str) -> &'static str {
        match name {
            "seal.json" => "seal.json",
            GLOBAL_IDS_FILE => "g_ids.bin",
            _ => "other.bin",
        }
    }

    fn object_cache_path(&self, sid: &str, name: &str) -> PathBuf {
        self.cache_dir.join(sid).join(Self::cache_file_name(name))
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

    fn extract_seal_info(seal_bytes: &[u8]) -> Option<(String, Option<u64>)> {
        let v: serde_json::Value = serde_json::from_slice(seal_bytes).ok()?;
        let sid = v.get("store_id")?.as_str()?.trim().to_owned();
        if sid.len() != 32 || !sid.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let ids_sz = v
            .get("object_sizes")
            .and_then(|o| o.get(GLOBAL_IDS_FILE))
            .and_then(|x| x.as_u64());
        Some((sid, ids_sz))
    }

    fn extract_plain_ids_store_id(ids_bytes: &[u8]) -> Option<String> {
        if ids_bytes.len() >= 24 && &ids_bytes[0..4] == MAGIC_GLOBAL_IDS {
            Some(hex_encode_bytes(&ids_bytes[8..24]))
        } else {
            None
        }
    }
}

impl<B: Blob> Blob for GlobalCacheBlob<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<Option<Vec<u8>>> = vec![None; reqs.len()];
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_reqs: Vec<ReadReq<'_>> = Vec::new();

        let cur_sid = self.store_id_hex();
        for (i, req) in reqs.iter().enumerate() {
            if Self::is_cacheable(req.name, req.range) {
                if let Some(ref sid) = cur_sid {
                    if let Ok(bytes) = fs::read(self.object_cache_path(sid, req.name)) {
                        out[i] = Some(bytes);
                        continue;
                    }
                }
            }
            miss_indices.push(i);
            miss_reqs.push(*req);
        }

        if !miss_reqs.is_empty() {
            let fetched = self.inner.read_batch(&miss_reqs)?;

            // Discover store_id (and expected sealed g/ids.bin length if parted) from fetched bytes.
            let mut discovered_sid = cur_sid;
            let mut expected_ids_sz = self.expected_ids_len.read().ok().and_then(|g| *g);

            for (req, buf) in miss_reqs.iter().zip(fetched.iter()) {
                if req.name == "seal.json" {
                    if let Some((sid, ids_sz)) = Self::extract_seal_info(buf) {
                        discovered_sid = Some(sid);
                        if ids_sz.is_some() {
                            expected_ids_sz = ids_sz;
                        }
                    }
                }
            }
            if discovered_sid.is_none() {
                for (req, buf) in miss_reqs.iter().zip(fetched.iter()) {
                    if req.name == GLOBAL_IDS_FILE {
                        if let Some(sid) = Self::extract_plain_ids_store_id(buf) {
                            discovered_sid = Some(sid);
                        }
                    }
                }
            }

            if let Some(ref sid) = discovered_sid {
                if let Ok(mut g) = self.store_id_hex.write() {
                    *g = Some(sid.clone());
                }
                if let Ok(mut g) = self.expected_ids_len.write() {
                    *g = expected_ids_sz;
                }
                let ptr_path = self
                    .cache_dir
                    .join("targets")
                    .join(format!("{}.store_id", self.target_hash));
                Self::write_atomic(&ptr_path, sid.as_bytes());

                for (req, buf) in miss_reqs.iter().zip(fetched.iter()) {
                    if !Self::is_cacheable(req.name, req.range) {
                        continue;
                    }
                    if req.name == GLOBAL_IDS_FILE {
                        if let Some(exp) = expected_ids_sz {
                            if buf.len() as u64 != exp {
                                // Partial multi-part fetch before seal.json configured object_sizes;
                                // wait for SealedBlob's refetch of the complete object.
                                continue;
                            }
                        }
                    }
                    Self::write_atomic(&self.object_cache_path(sid, req.name), buf);
                }
            }

            for (idx, buf) in miss_indices.into_iter().zip(fetched.into_iter()) {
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
}

// ============================================================================
// Block Encoding & Decoding for `g/post.bin`
// ============================================================================

/// Encode one impact-ordered block of `1..=128` `(global_doc_id, impact_s)` postings into `out`.
/// Returns `block_max_u16` (admissible upper bound via `ceil`).
fn encode_impact_block(
    chunk: &mut [(u32, f32)],
    impact_max_s: f32,
    out: &mut Vec<u8>,
) -> u16 {
    debug_assert!(!chunk.is_empty() && chunk.len() <= GLOBAL_POST_BLOCK_SIZE);
    let mut raw_max = 0.0f32;
    let mut raw_min = f32::INFINITY;
    for &(_, s) in chunk.iter() {
        if s > raw_max {
            raw_max = s;
        }
        if s < raw_min {
            raw_min = s;
        }
    }
    let scale_inv = 65535.0f32 / impact_max_s.max(1e-6);
    let scale = impact_max_s / 65535.0f32;
    let block_max_u16 = (raw_max * scale_inv).ceil().clamp(1.0, 65535.0) as u16;
    let block_min_u16 = (raw_min * scale_inv)
        .floor()
        .clamp(0.0, block_max_u16 as f32) as u16;

    // Sort postings inside the block by ascending global doc ID for tight delta+varint encoding.
    chunk.sort_unstable_by_key(|&(doc_id, _)| doc_id);

    let count = chunk.len();
    let is_flat = block_max_u16 == block_min_u16;
    let ctrl = ((count - 1) as u8) | if is_flat { BLOCK_FLAT_FLAG } else { 0 };
    out.push(ctrl);
    out.extend_from_slice(&block_max_u16.to_le_bytes());
    if !is_flat {
        out.extend_from_slice(&block_min_u16.to_le_bytes());
    }

    let mut prev = 0u32;
    for (i, &(doc_id, _)) in chunk.iter().enumerate() {
        let delta = if i == 0 { doc_id } else { doc_id - prev - 1 };
        prev = doc_id;
        write_varint_u32(delta, out);
    }

    if !is_flat {
        let bmax = (block_max_u16 as f32) * scale;
        let bmin = (block_min_u16 as f32) * scale;
        let inv_span = 4095.0f32 / (bmax - bmin).max(1e-9);
        let pairs = count / 2;
        for p in 0..pairs {
            let q0 = ((chunk[2 * p].1 - bmin) * inv_span)
                .round()
                .clamp(0.0, 4095.0) as u16;
            let q1 = ((chunk[2 * p + 1].1 - bmin) * inv_span)
                .round()
                .clamp(0.0, 4095.0) as u16;
            out.push((q0 & 0xff) as u8);
            out.push((q1 & 0xff) as u8);
            out.push((((q0 >> 8) & 0x0f) as u8) | ((((q1 >> 8) & 0x0f) as u8) << 4));
        }
        if (count & 1) == 1 {
            let q = ((chunk[count - 1].1 - bmin) * inv_span)
                .round()
                .clamp(0.0, 4095.0) as u16;
            out.extend_from_slice(&q.to_le_bytes());
        }
    }
    block_max_u16
}

/// Encode a term's entire posting list into `term_buf` (reused buffer).
/// Returns `prefix_len` (byte length covering blocks `0..min(nblocks, prefix_blocks)` plus
/// `tail_dir` if `nblocks > prefix_blocks`).
fn encode_term_postings(
    postings: &mut [(u32, f32)],
    prefix_blocks: u32,
    impact_max_s: f32,
    term_buf: &mut Vec<u8>,
    tail_buf: &mut Vec<u8>,
    tail_dir: &mut Vec<u8>,
) -> u32 {
    term_buf.clear();
    if postings.is_empty() {
        return 0;
    }
    // Sort by descending impact (ties broken by ascending global doc ID).
    postings.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let pblocks = prefix_blocks as usize;
    let nblocks = postings.len().div_ceil(GLOBAL_POST_BLOCK_SIZE);

    if nblocks <= pblocks {
        for chunk in postings.chunks_mut(GLOBAL_POST_BLOCK_SIZE) {
            encode_impact_block(chunk, impact_max_s, term_buf);
        }
        return term_buf.len() as u32;
    }

    // Encode prefix blocks directly into term_buf.
    let split_idx = pblocks * GLOBAL_POST_BLOCK_SIZE;
    let (head, tail) = postings.split_at_mut(split_idx);
    for chunk in head.chunks_mut(GLOBAL_POST_BLOCK_SIZE) {
        encode_impact_block(chunk, impact_max_s, term_buf);
    }

    // Encode tail blocks into tail_buf and record compact tail_dir.
    tail_buf.clear();
    tail_dir.clear();
    for chunk in tail.chunks_mut(GLOBAL_POST_BLOCK_SIZE) {
        let start = tail_buf.len();
        let bmax_u16 = encode_impact_block(chunk, impact_max_s, tail_buf);
        let blen = (tail_buf.len() - start) as u32;
        tail_dir.extend_from_slice(&bmax_u16.to_le_bytes());
        write_varint_u32(blen, tail_dir);
    }

    // Append tail_dir right after prefix blocks (included in prefix_len!).
    term_buf.extend_from_slice(tail_dir);
    let prefix_len = term_buf.len() as u32;
    // Append tail blocks immediately after prefix_len.
    term_buf.extend_from_slice(tail_buf);
    prefix_len
}

// ============================================================================
// Streaming Sink Abstraction, Disk Budget Enforcement, & Shard-by-Shard Builder
// ============================================================================

/// Destination sink for streaming `excellentdb build-global` output objects (local dir or remote HTTP).
pub trait BlobSink: Send + Sync {
    /// Return `Some(len)` if raw object `raw_name` already exists with exact byte length `len`.
    fn head_len(&self, raw_name: &str) -> Result<Option<u64>>;
    /// Upload/write complete raw object `raw_name` atomically.
    fn put_object(&self, raw_name: &str, data: &[u8]) -> Result<()>;
    /// Upload/move a completed local temp file at `tmp_path` (`len` bytes) into `raw_name`.
    /// Returns `true` if `tmp_path` was moved into local destination storage (still occupies
    /// local disk when `is_local_fs()` is true), or `false` if `tmp_path` was deleted after upload.
    fn put_from_temp_file(&self, raw_name: &str, tmp_path: &Path, len: u64) -> Result<bool> {
        let mut buf = vec![0u8; len as usize];
        if len > 0 {
            let mut f = File::open(tmp_path)?;
            f.read_exact(&mut buf)?;
        }
        self.put_object(raw_name, &buf)?;
        let _ = fs::remove_file(tmp_path);
        Ok(false)
    }
    /// Read an optional small metadata object (e.g. `seal.json`), returning `None` if absent.
    fn read_optional(&self, raw_name: &str) -> Result<Option<Vec<u8>>>;
    /// Whether objects written to this sink occupy local disk counted against `--max-local-gib`.
    fn is_local_fs(&self) -> bool;
    /// Cumulative bytes actually uploaded/written (excluding skipped resumed parts).
    fn bytes_uploaded(&self) -> u64;
    /// `(parts_uploaded, parts_skipped)` counters.
    fn part_counts(&self) -> (u64, u64);
    /// Record a part skipped because `head_len` matched the expected byte size.
    fn record_skipped(&self);
}

/// Local-directory [`BlobSink`] (atomic write via `.tmp` + rename).
pub struct LocalDirSink {
    dir: PathBuf,
    local_fs: bool,
    bytes_uploaded: AtomicU64,
    parts_uploaded: AtomicU64,
    parts_skipped: AtomicU64,
}

impl LocalDirSink {
    /// Create a local filesystem sink whose written objects count toward `--max-local-gib`.
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            local_fs: true,
            bytes_uploaded: AtomicU64::new(0),
            parts_uploaded: AtomicU64::new(0),
            parts_skipped: AtomicU64::new(0),
        }
    }

    /// Create a local directory sink simulating a remote bucket (written objects do not count
    /// against local staging disk budget, matching `--dst-url` behavior for local verification).
    pub fn simulated_remote(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            local_fs: false,
            bytes_uploaded: AtomicU64::new(0),
            parts_uploaded: AtomicU64::new(0),
            parts_skipped: AtomicU64::new(0),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl BlobSink for LocalDirSink {
    fn head_len(&self, raw_name: &str) -> Result<Option<u64>> {
        match fs::metadata(self.dir.join(raw_name)) {
            Ok(m) if m.is_file() => Ok(Some(m.len())),
            Ok(_) => Ok(None),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn put_object(&self, raw_name: &str, data: &[u8]) -> Result<()> {
        let target = self.dir.join(raw_name);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = target.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &target)?;
        self.bytes_uploaded
            .fetch_add(data.len() as u64, AtomicOrdering::Relaxed);
        self.parts_uploaded.fetch_add(1, AtomicOrdering::Relaxed);
        Ok(())
    }

    fn put_from_temp_file(&self, raw_name: &str, tmp_path: &Path, len: u64) -> Result<bool> {
        let target = self.dir.join(raw_name);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if fs::rename(tmp_path, &target).is_err() {
            // Cross-device fallback (e.g. /tmp -> another mount).
            let mut buf = vec![0u8; len as usize];
            if len > 0 {
                let mut f = File::open(tmp_path)?;
                f.read_exact(&mut buf)?;
            }
            let tmp = target.with_extension(format!("tmp.{}", std::process::id()));
            fs::write(&tmp, &buf)?;
            fs::rename(&tmp, &target)?;
            let _ = fs::remove_file(tmp_path);
        }
        self.bytes_uploaded.fetch_add(len, AtomicOrdering::Relaxed);
        self.parts_uploaded.fetch_add(1, AtomicOrdering::Relaxed);
        Ok(self.local_fs)
    }

    fn read_optional(&self, raw_name: &str) -> Result<Option<Vec<u8>>> {
        match fs::read(self.dir.join(raw_name)) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn is_local_fs(&self) -> bool {
        self.local_fs
    }

    fn bytes_uploaded(&self) -> u64 {
        self.bytes_uploaded.load(AtomicOrdering::Relaxed)
    }

    fn part_counts(&self) -> (u64, u64) {
        (
            self.parts_uploaded.load(AtomicOrdering::Relaxed),
            self.parts_skipped.load(AtomicOrdering::Relaxed),
        )
    }

    fn record_skipped(&self) {
        self.parts_skipped.fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// Remote HTTP/HTTPS [`BlobSink`] wrapping [`HttpBlob`] (HEAD resume, PUT upload, optional HEAD verify).
pub struct HttpBlobSink {
    http: Arc<HttpBlob>,
    verify: bool,
    bytes_uploaded: AtomicU64,
    parts_uploaded: AtomicU64,
    parts_skipped: AtomicU64,
}

impl HttpBlobSink {
    pub fn new(http: Arc<HttpBlob>, verify: bool) -> Self {
        Self {
            http,
            verify,
            bytes_uploaded: AtomicU64::new(0),
            parts_uploaded: AtomicU64::new(0),
            parts_skipped: AtomicU64::new(0),
        }
    }

    pub fn http(&self) -> &Arc<HttpBlob> {
        &self.http
    }
}

impl BlobSink for HttpBlobSink {
    fn head_len(&self, raw_name: &str) -> Result<Option<u64>> {
        self.http.head_object_len(raw_name)
    }

    fn put_object(&self, raw_name: &str, data: &[u8]) -> Result<()> {
        self.http.put_object(raw_name, data)?;
        if self.verify {
            let got = self.http.head_object_len(raw_name)?;
            if got != Some(data.len() as u64) {
                return Err(Error::Io(io::Error::other(format!(
                    "HEAD verification failed for {raw_name}: expected {} bytes, got {got:?}",
                    data.len()
                ))));
            }
        }
        self.bytes_uploaded
            .fetch_add(data.len() as u64, AtomicOrdering::Relaxed);
        self.parts_uploaded.fetch_add(1, AtomicOrdering::Relaxed);
        Ok(())
    }

    fn read_optional(&self, raw_name: &str) -> Result<Option<Vec<u8>>> {
        match self.http.read_all(raw_name) {
            Ok(b) => Ok(Some(b)),
            Err(Error::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn is_local_fs(&self) -> bool {
        false
    }

    fn bytes_uploaded(&self) -> u64 {
        self.bytes_uploaded.load(AtomicOrdering::Relaxed)
    }

    fn part_counts(&self) -> (u64, u64) {
        (
            self.parts_uploaded.load(AtomicOrdering::Relaxed),
            self.parts_skipped.load(AtomicOrdering::Relaxed),
        )
    }

    fn record_skipped(&self) {
        self.parts_skipped.fetch_add(1, AtomicOrdering::Relaxed);
    }
}

/// Hard local-disk budget tracker: aborts cleanly BEFORE any write would exceed `max_bytes`.
struct LocalDiskBudget {
    max_bytes: u64,
    cur_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    total_written: AtomicU64,
}

impl LocalDiskBudget {
    fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            cur_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            total_written: AtomicU64::new(0),
        }
    }

    fn reserve(&self, add: u64) -> Result<()> {
        if add == 0 {
            return Ok(());
        }
        let cur = self.cur_bytes.load(AtomicOrdering::Relaxed);
        let next = cur.saturating_add(add);
        if next > self.max_bytes {
            return Err(Error::InvalidInput(format!(
                "local disk budget exceeded: current {cur} B + next {add} B = {next} B > limit {} B ({:.3} GiB); increase --max-local-gib or use a smaller --part-size",
                self.max_bytes,
                self.max_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )));
        }
        self.cur_bytes.store(next, AtomicOrdering::Relaxed);
        let prev_peak = self.peak_bytes.load(AtomicOrdering::Relaxed);
        if next > prev_peak {
            self.peak_bytes.store(next, AtomicOrdering::Relaxed);
        }
        self.total_written.fetch_add(add, AtomicOrdering::Relaxed);
        Ok(())
    }

    fn release(&self, sub: u64) {
        if sub == 0 {
            return;
        }
        let cur = self.cur_bytes.load(AtomicOrdering::Relaxed);
        self.cur_bytes
            .store(cur.saturating_sub(sub), AtomicOrdering::Relaxed);
    }

    fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(AtomicOrdering::Relaxed)
    }
}

/// RAII cleanup guard ensuring temporary staging files are removed on normal exit or abort.
struct StageDirGuard {
    dir: PathBuf,
}

impl StageDirGuard {
    fn create(dir: PathBuf) -> Result<Self> {
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for StageDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Streams plaintext bytes of one logical object (optionally sealed in fixed `TSB1` blocks)
/// sequentially into fixed-size parts (e.g. 32 MiB), uploading (or skipping via HEAD resume)
/// and deleting each local temp part file as soon as it is complete.
struct StreamingObjectWriter<'a, S: BlobSink> {
    rel_name: String,
    stage_dir: &'a Path,
    sink: &'a S,
    budget: &'a LocalDiskBudget,
    part_size: u64,
    resume: bool,
    block_size: usize,
    #[cfg(feature = "seal")]
    sealer: Option<StreamBlockSealer>,
    plain_buf: Vec<u8>,
    sealed_blk: Vec<u8>,
    plain_total: u64,
    stored_total: u64,
    part_sizes: Vec<u64>,
    cur_part_idx: u32,
    cur_part_written: u64,
    cur_tmp_path: Option<PathBuf>,
    cur_writer: Option<BufWriter<File>>,
}

impl<'a, S: BlobSink> StreamingObjectWriter<'a, S> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rel_name: impl Into<String>,
        stage_dir: &'a Path,
        sink: &'a S,
        budget: &'a LocalDiskBudget,
        part_size: u64,
        resume: bool,
        block_size: usize,
        #[cfg(feature = "seal")] sealer: Option<StreamBlockSealer>,
    ) -> Self {
        let plain_cap = if block_size > 0 { block_size } else { 0 };
        Self {
            rel_name: rel_name.into(),
            stage_dir,
            sink,
            budget,
            part_size,
            resume,
            block_size,
            #[cfg(feature = "seal")]
            sealer,
            plain_buf: Vec::with_capacity(plain_cap),
            sealed_blk: Vec::with_capacity(plain_cap + 64),
            plain_total: 0,
            stored_total: 0,
            part_sizes: Vec::new(),
            cur_part_idx: 0,
            cur_part_written: 0,
            cur_tmp_path: None,
            cur_writer: None,
        }
    }

    fn open_part_tmp(&mut self) -> Result<()> {
        let safe_name = self.rel_name.replace('/', "_");
        let tmp_name = if self.part_size == 0 {
            format!(".obj.{safe_name}.tmp")
        } else {
            format!(".part.{safe_name}.p{:05}.tmp", self.cur_part_idx)
        };
        let path = self.stage_dir.join(tmp_name);
        let f = File::create(&path)?;
        self.cur_tmp_path = Some(path);
        self.cur_writer = Some(BufWriter::with_capacity(256 * 1024, f));
        self.cur_part_written = 0;
        Ok(())
    }

    fn flush_current_part(&mut self) -> Result<()> {
        let Some(mut w) = self.cur_writer.take() else {
            return Ok(());
        };
        w.flush()?;
        drop(w);
        let tmp_path = self.cur_tmp_path.take().expect("tmp path present");
        let len = self.cur_part_written;
        let remote_name = if self.part_size == 0 {
            self.rel_name.clone()
        } else {
            part_object_name(&self.rel_name, self.cur_part_idx)
        };

        let mut skipped = false;
        if self.resume {
            if let Some(existing_len) = self.sink.head_len(&remote_name)? {
                if existing_len == len {
                    self.sink.record_skipped();
                    skipped = true;
                }
            }
        }

        if skipped {
            let _ = fs::remove_file(&tmp_path);
            self.budget.release(len);
        } else {
            let kept_local = self.sink.put_from_temp_file(&remote_name, &tmp_path, len)?;
            if !kept_local {
                self.budget.release(len);
            }
        }

        self.part_sizes.push(len);
        self.cur_part_idx += 1;
        self.cur_part_written = 0;
        Ok(())
    }

    fn write_raw_output(&mut self, mut data: &[u8]) -> Result<()> {
        if self.cur_writer.is_none() {
            self.open_part_tmp()?;
        }
        if self.part_size == 0 {
            self.budget.reserve(data.len() as u64)?;
            self.cur_writer.as_mut().unwrap().write_all(data)?;
            self.cur_part_written += data.len() as u64;
            self.stored_total += data.len() as u64;
            return Ok(());
        }
        while !data.is_empty() {
            if self.cur_writer.is_none() {
                self.open_part_tmp()?;
            }
            if self.cur_part_written >= self.part_size {
                self.flush_current_part()?;
                self.open_part_tmp()?;
            }
            let room = (self.part_size - self.cur_part_written) as usize;
            let take = data.len().min(room);
            self.budget.reserve(take as u64)?;
            self.cur_writer.as_mut().unwrap().write_all(&data[..take])?;
            self.cur_part_written += take as u64;
            self.stored_total += take as u64;
            data = &data[take..];
            if self.cur_part_written >= self.part_size {
                self.flush_current_part()?;
            }
        }
        Ok(())
    }

    /// Append plaintext bytes to this streaming object.
    fn write_plain(&mut self, mut data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.plain_total += data.len() as u64;
        #[cfg(feature = "seal")]
        if self.sealer.is_some() {
            let bs = self.block_size;
            while !data.is_empty() {
                if self.plain_buf.is_empty() && data.len() >= bs {
                    self.sealed_blk.clear();
                    self.sealer
                        .as_mut()
                        .unwrap()
                        .seal_next_block(&data[..bs], &mut self.sealed_blk)?;
                    let blk = std::mem::take(&mut self.sealed_blk);
                    let res = self.write_raw_output(&blk);
                    self.sealed_blk = blk;
                    res?;
                    data = &data[bs..];
                } else {
                    let room = bs - self.plain_buf.len();
                    let take = data.len().min(room);
                    self.plain_buf.extend_from_slice(&data[..take]);
                    data = &data[take..];
                    if self.plain_buf.len() == bs {
                        self.sealed_blk.clear();
                        self.sealer
                            .as_mut()
                            .unwrap()
                            .seal_next_block(&self.plain_buf, &mut self.sealed_blk)?;
                        self.plain_buf.clear();
                        let blk = std::mem::take(&mut self.sealed_blk);
                        let res = self.write_raw_output(&blk);
                        self.sealed_blk = blk;
                        res?;
                    }
                }
            }
            return Ok(());
        }
        self.write_raw_output(data)
    }

    /// Finalize all remaining buffered plaintext, upload/skip the final part, delete temp files,
    /// and return the per-object manifest record.
    fn finish(mut self) -> Result<GlobalObjectManifest> {
        #[cfg(feature = "seal")]
        if let Some(ref mut sealer) = self.sealer {
            if !self.plain_buf.is_empty() || sealer.blocks_sealed() == 0 {
                self.sealed_blk.clear();
                sealer.seal_next_block(&self.plain_buf, &mut self.sealed_blk)?;
                self.plain_buf.clear();
                let blk = std::mem::take(&mut self.sealed_blk);
                let res = self.write_raw_output(&blk);
                self.sealed_blk = blk;
                res?;
            }
        }
        if self.cur_writer.is_none() && self.part_sizes.is_empty() {
            // Empty unsealed object -> 0-byte file/part.
            self.open_part_tmp()?;
        }
        if self.cur_writer.is_some() {
            self.flush_current_part()?;
        }
        Ok(GlobalObjectManifest {
            plain_bytes: self.plain_total,
            stored_bytes: self.stored_total,
            block_size: self.block_size,
            part_size: self.part_size,
            part_count: self.part_sizes.len() as u64,
            part_sizes: self.part_sizes,
        })
    }
}

#[inline]
fn align_window(offset: u64, len: usize, win_size: usize) -> (u64, usize) {
    let aligned_off = offset & !(WINDOW_ALIGN_BYTES - 1);
    let need = ((offset - aligned_off) as usize).saturating_add(len);
    let raw_len = need.max(win_size);
    let align = WINDOW_ALIGN_BYTES as usize;
    let aligned_len = raw_len.div_ceil(align) * align;
    (aligned_off, aligned_len)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefillKind {
    Dict,
    Post,
}

struct ShardTermItem {
    term: String,
    df: u32,
    post_offset: u64,
    post_len: u32,
    inline: Option<Vec<u8>>,
}

struct ShardTermCursor {
    doc_base: u32,
    num_docs: u32,
    has_user_field: bool,
    has_key_field: bool,
    dict_name: String,
    post_name: String,
    dict_blocks: Vec<DictBlockMeta>,
    next_block: usize,
    entries: Vec<ShardTermItem>,
    entry_idx: usize,
    dict_win_off: u64,
    dict_win: Vec<u8>,
    post_win_off: u64,
    post_win: Vec<u8>,
}

impl ShardTermCursor {
    fn new_with_initial_dict(
        shard_name: &str,
        doc_base: u32,
        num_docs: u32,
        has_user_field: bool,
        has_key_field: bool,
        dict_blocks: Vec<DictBlockMeta>,
        initial_dict_off: u64,
        initial_dict_win: Vec<u8>,
    ) -> Self {
        Self {
            doc_base,
            num_docs,
            has_user_field,
            has_key_field,
            dict_name: format!("{shard_name}/{DICT_FILE}"),
            post_name: format!("{shard_name}/{POSTINGS_FILE}"),
            dict_blocks,
            next_block: 0,
            entries: Vec::new(),
            entry_idx: 0,
            dict_win_off: initial_dict_off,
            dict_win: initial_dict_win,
            post_win_off: 0,
            post_win: Vec::new(),
        }
    }

    fn current_term(&self) -> Option<&str> {
        self.entries.get(self.entry_idx).map(|e| e.term.as_str())
    }

    #[inline]
    fn has_dict_slice(&self, offset: u64, len: usize) -> bool {
        let win_end = self.dict_win_off + self.dict_win.len() as u64;
        offset >= self.dict_win_off && offset + (len as u64) <= win_end
    }

    #[inline]
    fn has_post_slice(&self, offset: u64, len: usize) -> bool {
        let win_end = self.post_win_off + self.post_win.len() as u64;
        offset >= self.post_win_off && offset + (len as u64) <= win_end
    }

    /// Next uncached `dict.bin` window if `next_block` falls outside the current `dict_win`.
    fn pending_dict_refill(&self, dict_win_size: usize) -> Option<(u64, usize)> {
        let blk = self.dict_blocks.get(self.next_block)?;
        let len = blk.len as usize;
        if self.has_dict_slice(blk.offset, len) {
            None
        } else {
            Some(align_window(blk.offset, len, dict_win_size))
        }
    }

    /// Next uncached `postings.bin` window for the earliest upcoming external posting entry.
    fn pending_post_refill(&self, post_win_size: usize) -> Option<(u64, usize)> {
        let item = self.entries[self.entry_idx..]
            .iter()
            .find(|e| e.inline.is_none())?;
        let len = item.post_len as usize;
        if self.has_post_slice(item.post_offset, len) {
            None
        } else {
            Some(align_window(item.post_offset, len, post_win_size))
        }
    }

    /// Load the next non-empty dict block from `dict_win`, returning `Ok(None)` if a dict refill
    /// for `(offset, len)` is needed first, `Ok(Some(true))` if entries were loaded, or
    /// `Ok(Some(false))` if the shard is exhausted.
    fn try_load_next_block(&mut self) -> Result<std::result::Result<bool, (u64, usize)>> {
        self.entries.clear();
        self.entry_idx = 0;
        while self.next_block < self.dict_blocks.len() {
            let blk = &self.dict_blocks[self.next_block];
            let off = blk.offset;
            let len = blk.len as usize;
            if !self.has_dict_slice(off, len) {
                return Ok(Err((off, len)));
            }
            self.next_block += 1;

            let rel = (off - self.dict_win_off) as usize;
            let comp = &self.dict_win[rel..rel + len];
            let raw = decompress_dict_block(comp)?;
            let mut pos = 0usize;
            let count = read_varint_u32(&raw, &mut pos) as usize;
            let mut prev_ext_offset = read_varint_u64(&raw, &mut pos);
            let mut term_buf: Vec<u8> = Vec::with_capacity(128);
            self.entries.reserve(count);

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
                    let inline = raw[pos..pos + ilen].to_vec();
                    pos += ilen;
                    self.entries.push(ShardTermItem {
                        term,
                        df,
                        post_offset: 0,
                        post_len: ilen as u32,
                        inline: Some(inline),
                    });
                } else {
                    let delta = read_varint_u64(&raw, &mut pos);
                    let plen = read_varint_u32(&raw, &mut pos);
                    prev_ext_offset += delta;
                    self.entries.push(ShardTermItem {
                        term,
                        df,
                        post_offset: prev_ext_offset,
                        post_len: plen,
                        inline: None,
                    });
                }
            }
            if !self.entries.is_empty() {
                return Ok(Ok(true));
            }
        }
        // Release window buffers once shard is exhausted.
        self.dict_win = Vec::new();
        self.post_win = Vec::new();
        Ok(Ok(false))
    }

    fn current_missing_post_slice(&self) -> Option<(u64, usize)> {
        let item = &self.entries[self.entry_idx];
        if item.inline.is_some() {
            return None;
        }
        let len = item.post_len as usize;
        if self.has_post_slice(item.post_offset, len) {
            None
        } else {
            Some((item.post_offset, len))
        }
    }

    /// Decode current term's postings (caller has ensured `post_win` covers any external slice),
    /// append `(global_doc_id, s)` to `out_postings`, and advance `entry_idx`. Returns `true`
    /// if the current block still has entries or `false` if the caller must load the next block.
    fn emit_current_from_buffer(
        &mut self,
        inv_dl: &[f32],
        inv_udl: &[f32],
        inv_kdl: &[f32],
        body_scratch: &mut Vec<(u32, u32, u32, u32)>,
        out_postings: &mut Vec<(u32, f32)>,
    ) -> Result<bool> {
        let item = &self.entries[self.entry_idx];
        let df = item.df;
        let doc_base = self.doc_base;
        let num_docs = self.num_docs;
        let use_user = self.has_user_field;
        let use_key = self.has_key_field;

        let bytes: &[u8] = if let Some(ref ib) = item.inline {
            ib.as_slice()
        } else {
            let rel = (item.post_offset - self.post_win_off) as usize;
            let len = item.post_len as usize;
            if rel + len > self.post_win.len() {
                return Err(Error::Format(format!(
                    "truncated postings slice at {}..{} in {}",
                    item.post_offset,
                    item.post_offset + len as u64,
                    self.post_name
                )));
            }
            &self.post_win[rel..rel + len]
        };

        if !use_user && !use_key {
            let _ = for_each_posting(bytes, df, |local_doc, tf| {
                if local_doc >= num_docs {
                    return;
                }
                let gid = doc_base + local_doc;
                let nb = (tf as f32) * inv_dl[gid as usize];
                let s = nb / (nb + BM25_K1);
                if s > 0.0 {
                    out_postings.push((gid, s));
                }
            });
        } else {
            body_scratch.clear();
            let tail = for_each_posting(bytes, df, |local_doc, tf| {
                if local_doc < num_docs {
                    body_scratch.push((local_doc, tf, 0, 0));
                }
            });
            let mut ui = 0usize;
            let ktail = if use_user {
                for_each_user_posting(tail, |local_doc, utf| {
                    if local_doc >= num_docs {
                        return;
                    }
                    while ui < body_scratch.len() && body_scratch[ui].0 < local_doc {
                        ui += 1;
                    }
                    if ui < body_scratch.len() && body_scratch[ui].0 == local_doc {
                        body_scratch[ui].2 = utf;
                    } else {
                        body_scratch.insert(ui, (local_doc, 0, utf, 0));
                    }
                })
            } else {
                for_each_user_posting(tail, |_, _| {})
            };
            if use_key {
                let mut ki = 0usize;
                for_each_key_posting(ktail, |local_doc, ktf| {
                    if local_doc >= num_docs {
                        return;
                    }
                    while ki < body_scratch.len() && body_scratch[ki].0 < local_doc {
                        ki += 1;
                    }
                    if ki < body_scratch.len() && body_scratch[ki].0 == local_doc {
                        body_scratch[ki].3 = ktf;
                    } else {
                        body_scratch.insert(ki, (local_doc, 0, 0, ktf));
                    }
                });
            }

            for &(local_doc, tf, utf, ktf) in body_scratch.iter() {
                let gid = doc_base + local_doc;
                let gidx = gid as usize;
                let nb = (tf as f32) * inv_dl[gidx];
                let nu = if use_user && utf > 0 {
                    (utf as f32) * inv_udl[gidx]
                } else {
                    0.0
                };
                let nk = if use_key && ktf > 0 {
                    (ktf as f32) * inv_kdl[gidx]
                } else {
                    0.0
                };
                let p = nb
                    + if use_user { BM25F_USER_WEIGHT * nu } else { 0.0 }
                    + if use_key { BM25F_KEY_WEIGHT * nk } else { 0.0 };
                let mut s = if p > 0.0 { p / (p + BM25_K1) } else { 0.0 };
                if use_user && nu > 0.0 {
                    s += USER_FIELD_BONUS * nu / (nu + BM25_K1);
                }
                if use_key && nk > 0.0 {
                    s += KEY_FIELD_BONUS * nk / (nk + BM25_K1);
                }
                if s > 0.0 {
                    out_postings.push((gid, s));
                }
            }
        }

        self.entry_idx += 1;
        Ok(self.entry_idx < self.entries.len())
    }
}

/// Refill cursor `primary_si` (dict or postings) in ONE batched `blob.read_batch`, opportunistically
/// piggybacking other active cursors whose next dict block or next external posting falls outside
/// their current read window (capped at `MAX_REFILL_BATCH_BYTES` and `MAX_REFILL_BATCH_REQS`).
fn refill_cursors_batched<B: Blob>(
    blob: &B,
    cursors: &mut [Option<ShardTermCursor>],
    primary_si: usize,
    primary_kind: RefillKind,
    primary_offset: u64,
    primary_len: usize,
    dict_win_size: usize,
    post_win_size: usize,
) -> Result<()> {
    let win_size = match primary_kind {
        RefillKind::Dict => dict_win_size,
        RefillKind::Post => post_win_size,
    };
    let (p_off, p_len) = align_window(primary_offset, primary_len, win_size);
    let mut plan: Vec<(usize, RefillKind, u64, usize)> = Vec::with_capacity(MAX_REFILL_BATCH_REQS);
    plan.push((primary_si, primary_kind, p_off, p_len));
    let mut total_bytes = p_len;

    for (si, cur_opt) in cursors.iter().enumerate() {
        if plan.len() >= MAX_REFILL_BATCH_REQS || total_bytes >= MAX_REFILL_BATCH_BYTES {
            break;
        }
        let Some(cur) = cur_opt else { continue };
        if si == primary_si {
            // Also check the complementary stream on the primary cursor if needed.
            let other_kind = match primary_kind {
                RefillKind::Dict => RefillKind::Post,
                RefillKind::Post => RefillKind::Dict,
            };
            let cand = match other_kind {
                RefillKind::Dict => cur.pending_dict_refill(dict_win_size),
                RefillKind::Post => cur.pending_post_refill(post_win_size),
            };
            if let Some((off, len)) = cand {
                if total_bytes + len <= MAX_REFILL_BATCH_BYTES {
                    plan.push((si, other_kind, off, len));
                    total_bytes += len;
                }
            }
            continue;
        }
        if let Some((off, len)) = cur.pending_dict_refill(dict_win_size) {
            if plan.len() < MAX_REFILL_BATCH_REQS && total_bytes + len <= MAX_REFILL_BATCH_BYTES {
                plan.push((si, RefillKind::Dict, off, len));
                total_bytes += len;
            }
        }
        if let Some((off, len)) = cur.pending_post_refill(post_win_size) {
            if plan.len() < MAX_REFILL_BATCH_REQS && total_bytes + len <= MAX_REFILL_BATCH_BYTES {
                plan.push((si, RefillKind::Post, off, len));
                total_bytes += len;
            }
        }
    }

    let reqs: Vec<ReadReq<'_>> = plan
        .iter()
        .map(|&(si, kind, off, len)| {
            let cur = cursors[si].as_ref().expect("active cursor");
            let name = match kind {
                RefillKind::Dict => cur.dict_name.as_str(),
                RefillKind::Post => cur.post_name.as_str(),
            };
            ReadReq {
                name,
                range: ReadRange::Clamped {
                    offset: off,
                    max_len: len,
                },
            }
        })
        .collect();

    let bufs = blob.read_batch(&reqs)?;
    for ((si, kind, off, _), buf) in plan.into_iter().zip(bufs.into_iter()) {
        let cur = cursors[si].as_mut().expect("active cursor");
        match kind {
            RefillKind::Dict => {
                cur.dict_win_off = off;
                cur.dict_win = buf;
            }
            RefillKind::Post => {
                cur.post_win_off = off;
                cur.post_win = buf;
            }
        }
    }

    // Verify primary request actually received enough bytes for the requested slice.
    let primary = cursors[primary_si].as_ref().expect("primary cursor");
    let ok = match primary_kind {
        RefillKind::Dict => primary.has_dict_slice(primary_offset, primary_len),
        RefillKind::Post => primary.has_post_slice(primary_offset, primary_len),
    };
    if !ok {
        let name = match primary_kind {
            RefillKind::Dict => primary.dict_name.as_str(),
            RefillKind::Post => primary.post_name.as_str(),
        };
        return Err(Error::Format(format!(
            "truncated slice at {primary_offset}..{} in {name}",
            primary_offset + primary_len as u64
        )));
    }
    Ok(())
}

/// Fetch `requests` (grouped into batches) across at most `max_concurrency` (`<= 8`) parallel threads.
fn fetch_batches_bounded<B: Blob>(
    blob: &Arc<B>,
    batches: &[Vec<(String, ReadRange)>],
    max_concurrency: usize,
) -> Result<Vec<Vec<Vec<u8>>>> {
    let nb = batches.len();
    if nb == 0 {
        return Ok(Vec::new());
    }
    let workers = nb.min(max_concurrency.clamp(1, MAX_GLOBAL_BUILD_CONCURRENCY));
    if workers <= 1 || nb == 1 {
        let mut out = Vec::with_capacity(nb);
        for batch in batches {
            let reqs: Vec<ReadReq<'_>> = batch
                .iter()
                .map(|(n, r)| ReadReq {
                    name: n.as_str(),
                    range: *r,
                })
                .collect();
            out.push(blob.read_batch(&reqs)?);
        }
        return Ok(out);
    }

    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<Vec<Vec<u8>>>>>> =
        Mutex::new((0..nb).map(|_| None).collect());

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let blob = Arc::clone(blob);
            let next_ref = &next;
            let results_ref = &results;
            scope.spawn(move || loop {
                let idx = next_ref.fetch_add(1, AtomicOrdering::Relaxed);
                if idx >= nb {
                    break;
                }
                let batch = &batches[idx];
                let reqs: Vec<ReadReq<'_>> = batch
                    .iter()
                    .map(|(n, r)| ReadReq {
                        name: n.as_str(),
                        range: *r,
                    })
                    .collect();
                let res = blob.read_batch(&reqs);
                if let Ok(mut g) = results_ref.lock() {
                    g[idx] = Some(res);
                }
            });
        }
    });

    results
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .into_iter()
        .map(|o| o.expect("batch worker result"))
        .collect()
}

/// Hash-prefix bucketed spill writer (64 buckets by top 6 bits of `h1`), enforcing `LocalDiskBudget`.
struct SlotSpillBuckets {
    paths: Vec<PathBuf>,
    writers: Vec<BufWriter<File>>,
    counts: Vec<u64>,
    bytes: Vec<u64>,
}

impl SlotSpillBuckets {
    fn create(stage_dir: &Path) -> Result<Self> {
        let mut paths = Vec::with_capacity(NUM_SPILL_BUCKETS);
        let mut writers = Vec::with_capacity(NUM_SPILL_BUCKETS);
        for b in 0..NUM_SPILL_BUCKETS {
            let p = stage_dir.join(format!(".slot_spill_b{b:02}.tmp"));
            let f = File::create(&p)?;
            paths.push(p);
            writers.push(BufWriter::with_capacity(64 * 1024, f));
        }
        Ok(Self {
            paths,
            writers,
            counts: vec![0u64; NUM_SPILL_BUCKETS],
            bytes: vec![0u64; NUM_SPILL_BUCKETS],
        })
    }

    fn write_record(
        &mut self,
        h1: u64,
        slot_bytes: &[u8; GLOBAL_SLOT_BYTES],
        budget: &LocalDiskBudget,
    ) -> Result<()> {
        budget.reserve(24)?;
        let b = (h1 >> 58) as usize;
        let w = &mut self.writers[b];
        w.write_all(&h1.to_le_bytes())?;
        w.write_all(slot_bytes)?;
        self.counts[b] += 1;
        self.bytes[b] += 24;
        Ok(())
    }

    fn finish_writing(mut self) -> Result<(Vec<PathBuf>, Vec<u64>, Vec<u64>)> {
        for w in &mut self.writers {
            w.flush()?;
        }
        drop(self.writers);
        Ok((self.paths, self.counts, self.bytes))
    }
}

/// Insert one slot into a Robin Hood open-addressing table using 1-byte `psl` (`dist + 1`, 0 = empty).
/// Produces bit-identical placement to storing explicit home indices while using 4x less aux RAM.
#[inline]
fn robin_hood_insert_psl(
    home: usize,
    mut cur_slot: [u8; GLOBAL_SLOT_BYTES],
    table: &mut [[u8; GLOBAL_SLOT_BYTES]],
    psl: &mut [u8],
) -> Result<()> {
    let n = table.len();
    let mut pos = home;
    let mut dist = 0usize;
    loop {
        if dist >= 254 {
            return Err(Error::Format(
                "Robin Hood probe distance exceeded 254 slots".into(),
            ));
        }
        let existing = psl[pos];
        if existing == 0 {
            table[pos] = cur_slot;
            psl[pos] = (dist + 1) as u8;
            return Ok(());
        }
        let existing_dist = (existing - 1) as usize;
        if existing_dist < dist {
            std::mem::swap(&mut table[pos], &mut cur_slot);
            psl[pos] = (dist + 1) as u8;
            dist = existing_dist;
        }
        pos += 1;
        if pos == n {
            pos = 0;
        }
        dist += 1;
    }
}

#[derive(Eq, PartialEq)]
struct MergeHeapItem {
    term: String,
    shard_idx: usize,
}

impl Ord for MergeHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by term, then shard_idx.
        other
            .term
            .cmp(&self.term)
            .then_with(|| other.shard_idx.cmp(&self.shard_idx))
    }
}

impl PartialOrd for MergeHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Build the global keyword index (`g/slots.bin` or `g/slots.NNNN.bin`, `g/post.bin`, `g/ids.bin`,
/// `g/MANIFEST.json`) from a local sharded store directory into a local destination directory.
pub fn build_global_index(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
    #[cfg(feature = "seal")] key_opt: Option<&StoreKey>,
    #[cfg(not(feature = "seal"))] key_opt: Option<&()>,
    opts: &GlobalBuildOptions,
) -> Result<GlobalBuildStats> {
    let src_dir = src_dir.as_ref();
    let dst_dir = dst_dir.as_ref();
    let sink = LocalDirSink::new(dst_dir);

    #[cfg(feature = "seal")]
    let src_is_sealed = src_dir.join(SEAL_META_FILE).exists();
    #[cfg(not(feature = "seal"))]
    let src_is_sealed = false;

    if src_is_sealed {
        #[cfg(feature = "seal")]
        {
            let key = key_opt.ok_or_else(|| {
                Error::InvalidInput(
                    "source store is sealed (seal.json present); pass --key-file".into(),
                )
            })?;
            let blob = SealedBlob::open(LocalBlob::open(src_dir), key.clone())?
                .with_coalesce_gap(0);
            let src_seal_meta = Some(blob.meta()?.clone());
            return build_global_index_streaming(
                Arc::new(blob),
                src_seal_meta,
                &sink,
                Some(key),
                opts,
            );
        }
        #[cfg(not(feature = "seal"))]
        {
            return Err(Error::InvalidInput(
                "sealed source requires building excellentdb with `seal` feature".into(),
            ));
        }
    }

    let blob = Arc::new(LocalBlob::open(src_dir));
    build_global_index_streaming(blob, None, &sink, key_opt, opts)
}

/// Build the global keyword index streaming from any source [`Blob`] (local or remote sealed
/// `HttpBlob`, reading ONLY `manifest.json`, `meta.bin`, `dict.bin`, `postings.bin` — never
/// `docs.bin` or `vectors.bin`) into any destination [`BlobSink`] (local directory or remote
/// `HttpBlobSink`).
///
/// Enforces `opts.max_local_bytes` (default 3 GiB), streams `g/post.bin`, `g/slots*.bin`, and
/// `g/ids.bin` in fixed parts (default 32 MiB when sealed/remote), skips already-present parts
/// via `HEAD` when `opts.resume` is true, deletes each local temp part immediately after upload,
/// shards `g/slots.NNNN.bin` into ~256 MiB hash-prefix files whenever the table would exceed
/// `opts.slots_shard_threshold_bytes` (default 2.5 GiB), and writes `g/MANIFEST.json`.
pub fn build_global_index_streaming<B: Blob + 'static, S: BlobSink>(
    blob: Arc<B>,
    #[cfg(feature = "seal")] src_seal_meta: Option<SealMeta>,
    #[cfg(not(feature = "seal"))] _src_seal_meta: Option<()>,
    sink: &S,
    #[cfg(feature = "seal")] key_opt: Option<&StoreKey>,
    #[cfg(not(feature = "seal"))] _key_opt: Option<&()>,
    opts: &GlobalBuildOptions,
) -> Result<GlobalBuildStats> {
    if opts.prefix_blocks == 0 {
        return Err(Error::InvalidInput("prefix_blocks must be >= 1".into()));
    }
    if !(25..=60).contains(&opts.load_factor_pct) {
        return Err(Error::InvalidInput(
            "load_factor_pct must be between 25 and 60".into(),
        ));
    }
    if opts.max_local_bytes == 0 {
        return Err(Error::InvalidInput("max_local_bytes must be > 0".into()));
    }

    let t0 = Instant::now();
    let max_conc = opts.max_concurrency.clamp(1, MAX_GLOBAL_BUILD_CONCURRENCY);
    let stats_before = blob.stats();

    let manifest_bytes = blob.read_all(MANIFEST_FILE)?;
    let manifest = Manifest::from_json_bytes(&manifest_bytes)?;
    if manifest.shards.is_empty() || manifest.total_docs == 0 {
        return Err(Error::InvalidInput(
            "source sharded store has no shards or 0 documents".into(),
        ));
    }

    let num_shards = manifest.shards.len();
    let total_docs = manifest.total_docs;
    let total_docs_usize = total_docs as usize;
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

    let base_norm = 1.0f32 - BM25_B;
    let inv_avg_dl = BM25_B / global_avg_dl.max(1e-6);

    // Pass 1: fetch each shard's `meta.bin` in batched chunks (<= 16 shards/batch, <= 8 parallel),
    // then process in strict shard order to collect per-doc norms, doc IDs, and dict block anchors.
    let mut inv_dl = vec![0.0f32; total_docs_usize];
    let mut inv_udl: Vec<f32> = Vec::new();
    let mut inv_kdl: Vec<f32> = Vec::new();
    let mut shard_names = Vec::with_capacity(num_shards);
    let mut shard_doc_bases = Vec::with_capacity(num_shards + 1);
    shard_doc_bases.push(0u32);
    let mut shard_has_user = Vec::with_capacity(num_shards);
    let mut shard_has_key = Vec::with_capacity(num_shards);
    let mut shard_dict_blocks: Vec<Vec<DictBlockMeta>> = Vec::with_capacity(num_shards);

    let mut all_uuid16 = true;
    let mut uuid16_raw: Vec<u8> = Vec::with_capacity(total_docs_usize * 16);
    let mut utf8_offsets: Vec<u32> = Vec::new();
    let mut utf8_data: Vec<u8> = Vec::new();
    let mut first_doc_id = String::new();
    let mut last_doc_id = String::new();
    let mut any_user_field = false;
    let mut any_key_field = false;

    let mut doc_cursor = 0u32;
    let meta_group_size = META_BATCH_SHARDS * max_conc;
    for group_start in (0..num_shards).step_by(meta_group_size) {
        let group_end = (group_start + meta_group_size).min(num_shards);
        let mut batches: Vec<Vec<(String, ReadRange)>> = Vec::new();
        for chunk_start in (group_start..group_end).step_by(META_BATCH_SHARDS) {
            let chunk_end = (chunk_start + META_BATCH_SHARDS).min(group_end);
            let reqs = manifest.shards[chunk_start..chunk_end]
                .iter()
                .map(|e| (format!("{}/{META_FILE}", e.name), ReadRange::All))
                .collect();
            batches.push(reqs);
        }
        let fetched_batches = fetch_batches_bounded(&blob, &batches, max_conc)?;
        let mut flat_metas = fetched_batches.into_iter().flatten();

        for entry in &manifest.shards[group_start..group_end] {
            let meta_bytes = flat_metas
                .next()
                .ok_or_else(|| Error::Format("missing shard meta.bin in batch response".into()))?;
            let meta = decode_meta(&meta_bytes)?;
            let n = meta.num_docs as usize;
            let doc_base = doc_cursor;
            if doc_base as usize + n > total_docs_usize {
                return Err(Error::Format(
                    "shard doc counts exceed manifest.total_docs".into(),
                ));
            }

            if meta.has_user_field {
                any_user_field = true;
                if inv_udl.is_empty() {
                    inv_udl.resize(total_docs_usize, 0.0);
                }
                let eff_avg_u = if global_avg_user_dl > 0.0 {
                    global_avg_user_dl
                } else {
                    meta.avg_user_dl
                };
                let inv_avg_u = BM25_B / eff_avg_u.max(1e-6);
                for (di, &udl) in meta.user_doc_lens.iter().take(n).enumerate() {
                    inv_udl[doc_base as usize + di] =
                        1.0f32 / (base_norm + (udl as f32) * inv_avg_u);
                }
            }
            if meta.has_key_field {
                any_key_field = true;
                if inv_kdl.is_empty() {
                    inv_kdl.resize(total_docs_usize, 0.0);
                }
                let eff_avg_k = if global_avg_key_dl > 0.0 {
                    global_avg_key_dl
                } else {
                    meta.avg_key_dl
                };
                let inv_avg_k = BM25_B / eff_avg_k.max(1e-6);
                for (di, &kdl) in meta.key_doc_lens.iter().take(n).enumerate() {
                    inv_kdl[doc_base as usize + di] =
                        1.0f32 / (base_norm + (kdl as f32) * inv_avg_k);
                }
            }

            for (di, &dl) in meta.doc_lens.iter().take(n).enumerate() {
                inv_dl[doc_base as usize + di] = 1.0f32 / (base_norm + (dl as f32) * inv_avg_dl);
            }

            for id in meta.doc_ids.iter().take(n) {
                if first_doc_id.is_empty() {
                    first_doc_id = id.clone();
                }
                last_doc_id = id.clone();
                if all_uuid16 {
                    if let Some(u) = parse_canonical_uuid16(id) {
                        uuid16_raw.extend_from_slice(&u);
                    } else {
                        all_uuid16 = false;
                        let prev_count = uuid16_raw.len() / 16;
                        utf8_offsets.reserve(total_docs_usize + 1);
                        utf8_data.reserve(prev_count * 36 + id.len());
                        utf8_offsets.push(0);
                        for ci in 0..prev_count {
                            let s = format_uuid16(&uuid16_raw[ci * 16..ci * 16 + 16]);
                            utf8_data.extend_from_slice(s.as_bytes());
                            utf8_offsets.push(utf8_data.len() as u32);
                        }
                        uuid16_raw = Vec::new();
                        utf8_data.extend_from_slice(id.as_bytes());
                        utf8_offsets.push(utf8_data.len() as u32);
                    }
                } else {
                    if utf8_offsets.is_empty() {
                        utf8_offsets.push(0);
                    }
                    utf8_data.extend_from_slice(id.as_bytes());
                    utf8_offsets.push(utf8_data.len() as u32);
                }
            }

            doc_cursor += meta.num_docs;
            shard_names.push(entry.name.clone());
            shard_doc_bases.push(doc_cursor);
            shard_has_user.push(meta.has_user_field);
            shard_has_key.push(meta.has_key_field);
            shard_dict_blocks.push(meta.dict_blocks);
        }
    }

    if doc_cursor != total_docs {
        return Err(Error::Format(format!(
            "total docs across shards ({doc_cursor}) != manifest.total_docs ({total_docs})"
        )));
    }

    let impact_max_s: f32 = if any_key_field {
        1.50
    } else if any_user_field {
        1.25
    } else {
        1.00
    };

    // Determine deterministic `store_id` (reuse dst seal.json or src seal.json when present;
    // otherwise derive deterministically from shard layout so restarts are byte-identical!).
    #[cfg(feature = "seal")]
    let existing_dst_seal: Option<SealMeta> = match sink.read_optional(SEAL_META_FILE)? {
        Some(raw) => Some(SealMeta::from_json_bytes(&raw)?),
        None => None,
    };

    let store_id: [u8; 16] = if let Some(sid) = opts.store_id {
        sid
    } else {
        #[cfg(feature = "seal")]
        {
            if let Some(ref m) = existing_dst_seal {
                m.store_id
            } else if let Some(ref m) = src_seal_meta {
                m.store_id
            } else {
                derive_plain_store_id(
                    &shard_names,
                    &shard_doc_bases,
                    manifest.total_weighted_dl,
                    &first_doc_id,
                    &last_doc_id,
                )
            }
        }
        #[cfg(not(feature = "seal"))]
        {
            derive_plain_store_id(
                &shard_names,
                &shard_doc_bases,
                manifest.total_weighted_dl,
                &first_doc_id,
                &last_doc_id,
            )
        }
    };

    #[cfg(feature = "seal")]
    let do_seal = key_opt.is_some();
    #[cfg(not(feature = "seal"))]
    let do_seal = false;

    // Resolve output part size: explicit `--part-size` wins; remote sinks default to 32 MiB;
    // local sealed builds inherit seal.json or 32 MiB; local plain builds default to 0 (single files).
    let out_part_size: u64 = if let Some(ps) = opts.part_size {
        ps
    } else if !sink.is_local_fs() {
        #[cfg(feature = "seal")]
        let inherited = existing_dst_seal
            .as_ref()
            .or(src_seal_meta.as_ref())
            .map(|m| m.part_size)
            .unwrap_or(0);
        #[cfg(not(feature = "seal"))]
        let inherited = 0u64;
        if inherited > 0 {
            inherited
        } else {
            DEFAULT_PART_SIZE
        }
    } else if do_seal {
        #[cfg(feature = "seal")]
        {
            if let Some(ref m) = existing_dst_seal {
                m.part_size
            } else if let Some(ref m) = src_seal_meta {
                m.part_size
            } else {
                DEFAULT_PART_SIZE
            }
        }
        #[cfg(not(feature = "seal"))]
        {
            DEFAULT_PART_SIZE
        }
    } else {
        0
    };

    // Create auto-cleaned local staging directory + hard disk budget tracker.
    let stage_root = match opts.stage_dir {
        Some(ref p) => p.clone(),
        None => std::env::temp_dir().join(format!(
            "excellentdb-build-global-{}-{}",
            std::process::id(),
            t0.elapsed().as_nanos()
        )),
    };
    let stage_guard = StageDirGuard::create(stage_root)?;
    let budget = LocalDiskBudget::new(opts.max_local_bytes);

    // Dynamic bounded cursor window sizes (total <= ~324 MiB even across 216 shards).
    let align = WINDOW_ALIGN_BYTES as usize;
    let dict_win_size = ((128 * 1024 * 1024 / num_shards.max(1)).clamp(256 * 1024, 1024 * 1024)
        / align)
        * align;
    let post_win_size = ((256 * 1024 * 1024 / num_shards.max(1)).clamp(256 * 1024, 2 * 1024 * 1024)
        / align)
        * align;

    // Pass 2: initialize all shard cursors with batched parallel initial dict.bin window reads.
    let mut init_batches: Vec<Vec<(String, ReadRange)>> = Vec::new();
    let mut init_shard_indices: Vec<usize> = Vec::with_capacity(num_shards);
    let mut init_offsets: Vec<u64> = Vec::with_capacity(num_shards);
    let mut cur_batch: Vec<(String, ReadRange)> = Vec::new();
    let mut cur_batch_bytes = 0usize;

    for si in 0..num_shards {
        if shard_dict_blocks[si].is_empty() {
            continue;
        }
        let blk0 = &shard_dict_blocks[si][0];
        let (off, len) = align_window(blk0.offset, blk0.len as usize, dict_win_size);
        if !cur_batch.is_empty()
            && (cur_batch.len() >= MAX_REFILL_BATCH_REQS
                || cur_batch_bytes + len > MAX_REFILL_BATCH_BYTES)
        {
            init_batches.push(std::mem::take(&mut cur_batch));
            cur_batch_bytes = 0;
        }
        cur_batch.push((
            format!("{}/{DICT_FILE}", shard_names[si]),
            ReadRange::Clamped {
                offset: off,
                max_len: len,
            },
        ));
        cur_batch_bytes += len;
        init_shard_indices.push(si);
        init_offsets.push(off);
    }
    if !cur_batch.is_empty() {
        init_batches.push(cur_batch);
    }

    let init_fetched = fetch_batches_bounded(&blob, &init_batches, max_conc)?;
    let mut init_bufs = init_fetched.into_iter().flatten();
    let mut cursors: Vec<Option<ShardTermCursor>> = (0..num_shards).map(|_| None).collect();
    let mut heap: BinaryHeap<MergeHeapItem> = BinaryHeap::with_capacity(num_shards);

    for (si, init_off) in init_shard_indices.into_iter().zip(init_offsets.into_iter()) {
        let buf = init_bufs.next().unwrap_or_default();
        let dblocks = std::mem::take(&mut shard_dict_blocks[si]);
        let doc_base = shard_doc_bases[si];
        let ndocs = shard_doc_bases[si + 1] - doc_base;
        let mut cursor = ShardTermCursor::new_with_initial_dict(
            &shard_names[si],
            doc_base,
            ndocs,
            shard_has_user[si],
            shard_has_key[si],
            dblocks,
            init_off,
            buf,
        );
        match cursor.try_load_next_block()? {
            Ok(true) => {
                if let Some(term) = cursor.current_term() {
                    heap.push(MergeHeapItem {
                        term: term.to_owned(),
                        shard_idx: si,
                    });
                }
                cursors[si] = Some(cursor);
            }
            Ok(false) => {}
            Err((miss_off, miss_len)) => {
                cursors[si] = Some(cursor);
                refill_cursors_batched(
                    blob.as_ref(),
                    &mut cursors,
                    si,
                    RefillKind::Dict,
                    miss_off,
                    miss_len,
                    dict_win_size,
                    post_win_size,
                )?;
                let cur = cursors[si].as_mut().unwrap();
                if matches!(cur.try_load_next_block()?, Ok(true)) {
                    if let Some(term) = cur.current_term() {
                        heap.push(MergeHeapItem {
                            term: term.to_owned(),
                            shard_idx: si,
                        });
                    }
                } else {
                    cursors[si] = None;
                }
            }
        }
    }

    // Stream `g/post.bin` directly through `StreamingObjectWriter` (32 MiB sealed parts uploaded
    // and deleted immediately as soon as complete).
    #[cfg(feature = "seal")]
    let post_sealer = match key_opt {
        Some(key) => Some(StreamBlockSealer::new(
            key,
            store_id,
            DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE,
            GLOBAL_POST_FILE,
        )?),
        None => None,
    };
    #[cfg(feature = "seal")]
    let post_bsize = if do_seal {
        DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE
    } else {
        0
    };
    #[cfg(not(feature = "seal"))]
    let post_bsize = 0usize;

    let mut post_writer = StreamingObjectWriter::new(
        GLOBAL_POST_FILE,
        stage_guard.path(),
        sink,
        &budget,
        out_part_size,
        opts.resume,
        post_bsize,
        #[cfg(feature = "seal")]
        post_sealer,
    );
    post_writer.write_plain(MAGIC_GLOBAL_POST)?;
    post_writer.write_plain(&GLOBAL_FORMAT_VERSION.to_le_bytes())?;
    post_writer.write_plain(&0u64.to_le_bytes())?;
    let mut post_offset: u64 = 16;

    // Compact slot records: (home_hash_u64, slot_16B) = 24 bytes/term.
    // Spills into 64 hash-prefix bucket files if exceeding `opts.max_inmem_slot_records`.
    let max_inmem = opts.max_inmem_slot_records.max(1);
    let mut slot_records: Vec<(u64, [u8; GLOBAL_SLOT_BYTES])> = Vec::new();
    let mut spill_buckets: Option<SlotSpillBuckets> = None;
    let mut unique_terms = 0u64;

    let mut body_scratch: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut merged_postings: Vec<(u32, f32)> = Vec::new();
    let mut term_buf: Vec<u8> = Vec::new();
    let mut tail_buf: Vec<u8> = Vec::new();
    let mut tail_dir: Vec<u8> = Vec::new();
    let mut matching_shards: Vec<usize> = Vec::with_capacity(num_shards);

    while let Some(top) = heap.pop() {
        let cur_term = top.term;
        matching_shards.clear();
        matching_shards.push(top.shard_idx);
        while let Some(peek) = heap.peek() {
            if peek.term == cur_term {
                matching_shards.push(heap.pop().unwrap().shard_idx);
            } else {
                break;
            }
        }

        merged_postings.clear();
        for &si in &matching_shards {
            // Ensure current external posting slice is buffered (batch-refilling peers if needed).
            if let Some((poff, plen)) = cursors[si]
                .as_ref()
                .expect("active cursor")
                .current_missing_post_slice()
            {
                refill_cursors_batched(
                    blob.as_ref(),
                    &mut cursors,
                    si,
                    RefillKind::Post,
                    poff,
                    plen,
                    dict_win_size,
                    post_win_size,
                )?;
            }

            let cur = cursors[si].as_mut().expect("active cursor");
            let still_in_block = cur.emit_current_from_buffer(
                &inv_dl,
                &inv_udl,
                &inv_kdl,
                &mut body_scratch,
                &mut merged_postings,
            )?;

            let has_more = if still_in_block {
                true
            } else {
                loop {
                    match cursors[si].as_mut().unwrap().try_load_next_block()? {
                        Ok(more) => break more,
                        Err((doff, dlen)) => {
                            refill_cursors_batched(
                                blob.as_ref(),
                                &mut cursors,
                                si,
                                RefillKind::Dict,
                                doff,
                                dlen,
                                dict_win_size,
                                post_win_size,
                            )?;
                        }
                    }
                }
            };

            if has_more {
                if let Some(next_term) = cursors[si].as_ref().unwrap().current_term() {
                    heap.push(MergeHeapItem {
                        term: next_term.to_owned(),
                        shard_idx: si,
                    });
                }
            } else {
                cursors[si] = None;
            }
        }

        if merged_postings.is_empty() {
            continue;
        }
        let df = merged_postings.len() as u32;
        if df > 0x00ff_ffff {
            return Err(Error::Format(format!(
                "term df {df} exceeds 24-bit slot limit"
            )));
        }
        let prefix_len = encode_term_postings(
            &mut merged_postings,
            opts.prefix_blocks,
            impact_max_s,
            &mut term_buf,
            &mut tail_buf,
            &mut tail_dir,
        );
        if prefix_len > 0x00ff_ffff {
            return Err(Error::Format(format!(
                "term prefix_len {prefix_len} exceeds 24-bit slot limit"
            )));
        }
        if post_offset > 0x00ff_ffff_ffff {
            return Err(Error::Format("g/post.bin offset exceeds 40-bit limit".into()));
        }

        post_writer.write_plain(&term_buf)?;
        let h1 = hash64(SLOT_HOME_SEED, cur_term.as_bytes());
        let h2 = hash64(SLOT_TAG_SEED, cur_term.as_bytes());
        let raw_tag = h2 & 0x00ff_ffff_ffff;
        let tag = if raw_tag == 0 { 1 } else { raw_tag };
        let slot_bytes = SlotEntry {
            tag,
            df,
            post_offset,
            prefix_len,
        }
        .encode();
        post_offset += term_buf.len() as u64;
        unique_terms += 1;

        if let Some(ref mut sb) = spill_buckets {
            sb.write_record(h1, &slot_bytes, &budget)?;
        } else if slot_records.len() < max_inmem {
            slot_records.push((h1, slot_bytes));
        } else {
            let mut sb = SlotSpillBuckets::create(stage_guard.path())?;
            for (rh, rs) in slot_records.drain(..) {
                sb.write_record(rh, &rs, &budget)?;
            }
            slot_records.shrink_to_fit();
            sb.write_record(h1, &slot_bytes, &budget)?;
            spill_buckets = Some(sb);
        }
    }

    let post_manifest = post_writer.finish()?;
    let post_bytes = post_manifest.plain_bytes;

    // Free Pass 1/2 buffers before allocating Robin Hood slot table(s).
    drop(cursors);
    drop(inv_dl);
    drop(inv_udl);
    drop(inv_kdl);
    drop(body_scratch);
    drop(merged_postings);
    drop(term_buf);
    drop(tail_buf);
    drop(tail_dir);

    let mut objects_manifest: BTreeMap<String, GlobalObjectManifest> = BTreeMap::new();
    objects_manifest.insert(GLOBAL_POST_FILE.to_owned(), post_manifest);

    // Pass 3: build Robin Hood slot table — single `g/slots.bin` if <= slots_shard_threshold_bytes
    // (default 2.5 GiB) and not spilled, otherwise hash-prefix sharded `g/slots.0000.bin..`
    // (~256 MiB each, built and streamed one shard at a time).
    let single_num_slots = ((unique_terms * 100) / (opts.load_factor_pct as u64) + 1).max(16);
    let est_single_slots_bytes = single_num_slots.saturating_mul(GLOBAL_SLOT_BYTES as u64);
    let spilled = spill_buckets.is_some();
    let need_shard = spilled || est_single_slots_bytes > opts.slots_shard_threshold_bytes;

    #[cfg(feature = "seal")]
    let slots_bsize = if do_seal {
        DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE
    } else {
        0
    };
    #[cfg(not(feature = "seal"))]
    let slots_bsize = 0usize;

    let (slot_shards, num_slots_field, total_slots_count, probe_window, slots_bytes): (
        u32,
        u64,
        u64,
        u32,
        u64,
    ) = if !need_shard {
        if single_num_slots > u32::MAX as u64 {
            return Err(Error::Format(
                "num_slots exceeds u32::MAX single-table limit".into(),
            ));
        }
        let n_slots = single_num_slots as usize;
        let mut table: Vec<[u8; GLOBAL_SLOT_BYTES]> = vec![[0u8; GLOBAL_SLOT_BYTES]; n_slots];
        let mut psl: Vec<u8> = vec![0u8; n_slots];
        for (h1, sb) in slot_records.drain(..) {
            let home = (h1 % single_num_slots) as usize;
            robin_hood_insert_psl(home, sb, &mut table, &mut psl)?;
        }
        drop(slot_records);

        let max_probe = psl.iter().copied().max().unwrap_or(1).max(1) as u32;
        drop(psl);

        let wrap_slots = (max_probe as usize).saturating_sub(1).min(n_slots);
        #[cfg(feature = "seal")]
        let slots_sealer = match key_opt {
            Some(key) => Some(StreamBlockSealer::new(
                key,
                store_id,
                DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
                GLOBAL_SLOTS_FILE,
            )?),
            None => None,
        };
        let mut slots_writer = StreamingObjectWriter::new(
            GLOBAL_SLOTS_FILE,
            stage_guard.path(),
            sink,
            &budget,
            out_part_size,
            opts.resume,
            slots_bsize,
            #[cfg(feature = "seal")]
            slots_sealer,
        );
        for chunk in table.chunks(4096) {
            let byte_slice: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    chunk.as_ptr() as *const u8,
                    chunk.len() * GLOBAL_SLOT_BYTES,
                )
            };
            slots_writer.write_plain(byte_slice)?;
        }
        if wrap_slots > 0 {
            let wrap_slice: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    table.as_ptr() as *const u8,
                    wrap_slots * GLOBAL_SLOT_BYTES,
                )
            };
            slots_writer.write_plain(wrap_slice)?;
        }
        drop(table);
        let slots_manifest = slots_writer.finish()?;
        let sb_plain = slots_manifest.plain_bytes;
        objects_manifest.insert(GLOBAL_SLOTS_FILE.to_owned(), slots_manifest);
        (0u32, single_num_slots, single_num_slots, max_probe, sb_plain)
    } else {
        // Sharded hash-prefix slot tables: g/slots.0000.bin .. g/slots.{S-1:04}.bin
        let target_shard_bytes = opts.slots_shard_target_bytes.max(1024);
        let mut s_cnt: u32 = 2;
        while (s_cnt as usize) < NUM_SPILL_BUCKETS
            && est_single_slots_bytes.div_ceil(s_cnt as u64) > target_shard_bytes
        {
            s_cnt <<= 1;
        }
        let k = s_cnt.trailing_zeros();
        let low_mask = (1u64 << (64 - k)) - 1;
        let buckets_per_shard = NUM_SPILL_BUCKETS / (s_cnt as usize);

        let spilled_info = match spill_buckets.take() {
            Some(sb) => Some(sb.finish_writing()?),
            None => None,
        };

        let mut shard_counts = vec![0u64; s_cnt as usize];
        if let Some((_, ref b_counts, _)) = spilled_info {
            for s in 0..(s_cnt as usize) {
                let start_b = s * buckets_per_shard;
                shard_counts[s] = b_counts[start_b..start_b + buckets_per_shard]
                    .iter()
                    .sum();
            }
        } else {
            for &(h1, _) in &slot_records {
                let s = (h1 >> (64 - k)) as usize;
                shard_counts[s] += 1;
            }
        }

        let max_shard_terms = shard_counts.iter().copied().max().unwrap_or(0);
        let slots_per_shard =
            ((max_shard_terms * 100) / (opts.load_factor_pct as u64) + 1).max(16);
        if slots_per_shard > u32::MAX as u64 {
            return Err(Error::Format(
                "slots_per_shard exceeds u32::MAX limit".into(),
            ));
        }
        let n_per = slots_per_shard as usize;
        let wrap_slots = SHARDED_SLOTS_MAX_WRAP.min(n_per);
        let mut global_max_probe = 1u32;
        let mut total_slots_plain = 0u64;

        // If records are in RAM (not spilled), partition them by shard once so each shard's
        // records can be dropped right after building that shard.
        let mut mem_by_shard: Vec<Vec<(u64, [u8; GLOBAL_SLOT_BYTES])>> = if spilled_info.is_none() {
            let mut v: Vec<Vec<(u64, [u8; GLOBAL_SLOT_BYTES])>> = shard_counts
                .iter()
                .map(|&c| Vec::with_capacity(c as usize))
                .collect();
            for (h1, sb) in slot_records.drain(..) {
                let s = (h1 >> (64 - k)) as usize;
                v[s].push((h1, sb));
            }
            drop(slot_records);
            v
        } else {
            drop(slot_records);
            Vec::new()
        };

        for s in 0..(s_cnt as usize) {
            let mut table: Vec<[u8; GLOBAL_SLOT_BYTES]> = vec![[0u8; GLOBAL_SLOT_BYTES]; n_per];
            let mut psl: Vec<u8> = vec![0u8; n_per];

            if let Some((ref b_paths, ref b_counts, ref b_bytes)) = spilled_info {
                let start_b = s * buckets_per_shard;
                for b in start_b..start_b + buckets_per_shard {
                    let cnt = b_counts[b];
                    if cnt > 0 {
                        let mut reader =
                            BufReader::with_capacity(256 * 1024, File::open(&b_paths[b])?);
                        let mut rec = [0u8; 24];
                        for _ in 0..cnt {
                            reader.read_exact(&mut rec)?;
                            let h1 = u64::from_le_bytes(rec[0..8].try_into().unwrap());
                            let mut sb = [0u8; GLOBAL_SLOT_BYTES];
                            sb.copy_from_slice(&rec[8..24]);
                            let home = ((h1 & low_mask) % slots_per_shard) as usize;
                            robin_hood_insert_psl(home, sb, &mut table, &mut psl)?;
                        }
                    }
                    let _ = fs::remove_file(&b_paths[b]);
                    budget.release(b_bytes[b]);
                }
            } else {
                let recs = std::mem::take(&mut mem_by_shard[s]);
                for (h1, sb) in recs {
                    let home = ((h1 & low_mask) % slots_per_shard) as usize;
                    robin_hood_insert_psl(home, sb, &mut table, &mut psl)?;
                }
            }

            let shard_max_probe = psl.iter().copied().max().unwrap_or(1).max(1) as u32;
            drop(psl);
            if (shard_max_probe as usize) > wrap_slots + 1 {
                return Err(Error::Format(format!(
                    "sharded slot table {s} probe_window {shard_max_probe} exceeds wrap tail {}",
                    wrap_slots + 1
                )));
            }
            if shard_max_probe > global_max_probe {
                global_max_probe = shard_max_probe;
            }

            let shard_file = global_slots_shard_file(s as u32);
            #[cfg(feature = "seal")]
            let slots_sealer = match key_opt {
                Some(key) => Some(StreamBlockSealer::new(
                    key,
                    store_id,
                    DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
                    &shard_file,
                )?),
                None => None,
            };
            let mut slots_writer = StreamingObjectWriter::new(
                &shard_file,
                stage_guard.path(),
                sink,
                &budget,
                out_part_size,
                opts.resume,
                slots_bsize,
                #[cfg(feature = "seal")]
                slots_sealer,
            );
            for chunk in table.chunks(4096) {
                let byte_slice: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        chunk.as_ptr() as *const u8,
                        chunk.len() * GLOBAL_SLOT_BYTES,
                    )
                };
                slots_writer.write_plain(byte_slice)?;
            }
            if wrap_slots > 0 {
                let wrap_slice: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        table.as_ptr() as *const u8,
                        wrap_slots * GLOBAL_SLOT_BYTES,
                    )
                };
                slots_writer.write_plain(wrap_slice)?;
            }
            drop(table);
            let sm = slots_writer.finish()?;
            total_slots_plain += sm.plain_bytes;
            objects_manifest.insert(shard_file, sm);
        }

        (
            s_cnt,
            slots_per_shard,
            slots_per_shard * (s_cnt as u64),
            global_max_probe,
            total_slots_plain,
        )
    };

    // Pass 4: stream `g/ids.bin` through `StreamingObjectWriter`.
    let mut flags = 0u32;
    if all_uuid16 {
        flags |= FLAG_UUID16;
    }
    if any_user_field {
        flags |= FLAG_HAS_USER_FIELD;
    }
    if any_key_field {
        flags |= FLAG_HAS_KEY_FIELD;
    }
    let id_storage = if all_uuid16 {
        DocIdStorage::Uuid16(uuid16_raw)
    } else {
        DocIdStorage::Utf8 {
            offsets: utf8_offsets,
            data: utf8_data,
        }
    };
    let global_ids = GlobalIds {
        store_id,
        total_docs,
        num_slots: num_slots_field,
        slot_shards,
        probe_window,
        prefix_blocks: opts.prefix_blocks,
        impact_max_s,
        avg_dl: global_avg_dl,
        avg_user_dl: global_avg_user_dl,
        avg_key_dl: global_avg_key_dl,
        flags,
        shard_names,
        shard_doc_bases,
        id_storage,
    };
    let ids_encoded = global_ids.encode();

    #[cfg(feature = "seal")]
    let ids_sealer = match key_opt {
        Some(key) => Some(StreamBlockSealer::new(
            key,
            store_id,
            DEFAULT_SEAL_BLOCK_SIZE,
            GLOBAL_IDS_FILE,
        )?),
        None => None,
    };
    #[cfg(feature = "seal")]
    let ids_bsize = if do_seal { DEFAULT_SEAL_BLOCK_SIZE } else { 0 };
    #[cfg(not(feature = "seal"))]
    let ids_bsize = 0usize;

    let mut ids_writer = StreamingObjectWriter::new(
        GLOBAL_IDS_FILE,
        stage_guard.path(),
        sink,
        &budget,
        out_part_size,
        opts.resume,
        ids_bsize,
        #[cfg(feature = "seal")]
        ids_sealer,
    );
    ids_writer.write_plain(&ids_encoded)?;
    drop(ids_encoded);
    let ids_manifest = ids_writer.finish()?;
    let ids_bytes = ids_manifest.plain_bytes;
    objects_manifest.insert(GLOBAL_IDS_FILE.to_owned(), ids_manifest);

    let total_global_bytes = slots_bytes + post_bytes + ids_bytes;
    let total_stored_bytes: u64 = objects_manifest.values().map(|m| m.stored_bytes).sum();
    let total_parts: u64 = objects_manifest.values().map(|m| m.part_count).sum();

    #[cfg(feature = "seal")]
    let sid_hex = format_store_id_hex(&store_id);
    #[cfg(not(feature = "seal"))]
    let sid_hex = hex_encode_bytes(&store_id);

    // Write `g/MANIFEST.json` recording part sizes, counts, and slot sharding metadata.
    let g_manifest = GlobalManifest {
        version: GLOBAL_FORMAT_VERSION,
        store_id: sid_hex.clone(),
        docs: total_docs,
        shards: num_shards,
        unique_terms,
        load_factor_pct: opts.load_factor_pct,
        probe_window,
        prefix_blocks: opts.prefix_blocks,
        sealed: do_seal,
        part_size: out_part_size,
        slots_sharded: slot_shards > 1,
        slot_shards,
        slots_per_shard: num_slots_field,
        total_plain_bytes: total_global_bytes,
        total_stored_bytes,
        total_parts,
        objects: objects_manifest.clone(),
    };
    let g_manifest_json = g_manifest.to_json_pretty()?;
    let manifest_bytes_len = g_manifest_json.len() as u64;
    if sink.is_local_fs() {
        budget.reserve(manifest_bytes_len)?;
    }
    sink.put_object(GLOBAL_MANIFEST_FILE, g_manifest_json.as_bytes())?;

    // If sealing, update & upload `seal.json` LAST as the atomic commit marker.
    #[cfg(feature = "seal")]
    let mut final_sealed_bytes = if do_seal { total_stored_bytes } else { 0u64 };
    #[cfg(not(feature = "seal"))]
    let final_sealed_bytes = 0u64;

    #[cfg(feature = "seal")]
    if let Some(key) = key_opt {
        let mut seal_meta = if let Some(m) = existing_dst_seal {
            m
        } else if let Some(m) = src_seal_meta {
            m
        } else {
            let key_id = derive_key_id(key, &store_id)?;
            SealMeta {
                version: SEAL_VERSION,
                store_id,
                key_id,
                block_size: DEFAULT_SEAL_BLOCK_SIZE,
                sharded: true,
                part_size: out_part_size,
                object_block_sizes: BTreeMap::new(),
                object_sizes: BTreeMap::new(),
            }
        };
        seal_meta.part_size = out_part_size;
        seal_meta.object_block_sizes.insert(
            GLOBAL_SLOTS_FILE.to_owned(),
            DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
        );
        if slot_shards > 1 {
            for s in 0..slot_shards {
                seal_meta.object_block_sizes.insert(
                    global_slots_shard_file(s),
                    DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
                );
            }
        }
        seal_meta.object_block_sizes.insert(
            GLOBAL_POST_FILE.to_owned(),
            DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE,
        );
        if seal_meta.part_size > 0 {
            for (obj_name, om) in &objects_manifest {
                seal_meta.object_sizes.insert(obj_name.clone(), om.stored_bytes);
            }
        }
        let seal_json = seal_meta.to_json_pretty()?;
        let sj_len = seal_json.len() as u64;
        if sink.is_local_fs() {
            budget.reserve(sj_len)?;
        }
        sink.put_object(SEAL_META_FILE, seal_json.as_bytes())?;
        final_sealed_bytes += sj_len;
    }

    drop(stage_guard);

    let stats_after = blob.stats();
    let bytes_downloaded = stats_after.bytes.saturating_sub(stats_before.bytes);
    let bytes_uploaded = sink.bytes_uploaded();
    let (_, parts_skipped) = sink.part_counts();
    let parts_uploaded = total_parts.saturating_sub(parts_skipped);
    let peak_local_disk_bytes = budget.peak_bytes();
    let load_factor = if total_slots_count > 0 {
        unique_terms as f64 / total_slots_count as f64
    } else {
        0.0
    };

    Ok(GlobalBuildStats {
        docs: total_docs,
        shards: num_shards,
        unique_terms,
        num_slots: total_slots_count,
        slot_shards,
        slots_per_shard: num_slots_field,
        probe_window,
        prefix_blocks: opts.prefix_blocks,
        load_factor,
        impact_max_s,
        store_id_hex: sid_hex,
        slots_bytes,
        post_bytes,
        ids_bytes,
        total_global_bytes,
        peak_disk_written_bytes: peak_local_disk_bytes,
        peak_local_disk_bytes,
        peak_rss_bytes: peak_rss_bytes(),
        bytes_downloaded,
        bytes_uploaded,
        parts_total: total_parts,
        parts_uploaded,
        parts_skipped,
        manifest_bytes: manifest_bytes_len,
        sealed: do_seal,
        sealed_bytes: final_sealed_bytes,
        secs: t0.elapsed().as_secs_f64(),
    })
}

// ============================================================================
// Impact-Ordered Block-Max Early-Stopping Scorer (shared by Warm & Cold)
// ============================================================================

/// Maximum `total_docs` for which we use direct-indexed dense scratch arrays (zero hashing).
/// Above this threshold (e.g. 1.14M traces), we use the sparse open-addressing table so cold
/// queries touch only `O(touched_docs)` memory (~48 KiB).
const DENSE_SCRATCH_MAX_DOCS: u32 = 250_000;

/// Combined dense/sparse doc score scratch reused via `thread_local!`.
struct DocScoreTable {
    // Dense direct-indexed buffers (used when total_docs <= DENSE_SCRATCH_MAX_DOCS)
    dense_scores: Vec<f32>,
    dense_masks: Vec<u64>,
    dense_touched: Vec<u32>,
    dense_dirty: bool,
    // Sparse open-addressing buffers (used when total_docs > DENSE_SCRATCH_MAX_DOCS)
    keys: Vec<u32>,
    scores: Vec<f32>,
    masks: Vec<u64>,
    touched: Vec<usize>,
    sparse_dirty: bool,
    // Shared reusable scratch vectors
    candidates: Vec<usize>,
    top_sorted: Vec<(usize, f32, f32)>,
    scored_buf: Vec<(u32, f32)>,
    use_dense: bool,
}

impl DocScoreTable {
    fn new() -> Self {
        Self {
            dense_scores: Vec::new(),
            dense_masks: Vec::new(),
            dense_touched: Vec::new(),
            dense_dirty: false,
            keys: Vec::new(),
            scores: Vec::new(),
            masks: Vec::new(),
            touched: Vec::new(),
            sparse_dirty: false,
            candidates: Vec::new(),
            top_sorted: Vec::new(),
            scored_buf: Vec::new(),
            use_dense: true,
        }
    }

    fn reset(&mut self, total_docs: u32) {
        self.use_dense = total_docs <= DENSE_SCRATCH_MAX_DOCS;
        if self.use_dense {
            let n = total_docs as usize;
            if self.dense_dirty {
                self.dense_scores.fill(0.0);
                self.dense_masks.fill(0);
                self.dense_touched.clear();
                self.dense_dirty = false;
            } else if !self.dense_touched.is_empty() {
                for &d in &self.dense_touched {
                    let i = d as usize;
                    if i < self.dense_scores.len() {
                        self.dense_scores[i] = 0.0;
                        self.dense_masks[i] = 0;
                    }
                }
                self.dense_touched.clear();
            }
            if self.dense_scores.len() < n {
                self.dense_scores.resize(n, 0.0);
                self.dense_masks.resize(n, 0);
            }
            self.dense_dirty = true;
        } else {
            let want = 2048usize;
            if self.keys.is_empty() {
                self.keys.resize(want, u32::MAX);
                self.scores.resize(want, 0.0);
                self.masks.resize(want, 0);
            } else if self.sparse_dirty {
                self.keys.fill(u32::MAX);
                self.touched.clear();
                self.sparse_dirty = false;
            } else {
                for &idx in &self.touched {
                    self.keys[idx] = u32::MAX;
                }
                self.touched.clear();
            }
            self.sparse_dirty = true;
        }
        self.candidates.clear();
        self.top_sorted.clear();
        self.scored_buf.clear();
    }

    fn finish(&mut self) {
        if self.use_dense {
            for &d in &self.dense_touched {
                let i = d as usize;
                self.dense_scores[i] = 0.0;
                self.dense_masks[i] = 0;
            }
            self.dense_touched.clear();
            self.dense_dirty = false;
        } else {
            for &idx in &self.touched {
                self.keys[idx] = u32::MAX;
            }
            self.touched.clear();
            self.sparse_dirty = false;
        }
    }

    #[inline(always)]
    fn grow_sparse(&mut self) {
        let new_cap = (self.keys.len() * 2).max(2048);
        let mask = new_cap - 1;
        let mut new_keys = vec![u32::MAX; new_cap];
        let mut new_scores = vec![0.0f32; new_cap];
        let mut new_masks = vec![0u64; new_cap];
        let mut new_touched = Vec::with_capacity(self.touched.len());

        for &old_idx in &self.touched {
            let k = self.keys[old_idx];
            let s = self.scores[old_idx];
            let m = self.masks[old_idx];
            let mut pos = (k.wrapping_mul(0x9e37_79b1) as usize) & mask;
            while new_keys[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            new_keys[pos] = k;
            new_scores[pos] = s;
            new_masks[pos] = m;
            new_touched.push(pos);
        }
        self.keys = new_keys;
        self.scores = new_scores;
        self.masks = new_masks;
        self.touched = new_touched;
    }

    /// Add `contrib` for `(doc_id, bit)`. If `only_existing` is true, ignores unseen docs.
    #[inline(always)]
    fn add(&mut self, doc_id: u32, contrib: f32, bit: u64, only_existing: bool) -> Option<f32> {
        if self.use_dense {
            let idx = doc_id as usize;
            if idx >= self.dense_scores.len() {
                return None;
            }
            let prev = self.dense_scores[idx];
            if prev == 0.0 {
                if only_existing {
                    return None;
                }
                self.dense_touched.push(doc_id);
                self.dense_scores[idx] = contrib;
                self.dense_masks[idx] = bit;
                return Some(contrib);
            }
            let ns = prev + contrib;
            self.dense_scores[idx] = ns;
            self.dense_masks[idx] |= bit;
            return Some(ns);
        }

        if !only_existing && (self.touched.len() + 1) * 10 >= self.keys.len() * 7 {
            self.grow_sparse();
        }
        let cap_mask = self.keys.len() - 1;
        let mut pos = (doc_id.wrapping_mul(0x9e37_79b1) as usize) & cap_mask;
        loop {
            let k = self.keys[pos];
            if k == doc_id {
                let ns = self.scores[pos] + contrib;
                self.scores[pos] = ns;
                self.masks[pos] |= bit;
                return Some(ns);
            }
            if k == u32::MAX {
                if only_existing {
                    return None;
                }
                self.keys[pos] = doc_id;
                self.scores[pos] = contrib;
                self.masks[pos] = bit;
                self.touched.push(pos);
                return Some(contrib);
            }
            pos = (pos + 1) & cap_mask;
        }
    }

    #[inline(always)]
    fn slot_mask(&self, idx: usize) -> u64 {
        if self.use_dense {
            self.dense_masks[idx]
        } else {
            self.masks[idx]
        }
    }

    #[inline(always)]
    fn slot_doc_id(&self, idx: usize) -> u32 {
        if self.use_dense {
            idx as u32
        } else {
            self.keys[idx]
        }
    }
}

thread_local! {
    static GLOBAL_SCORE_SCRATCH: RefCell<DocScoreTable> = RefCell::new(DocScoreTable::new());
}

struct TermCursor<'a> {
    w_idf_k1p1: f32,
    bit: u64,
    head_buf: &'a [u8],
    tail_buf: &'a [u8],
    head_blocks: usize,
    total_avail_blocks: usize,
    cur_blk: usize,
    in_tail: bool,
    pos: usize,
    cur_ub: f32,
    exhausted: bool,
    /// Upper bound of the very first unfetched tail block (only non-zero in Cold mode when
    /// `nblocks > prefix_blocks` and tail blocks were not fetched).
    unfetched_tail_ub: f32,
}

impl<'a> TermCursor<'a> {
    fn new(
        w_idf_k1p1: f32,
        bit: u64,
        df: u32,
        prefix_blocks: u32,
        head_buf: &'a [u8],
        tail_buf: &'a [u8],
        impact_scale: f32,
    ) -> Result<Self> {
        let nblocks = (df as usize).div_ceil(GLOBAL_POST_BLOCK_SIZE);
        let head_blocks = nblocks.min(prefix_blocks as usize);
        let total_avail_blocks = if tail_buf.is_empty() {
            head_blocks
        } else {
            nblocks
        };
        let mut tc = Self {
            w_idf_k1p1,
            bit,
            head_buf,
            tail_buf,
            head_blocks,
            total_avail_blocks,
            cur_blk: 0,
            in_tail: false,
            pos: 0,
            cur_ub: 0.0,
            exhausted: false,
            unfetched_tail_ub: 0.0,
        };
        tc.refresh_ub(impact_scale)?;
        Ok(tc)
    }

    #[inline]
    fn active_buf(&self) -> &'a [u8] {
        if self.in_tail {
            self.tail_buf
        } else {
            self.head_buf
        }
    }

    fn refresh_ub(&mut self, impact_scale: f32) -> Result<()> {
        if self.exhausted || self.cur_blk >= self.total_avail_blocks {
            self.cur_ub = 0.0;
            self.exhausted = true;
            return Ok(());
        }
        let buf = self.active_buf();
        if self.pos + 3 > buf.len() {
            return Err(Error::Format("truncated global posting block header".into()));
        }
        let bmax_u16 = u16::from_le_bytes([buf[self.pos + 1], buf[self.pos + 2]]);
        self.cur_ub = self.w_idf_k1p1 * (bmax_u16 as f32) * impact_scale;
        Ok(())
    }

    fn decode_next_block(
        &mut self,
        impact_scale: f32,
        table: &mut DocScoreTable,
        top_k: &mut Vec<(u32, f32)>,
        kth_score: &mut f32,
        k: usize,
        only_existing: bool,
    ) -> Result<()> {
        let buf = self.active_buf();
        let mut pos = self.pos;
        if pos + 3 > buf.len() {
            return Err(Error::Format("truncated global posting block".into()));
        }
        let ctrl = buf[pos];
        let count = ((ctrl & 0x7f) as usize) + 1;
        let is_flat = (ctrl & BLOCK_FLAT_FLAG) != 0;
        let bmax_u16 = u16::from_le_bytes([buf[pos + 1], buf[pos + 2]]);
        pos += 3;
        let bmax = (bmax_u16 as f32) * impact_scale;

        let (bmin, step) = if is_flat {
            (bmax, 0.0f32)
        } else {
            if pos + 2 > buf.len() {
                return Err(Error::Format("truncated global posting block min".into()));
            }
            let bmin_u16 = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
            pos += 2;
            let bmin = (bmin_u16 as f32) * impact_scale;
            (bmin, (bmax - bmin) / 4095.0f32)
        };

        let w = self.w_idf_k1p1;
        let bit = self.bit;

        let mut docids = [0u32; GLOBAL_POST_BLOCK_SIZE];
        let mut prev = 0u32;
        let blen = buf.len();
        for i in 0..count {
            let delta = if pos + 5 <= blen {
                read_varint_u32(buf, &mut pos)
            } else {
                read_varint_u32_checked(buf, &mut pos)?
            };
            let doc_id = if i == 0 { delta } else { prev + 1 + delta };
            prev = doc_id;
            docids[i] = doc_id;
        }

        if is_flat {
            let contrib = w * bmax;
            for &doc_id in &docids[..count] {
                if let Some(ns) = table.add(doc_id, contrib, bit, only_existing) {
                    if top_k.len() < k || ns > *kth_score {
                        update_top_k(top_k, kth_score, k, doc_id, ns);
                    }
                }
            }
        } else {
            let pairs = count / 2;
            let rem = count & 1;
            let imp_bytes = pairs * 3 + rem * 2;
            if pos + imp_bytes > blen {
                return Err(Error::Format("truncated global posting impacts".into()));
            }
            let imps = &buf[pos..pos + imp_bytes];
            pos += imp_bytes;
            let w_bmin = w * bmin;
            let w_step = w * step;
            for p in 0..pairs {
                let b0 = imps[3 * p] as u32;
                let b1 = imps[3 * p + 1] as u32;
                let b2 = imps[3 * p + 2] as u32;
                let q0 = b0 | ((b2 & 0x0f) << 8);
                let q1 = b1 | ((b2 >> 4) << 8);

                let d0 = docids[2 * p];
                let c0 = w_bmin + (q0 as f32) * w_step;
                if let Some(ns) = table.add(d0, c0, bit, only_existing) {
                    if top_k.len() < k || ns > *kth_score {
                        update_top_k(top_k, kth_score, k, d0, ns);
                    }
                }

                let d1 = docids[2 * p + 1];
                let c1 = w_bmin + (q1 as f32) * w_step;
                if let Some(ns) = table.add(d1, c1, bit, only_existing) {
                    if top_k.len() < k || ns > *kth_score {
                        update_top_k(top_k, kth_score, k, d1, ns);
                    }
                }
            }
            if rem == 1 {
                let off = pairs * 3;
                let q = u16::from_le_bytes([imps[off], imps[off + 1]]) as u32;
                let dl = docids[count - 1];
                let cl = w_bmin + (q as f32) * w_step;
                if let Some(ns) = table.add(dl, cl, bit, only_existing) {
                    if top_k.len() < k || ns > *kth_score {
                        update_top_k(top_k, kth_score, k, dl, ns);
                    }
                }
            }
        }

        self.cur_blk += 1;
        if !self.in_tail && self.cur_blk == self.head_blocks {
            if self.total_avail_blocks > self.head_blocks {
                // Transition seamlessly into tail_buf (Warm mode).
                self.in_tail = true;
                self.pos = 0;
            } else {
                // In Cold mode, if tail_dir is present at `pos`, peek block_max of first unfetched block.
                if pos + 2 <= buf.len() {
                    let tail_max_u16 = u16::from_le_bytes([buf[pos], buf[pos + 1]]);
                    self.unfetched_tail_ub = w * (tail_max_u16 as f32) * impact_scale;
                }
                self.pos = pos;
                self.exhausted = true;
                self.cur_ub = 0.0;
                return Ok(());
            }
        } else {
            self.pos = pos;
        }
        self.refresh_ub(impact_scale)?;
        Ok(())
    }
}

#[inline(always)]
fn update_top_k(top_k: &mut Vec<(u32, f32)>, kth_score: &mut f32, k: usize, doc_id: u32, score: f32) {
    if top_k.len() < k {
        if let Some(entry) = top_k.iter_mut().find(|x| x.0 == doc_id) {
            entry.1 = score;
        } else {
            top_k.push((doc_id, score));
        }
        if top_k.len() == k {
            *kth_score = top_k.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
        }
        return;
    }
    if score <= *kth_score {
        return;
    }
    if let Some(entry) = top_k.iter_mut().find(|x| x.0 == doc_id) {
        entry.1 = score;
    } else {
        // Replace current minimum entry in top_k.
        let mut min_i = 0usize;
        let mut min_s = top_k[0].1;
        for (i, &(_, s)) in top_k.iter().enumerate().skip(1) {
            if s < min_s {
                min_s = s;
                min_i = i;
            }
        }
        top_k[min_i] = (doc_id, score);
    }
    *kth_score = top_k.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
}

struct PreparedTerm<'a> {
    w_idf_k1p1: f32,
    df: u32,
    head_buf: &'a [u8],
    tail_buf: &'a [u8],
}

/// Score prepared terms using impact-ordered Block-Max early stopping.
fn score_global_terms(
    ids: &GlobalIds,
    terms: &[PreparedTerm<'_>],
    k: usize,
) -> Result<(Vec<GlobalHit>, usize, usize, bool)> {
    let (hits, decoded, skipped, exact, _) = score_global_terms_inner(ids, terms, k)?;
    Ok((hits, decoded, skipped, exact))
}

/// Score prepared terms and also return `(term_idx, tail_dir_pos)` for any term that reached
/// the end of `head_buf` with a non-zero unfetched tail upper bound.
fn score_global_terms_inner(
    ids: &GlobalIds,
    terms: &[PreparedTerm<'_>],
    k: usize,
) -> Result<(Vec<GlobalHit>, usize, usize, bool, Vec<(usize, usize)>)> {
    if k == 0 || terms.is_empty() {
        return Ok((Vec::new(), 0, 0, true, Vec::new()));
    }
    let impact_scale = ids.impact_max_s / 65535.0f32;
    let use_bitmask = terms.len() <= 64;

    let mut cursors: Vec<TermCursor<'_>> = Vec::with_capacity(terms.len());
    let mut total_avail_blocks = 0usize;
    for (ti, t) in terms.iter().enumerate() {
        let bit = if use_bitmask { 1u64 << ti } else { 0u64 };
        let tc = TermCursor::new(
            t.w_idf_k1p1,
            bit,
            t.df,
            ids.prefix_blocks,
            t.head_buf,
            t.tail_buf,
            impact_scale,
        )?;
        total_avail_blocks += tc.total_avail_blocks;
        cursors.push(tc);
    }

    GLOBAL_SCORE_SCRATCH.with(|cell| {
        let mut table = cell.borrow_mut();
        table.reset(ids.total_docs);

        let mut top_k: Vec<(u32, f32)> = Vec::with_capacity(k);
        let mut kth_score = 0.0f32;
        let mut only_existing = false;
        let mut blocks_decoded = 0usize;
        let mut last_prune_kth = -1.0f32;
        let mut last_prune_ub = f32::INFINITY;
        let mut blocks_since_prune = 0usize;
        let mut active_ubs: Vec<(u64, f32)> = Vec::with_capacity(cursors.len());

        loop {
            // Pick active term with largest current block upper bound.
            let mut best_ti = None;
            let mut best_ub = 0.0f32;
            let mut unseen_ub = 0.0f32;
            for (ti, tc) in cursors.iter().enumerate() {
                if !tc.exhausted && tc.cur_ub > 0.0 {
                    unseen_ub += tc.cur_ub;
                    if tc.cur_ub > best_ub {
                        best_ub = tc.cur_ub;
                        best_ti = Some(ti);
                    }
                }
            }
            let Some(ti) = best_ti else {
                break;
            };

            // Check early stopping once we have `k` touched docs and unseen docs can't beat kth_score.
            if top_k.len() == k && unseen_ub < kth_score {
                let need_prune = !only_existing
                    || table.candidates.len() <= 64
                    || kth_score > last_prune_kth * 1.005
                    || unseen_ub <= last_prune_ub * 0.90
                    || blocks_since_prune >= 12;

                if need_prune {
                    active_ubs.clear();
                    for tc in &cursors {
                        if !tc.exhausted && tc.cur_ub > 0.0 {
                            active_ubs.push((tc.bit, tc.cur_ub));
                        }
                    }

                    if !only_existing {
                        only_existing = true;
                        let DocScoreTable {
                            use_dense,
                            dense_scores,
                            dense_masks,
                            dense_touched,
                            scores,
                            masks,
                            touched,
                            candidates,
                            ..
                        } = &mut *table;
                        candidates.clear();
                        if *use_dense {
                            for &doc_id in dense_touched.iter() {
                                let idx = doc_id as usize;
                                let s = dense_scores[idx];
                                let rem = compute_rem_ub_fast(
                                    dense_masks[idx],
                                    &active_ubs,
                                    use_bitmask,
                                    unseen_ub,
                                );
                                if s + rem >= kth_score {
                                    candidates.push(idx);
                                }
                            }
                        } else {
                            for &idx in touched.iter() {
                                let s = scores[idx];
                                let rem = compute_rem_ub_fast(
                                    masks[idx],
                                    &active_ubs,
                                    use_bitmask,
                                    unseen_ub,
                                );
                                if s + rem >= kth_score {
                                    candidates.push(idx);
                                }
                            }
                        }
                    } else {
                        let DocScoreTable {
                            use_dense,
                            dense_scores,
                            dense_masks,
                            scores,
                            masks,
                            candidates,
                            ..
                        } = &mut *table;
                        let use_dense = *use_dense;
                        candidates.retain(|&idx| {
                            let (s, m) = if use_dense {
                                (dense_scores[idx], dense_masks[idx])
                            } else {
                                (scores[idx], masks[idx])
                            };
                            let rem = compute_rem_ub_fast(m, &active_ubs, use_bitmask, unseen_ub);
                            s + rem >= kth_score
                        });
                    }

                    last_prune_kth = kth_score;
                    last_prune_ub = unseen_ub;
                    blocks_since_prune = 0;

                    // Prune terms not needed by any remaining candidate (when bitmask active).
                    if use_bitmask {
                        let mut needed_mask = 0u64;
                        for &idx in &table.candidates {
                            needed_mask |= !table.slot_mask(idx);
                        }
                        let mut any_pruned = false;
                        for tc in cursors.iter_mut() {
                            if !tc.exhausted && (needed_mask & tc.bit) == 0 {
                                tc.exhausted = true;
                                tc.cur_ub = 0.0;
                                any_pruned = true;
                            }
                        }
                        if any_pruned {
                            continue;
                        }
                    }

                    // Check if top-k membership AND exact rank order are provably final.
                    if table.candidates.len() <= k {
                        let DocScoreTable {
                            use_dense,
                            dense_scores,
                            dense_masks,
                            scores,
                            masks,
                            candidates,
                            top_sorted,
                            ..
                        } = &mut *table;
                        let use_dense = *use_dense;
                        top_sorted.clear();
                        for &idx in candidates.iter() {
                            let (s, m) = if use_dense {
                                (dense_scores[idx], dense_masks[idx])
                            } else {
                                (scores[idx], masks[idx])
                            };
                            let rem = compute_rem_ub_fast(m, &active_ubs, use_bitmask, unseen_ub);
                            top_sorted.push((idx, s, s + rem));
                        }
                        top_sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                        let mut order_locked = true;
                        'pair_check: for i in 0..top_sorted.len() {
                            for j in (i + 1)..top_sorted.len() {
                                if top_sorted[j].2 >= top_sorted[i].1 {
                                    order_locked = false;
                                    break 'pair_check;
                                }
                            }
                        }
                        if order_locked {
                            break;
                        }
                    }
                }
            }

            cursors[ti].decode_next_block(
                impact_scale,
                &mut table,
                &mut top_k,
                &mut kth_score,
                k,
                only_existing,
            )?;
            blocks_decoded += 1;
            if only_existing {
                blocks_since_prune += 1;
            }
        }

        // Check whether any unfetched tail blocks (Cold mode) could have changed top-k.
        let total_unfetched_ub: f32 = cursors.iter().map(|c| c.unfetched_tail_ub).sum();
        let provably_exact = if total_unfetched_ub == 0.0 {
            true
        } else if top_k.len() < k {
            false
        } else {
            total_unfetched_ub < kth_score
                && if table.use_dense {
                    table.dense_touched.iter().all(|&doc_id| {
                        if top_k.iter().any(|&(id, _)| id == doc_id) {
                            true
                        } else {
                            let idx = doc_id as usize;
                            let mut tail_rem = 0.0f32;
                            let m = table.dense_masks[idx];
                            for c in &cursors {
                                if c.unfetched_tail_ub > 0.0 && (!use_bitmask || (m & c.bit) == 0) {
                                    tail_rem += c.unfetched_tail_ub;
                                }
                            }
                            table.dense_scores[idx] + tail_rem < kth_score
                        }
                    })
                } else {
                    table.touched.iter().all(|&slot_idx| {
                        let doc_id = table.slot_doc_id(slot_idx);
                        if top_k.iter().any(|&(id, _)| id == doc_id) {
                            true
                        } else {
                            let mut tail_rem = 0.0f32;
                            let m = table.masks[slot_idx];
                            for c in &cursors {
                                if c.unfetched_tail_ub > 0.0 && (!use_bitmask || (m & c.bit) == 0) {
                                    tail_rem += c.unfetched_tail_ub;
                                }
                            }
                            table.scores[slot_idx] + tail_rem < kth_score
                        }
                    })
                }
        };

        {
            let DocScoreTable {
                use_dense,
                dense_scores,
                dense_touched,
                keys,
                scores,
                touched,
                scored_buf,
                ..
            } = &mut *table;
            scored_buf.clear();
            if *use_dense {
                scored_buf.reserve(dense_touched.len());
                for &d in dense_touched.iter() {
                    scored_buf.push((d, dense_scores[d as usize]));
                }
            } else {
                scored_buf.reserve(touched.len());
                for &idx in touched.iter() {
                    scored_buf.push((keys[idx], scores[idx]));
                }
            }
        }

        let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
            b.1.total_cmp(&a.1)
                .then_with(|| ids.cmp_doc_ids(a.0, b.0))
        };
        if table.scored_buf.len() > k {
            table.scored_buf.select_nth_unstable_by(k, cmp);
            table.scored_buf.truncate(k);
        }
        table.scored_buf.sort_unstable_by(cmp);

        let hits: Vec<GlobalHit> = table
            .scored_buf
            .iter()
            .filter_map(|&(gid, score)| {
                let (shard_idx, shard_name, local_doc_id) = ids.resolve_shard(gid)?;
                Some(GlobalHit {
                    global_doc_id: gid,
                    id: ids.doc_id(gid),
                    score,
                    shard_idx,
                    shard_name: shard_name.to_owned(),
                    local_doc_id,
                })
            })
            .collect();

        table.finish();

        let blocks_skipped = total_avail_blocks.saturating_sub(blocks_decoded);
        let exhausted_tails: Vec<(usize, usize)> = cursors
            .iter()
            .enumerate()
            .filter(|(_, c)| c.unfetched_tail_ub > 0.0)
            .map(|(ti, c)| (ti, c.pos))
            .collect();
        Ok((hits, blocks_decoded, blocks_skipped, provably_exact, exhausted_tails))
    })
}

#[inline(always)]
fn compute_rem_ub_fast(
    mask: u64,
    active_ubs: &[(u64, f32)],
    use_bitmask: bool,
    unseen_ub: f32,
) -> f32 {
    if !use_bitmask {
        return unseen_ub;
    }
    let mut rem = 0.0f32;
    for &(bit, ub) in active_ubs {
        if (mask & bit) == 0 {
            rem += ub;
        }
    }
    rem
}

fn filter_and_weight_matched(
    total_docs: u32,
    matched: Vec<(u32, SlotEntry)>,
) -> Vec<(f32, SlotEntry)> {
    if matched.is_empty() {
        return Vec::new();
    }
    let max_common_df = ((total_docs as u64) * 85 / 100) as u32;
    let non_common_count = matched.iter().filter(|(_, s)| s.df <= max_common_df).count();
    let skip_common = non_common_count >= 2;

    let mut weighted: Vec<(f32, SlotEntry)> = Vec::with_capacity(matched.len());
    for (qtf, slot) in matched {
        if skip_common && slot.df > max_common_df {
            continue;
        }
        let qtf_f = qtf as f32;
        let qw = (qtf_f * (BM25_K3 + 1.0)) / (qtf_f + BM25_K3);
        let w_idf_k1p1 = idf(total_docs, slot.df) * qw * (BM25_K1 + 1.0);
        weighted.push((w_idf_k1p1, slot));
    }
    // Highest IDF first for faster threshold growth.
    weighted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    weighted
}

// ============================================================================
// Cold 2-Round Global Keyword Search
// ============================================================================

/// Ensure `g/ids.bin` (and `seal.json` if sealed) is loaded through `blob` (populating any
/// underlying [`GlobalCacheBlob`] on first run) and return decoded [`GlobalIds`] + bootstrap stats.
pub fn load_global_ids<B: Blob>(blob: &B) -> Result<(GlobalIds, BlobStats)> {
    let before = blob.stats();
    let bytes = blob.read_all(GLOBAL_IDS_FILE)?;
    let ids = GlobalIds::decode(&bytes)?;
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((ids, delta))
}

/// Run a cold 2-round global keyword query through any [`Blob`].
///
/// - Pre-step: loads `g/ids.bin` (0 remote rounds when served from [`GlobalCacheBlob`]).
/// - Round 1: ONE `blob.read_batch` fetching the slot window for every distinct query term.
/// - Round 2: ONE `blob.read_batch` fetching the prefix blocks in `g/post.bin` for surviving terms.
/// - Returns `(hits, query_stats, diag)` where `query_stats` counts ONLY the query rounds
///   (and bootstrap if `ids` was not already cached on local disk).
pub fn cold_search_global<B: Blob>(
    blob: &B,
    q: &str,
    k: usize,
) -> Result<(Vec<GlobalHit>, BlobStats, GlobalQueryDiag)> {
    let before = blob.stats();
    let (ids, _) = load_global_ids(blob)?;
    let (hits, diag) = cold_search_global_with_ids(blob, &ids, q, k)?;
    let after = blob.stats();
    let delta = BlobStats {
        gets: after.gets.saturating_sub(before.gets),
        rounds: after.rounds.saturating_sub(before.rounds),
        bytes: after.bytes.saturating_sub(before.bytes),
    };
    Ok((hits, delta, diag))
}

/// Run a cold 2-round global keyword query given an already-loaded [`GlobalIds`] handle
/// (counting ONLY Round 1 `g/slots.bin` and Round 2 `g/post.bin` in `BlobStats`).
pub fn cold_search_global_with_ids<B: Blob>(
    blob: &B,
    ids: &GlobalIds,
    q: &str,
    k: usize,
) -> Result<(Vec<GlobalHit>, GlobalQueryDiag)> {
    if k == 0 || ids.total_docs == 0 {
        return Ok((Vec::new(), GlobalQueryDiag::default()));
    }
    let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
    tokenize(q, |tok| {
        *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
    });
    if qtf_map.is_empty() {
        return Ok((Vec::new(), GlobalQueryDiag::default()));
    }

    let query_terms = qtf_map.len();
    let win_bytes = (ids.probe_window as usize) * GLOBAL_SLOT_BYTES;
    let mut term_meta: Vec<(u32, u64)> = Vec::with_capacity(query_terms);
    let mut slot_names: Vec<String> = Vec::with_capacity(query_terms);
    let mut slot_offsets: Vec<u64> = Vec::with_capacity(query_terms);

    for (term, &qtf) in &qtf_map {
        let (shard_opt, home, tag) = term_slot_location(term, ids.num_slots, ids.slot_shards);
        term_meta.push((qtf, tag));
        slot_names.push(match shard_opt {
            Some(s) => global_slots_shard_file(s),
            None => GLOBAL_SLOTS_FILE.to_owned(),
        });
        slot_offsets.push(home * (GLOBAL_SLOT_BYTES as u64));
    }

    let slot_reqs: Vec<ReadReq<'_>> = slot_names
        .iter()
        .zip(slot_offsets.iter())
        .map(|(name, &offset)| ReadReq {
            name: name.as_str(),
            range: ReadRange::Slice {
                offset,
                len: win_bytes,
            },
        })
        .collect();

    // Round 1: fetch slot windows for every distinct query term in ONE batch.
    let slot_bufs = blob.read_batch(&slot_reqs)?;

    let mut matched: Vec<(u32, SlotEntry)> = Vec::with_capacity(query_terms);
    for ((qtf, tag), buf) in term_meta.into_iter().zip(slot_bufs.iter()) {
        if let Some(entry) = find_slot_in_window(buf, tag) {
            matched.push((qtf, entry));
        }
    }
    let matched_terms = matched.len();
    let weighted = filter_and_weight_matched(ids.total_docs, matched);
    if weighted.is_empty() {
        return Ok((
            Vec::new(),
            GlobalQueryDiag {
                query_terms,
                matched_terms,
                scored_terms: 0,
                blocks_decoded: 0,
                blocks_skipped: 0,
                provably_exact: true,
            },
        ));
    }

    // Round 2: fetch prefix posting blocks for every surviving term in ONE batch.
    let post_reqs: Vec<ReadReq<'_>> = weighted
        .iter()
        .map(|(_, slot)| ReadReq {
            name: GLOBAL_POST_FILE,
            range: ReadRange::Slice {
                offset: slot.post_offset,
                len: slot.prefix_len as usize,
            },
        })
        .collect();
    let post_bufs = blob.read_batch(&post_reqs)?;

    let prepared: Vec<PreparedTerm<'_>> = weighted
        .iter()
        .zip(post_bufs.iter())
        .map(|(&(w_idf_k1p1, slot), buf)| PreparedTerm {
            w_idf_k1p1,
            df: slot.df,
            head_buf: buf.as_slice(),
            tail_buf: &[],
        })
        .collect();

    let (hits, blocks_decoded, blocks_skipped, provably_exact) =
        score_global_terms(ids, &prepared, k)?;
    Ok((
        hits,
        GlobalQueryDiag {
            query_terms,
            matched_terms,
            scored_terms: weighted.len(),
            blocks_decoded,
            blocks_skipped,
            provably_exact,
        },
    ))
}

/// Optional third step (never counted in query rounds): fetch the full text of a [`GlobalHit`]
/// directly from its shard's `docs.idx` and `docs.bin`.
pub fn fetch_global_hit_text<B: Blob>(blob: &B, hit: &GlobalHit) -> Result<String> {
    let idx_name = format!("{}/{DOCS_IDX_FILE}", hit.shard_name);
    let docs_name = format!("{}/{DOCS_FILE}", hit.shard_name);
    let idx_bytes = blob.read_all(&idx_name)?;
    let docs_idx = crate::format::decode_docs_idx(&idx_bytes)?;
    reconstruct_doc_prefixed(blob, &docs_name, &docs_idx, hit.local_doc_id as usize)
}

// ============================================================================
// Warm Demand-Paged Global Keyword Store (`GlobalStore`)
// ============================================================================

/// Fixed cache block size for `g/slots*.bin` (4 KiB, matching sealed slot block size).
const GLOBAL_SLOTS_CACHE_BLOCK_SIZE: u64 = 4096;
/// Fixed cache block size for `g/post.bin` (16 KiB, matching sealed posting block size).
const GLOBAL_POST_CACHE_BLOCK_SIZE: u64 = 16384;
/// Maximum contiguous byte span per cache-fill range request (4 MiB, safely under 8 MiB batch cap).
const MAX_CACHE_RUN_BYTES: u64 = 4 * 1024 * 1024;

/// Warm handle over `g/ids.bin`, `g/slots.bin` (or `g/slots.NNNN.bin`), and `g/post.bin`.
///
/// Demand-pages ONLY the needed 4 KiB slot blocks and 16 KiB posting blocks into in-memory
/// caches on first touch and reuses them across subsequent queries — never prefetching whole
/// multi-GB `g/slots*.bin` or `g/post.bin` files. Fetches tail blocks on demand whenever a
/// query exhausts a term's prefix, preserving bit-identical Block-Max scoring across all blocks.
pub struct GlobalStore<B: Blob = LocalBlob> {
    blob: B,
    ids: GlobalIds,
    slot_blocks: RwLock<HashMap<(u32, u64), Vec<u8>>>,
    post_blocks: RwLock<HashMap<u64, Vec<u8>>>,
    tail_lens: RwLock<HashMap<u64, u64>>,
}

impl GlobalStore<LocalBlob> {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        Self::open_blob(LocalBlob::open(dir))
    }
}

fn parse_tail_dir_total_len(tail_dir: &[u8], n_tail_blocks: usize) -> Result<u64> {
    let mut pos = 0usize;
    let mut total = 0u64;
    for _ in 0..n_tail_blocks {
        if pos + 2 > tail_dir.len() {
            return Err(Error::Format("truncated global posting tail_dir".into()));
        }
        pos += 2; // bmax_u16
        let blen = read_varint_u32_checked(tail_dir, &mut pos)?;
        total = total
            .checked_add(blen as u64)
            .ok_or_else(|| Error::Format("global posting tail length overflow".into()))?;
    }
    Ok(total)
}

fn assemble_cached_post_slice(
    blocks: &HashMap<u64, Vec<u8>>,
    offset: u64,
    len: usize,
) -> Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let bsize = GLOBAL_POST_CACHE_BLOCK_SIZE;
    let first_blk = offset / bsize;
    let last_blk = (offset + (len as u64) - 1) / bsize;
    let mut out = Vec::with_capacity(len);
    for blk in first_blk..=last_blk {
        let data = blocks
            .get(&blk)
            .ok_or_else(|| Error::Format("missing cached g/post.bin block".into()))?;
        let blk_start = blk * bsize;
        let lo = offset.saturating_sub(blk_start) as usize;
        let want = (len - out.len()).min((bsize as usize).saturating_sub(lo));
        if lo + want > data.len() {
            return Err(Error::Format("global posting range out of bounds".into()));
        }
        out.extend_from_slice(&data[lo..lo + want]);
    }
    Ok(out)
}

impl<B: Blob> GlobalStore<B> {
    pub fn open_blob(blob: B) -> Result<Self> {
        let ids_bytes = blob.read_all(GLOBAL_IDS_FILE)?;
        let ids = GlobalIds::decode(&ids_bytes)?;
        Ok(Self {
            blob,
            ids,
            slot_blocks: RwLock::new(HashMap::new()),
            post_blocks: RwLock::new(HashMap::new()),
            tail_lens: RwLock::new(HashMap::new()),
        })
    }

    pub fn blob(&self) -> &B {
        &self.blob
    }

    pub fn ids(&self) -> &GlobalIds {
        &self.ids
    }

    /// Number of 4 KiB slot blocks currently cached in memory.
    pub fn cached_slot_blocks(&self) -> usize {
        self.slot_blocks.read().map(|m| m.len()).unwrap_or(0)
    }

    /// Number of 16 KiB posting blocks currently cached in memory.
    pub fn cached_post_blocks(&self) -> usize {
        self.post_blocks.read().map(|m| m.len()).unwrap_or(0)
    }

    fn ensure_slot_windows(&self, lookups: &[(u32, u64)], win_bytes: usize) -> Result<()> {
        if lookups.is_empty() || win_bytes == 0 {
            return Ok(());
        }
        let bsize = GLOBAL_SLOTS_CACHE_BLOCK_SIZE;
        let mut missing: Vec<(u32, u64)> = Vec::new();
        {
            let guard = self.slot_blocks.read().unwrap_or_else(|e| e.into_inner());
            for &(s_idx, off) in lookups {
                let first_blk = off / bsize;
                let last_blk = (off + (win_bytes as u64) - 1) / bsize;
                for blk in first_blk..=last_blk {
                    if !guard.contains_key(&(s_idx, blk)) {
                        missing.push((s_idx, blk));
                    }
                }
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();

        let max_run_blks = (MAX_CACHE_RUN_BYTES / bsize).max(1);
        let mut runs: Vec<(u32, u64, u64)> = Vec::new();
        let mut idx = 0usize;
        while idx < missing.len() {
            let (s_idx, run_start) = missing[idx];
            let mut run_end = run_start;
            idx += 1;
            while idx < missing.len()
                && missing[idx].0 == s_idx
                && missing[idx].1 == run_end + 1
                && (run_end + 1 - run_start) < max_run_blks
            {
                run_end = missing[idx].1;
                idx += 1;
            }
            runs.push((s_idx, run_start, run_end));
        }

        let names: Vec<String> = runs
            .iter()
            .map(|&(s_idx, _, _)| {
                if self.ids.slot_shards > 1 {
                    global_slots_shard_file(s_idx)
                } else {
                    GLOBAL_SLOTS_FILE.to_owned()
                }
            })
            .collect();
        let reqs: Vec<ReadReq<'_>> = runs
            .iter()
            .zip(names.iter())
            .map(|(&(_, run_start, run_end), name)| {
                let num_blks = run_end - run_start + 1;
                ReadReq {
                    name: name.as_str(),
                    range: ReadRange::Clamped {
                        offset: run_start * bsize,
                        max_len: (num_blks * bsize) as usize,
                    },
                }
            })
            .collect();

        let bufs = self.blob.read_batch(&reqs)?;
        let mut guard = self.slot_blocks.write().unwrap_or_else(|e| e.into_inner());
        for (&(s_idx, run_start, run_end), buf) in runs.iter().zip(bufs.iter()) {
            let num_blks = run_end - run_start + 1;
            for i in 0..num_blks {
                let lo = (i * bsize) as usize;
                let chunk = if lo < buf.len() {
                    let hi = (lo + bsize as usize).min(buf.len());
                    buf[lo..hi].to_vec()
                } else {
                    Vec::new()
                };
                guard.entry((s_idx, run_start + i)).or_insert(chunk);
            }
        }
        Ok(())
    }

    fn ensure_post_ranges(&self, ranges: &[(u64, u64)]) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let bsize = GLOBAL_POST_CACHE_BLOCK_SIZE;
        let mut missing: Vec<u64> = Vec::new();
        {
            let guard = self.post_blocks.read().unwrap_or_else(|e| e.into_inner());
            for &(off, len) in ranges {
                if len == 0 {
                    continue;
                }
                let first_blk = off / bsize;
                let last_blk = (off + len - 1) / bsize;
                for blk in first_blk..=last_blk {
                    if !guard.contains_key(&blk) {
                        missing.push(blk);
                    }
                }
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();

        let max_run_blks = (MAX_CACHE_RUN_BYTES / bsize).max(1);
        let mut runs: Vec<(u64, u64)> = Vec::new();
        let mut idx = 0usize;
        while idx < missing.len() {
            let run_start = missing[idx];
            let mut run_end = run_start;
            idx += 1;
            while idx < missing.len()
                && missing[idx] == run_end + 1
                && (run_end + 1 - run_start) < max_run_blks
            {
                run_end = missing[idx];
                idx += 1;
            }
            runs.push((run_start, run_end));
        }

        let reqs: Vec<ReadReq<'_>> = runs
            .iter()
            .map(|&(run_start, run_end)| {
                let num_blks = run_end - run_start + 1;
                ReadReq {
                    name: GLOBAL_POST_FILE,
                    range: ReadRange::Clamped {
                        offset: run_start * bsize,
                        max_len: (num_blks * bsize) as usize,
                    },
                }
            })
            .collect();

        let bufs = self.blob.read_batch(&reqs)?;
        let mut guard = self.post_blocks.write().unwrap_or_else(|e| e.into_inner());
        for (&(run_start, run_end), buf) in runs.iter().zip(bufs.iter()) {
            let num_blks = run_end - run_start + 1;
            for i in 0..num_blks {
                let lo = (i * bsize) as usize;
                let chunk = if lo < buf.len() {
                    let hi = (lo + bsize as usize).min(buf.len());
                    buf[lo..hi].to_vec()
                } else {
                    Vec::new()
                };
                guard.entry(run_start + i).or_insert(chunk);
            }
        }
        Ok(())
    }

    /// Execute a warm global keyword search with Block-Max early stopping, demand-paging only
    /// needed slot and posting blocks into the in-memory block cache.
    pub fn search_kw(&self, q: &str, k: usize) -> Result<Vec<GlobalHit>> {
        if k == 0 || self.ids.total_docs == 0 {
            return Ok(Vec::new());
        }

        let mut qtf_map: BTreeMap<String, u32> = BTreeMap::new();
        tokenize(q, |tok| {
            *qtf_map.entry(tok.to_owned()).or_insert(0) += 1;
        });
        if qtf_map.is_empty() {
            return Ok(Vec::new());
        }

        let win_bytes = (self.ids.probe_window as usize) * GLOBAL_SLOT_BYTES;
        let mut term_probes: Vec<(u32, u64, u32, u64)> = Vec::with_capacity(qtf_map.len());
        let mut slot_lookups: Vec<(u32, u64)> = Vec::with_capacity(qtf_map.len());
        for (term, &qtf) in &qtf_map {
            let (shard_opt, home, tag) =
                term_slot_location(term, self.ids.num_slots, self.ids.slot_shards);
            let s_idx = shard_opt.unwrap_or(0);
            let off = home * (GLOBAL_SLOT_BYTES as u64);
            term_probes.push((s_idx, off, qtf, tag));
            slot_lookups.push((s_idx, off));
        }

        // Demand-page any missing 4 KiB slot blocks in ONE batch.
        self.ensure_slot_windows(&slot_lookups, win_bytes)?;

        let mut matched: Vec<(u32, SlotEntry)> = Vec::with_capacity(term_probes.len());
        {
            let guard = self.slot_blocks.read().unwrap_or_else(|e| e.into_inner());
            let bsize = GLOBAL_SLOTS_CACHE_BLOCK_SIZE;
            let mut scratch = Vec::new();
            for &(s_idx, off, qtf, tag) in &term_probes {
                let first_blk = off / bsize;
                let last_blk = (off + (win_bytes as u64) - 1) / bsize;
                if first_blk == last_blk {
                    if let Some(blk) = guard.get(&(s_idx, first_blk)) {
                        let lo = (off - first_blk * bsize) as usize;
                        if lo + win_bytes <= blk.len() {
                            if let Some(entry) = find_slot_in_window(&blk[lo..lo + win_bytes], tag) {
                                matched.push((qtf, entry));
                            }
                        }
                    }
                } else {
                    scratch.clear();
                    let mut ok = true;
                    for blk_idx in first_blk..=last_blk {
                        let Some(blk) = guard.get(&(s_idx, blk_idx)) else {
                            ok = false;
                            break;
                        };
                        let blk_start = blk_idx * bsize;
                        let lo = off.saturating_sub(blk_start) as usize;
                        let want = (win_bytes - scratch.len())
                            .min((bsize as usize).saturating_sub(lo));
                        if lo + want > blk.len() {
                            ok = false;
                            break;
                        }
                        scratch.extend_from_slice(&blk[lo..lo + want]);
                    }
                    if ok && scratch.len() == win_bytes {
                        if let Some(entry) = find_slot_in_window(&scratch, tag) {
                            matched.push((qtf, entry));
                        }
                    }
                }
            }
        }

        let weighted = filter_and_weight_matched(self.ids.total_docs, matched);
        if weighted.is_empty() {
            return Ok(Vec::new());
        }

        // Collect prefix ranges + any already-known tail ranges from previous queries.
        let mut post_ranges: Vec<(u64, u64)> = Vec::with_capacity(weighted.len());
        let mut known_tails: Vec<Option<u64>> = Vec::with_capacity(weighted.len());
        {
            let tail_guard = self.tail_lens.read().unwrap_or_else(|e| e.into_inner());
            for &(_, slot) in &weighted {
                let tlen = tail_guard.get(&slot.post_offset).copied();
                known_tails.push(tlen);
                let total = (slot.prefix_len as u64) + tlen.unwrap_or(0);
                post_ranges.push((slot.post_offset, total));
            }
        }

        // Demand-page any missing 16 KiB posting blocks in ONE batch.
        self.ensure_post_ranges(&post_ranges)?;

        let (head_bufs, mut tail_bufs): (Vec<Vec<u8>>, Vec<Vec<u8>>) = {
            let guard = self.post_blocks.read().unwrap_or_else(|e| e.into_inner());
            let mut heads = Vec::with_capacity(weighted.len());
            let mut tails = Vec::with_capacity(weighted.len());
            for (&(_, slot), &tlen_opt) in weighted.iter().zip(known_tails.iter()) {
                heads.push(assemble_cached_post_slice(
                    &guard,
                    slot.post_offset,
                    slot.prefix_len as usize,
                )?);
                if let Some(tlen) = tlen_opt {
                    tails.push(assemble_cached_post_slice(
                        &guard,
                        slot.post_offset + slot.prefix_len as u64,
                        tlen as usize,
                    )?);
                } else {
                    tails.push(Vec::new());
                }
            }
            (heads, tails)
        };

        let prepared: Vec<PreparedTerm<'_>> = weighted
            .iter()
            .zip(head_bufs.iter().zip(tail_bufs.iter()))
            .map(|(&(w_idf_k1p1, slot), (hb, tb))| PreparedTerm {
                w_idf_k1p1,
                df: slot.df,
                head_buf: hb.as_slice(),
                tail_buf: tb.as_slice(),
            })
            .collect();

        let (hits, _, _, _, exhausted_tails) = score_global_terms_inner(&self.ids, &prepared, k)?;
        if exhausted_tails.is_empty() {
            return Ok(hits);
        }

        // Rare path (<1% of queries): at least one term exhausted its prefix_blocks before
        // Block-Max early-stopped. Parse tail_dir, fetch only those terms' tail blocks, cache
        // them for reuse, and re-score for exact parity across all blocks.
        let pblocks = self.ids.prefix_blocks as usize;
        let mut new_tail_ranges: Vec<(u64, u64)> = Vec::with_capacity(exhausted_tails.len());
        let mut resolved_tails: Vec<(usize, u64, u64)> = Vec::with_capacity(exhausted_tails.len());
        for (ti, tail_dir_pos) in exhausted_tails {
            let slot = weighted[ti].1;
            let nblocks = (slot.df as usize).div_ceil(GLOBAL_POST_BLOCK_SIZE);
            let n_tail = nblocks.saturating_sub(pblocks);
            if n_tail == 0 {
                continue;
            }
            let tail_len = parse_tail_dir_total_len(&head_bufs[ti][tail_dir_pos..], n_tail)?;
            let tail_off = slot.post_offset + slot.prefix_len as u64;
            new_tail_ranges.push((tail_off, tail_len));
            resolved_tails.push((ti, tail_off, tail_len));
        }
        if resolved_tails.is_empty() {
            return Ok(hits);
        }

        self.ensure_post_ranges(&new_tail_ranges)?;
        {
            let mut tail_guard = self.tail_lens.write().unwrap_or_else(|e| e.into_inner());
            for &(ti, _, tail_len) in &resolved_tails {
                tail_guard.insert(weighted[ti].1.post_offset, tail_len);
            }
        }
        {
            let guard = self.post_blocks.read().unwrap_or_else(|e| e.into_inner());
            for &(ti, tail_off, tail_len) in &resolved_tails {
                tail_bufs[ti] = assemble_cached_post_slice(&guard, tail_off, tail_len as usize)?;
            }
        }

        let prepared2: Vec<PreparedTerm<'_>> = weighted
            .iter()
            .zip(head_bufs.iter().zip(tail_bufs.iter()))
            .map(|(&(w_idf_k1p1, slot), (hb, tb))| PreparedTerm {
                w_idf_k1p1,
                df: slot.df,
                head_buf: hb.as_slice(),
                tail_buf: tb.as_slice(),
            })
            .collect();
        let (hits2, _, _, _, _) = score_global_terms_inner(&self.ids, &prepared2, k)?;
        Ok(hits2)
    }

    /// Fetch the full text of a [`GlobalHit`] (third optional display step).
    pub fn fetch_text(&self, hit: &GlobalHit) -> Result<String> {
        fetch_global_hit_text(&self.blob, hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    static UT_ID: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = UT_ID.fetch_add(1, AtomicOrdering::Relaxed);
        let d = std::env::temp_dir().join(format!("excellentdb-global-ut-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn slot_16byte_roundtrip_and_empty() {
        let empty = [0u8; 16];
        assert!(slot_is_empty(&empty));
        assert!(SlotEntry::decode(&empty).is_none());

        let s = SlotEntry {
            tag: 0x00ab_cdef_1234,
            df: 1_234_567,
            post_offset: 0x0078_9abc_def0,
            prefix_len: 123_456,
        };
        let enc = s.encode();
        assert_eq!(enc.len(), 16);
        assert!(!slot_is_empty(&enc));
        assert_eq!(SlotEntry::decode(&enc), Some(s));
    }

    #[test]
    fn global_ids_uuid16_and_utf8_roundtrip() {
        let u1 = "2760ef54-9487-4081-9d4a-720f303acb00";
        let u2 = "b9bbbeff-4351-4601-a041-15e92f79bc74";
        let mut raw = Vec::new();
        raw.extend_from_slice(&parse_canonical_uuid16(u1).unwrap());
        raw.extend_from_slice(&parse_canonical_uuid16(u2).unwrap());

        let g_uuid = GlobalIds {
            store_id: [0x5a; 16],
            total_docs: 2,
            num_slots: 64,
            slot_shards: 0,
            probe_window: 8,
            prefix_blocks: 8,
            impact_max_s: 1.0,
            avg_dl: 100.0,
            avg_user_dl: 0.0,
            avg_key_dl: 0.0,
            flags: FLAG_UUID16,
            shard_names: vec!["shard-0001".into(), "shard-0002".into()],
            shard_doc_bases: vec![0, 1, 2],
            id_storage: DocIdStorage::Uuid16(raw),
        };
        let dec = GlobalIds::decode(&g_uuid.encode()).unwrap();
        assert_eq!(dec.doc_id(0), u1);
        assert_eq!(dec.doc_id(1), u2);
        assert_eq!(dec.resolve_shard(0), Some((0, "shard-0001", 0)));
        assert_eq!(dec.resolve_shard(1), Some((1, "shard-0002", 0)));
        assert_eq!(dec.cmp_doc_ids(0, 1), u1.cmp(u2));

        // Arbitrary UTF-8 IDs
        let mut data = Vec::new();
        let mut offsets = vec![0u32];
        for s in ["trace-alpha", "trace-beta-99"] {
            data.extend_from_slice(s.as_bytes());
            offsets.push(data.len() as u32);
        }
        let g_utf8 = GlobalIds {
            flags: 0,
            id_storage: DocIdStorage::Utf8 { offsets, data },
            ..g_uuid
        };
        let dec2 = GlobalIds::decode(&g_utf8.encode()).unwrap();
        assert_eq!(dec2.doc_id(0), "trace-alpha");
        assert_eq!(dec2.doc_id(1), "trace-beta-99");
    }

    #[test]
    fn impact_blocks_early_stopping_matches_exhaustive() {
        // Create 2 terms spanning >128*10 postings with sharp high-impact heads so Block-Max
        // early stopping skips tail blocks while returning exact top-10.
        let n_docs = 2000u32;
        let mut data = Vec::new();
        let mut offsets = vec![0u32];
        for i in 0..n_docs {
            let s = format!("doc-{i:04}");
            data.extend_from_slice(s.as_bytes());
            offsets.push(data.len() as u32);
        }
        let ids = GlobalIds {
            store_id: [1u8; 16],
            total_docs: n_docs,
            num_slots: 64,
            slot_shards: 0,
            probe_window: 8,
            prefix_blocks: 8,
            impact_max_s: 1.0,
            avg_dl: 100.0,
            avg_user_dl: 0.0,
            avg_key_dl: 0.0,
            flags: 0,
            shard_names: vec!["shard-0001".into()],
            shard_doc_bases: vec![0, n_docs],
            id_storage: DocIdStorage::Utf8 { offsets, data },
        };

        let p1: Vec<(u32, f32)> = (0..1500u32)
            .map(|d| {
                let s = if d < 15 {
                    0.95 - (d as f32) * 0.01
                } else {
                    0.05 + ((d % 50) as f32) * 0.002
                };
                (d, s)
            })
            .collect();
        let p2: Vec<(u32, f32)> = (0..1500u32)
            .map(|d| {
                let s = if d < 15 {
                    0.92 - (d as f32) * 0.012
                } else {
                    0.04 + ((d % 40) as f32) * 0.002
                };
                (d, s)
            })
            .collect();

        let (mut b1, mut b2, mut tb, mut td) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let plen1 = encode_term_postings(&mut p1.clone(), 8, 1.0, &mut b1, &mut tb, &mut td) as usize;
        let plen2 = encode_term_postings(&mut p2.clone(), 8, 1.0, &mut b2, &mut tb, &mut td) as usize;

        let prepared = vec![
            PreparedTerm {
                w_idf_k1p1: 5.0,
                df: p1.len() as u32,
                head_buf: &b1[..plen1],
                tail_buf: &b1[plen1..],
            },
            PreparedTerm {
                w_idf_k1p1: 4.5,
                df: p2.len() as u32,
                head_buf: &b2[..plen2],
                tail_buf: &b2[plen2..],
            },
        ];

        let (hits, decoded, skipped, exact) = score_global_terms(&ids, &prepared, 10).unwrap();
        assert_eq!(hits.len(), 10);
        assert!(exact);
        assert!(
            skipped > 0,
            "expected Block-Max early stopping to skip tail blocks (decoded={decoded}, skipped={skipped})"
        );
        // Top 10 must be docs 0..10 in exact order.
        for i in 0..10 {
            assert_eq!(hits[i].global_doc_id, i as u32);
        }
        // Compute exact reference scores and verify close match.
        let mut exact_scores: Vec<(u32, f32)> = (0..1500u32)
            .map(|d| {
                let s1 = p1[d as usize].1;
                let s2 = p2[d as usize].1;
                (d, 5.0 * s1 + 4.5 * s2)
            })
            .collect();
        exact_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        for i in 0..10 {
            assert_eq!(hits[i].global_doc_id, exact_scores[i].0);
            assert!((hits[i].score - exact_scores[i].1).abs() < 0.02);
        }
    }

    #[test]
    fn global_cache_blob_caches_ids_by_store_id() {
        let store_dir = temp_dir("cache-store");
        let cache_dir = temp_dir("cache-dir");
        fs::create_dir_all(store_dir.join("g")).unwrap();

        let ids = GlobalIds {
            store_id: [0xab; 16],
            total_docs: 1,
            num_slots: 16,
            slot_shards: 0,
            probe_window: 4,
            prefix_blocks: 8,
            impact_max_s: 1.0,
            avg_dl: 10.0,
            avg_user_dl: 0.0,
            avg_key_dl: 0.0,
            flags: 0,
            shard_names: vec!["shard-0001".into()],
            shard_doc_bases: vec![0, 1],
            id_storage: DocIdStorage::Utf8 {
                offsets: vec![0, 2],
                data: b"d0".to_vec(),
            },
        };
        let encoded = ids.encode();
        fs::write(store_dir.join(GLOBAL_IDS_FILE), &encoded).unwrap();
        let target_key = local_target_cache_key(&store_dir, false);

        // First fetch: cache miss -> 1 round on inner LocalBlob, writes <cache_dir>/<store_id>/g_ids.bin
        let cb1 = GlobalCacheBlob::new(LocalBlob::open(&store_dir), &cache_dir, &target_key).unwrap();
        let (dec1, st1) = load_global_ids(&cb1).unwrap();
        assert_eq!(dec1.doc_id(0), "d0");
        assert_eq!(st1.rounds, 1);
        assert_eq!(st1.gets, 1);
        assert!(cache_dir
            .join(dec1.store_id_hex())
            .join("g_ids.bin")
            .exists());

        // Second fetch (fresh handle): cache hit -> 0 rounds, 0 gets, 0 bytes on inner LocalBlob!
        let cb2 = GlobalCacheBlob::new(LocalBlob::open(&store_dir), &cache_dir, &target_key).unwrap();
        let (dec2, st2) = load_global_ids(&cb2).unwrap();
        assert_eq!(dec2.doc_id(0), "d0");
        assert_eq!(st2.rounds, 0);
        assert_eq!(st2.gets, 0);
        assert_eq!(st2.bytes, 0);

        let _ = fs::remove_dir_all(&store_dir);
        let _ = fs::remove_dir_all(&cache_dir);
    }
}

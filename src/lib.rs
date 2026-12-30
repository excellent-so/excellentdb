// SPDX-License-Identifier: Apache-2.0

//! `excellentdb` — compact, lossless, object-store-friendly storage and search engine for coding-agent traces.
//!
//! # Quick start
//! ```no_run
//! use excellentdb::{IngestOptions, Mode, Query, Step, Store, Trace};
//!
//! let traces = vec![Trace {
//!     id: "t1".into(),
//!     repo: "org/repo".into(),
//!     steps: vec![Step {
//!         role: "user".into(),
//!         text: "Fix typing_extensions dependency issue".into(),
//!     }],
//! }];
//! excellentdb::ingest(traces.into_iter(), "store_dir", &IngestOptions::default())?;
//!
//! let store = Store::open("store_dir")?;
//! let hits = store.search(&Query {
//!     text: "typing_extensions".into(),
//!     mode: Mode::Hybrid,
//!     k: 5,
//! })?;
//! let text = store.get(&hits[0].id)?;
//! # let _ = text;
//! # Ok::<(), excellentdb::Error>(())
//! ```

pub mod assoc;
pub mod blob;
pub mod bloom;
mod codec;
pub mod error;
mod format;
pub mod global;
pub mod http_blob;
pub mod ingest;
pub mod ivf;
pub mod keyfield;
pub mod log;
pub mod query;
#[cfg(feature = "seal")]
pub mod seal;
pub mod shard;
mod text;

pub use assoc::{
    build_assoc_from_jsonl, build_assoc_from_reader, build_assoc_from_traces, AssocBuildConfig,
    AssocMethod, AssocModel, ASSOC_FILE, SEM_VECS_FILE,
};
pub use blob::{
    is_part_filename, part_object_name, ArcBlob, Blob, BlobStats, BlobStore, LocalBlob,
    PrefixedBlob, ReadRange, ReadReq, RoutingCacheBlob, DEFAULT_PART_SIZE,
};
pub use codec::active_codec_name;
pub use error::{Error, Result};
pub use global::{
    build_global_index, build_global_index_streaming, cold_search_global,
    cold_search_global_with_ids, default_global_cache_dir, fetch_global_hit_text,
    global_slots_shard_file, load_global_ids, local_target_cache_key, peak_rss_bytes, BlobSink,
    GlobalBuildOptions, GlobalBuildStats, GlobalCacheBlob, GlobalHit, GlobalIds, GlobalManifest,
    GlobalObjectManifest, GlobalQueryDiag, GlobalStore, HttpBlobSink, LocalDirSink, SlotEntry,
    DEFAULT_GLOBAL_LOAD_FACTOR_PCT, DEFAULT_GLOBAL_PREFIX_BLOCKS, DEFAULT_MAX_LOCAL_BYTES,
    DEFAULT_MAX_LOCAL_GIB, DEFAULT_SLOTS_SHARD_TARGET_BYTES, DEFAULT_SLOTS_SHARD_THRESHOLD_BYTES,
    GLOBAL_IDS_FILE, GLOBAL_MANIFEST_FILE, GLOBAL_POST_BLOCK_SIZE, GLOBAL_POST_FILE,
    GLOBAL_SLOTS_FILE, GLOBAL_SLOT_BYTES, MAX_GLOBAL_BUILD_CONCURRENCY,
};
pub use http_blob::{
    upload_dir_to_http, upload_dir_to_http_with_options, HttpBlob, HttpUploadOptions,
    HttpUploadStats, DEFAULT_TOKEN_ENV, MAX_BATCH_RANGES, MAX_BATCH_RESPONSE_BYTES,
};
pub use ingest::{
    finalize_sharded_from_sidecars, ingest, ingest_jsonl, ingest_jsonl_sharded,
    ingest_reader_sharded, ingest_reader_single_shard, ingest_sharded, scan_boilerplate_jsonl,
    scan_boilerplate_reader, scan_boilerplate_traces, BoilerplateTable, IngestOptions, IngestStats,
    ShardOptions, ShardedIngestStats, SingleShardIngestStats, Step, Trace, DEFAULT_BLOOM_MAX_BYTES,
    DEFAULT_SHARD_BYTES,
};
#[doc(hidden)]
pub use format::{
    decode_meta, decode_shard_sidecar, encode_meta_v9, encode_shard_sidecar_v1, StoreMeta,
    BOILERPLATE_FILE, FORMAT_VERSION, FORMAT_VERSION_V10, FORMAT_VERSION_V9, META_FILE,
    SIDECAR_VERSION, SIDECAR_VERSION_V1, SIDECAR_VERSION_V2,
};
pub use query::{cold_search, get_doc, Hit, Mode, Query, Store, StoreStats};
#[cfg(feature = "seal")]
pub use seal::{
    derive_key_id, format_store_id_hex, generate_store_id, parse_store_id_hex, seal_bytes,
    seal_root_dir, seal_shard_dir, seal_single_file, seal_store_dir, sealed_len_to_plain_len,
    unseal_bytes, SealMeta, SealOptions, SealStoreStats, SealedBlob, StoreKey, StreamBlockSealer,
    DEFAULT_COALESCE_GAP_BYTES, DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE,
    DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE, DEFAULT_INDEX_SEAL_BLOCK_SIZE, DEFAULT_SEAL_BLOCK_SIZE,
    SEAL_BLOCK_OVERHEAD, SEAL_HEADER_LEN, SEAL_META_FILE,
};
pub use shard::{BloomSkipDiag, Manifest, MultiStore, MultiStoreStats, ShardEntry};

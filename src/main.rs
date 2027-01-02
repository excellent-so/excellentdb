// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "seal")]
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
mod cli;

#[cfg(feature = "seal")]
use excellentdb::{
    parse_store_id_hex, seal_root_dir, seal_shard_dir, seal_store_dir, SealOptions, SealedBlob,
    StoreKey, DEFAULT_COALESCE_GAP_BYTES, DEFAULT_GLOBAL_FWD_SEAL_BLOCK_SIZE, DEFAULT_GLOBAL_IDS_SEAL_BLOCK_SIZE,
    DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE, DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
    DEFAULT_INDEX_SEAL_BLOCK_SIZE, DEFAULT_SEAL_BLOCK_SIZE,
    SEAL_META_FILE,
};
use excellentdb::{
    active_codec_name, bootstrap_global_vec_cache, build_assoc_from_jsonl,
    build_global_index_streaming, build_global_vec_streaming, cold_search, cold_search_global,
    cold_search_global_vec, default_global_cache_dir, fetch_global_hit_texts,
    finalize_sharded_from_sidecars, get_doc, ingest_jsonl, ingest_jsonl_sharded,
    ingest_reader_sharded, ingest_reader_single_shard, load_global_ids, load_session_cards_jsonl,
    local_target_cache_key, scan_boilerplate_jsonl, scan_boilerplate_reader,
    upload_dir_to_http_with_options, AssocBuildConfig, AssocMethod, AssocModel, Blob, BlobSink,
    BlobStats, BoilerplateTable, DenseFusionMode, DenseFusionOptions, Error, GlobalBuildOptions,
    GlobalCacheBlob, GlobalHit, GlobalQueryDiag, GlobalStore, GlobalVecBuildOptions,
    GlobalVecCacheBlob, GlobalVecStore, HttpBlob, HttpBlobSink, HttpUploadOptions, IngestOptions,
    LocalBlob, LocalDirSink, Mode, MultiQueryFusion, MultiQueryOptions, MultiStore, Query, Result,
    RoutingCacheBlob, ShardOptions, DEFAULT_BLOOM_MAX_BYTES, DEFAULT_GLOBAL_PREFIX_BLOCKS,
    DEFAULT_GLOBAL_VEC_HASH_PROJ_DIM, DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE, DEFAULT_MAX_LOCAL_GIB,
    DEFAULT_PART_SIZE, DEFAULT_SHARD_BYTES, DEFAULT_SLOTS_SHARD_TARGET_BYTES,
    DEFAULT_SLOTS_SHARD_THRESHOLD_BYTES, DEFAULT_TOKEN_ENV, MAX_GLOBAL_BUILD_CONCURRENCY,
};

struct QueryItem {
    qid: i64,
    q: String,
    extra_queries: Vec<String>,
    qvec: Option<Vec<f32>>,
}

fn print_help() {
    println!(
        "\
excellentdb: a small database for coding-agent logs (codec: {})

USAGE:
  excellentdb <COMMAND> [OPTIONS]

EVERY DAY (each has its own --help):
  setup             Connect Claude Code and Codex, and import past sessions
  import            Save the sessions your agents already have
  export            Export live traces as JSONL/JSON (honors tombstones, TTL, and redactions)
  mcp               The MCP server your agents write to and search
  sessions          List live sessions with project/repo/author/agent/tag/time filters
  sql               Run a strictly read-only SQL SELECT query over entries, sessions, or turns
  explain           Inspect exact per-hit score breakdown, term frequencies, and supersede provenance
  schema            Print tables, columns, filters, SQL grammar, and CLI/MCP capabilities
  stats             Show store counts, projects, agents, tombstones, compression, and disk breakdown
  health            Verify lifecycle SHA-256 chain, shards, manifest, tombstones, and compaction ratio
  forget            Hide forgotten entries/sessions immediately from search, get, SQL, export, and MCP
  redact            Replace a turn or secret pattern with verbatim [REDACTED]
  supersede         Supersede an older entry/session with a newer replacement (keeps provenance)
  compact           Physically rewrite shards/logs to erase tombstoned and redacted bytes on disk

LARGE ARCHIVES:
  scan-boilerplate  Scan JSONL traces once (user turns only) to build global boilerplate.bin
  ingest            Ingest JSONL traces into a store directory (with lossless roundtrip check)
  ingest-shard      Ingest JSONL traces from FILE|- into ONE standalone shard + compact sidecar
  finalize-sharded  Build global manifest.json, routing.bin, trigrams.bin from shard sidecars
  build-global      Build global keyword index (g/slots.bin, g/post.bin, g/ids.bin) from shards
  build-global-vec  Build compact global ExtRaBitQ3 IVF vector index (g/vec_ivf.bin + g/vec_ivf.json)
  seal-store        Create a client-side XChaCha20-Poly1305 sealed copy (32 MiB parts by default)
  r2-upload         Upload a local store or shard directory to an R2-compatible Worker (resumable)
  search            Run a single ad-hoc query against a store (kw | vec | hybrid)
  get               Retrieve a full trace losslessly by document ID
  query             Run a batch query benchmark file (used by bench.py)
  help              Show this help message (use `--help --json` for machine-readable schema)

EXAMPLES:
  excellentdb ingest --input data/traces.jsonl --store data/store --shard-bytes 1G
  excellentdb scan-boilerplate --input data/traces.jsonl --out work/boilerplate.bin
  cat data/traces.jsonl | excellentdb ingest-shard --input - --out work/shard-0001 --shard-name shard-0001 --sidecar work/meta/shard-0001.sc --boilerplate work/boilerplate.bin
  excellentdb finalize-sharded --sidecar-dir work/meta --out work/root
  excellentdb seal-store --src data/store --dst data/store-sealed --key-file /path/to/store.key --gen-key
  EXCELLENTDB_R2_TOKEN=... excellentdb r2-upload --src data/store-sealed --url https://worker.example.workers.dev
  EXCELLENTDB_R2_TOKEN=... excellentdb search --url https://worker.example.workers.dev --sealed --key-file /path/to/store.key --q \"typing_extensions\" --mode kw --cold
  excellentdb get --store data/store --id <DOC_ID>
  excellentdb stats --store data/store

OPTIONS (ingest):
  --input FILE|-         JSONL file path or '-' to stream from stdin (required)
  --store DIR            Output store directory (required)
  --shard-bytes N        Input byte target per shard (default: 1GiB; 0 = single segment)
  --bloom-bytes N        Max Bloom filter bytes per shard (default: 64KiB; 0 disables Bloom)
  --boilerplate FILE     Precomputed global boilerplate.bin (required when --input -)
  --cards FILE           Optional lossless sidecar session cards JSONL ({{\"id\",\"card\"}})

OPTIONS (ingest-shard):
  --input FILE|-         JSONL file path or '-' to stream from stdin (required)
  --out DIR              Output single shard directory (required)
  --shard-name NAME      Logical shard name, e.g. shard-0001 (required)
  --sidecar FILE         Output compact sidecar metadata path (required)
  --boilerplate FILE     Precomputed global boilerplate.bin from `excellentdb scan-boilerplate` (required)
  --cards FILE           Optional lossless sidecar session cards JSONL ({{\"id\",\"card\"}})
  --bloom-bytes N        Max Bloom filter bytes for this shard (default: 64KiB)

OPTIONS (finalize-sharded):
  --sidecar-dir DIR      Directory containing per-shard sidecar files (required)
  --out DIR              Output directory for manifest.json, routing.bin, trigrams.bin (required)
  --shard-bytes N        Shard byte target recorded in manifest (default: 1GiB)

OPTIONS (seal-store):
  --src DIR              Plain source store or shard directory (required)
  --dst DIR              Sealed output directory (required)
  --key-file FILE        Path to 32-byte (or 64-hex) local key file (stays on device)
  --block-size N         Default plaintext block size per AEAD block (default: 64KiB)
  --dict-block-size N    Optional block-size override for dict.bin objects
  --postings-block-size N Optional block-size override for postings.bin objects
  --part-size N          Fixed part object size in bytes (default: 32MiB; 0 = single files)
  --store-id HEX         Explicit 32-hex store_id (for streaming per-shard sealing)
  --prefix PREFIX        Logical AAD/nonce prefix (e.g. shard-0001) when sealing one shard
  --no-seal-meta         Do not write seal.json (used with --prefix for per-shard sealing)
  --sharded              Force sharded=true in seal.json (used when sealing finalized root dir)
  --extra-sizes-json F   JSON object of shard sealed sizes to merge into seal.json
  --gen-key              Generate a new random 32-byte key file at --key-file if absent

OPTIONS (r2-upload):
  --src DIR              Local store or shard directory to upload (required)
  --url URL              http://127.0.0.1:PORT or https://... base URL of R2 Worker (required)
  --token-env VAR        Env var holding the bearer token (default: {DEFAULT_TOKEN_ENV}; never on CLI)
  --prefix PREFIX        Optional remote prefix (e.g. shard-0001)
  --part-size N          Fixed part size when splitting unparted files (default: 32MiB; 0 = as-is)
  --no-resume            Upload every part without skipping HEAD-matched sizes
  --no-verify            Skip post-PUT HEAD size verification
  --concurrency N        Parallel upload workers (default: 4)

OPTIONS (build-global):
  --src DIR              Local sharded source store directory (mutually exclusive with --src-url)
  --src-url URL          Remote http://127.0.0.1 or https:// source store URL
  --dst DIR              Local output directory (mutually exclusive with --dst-url)
  --dst-url URL          Remote http://127.0.0.1 or https:// destination URL (streaming 32MiB parts)
  --key-file FILE        32-byte (or 64-hex) key file for sealed source/destination
  --token-env VAR        Env var holding bearer token for --src-url/--dst-url (default: {DEFAULT_TOKEN_ENV})
  --max-local-gib N      Hard local disk budget in GiB (default: 3; aborts cleanly before exceeding)
  --part-size N          Output part size in bytes (default: 32MiB for sealed/remote, 0 for local plain)
  --concurrency N        Max parallel remote connections (default: 8, hard cap: 8)
  --no-resume            Upload every part without skipping HEAD-matched sizes
  --prefix-blocks N      Top-impact 128-posting blocks in Round-2 prefix (default: 64)
  --load-factor N        Slot table load factor percent 25..=85 (default: 75)
  --slots-shard-gib N    Threshold above which g/slots.bin shards into g/slots.NNNN.bin (default: 2.5)
  --slots-shard-target-mib N Target slot shard size in MiB when sharding (default: 256)

OPTIONS (search / query / get / stats):
  --store DIR            Path to local store directory (mutually exclusive with --url)
  --url URL              Remote http://127.0.0.1 or https:// base URL (mutually exclusive with --store)
  --token-env VAR        Env var holding the bearer token for --url (default: {DEFAULT_TOKEN_ENV})
  --part-size N          Fixed remote part size (default: 32MiB; 0 = legacy unparted)
  --sealed               Open a client-side sealed store (requires --key-file FILE)
  --key-file FILE        Path to local 32-byte (or 64-hex) store key file
  --coalesce-gap N       Max skipped byte gap coalesced into one sealed range GET (default: 0)
  --routing-cache DIR    Local disk cache dir for immutable root/routing ciphertext objects
  --q TEXT               Query string (search)
  --multi-query TEXT     Additional sub-query for batched multi-query search (repeatable)
  --multi-query-file F   File with one sub-query per line for batched multi-query search
  --fusion MODE          rrf | combmnz | calibrated (default: calibrated)
  --rrf-k N              RRF constant for multi-query fusion (default: 20)
  --multi-weights W,...  Comma-separated per-sub-query fusion weights
  --no-needle-gate       Disable structural needle short-circuit in multi-query search
  --dense-ivf            Fuse quantized dense IVF (dense_ivf.bin) with search / multi-query
  --dense-qvec FILE      (search) L2-normalized query vector (.json float array or raw .f32)
  --dense-qvecs FILE     (query) Raw little-endian .f32 matrix aligned 1:1 with filtered queries
  --dense-fusion MODE    rrf | margin-rrf | calibrated (default: margin-rrf)
  --dense-weight W       Base weight for dense IVF leg (default: 0.50)
  --dense-rrf-k N        RRF constant for dense IVF fusion (default: 20)
  --dense-nprobe N       Override IVF nprobe for dense search
  --no-dense-needle-gate Disable needle short-circuit on dense IVF fusion
  --mode MODE            kw | vec | hybrid (default: hybrid)
  --k N                  Number of results to return (default: 10)
  --cold                 Run uncached cold Blob read path and print I/O stats
  --global               Use the global keyword index (g/slots.bin, g/post.bin, g/ids.bin)
  --global-cache DIR     Local disk cache dir for immutable g/ids.bin (keyed by store_id)
  --fetch-text           (search --global) Optional 3rd step: fetch hit text (not counted in rounds)
  --project NAME         (search/query on live logs) Limit results to one project
  --repo REPO            Filter by exact or prefix repository (e.g. org/repo, org/, org*)
  --author NAME          (live logs) Filter by author
  --agent NAME           (live logs) Filter by agent (e.g. claude, codex, gemini)
  --tag TAG              (live logs) Require tag (repeatable)
  --since TIME           (live logs) Entries at or after TIME (ISO-8601, 7d/24h, or unix ms)
  --until TIME           (live logs) Entries at or before TIME
  --explain              (search) Show exact score breakdown, matched terms, filters, and provenance
  --include-superseded   (search on live logs) Include superseded traces for provenance inspection
  --ttl-days N           (search on live logs) Exclude entries older than N days
  --json                 Print machine-readable JSON output",
        active_codec_name()
    );
}

fn main() {
    if let Err(e) = run() {
        eprintln!("excellentdb: {e}");
        process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_help();
        return Ok(());
    }

    match args[1].as_str() {
        "-h" | "--help" | "help" => {
            if args[2..].iter().any(|a| a == "--json") {
                println!("{}", serde_json::to_string_pretty(&cli::ux::help_json())?);
            } else {
                print_help();
            }
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("excellentdb {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "setup" => cli::setup::run(&args[2..]),
        "import" => cli::import::run(&args[2..]),
        "export" => cli::ux::run_export(&args[2..]),
        "mcp" => cli::mcp::run(&args[2..]),
        "sessions" => cli::ux::run_sessions(&args[2..]),
        "sql" => cli::ux::run_sql(&args[2..]),
        "explain" => cli::ux::run_explain(&args[2..]),
        "schema" => cli::ux::run_schema(&args[2..]),
        "health" => cli::ux::run_health(&args[2..]),
        "forget" => cli::lifecycle::run_forget(&args[2..]),
        "redact" => cli::lifecycle::run_redact(&args[2..]),
        "supersede" => cli::lifecycle::run_supersede(&args[2..]),
        "compact" => cli::lifecycle::run_compact(&args[2..]),
        "ingest" => cmd_ingest(&args[2..]),
        "scan-boilerplate" => cmd_scan_boilerplate(&args[2..]),
        "build-assoc" => cmd_build_assoc(&args[2..]),
        "ingest-shard" => cmd_ingest_shard(&args[2..]),
        "finalize-sharded" => cmd_finalize_sharded(&args[2..]),
        "build-global" => cmd_build_global(&args[2..]),
        "build-global-vec" => cmd_build_global_vec(&args[2..]),
        "seal-store" => cmd_seal_store(&args[2..]),
        "repack-vectors" => cmd_repack_vectors(&args[2..]),
        "r2-upload" => cmd_r2_upload(&args[2..]),
        "search" => cmd_search(&args[2..]),
        "query" => cmd_query(&args[2..]),
        "get" => cmd_get(&args[2..]),
        "stats" => cmd_stats(&args[2..]),
        other => Err(Error::InvalidInput(format!(
            "unknown subcommand: {other} (run `excellentdb --help` for usage)"
        ))),
    }
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| Error::InvalidInput(format!("missing value for {flag}")))
}

fn parse_mode(s: &str) -> Result<Mode> {
    match s {
        "kw" => Ok(Mode::Keyword),
        "vec" => Ok(Mode::Vector),
        "hybrid" => Ok(Mode::Hybrid),
        other => Err(Error::InvalidInput(format!(
            "invalid --mode: {other} (expected kw, vec, or hybrid)"
        ))),
    }
}

fn parse_fusion(s: &str) -> Result<MultiQueryFusion> {
    match s {
        "rrf" => Ok(MultiQueryFusion::Rrf),
        "combmnz" => Ok(MultiQueryFusion::CombMnz),
        "calibrated" => Ok(MultiQueryFusion::Calibrated),
        other => Err(Error::InvalidInput(format!(
            "invalid --fusion: {other} (expected rrf, combmnz, or calibrated)"
        ))),
    }
}

fn parse_dense_fusion(s: &str) -> Result<DenseFusionMode> {
    match s {
        "rrf" => Ok(DenseFusionMode::Rrf),
        "margin-rrf" | "margin_rrf" => Ok(DenseFusionMode::MarginGatedRrf),
        "calibrated" => Ok(DenseFusionMode::Calibrated),
        other => Err(Error::InvalidInput(format!(
            "invalid --dense-fusion: {other} (expected rrf, margin-rrf, or calibrated)"
        ))),
    }
}

fn load_single_qvec(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() {
        return Err(Error::InvalidInput(format!(
            "empty dense query vector file: {}",
            path.display()
        )));
    }
    let first_non_ws = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
    if first_non_ws == Some(b'[') {
        let vals: Vec<f32> = serde_json::from_slice(&bytes).map_err(|e| {
            Error::InvalidInput(format!("invalid JSON float array in {}: {e}", path.display()))
        })?;
        return Ok(vals);
    }
    if bytes.len() % 4 != 0 {
        return Err(Error::InvalidInput(format!(
            "raw f32 vector file {} byte length ({}) is not divisible by 4",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn load_batch_qvecs(path: &Path, expected_count: usize) -> Result<Vec<Vec<f32>>> {
    if expected_count == 0 {
        return Ok(Vec::new());
    }
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(Error::InvalidInput(format!(
            "dense query vectors file {} byte length ({}) is not divisible by 4",
            path.display(),
            bytes.len()
        )));
    }
    let total_floats = bytes.len() / 4;
    if total_floats % expected_count != 0 || total_floats == 0 {
        return Err(Error::InvalidInput(format!(
            "dense query vectors file {} has {total_floats} floats, not evenly divisible by {expected_count} queries",
            path.display()
        )));
    }
    let dim = total_floats / expected_count;
    let mut out = Vec::with_capacity(expected_count);
    for row in bytes.chunks_exact(dim * 4) {
        out.push(
            row.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        );
    }
    Ok(out)
}

fn parse_weights(s: &str) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let w: f32 = p
            .parse()
            .map_err(|_| Error::InvalidInput(format!("invalid weight '{p}' in --multi-weights")))?;
        if !w.is_finite() || w < 0.0 {
            return Err(Error::InvalidInput(format!(
                "weight '{p}' in --multi-weights must be finite and >= 0"
            )));
        }
        out.push(w);
    }
    Ok(out)
}

fn parse_byte_size(raw: &str) -> Result<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(Error::InvalidInput("empty byte size".into()));
    }
    let lower = s.to_ascii_lowercase();
    let (num_str, mult): (&str, u64) = if let Some(p) = lower.strip_suffix("gib") {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("mib") {
        (p, 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("kib") {
        (p, 1024)
    } else if let Some(p) = lower.strip_suffix("gb") {
        (p, 1_000_000_000)
    } else if let Some(p) = lower.strip_suffix("mb") {
        (p, 1_000_000)
    } else if let Some(p) = lower.strip_suffix("kb") {
        (p, 1_000)
    } else if let Some(p) = lower.strip_suffix('g') {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix('m') {
        (p, 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix('k') {
        (p, 1024)
    } else if let Some(p) = lower.strip_suffix('b') {
        (p, 1)
    } else {
        (lower.as_str(), 1)
    };
    let n: u64 = num_str
        .trim()
        .parse()
        .map_err(|_| Error::InvalidInput(format!("invalid byte size: {raw}")))?;
    n.checked_mul(mult)
        .ok_or_else(|| Error::InvalidInput(format!("byte size overflow: {raw}")))
}

enum StoreTarget {
    Local(PathBuf),
    Http {
        url: String,
        token_env: String,
        part_size: u64,
    },
}

impl StoreTarget {
    fn from_opts(
        store_dir: Option<PathBuf>,
        url: Option<String>,
        token_env: String,
        part_size: u64,
    ) -> Result<Self> {
        match (store_dir, url) {
            (Some(d), None) => Ok(StoreTarget::Local(d)),
            (None, Some(u)) => Ok(StoreTarget::Http {
                url: u,
                token_env,
                part_size,
            }),
            (Some(_), Some(_)) => Err(Error::InvalidInput(
                "specify either --store DIR or --url URL, not both".into(),
            )),
            (None, None) => Err(Error::InvalidInput(
                "--store DIR or --url URL required".into(),
            )),
        }
    }

    fn label(&self) -> String {
        match self {
            StoreTarget::Local(p) => p.display().to_string(),
            StoreTarget::Http { url, .. } => url.clone(),
        }
    }
}

#[cfg(feature = "seal")]
fn load_key_file(key_file: &Option<PathBuf>) -> Result<StoreKey> {
    let p = key_file
        .as_ref()
        .ok_or_else(|| Error::InvalidInput("--sealed requires --key-file FILE".into()))?;
    StoreKey::from_file(p)
}

#[cfg(not(feature = "seal"))]
fn seal_disabled_err() -> Error {
    Error::InvalidInput(
        "this excellentdb binary was compiled without the `seal` feature; rebuild with `--features seal`"
            .into(),
    )
}

fn cmd_r2_upload(args: &[String]) -> Result<()> {
    let mut src: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut prefix: Option<String> = None;
    let mut part_size: u64 = DEFAULT_PART_SIZE;
    let mut resume = true;
    let mut verify = true;
    let mut concurrency: usize = 4;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb r2-upload --src DIR --url URL [--token-env {DEFAULT_TOKEN_ENV}] [--prefix PREFIX] [--part-size 32M] [--no-resume] [--no-verify] [--concurrency 4]"
                );
                return Ok(());
            }
            "--src" => src = Some(PathBuf::from(next_arg(args, &mut i, "--src")?)),
            "--url" => url = Some(next_arg(args, &mut i, "--url")?),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--prefix" => prefix = Some(next_arg(args, &mut i, "--prefix")?),
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = parse_byte_size(&s)?;
            }
            "--no-resume" => resume = false,
            "--no-verify" => verify = false,
            "--concurrency" => {
                let s = next_arg(args, &mut i, "--concurrency")?;
                concurrency = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --concurrency: {s}")))?;
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown r2-upload flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let src = src.ok_or_else(|| Error::InvalidInput("--src required".into()))?;
    let url = url.ok_or_else(|| Error::InvalidInput("--url required".into()))?;
    let http = HttpBlob::from_env(&url, &token_env)?.with_part_size(part_size);
    let opts = HttpUploadOptions {
        prefix,
        part_size,
        resume,
        verify,
        concurrency,
    };
    let st = upload_dir_to_http_with_options(&src, &http, &opts)?;
    let mb_s = if st.secs > 0.0 {
        (st.bytes_uploaded as f64 / 1e6) / st.secs
    } else {
        0.0
    };
    let out = json!({
        "files": st.files,
        "parts_total": st.parts_total,
        "parts_uploaded": st.parts_uploaded,
        "parts_skipped": st.parts_skipped,
        "bytes": st.bytes,
        "bytes_uploaded": st.bytes_uploaded,
        "secs": st.secs,
        "mb_s": mb_s,
    });
    println!("{out}");
    Ok(())
}

fn cmd_seal_store(args: &[String]) -> Result<()> {
    #[cfg(not(feature = "seal"))]
    {
        let _ = args;
        return Err(seal_disabled_err());
    }
    #[cfg(feature = "seal")]
    {
        let mut src: Option<PathBuf> = None;
        let mut dst: Option<PathBuf> = None;
        let mut key_file: Option<PathBuf> = None;
        let mut block_size: usize = DEFAULT_SEAL_BLOCK_SIZE;
        let mut dict_block_size: Option<usize> = Some(DEFAULT_INDEX_SEAL_BLOCK_SIZE);
        let mut postings_block_size: Option<usize> = Some(DEFAULT_INDEX_SEAL_BLOCK_SIZE);
        let mut vectors_block_size: Option<usize> = None;
        let mut block_size_explicit = false;
        let mut part_size: u64 = DEFAULT_PART_SIZE;
        let mut store_id_hex: Option<String> = None;
        let mut prefix: Option<String> = None;
        let mut no_seal_meta = false;
        let mut force_sharded = false;
        let mut extra_sizes_path: Option<PathBuf> = None;
        let mut gen_key = false;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "-h" | "--help" => {
                    println!(
                        "usage: excellentdb seal-store --src DIR --dst DIR --key-file FILE [--block-size 64K] [--dict-block-size N] [--postings-block-size N] [--part-size 32M] [--store-id HEX] [--prefix P] [--no-seal-meta] [--sharded] [--extra-sizes-json FILE] [--gen-key]"
                    );
                    return Ok(());
                }
                "--src" => src = Some(PathBuf::from(next_arg(args, &mut i, "--src")?)),
                "--dst" => dst = Some(PathBuf::from(next_arg(args, &mut i, "--dst")?)),
                "--key-file" => {
                    key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?))
                }
                "--block-size" => {
                    let s = next_arg(args, &mut i, "--block-size")?;
                    block_size = parse_byte_size(&s)? as usize;
                    block_size_explicit = true;
                }
                "--dict-block-size" => {
                    let s = next_arg(args, &mut i, "--dict-block-size")?;
                    let v = parse_byte_size(&s)? as usize;
                    dict_block_size = if v == 0 { None } else { Some(v) };
                }
                "--postings-block-size" => {
                    let s = next_arg(args, &mut i, "--postings-block-size")?;
                    let v = parse_byte_size(&s)? as usize;
                    postings_block_size = if v == 0 { None } else { Some(v) };
                }
                "--vectors-block-size" => {
                    let s = next_arg(args, &mut i, "--vectors-block-size")?;
                    let v = parse_byte_size(&s)? as usize;
                    vectors_block_size = if v == 0 { None } else { Some(v) };
                }
                "--part-size" => {
                    let s = next_arg(args, &mut i, "--part-size")?;
                    part_size = parse_byte_size(&s)?;
                }
                "--store-id" => store_id_hex = Some(next_arg(args, &mut i, "--store-id")?),
                "--prefix" => prefix = Some(next_arg(args, &mut i, "--prefix")?),
                "--no-seal-meta" => no_seal_meta = true,
                "--sharded" => force_sharded = true,
                "--extra-sizes-json" => {
                    extra_sizes_path = Some(PathBuf::from(next_arg(
                        args,
                        &mut i,
                        "--extra-sizes-json",
                    )?))
                }
                "--gen-key" => gen_key = true,
                other => {
                    return Err(Error::InvalidInput(format!(
                        "unknown seal-store flag: {other}"
                    )));
                }
            }
            i += 1;
        }

        let src = src.ok_or_else(|| Error::InvalidInput("--src required".into()))?;
        let dst = dst.ok_or_else(|| Error::InvalidInput("--dst required".into()))?;
        let key_file = key_file.ok_or_else(|| Error::InvalidInput("--key-file required".into()))?;

        let key = if gen_key && !key_file.exists() {
            let k = StoreKey::generate()?;
            k.write_hex_file(&key_file)?;
            k
        } else {
            StoreKey::from_file(&key_file)?
        };

        let store_id = match store_id_hex {
            Some(ref h) => Some(parse_store_id_hex(h)?),
            None => None,
        };
        let mut object_block_sizes = BTreeMap::new();
        // If caller explicitly set --block-size (e.g. sweep) without explicit index overrides,
        // keep uniform block_size; otherwise default dict.bin/postings.bin to 16 KiB.
        if !block_size_explicit || dict_block_size != Some(DEFAULT_INDEX_SEAL_BLOCK_SIZE) {
            if let Some(bs) = dict_block_size {
                if bs != block_size {
                    object_block_sizes.insert("dict.bin".to_owned(), bs);
                }
            }
        }
        if !block_size_explicit || postings_block_size != Some(DEFAULT_INDEX_SEAL_BLOCK_SIZE) {
            if let Some(bs) = postings_block_size {
                if bs != block_size {
                    object_block_sizes.insert("postings.bin".to_owned(), bs);
                }
            }
        }
        if let Some(bs) = vectors_block_size {
            if bs != block_size {
                object_block_sizes.insert("vectors.bin".to_owned(), bs);
            }
        }
        if !block_size_explicit {
            if DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE != block_size {
                object_block_sizes.insert(
                    "g/slots.bin".to_owned(),
                    DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
                );
            }
            if DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE != block_size {
                object_block_sizes.insert(
                    "g/post.bin".to_owned(),
                    DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE,
                );
            }
            if DEFAULT_GLOBAL_IDS_SEAL_BLOCK_SIZE != block_size {
                object_block_sizes.insert(
                    "g/ids.bin".to_owned(),
                    DEFAULT_GLOBAL_IDS_SEAL_BLOCK_SIZE,
                );
            }
            if DEFAULT_GLOBAL_FWD_SEAL_BLOCK_SIZE != block_size {
                object_block_sizes.insert(
                    "g/fwd.bin".to_owned(),
                    DEFAULT_GLOBAL_FWD_SEAL_BLOCK_SIZE,
                );
            }
        }

        let opts = SealOptions {
            block_size,
            part_size,
            store_id,
            object_block_sizes,
        };

        let t0 = Instant::now();
        let st = if let Some(ref pfx) = prefix {
            let sid = store_id.ok_or_else(|| {
                Error::InvalidInput("--prefix requires --store-id HEX".into())
            })?;
            let _ = no_seal_meta;
            seal_shard_dir(&src, &dst, pfx, &key, sid, &opts)?
        } else if let Some(ref extra_path) = extra_sizes_path {
            let sid = store_id.ok_or_else(|| {
                Error::InvalidInput("--extra-sizes-json requires --store-id HEX".into())
            })?;
            let raw = fs::read(extra_path)?;
            let v: serde_json::Value = serde_json::from_slice(&raw)?;
            let mut extra = BTreeMap::new();
            if let Some(obj) = v.as_object() {
                for (k, val) in obj {
                    if let Some(sz) = val.as_u64() {
                        extra.insert(k.clone(), sz);
                    }
                }
            }
            let sharded = force_sharded || src.join("manifest.json").exists();
            seal_root_dir(&src, &dst, &key, sid, sharded, &extra, &opts)?
        } else {
            seal_store_dir(&src, &dst, &key, &opts)?
        };
        let secs = t0.elapsed().as_secs_f64();
        let out = json!({
            "files": st.files,
            "parts": st.parts,
            "blocks": st.blocks,
            "block_size": st.block_size,
            "part_size": st.part_size,
            "plain_bytes": st.plain_bytes,
            "sealed_bytes": st.sealed_bytes,
            "seal_meta_bytes": st.seal_meta_bytes,
            "overhead_bytes": st.overhead_bytes(),
            "overhead_pct": st.overhead_pct(),
            "store_id": st.store_id_hex,
            "key_id": st.key_id_hex,
            "sharded": st.sharded,
            "object_sizes": st.object_sizes,
            "secs": secs,
        });
        println!("{out}");
        Ok(())
    }
}

fn cmd_scan_boilerplate(args: &[String]) -> Result<()> {
    let mut input: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("usage: excellentdb scan-boilerplate --input FILE|- --out FILE");
                return Ok(());
            }
            "--input" => input = Some(next_arg(args, &mut i, "--input")?),
            "--out" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown scan-boilerplate flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| Error::InvalidInput("--input required".into()))?;
    let out_path = out_path.ok_or_else(|| Error::InvalidInput("--out required".into()))?;
    let t0 = Instant::now();
    let bp = if input == "-" {
        scan_boilerplate_reader(io::stdin())?
    } else {
        scan_boilerplate_jsonl(Path::new(&input))?
    };
    let bytes = bp.save(&out_path)?;
    let secs = t0.elapsed().as_secs_f64();
    let line = json!({
        "total_user_docs": bp.total_user_docs,
        "min_df": bp.min_df,
        "demoted_shingles": bp.len(),
        "bytes": bytes,
        "secs": secs,
    });
    println!("{line}");
    Ok(())
}

fn cmd_build_assoc(args: &[String]) -> Result<()> {
    let mut input: Option<PathBuf> = None;
    let mut bp_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut cfg = AssocBuildConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(PathBuf::from(next_arg(args, &mut i, "--input")?)),
            "--boilerplate" => {
                bp_path = Some(PathBuf::from(next_arg(args, &mut i, "--boilerplate")?))
            }
            "--out" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--method" => {
                let m = next_arg(args, &mut i, "--method")?;
                cfg.method = match m.as_str() {
                    "svd" => AssocMethod::TruncatedSvd,
                    "ri" => AssocMethod::RandomIndexing,
                    other => {
                        return Err(Error::InvalidInput(format!(
                            "invalid --method {other} (expected svd or ri)"
                        )))
                    }
                };
            }
            "--dim" => {
                cfg.dim = next_arg(args, &mut i, "--dim")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --dim".into()))?;
            }
            "--max-vocab" => {
                cfg.max_vocab = next_arg(args, &mut i, "--max-vocab")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --max-vocab".into()))?;
            }
            "--window" => {
                cfg.window = next_arg(args, &mut i, "--window")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --window".into()))?;
            }
            "--doc-cooc" => {
                cfg.doc_cooc_weight = next_arg(args, &mut i, "--doc-cooc")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --doc-cooc".into()))?;
            }
            "--shift-k" => {
                cfg.shift_k = next_arg(args, &mut i, "--shift-k")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --shift-k".into()))?;
            }
            "--min-df" => {
                cfg.min_df = next_arg(args, &mut i, "--min-df")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --min-df".into()))?;
            }
            "--max-df-pct" => {
                cfg.max_df_pct = next_arg(args, &mut i, "--max-df-pct")?
                    .parse()
                    .map_err(|_| Error::InvalidInput("invalid --max-df-pct".into()))?;
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown build-assoc flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| Error::InvalidInput("--input required".into()))?;
    let out_path = out_path.ok_or_else(|| Error::InvalidInput("--out required".into()))?;
    let bp = match bp_path {
        Some(ref p) => BoilerplateTable::load(p)?,
        None => BoilerplateTable::empty(),
    };
    let t0 = Instant::now();
    let model = build_assoc_from_jsonl(&input, &bp, cfg)?;
    let bytes = model.save(&out_path)?;
    let secs = t0.elapsed().as_secs_f64();
    let line = json!({
        "vocab": model.vocab.len(),
        "dim": model.dim,
        "total_docs": model.total_docs,
        "bytes": bytes,
        "secs": secs,
    });
    println!("{line}");
    Ok(())
}

fn cmd_ingest(args: &[String]) -> Result<()> {
    let mut input: Option<String> = None;
    let mut store: Option<PathBuf> = None;
    let mut shard_bytes: u64 = DEFAULT_SHARD_BYTES;
    let mut bloom_bytes: usize = DEFAULT_BLOOM_MAX_BYTES;
    let mut boilerplate_path: Option<PathBuf> = None;
    let mut assoc_path: Option<PathBuf> = None;
    let mut cards_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb ingest --input FILE|- --store DIR [--shard-bytes N] [--bloom-bytes N] [--boilerplate FILE] [--assoc FILE] [--cards FILE]"
                );
                return Ok(());
            }
            "--input" => input = Some(next_arg(args, &mut i, "--input")?),
            "--store" => store = Some(PathBuf::from(next_arg(args, &mut i, "--store")?)),
            "--shard-bytes" => {
                let s = next_arg(args, &mut i, "--shard-bytes")?;
                shard_bytes = parse_byte_size(&s)?;
            }
            "--bloom-bytes" => {
                let s = next_arg(args, &mut i, "--bloom-bytes")?;
                bloom_bytes = parse_byte_size(&s)? as usize;
            }
            "--boilerplate" => {
                boilerplate_path = Some(PathBuf::from(next_arg(args, &mut i, "--boilerplate")?));
            }
            "--assoc" => {
                assoc_path = Some(PathBuf::from(next_arg(args, &mut i, "--assoc")?));
            }
            "--cards" => {
                cards_path = Some(PathBuf::from(next_arg(args, &mut i, "--cards")?));
            }
            other => {
                return Err(Error::InvalidInput(format!("unknown ingest flag: {other}")));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| Error::InvalidInput("--input required".into()))?;
    let store = store.ok_or_else(|| Error::InvalidInput("--store required".into()))?;
    if input == "-" && boilerplate_path.is_none() {
        return Err(Error::InvalidInput(
            "excellentdb ingest --input - requires --boilerplate FILE (build a global table first with: excellentdb scan-boilerplate --input FILE|- --out boilerplate.bin)"
                .into(),
        ));
    }
    let boilerplate = match boilerplate_path {
        Some(ref p) => Some(Arc::new(BoilerplateTable::load(p)?)),
        None => None,
    };
    let assoc = match assoc_path {
        Some(ref p) => Some(Arc::new(AssocModel::load(p)?)),
        None => None,
    };
    let session_cards = match cards_path {
        Some(ref p) => Some(Arc::new(load_session_cards_jsonl(p)?)),
        None => None,
    };
    let ingest_opts = IngestOptions {
        boilerplate,
        assoc,
        session_cards,
        ..IngestOptions::default()
    };

    if shard_bytes == 0 {
        if input == "-" {
            return Err(Error::InvalidInput(
                "--input - (stdin) requires sharded mode (--shard-bytes > 0)".into(),
            ));
        }
        let res = ingest_jsonl(Path::new(&input), &store, &ingest_opts)?;
        let line = json!({
            "docs": res.docs,
            "shards": 1,
            "secs": res.secs,
            "store_bytes": res.store_bytes,
        });
        println!("{line}");
        return Ok(());
    }

    let opts = ShardOptions {
        ingest: ingest_opts,
        shard_bytes,
        bloom_max_bytes: bloom_bytes,
    };
    let res = if input == "-" {
        ingest_reader_sharded(io::stdin(), &store, &opts)?
    } else {
        ingest_jsonl_sharded(Path::new(&input), &store, &opts)?
    };
    let line = json!({
        "docs": res.docs,
        "shards": res.shards,
        "secs": res.secs,
        "store_bytes": res.store_bytes,
        "input_bytes": res.input_bytes,
    });
    println!("{line}");
    Ok(())
}

fn cmd_ingest_shard(args: &[String]) -> Result<()> {
    let mut input: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut shard_name: Option<String> = None;
    let mut sidecar: Option<PathBuf> = None;
    let mut bloom_bytes: usize = DEFAULT_BLOOM_MAX_BYTES;
    let mut boilerplate_path: Option<PathBuf> = None;
    let mut assoc_path: Option<PathBuf> = None;
    let mut cards_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb ingest-shard --input FILE|- --out DIR --shard-name NAME --sidecar FILE [--bloom-bytes 64K] [--boilerplate FILE] [--assoc FILE] [--cards FILE]"
                );
                return Ok(());
            }
            "--input" => input = Some(next_arg(args, &mut i, "--input")?),
            "--out" => out_dir = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--shard-name" => shard_name = Some(next_arg(args, &mut i, "--shard-name")?),
            "--sidecar" => sidecar = Some(PathBuf::from(next_arg(args, &mut i, "--sidecar")?)),
            "--bloom-bytes" => {
                let s = next_arg(args, &mut i, "--bloom-bytes")?;
                bloom_bytes = parse_byte_size(&s)? as usize;
            }
            "--boilerplate" => {
                boilerplate_path = Some(PathBuf::from(next_arg(args, &mut i, "--boilerplate")?));
            }
            "--assoc" => {
                assoc_path = Some(PathBuf::from(next_arg(args, &mut i, "--assoc")?));
            }
            "--cards" => {
                cards_path = Some(PathBuf::from(next_arg(args, &mut i, "--cards")?));
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown ingest-shard flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| Error::InvalidInput("--input required".into()))?;
    let out_dir = out_dir.ok_or_else(|| Error::InvalidInput("--out required".into()))?;
    let shard_name = shard_name.ok_or_else(|| Error::InvalidInput("--shard-name required".into()))?;
    let sidecar = sidecar.ok_or_else(|| Error::InvalidInput("--sidecar required".into()))?;
    let bp_path = boilerplate_path.ok_or_else(|| {
        Error::InvalidInput(
            "excellentdb ingest-shard requires --boilerplate FILE (build a global table first with: excellentdb scan-boilerplate --input FILE|- --out boilerplate.bin)"
                .into(),
        )
    })?;
    let boilerplate = Some(Arc::new(BoilerplateTable::load(&bp_path)?));
    let assoc = match assoc_path {
        Some(ref p) => Some(Arc::new(AssocModel::load(p)?)),
        None => None,
    };
    let session_cards = match cards_path {
        Some(ref p) => Some(Arc::new(load_session_cards_jsonl(p)?)),
        None => None,
    };

    let opts = ShardOptions {
        ingest: IngestOptions {
            boilerplate,
            assoc,
            session_cards,
            ..IngestOptions::default()
        },
        shard_bytes: DEFAULT_SHARD_BYTES,
        bloom_max_bytes: bloom_bytes,
    };
    let st = if input == "-" {
        ingest_reader_single_shard(io::stdin(), &out_dir, shard_name, &sidecar, &opts)?
    } else {
        let f = File::open(&input)?;
        ingest_reader_single_shard(f, &out_dir, shard_name, &sidecar, &opts)?
    };
    let line = json!({
        "shard_name": st.entry.name,
        "docs": st.entry.docs,
        "total_weighted_dl": st.entry.total_weighted_dl,
        "avg_weighted_doc_len": st.entry.avg_weighted_doc_len,
        "store_bytes": st.entry.store_bytes,
        "input_bytes": st.entry.input_bytes,
        "dict_blocks": st.entry.dict_blocks,
        "unique_terms": st.entry.unique_terms,
        "bloom_bytes": st.entry.bloom_bytes,
        "sidecar_bytes": st.sidecar_bytes,
        "secs": st.secs,
    });
    println!("{line}");
    Ok(())
}

fn cmd_finalize_sharded(args: &[String]) -> Result<()> {
    let mut sidecar_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut shard_bytes: u64 = DEFAULT_SHARD_BYTES;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb finalize-sharded --sidecar-dir DIR --out DIR [--shard-bytes 1G]"
                );
                return Ok(());
            }
            "--sidecar-dir" => {
                sidecar_dir = Some(PathBuf::from(next_arg(args, &mut i, "--sidecar-dir")?))
            }
            "--out" => out_dir = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--shard-bytes" => {
                let s = next_arg(args, &mut i, "--shard-bytes")?;
                shard_bytes = parse_byte_size(&s)?;
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown finalize-sharded flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let sidecar_dir =
        sidecar_dir.ok_or_else(|| Error::InvalidInput("--sidecar-dir required".into()))?;
    let out_dir = out_dir.ok_or_else(|| Error::InvalidInput("--out required".into()))?;

    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&sidecar_dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file() {
            let fname = entry.file_name();
            if !fname.to_string_lossy().starts_with('.') {
                paths.push(p);
            }
        }
    }
    paths.sort();

    let st = finalize_sharded_from_sidecars(&paths, &out_dir, shard_bytes)?;
    let line = json!({
        "docs": st.docs,
        "shards": st.shards,
        "store_bytes": st.store_bytes,
        "input_bytes": st.input_bytes,
        "secs": st.secs,
    });
    println!("{line}");
    Ok(())
}

fn cmd_repack_vectors(args: &[String]) -> Result<()> {
    let mut src_vec: Option<PathBuf> = None;
    let mut dst_vec: Option<PathBuf> = None;
    let mut block_docs: u32 = excellentdb::DEFAULT_VEC_BLOCK_DOCS;
    let mut as_v11 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb repack-vectors --src-vec PATH --dst-vec PATH [--block-docs 32] [--v11]"
                );
                return Ok(());
            }
            "--src-vec" => src_vec = Some(PathBuf::from(next_arg(args, &mut i, "--src-vec")?)),
            "--dst-vec" => dst_vec = Some(PathBuf::from(next_arg(args, &mut i, "--dst-vec")?)),
            "--block-docs" => {
                let s = next_arg(args, &mut i, "--block-docs")?;
                block_docs = s
                    .parse::<u32>()
                    .map_err(|e| Error::InvalidInput(format!("invalid --block-docs: {e}")))?;
                if block_docs == 0 {
                    return Err(Error::InvalidInput("--block-docs must be >= 1".into()));
                }
            }
            "--v11" => as_v11 = true,
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown repack-vectors flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let src_vec = src_vec.ok_or_else(|| Error::InvalidInput("--src-vec required".into()))?;
    let dst_vec = dst_vec.ok_or_else(|| Error::InvalidInput("--dst-vec required".into()))?;

    let src_bytes = fs::read(&src_vec)?;
    let src_version = excellentdb::decode_vectors_version(&src_bytes)?;
    let decoded = excellentdb::decode_vectors(&src_bytes)?;
    let out_bytes = if as_v11 {
        excellentdb::encode_vectors_v11(
            decoded.num_vecs,
            decoded.dim,
            &decoded.trigram_idf,
            &decoded.vec_doc_ids,
            &decoded.scales,
            &decoded.vectors_i4,
        )?
    } else {
        excellentdb::encode_vectors_blocked(
            decoded.num_vecs,
            decoded.dim,
            &decoded.trigram_idf,
            &decoded.vec_doc_ids,
            &decoded.scales,
            &decoded.vectors_i4,
            block_docs,
        )?
    };
    let check = excellentdb::decode_vectors(&out_bytes)?;
    if check.num_vecs != decoded.num_vecs
        || check.dim != decoded.dim
        || check.trigram_idf != decoded.trigram_idf
        || check.vec_doc_ids != decoded.vec_doc_ids
        || check.scales != decoded.scales
        || check.vectors_i4 != decoded.vectors_i4
    {
        return Err(Error::Format(
            "repack-vectors bit-exact verification failed".into(),
        ));
    }
    let dst_version = excellentdb::decode_vectors_version(&out_bytes)?;
    if let Some(parent) = dst_vec.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(&dst_vec, &out_bytes)?;
    let out = json!({
        "src_version": src_version,
        "dst_version": dst_version,
        "src_bytes": src_bytes.len(),
        "dst_bytes": out_bytes.len(),
        "num_vecs": decoded.num_vecs,
        "block_docs": if as_v11 { serde_json::Value::Null } else { json!(block_docs) },
    });
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

fn cmd_build_global(args: &[String]) -> Result<()> {
    let mut src: Option<PathBuf> = None;
    let mut src_url: Option<String> = None;
    let mut dst: Option<PathBuf> = None;
    let mut dst_url: Option<String> = None;
    let mut key_file: Option<PathBuf> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut prefix_blocks: u32 = DEFAULT_GLOBAL_PREFIX_BLOCKS;
    let mut load_factor_pct: u32 = excellentdb::DEFAULT_GLOBAL_LOAD_FACTOR_PCT;
    let mut part_size: Option<u64> = None;
    let mut src_part_size: u64 = DEFAULT_PART_SIZE;
    let mut store_id_hex: Option<String> = None;
    let mut max_local_gib: f64 = DEFAULT_MAX_LOCAL_GIB;
    let mut concurrency: usize = MAX_GLOBAL_BUILD_CONCURRENCY;
    let mut resume = true;
    let mut verify_uploads = true;
    let mut slots_shard_threshold_bytes: u64 = DEFAULT_SLOTS_SHARD_THRESHOLD_BYTES;
    let mut slots_shard_target_bytes: u64 = DEFAULT_SLOTS_SHARD_TARGET_BYTES;
    let mut simulate_remote_dst = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb build-global (--src DIR | --src-url URL) (--dst DIR | --dst-url URL) [--key-file FILE] [--token-env {DEFAULT_TOKEN_ENV}] [--max-local-gib 3] [--part-size 32M] [--src-part-size 32M] [--concurrency 8] [--no-resume] [--no-verify] [--prefix-blocks 64] [--load-factor 90] [--slots-shard-gib 2.5] [--slots-shard-target-mib 256] [--store-id HEX]"
                );
                return Ok(());
            }
            "--src" => src = Some(PathBuf::from(next_arg(args, &mut i, "--src")?)),
            "--src-url" => src_url = Some(next_arg(args, &mut i, "--src-url")?),
            "--dst" => dst = Some(PathBuf::from(next_arg(args, &mut i, "--dst")?)),
            "--dst-url" => dst_url = Some(next_arg(args, &mut i, "--dst-url")?),
            "--key-file" => key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?)),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--prefix-blocks" => {
                let s = next_arg(args, &mut i, "--prefix-blocks")?;
                prefix_blocks = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --prefix-blocks: {s}")))?;
            }
            "--load-factor" => {
                let s = next_arg(args, &mut i, "--load-factor")?;
                load_factor_pct = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --load-factor: {s}")))?;
            }
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = Some(parse_byte_size(&s)?);
            }
            "--src-part-size" => {
                let s = next_arg(args, &mut i, "--src-part-size")?;
                src_part_size = parse_byte_size(&s)?;
            }
            "--store-id" => store_id_hex = Some(next_arg(args, &mut i, "--store-id")?),
            "--max-local-gib" => {
                let s = next_arg(args, &mut i, "--max-local-gib")?;
                max_local_gib = s
                    .parse::<f64>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --max-local-gib: {s}")))?;
                if !max_local_gib.is_finite() || max_local_gib <= 0.0 {
                    return Err(Error::InvalidInput(
                        "--max-local-gib must be a positive number".into(),
                    ));
                }
            }
            "--concurrency" => {
                let s = next_arg(args, &mut i, "--concurrency")?;
                concurrency = s
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --concurrency: {s}")))?;
                if concurrency == 0 {
                    return Err(Error::InvalidInput("--concurrency must be >= 1".into()));
                }
                concurrency = concurrency.min(MAX_GLOBAL_BUILD_CONCURRENCY);
            }
            "--no-resume" => resume = false,
            "--no-verify" => verify_uploads = false,
            "--slots-shard-gib" => {
                let s = next_arg(args, &mut i, "--slots-shard-gib")?;
                let gib: f64 = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --slots-shard-gib: {s}")))?;
                if !gib.is_finite() || gib <= 0.0 {
                    return Err(Error::InvalidInput(
                        "--slots-shard-gib must be positive".into(),
                    ));
                }
                slots_shard_threshold_bytes = (gib * 1024.0 * 1024.0 * 1024.0) as u64;
            }
            "--slots-shard-target-mib" => {
                let s = next_arg(args, &mut i, "--slots-shard-target-mib")?;
                let mib: f64 = s.parse().map_err(|_| {
                    Error::InvalidInput(format!("invalid --slots-shard-target-mib: {s}"))
                })?;
                if !mib.is_finite() || mib <= 0.0 {
                    return Err(Error::InvalidInput(
                        "--slots-shard-target-mib must be positive".into(),
                    ));
                }
                slots_shard_target_bytes = (mib * 1024.0 * 1024.0) as u64;
            }
            "--simulate-remote-dst" => simulate_remote_dst = true,
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown build-global flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let max_local_bytes = (max_local_gib * 1024.0 * 1024.0 * 1024.0).floor() as u64;
    if max_local_bytes == 0 {
        return Err(Error::InvalidInput("--max-local-gib too small".into()));
    }

    #[cfg(feature = "seal")]
    let store_id = match store_id_hex {
        Some(ref h) => Some(parse_store_id_hex(h)?),
        None => None,
    };
    #[cfg(not(feature = "seal"))]
    let store_id: Option<[u8; 16]> = {
        if store_id_hex.is_some() {
            return Err(Error::InvalidInput(
                "--store-id requires building with `seal` feature".into(),
            ));
        }
        None
    };

    let opts = GlobalBuildOptions {
        prefix_blocks,
        load_factor_pct,
        part_size,
        store_id,
        max_local_bytes,
        slots_shard_threshold_bytes,
        slots_shard_target_bytes,
        max_concurrency: concurrency,
        resume,
        verify_uploads,
        stage_dir: None,
        ..GlobalBuildOptions::default()
    };

    enum BuildSrc {
        Local(PathBuf),
        Url(String),
    }
    let build_src = match (src, src_url) {
        (Some(d), None) => BuildSrc::Local(d),
        (None, Some(u)) => BuildSrc::Url(u),
        (Some(_), Some(_)) => {
            return Err(Error::InvalidInput(
                "specify either --src DIR or --src-url URL, not both".into(),
            ));
        }
        (None, None) => {
            return Err(Error::InvalidInput(
                "--src DIR or --src-url URL required".into(),
            ));
        }
    };

    enum BuildDst {
        Local(LocalDirSink),
        Url(HttpBlobSink),
    }
    let build_dst = match (dst, dst_url) {
        (Some(d), None) => {
            let sink = if simulate_remote_dst {
                LocalDirSink::simulated_remote(d)
            } else {
                LocalDirSink::new(d)
            };
            BuildDst::Local(sink)
        }
        (None, Some(u)) => {
            let http = HttpBlob::from_env(&u, &token_env)?
                .with_part_size(part_size.unwrap_or(DEFAULT_PART_SIZE))
                .with_max_concurrency(concurrency);
            BuildDst::Url(HttpBlobSink::new(Arc::new(http), verify_uploads))
        }
        (Some(_), Some(_)) => {
            return Err(Error::InvalidInput(
                "specify either --dst DIR or --dst-url URL, not both".into(),
            ));
        }
        (None, None) => {
            return Err(Error::InvalidInput(
                "--dst DIR or --dst-url URL required".into(),
            ));
        }
    };

    fn run_with_sink<S: BlobSink>(
        build_src: BuildSrc,
        sink: &S,
        key_file: Option<&Path>,
        token_env: &str,
        src_part_size: u64,
        concurrency: usize,
        opts: &GlobalBuildOptions,
    ) -> Result<excellentdb::GlobalBuildStats> {
        #[cfg(feature = "seal")]
        let key_opt = match key_file {
            Some(p) => Some(StoreKey::from_file(p)?),
            None => None,
        };
        #[cfg(not(feature = "seal"))]
        {
            if key_file.is_some() {
                return Err(seal_disabled_err());
            }
        }

        match build_src {
            BuildSrc::Local(src_dir) => {
                #[cfg(feature = "seal")]
                let src_is_sealed = src_dir.join(SEAL_META_FILE).exists();
                #[cfg(not(feature = "seal"))]
                let src_is_sealed = false;

                if src_is_sealed {
                    #[cfg(feature = "seal")]
                    {
                        let key = key_opt.as_ref().ok_or_else(|| {
                            Error::InvalidInput(
                                "source store is sealed (seal.json present); pass --key-file".into(),
                            )
                        })?;
                        let sb = SealedBlob::open(LocalBlob::open(&src_dir), key.clone())?
                            .with_coalesce_gap(0);
                        let src_meta = Some(sb.meta()?.clone());
                        build_global_index_streaming(Arc::new(sb), src_meta, sink, Some(key), opts)
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        Err(seal_disabled_err())
                    }
                } else {
                    #[cfg(feature = "seal")]
                    {
                        build_global_index_streaming(
                            Arc::new(LocalBlob::open(&src_dir)),
                            None,
                            sink,
                            key_opt.as_ref(),
                            opts,
                        )
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        build_global_index_streaming(
                            Arc::new(LocalBlob::open(&src_dir)),
                            None,
                            sink,
                            None,
                            opts,
                        )
                    }
                }
            }
            BuildSrc::Url(url) => {
                let http = HttpBlob::from_env(&url, token_env)?
                    .with_part_size(src_part_size)
                    .with_max_concurrency(concurrency);
                #[cfg(feature = "seal")]
                let src_is_sealed = http.head_object_len(SEAL_META_FILE)?.is_some();
                #[cfg(not(feature = "seal"))]
                let src_is_sealed = false;

                if src_is_sealed {
                    #[cfg(feature = "seal")]
                    {
                        let key = key_opt.as_ref().ok_or_else(|| {
                            Error::InvalidInput(
                                "remote source store is sealed (seal.json present); pass --key-file"
                                    .into(),
                            )
                        })?;
                        let sb = SealedBlob::open(http, key.clone())?.with_coalesce_gap(0);
                        let src_meta = Some(sb.meta()?.clone());
                        build_global_index_streaming(Arc::new(sb), src_meta, sink, Some(key), opts)
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        Err(seal_disabled_err())
                    }
                } else {
                    #[cfg(feature = "seal")]
                    {
                        build_global_index_streaming(
                            Arc::new(http),
                            None,
                            sink,
                            key_opt.as_ref(),
                            opts,
                        )
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        build_global_index_streaming(Arc::new(http), None, sink, None, opts)
                    }
                }
            }
        }
    }

    let st = match &build_dst {
        BuildDst::Local(s) => run_with_sink(
            build_src,
            s,
            key_file.as_deref(),
            &token_env,
            src_part_size,
            concurrency,
            &opts,
        )?,
        BuildDst::Url(s) => run_with_sink(
            build_src,
            s,
            key_file.as_deref(),
            &token_env,
            src_part_size,
            concurrency,
            &opts,
        )?,
    };

    let peak_disk_mib = st.peak_local_disk_bytes as f64 / (1024.0 * 1024.0);
    let peak_rss_mib = st.peak_rss_bytes as f64 / (1024.0 * 1024.0);
    let dl_mib = st.bytes_downloaded as f64 / (1024.0 * 1024.0);
    let ul_mib = st.bytes_uploaded as f64 / (1024.0 * 1024.0);
    let slots_mode = if st.slot_shards > 1 {
        format!(
            "sharded ({} files g/slots.0000..{:04}.bin)",
            st.slot_shards,
            st.slot_shards - 1
        )
    } else {
        "single (g/slots.bin)".to_owned()
    };
    eprintln!(
        "build-global done in {:.2}s | docs={} shards={} terms={} slots={} | peak_local_disk={:.2} MiB | peak_rss={:.2} MiB | downloaded={:.2} MiB | uploaded={:.2} MiB | parts={}/{} skipped={}",
        st.secs,
        st.docs,
        st.shards,
        st.unique_terms,
        slots_mode,
        peak_disk_mib,
        peak_rss_mib,
        dl_mib,
        ul_mib,
        st.parts_uploaded,
        st.parts_total,
        st.parts_skipped,
    );

    let out = json!({
        "docs": st.docs,
        "shards": st.shards,
        "unique_terms": st.unique_terms,
        "num_slots": st.num_slots,
        "slot_shards": st.slot_shards,
        "slots_sharded": st.slot_shards > 1,
        "slots_per_shard": st.slots_per_shard,
        "probe_window": st.probe_window,
        "prefix_blocks": st.prefix_blocks,
        "load_factor": st.load_factor,
        "impact_max_s": st.impact_max_s,
        "store_id": st.store_id_hex,
        "slots_bytes": st.slots_bytes,
        "post_bytes": st.post_bytes,
        "ids_bytes": st.ids_bytes,
        "total_global_bytes": st.total_global_bytes,
        "manifest_bytes": st.manifest_bytes,
        "peak_disk_written_bytes": st.peak_disk_written_bytes,
        "peak_local_disk_bytes": st.peak_local_disk_bytes,
        "peak_local_disk_mib": peak_disk_mib,
        "peak_rss_bytes": st.peak_rss_bytes,
        "peak_rss_mib": peak_rss_mib,
        "bytes_downloaded": st.bytes_downloaded,
        "bytes_uploaded": st.bytes_uploaded,
        "parts_total": st.parts_total,
        "parts_uploaded": st.parts_uploaded,
        "parts_skipped": st.parts_skipped,
        "sealed": st.sealed,
        "sealed_bytes": st.sealed_bytes,
        "secs": st.secs,
    });
    println!("{out}");
    Ok(())
}

fn cmd_build_global_vec(args: &[String]) -> Result<()> {
    let mut src: Option<PathBuf> = None;
    let mut src_url: Option<String> = None;
    let mut dst: Option<PathBuf> = None;
    let mut dst_url: Option<String> = None;
    let mut key_file: Option<PathBuf> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut part_size: Option<u64> = None;
    let mut src_part_size: u64 = DEFAULT_PART_SIZE;
    let mut store_id_hex: Option<String> = None;
    let mut max_local_gib: f64 = DEFAULT_MAX_LOCAL_GIB;
    let mut concurrency: usize = MAX_GLOBAL_BUILD_CONCURRENCY;
    let mut resume = true;
    let mut verify_uploads = true;
    let mut num_clusters: Option<usize> = None;
    let mut default_nprobe: Option<usize> = None;
    let mut proj_dim: Option<usize> = None;
    let mut pool_docs = true;
    let mut kmeans_iters: usize = 8;
    let mut seal_block_size: usize = DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE;
    let mut simulate_remote_dst = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb build-global-vec (--src DIR | --src-url URL) (--dst DIR | --dst-url URL) [--key-file FILE] [--token-env {DEFAULT_TOKEN_ENV}] [--max-local-gib 3] [--part-size 32M] [--src-part-size 32M] [--concurrency 8] [--clusters K] [--nprobe P] [--proj-dim {DEFAULT_GLOBAL_VEC_HASH_PROJ_DIM}] [--per-chunk] [--kmeans-iters 8] [--seal-block-size {DEFAULT_GLOBAL_VEC_SEAL_BLOCK_SIZE}] [--no-resume] [--no-verify] [--store-id HEX]"
                );
                return Ok(());
            }
            "--src" => src = Some(PathBuf::from(next_arg(args, &mut i, "--src")?)),
            "--src-url" => src_url = Some(next_arg(args, &mut i, "--src-url")?),
            "--dst" => dst = Some(PathBuf::from(next_arg(args, &mut i, "--dst")?)),
            "--dst-url" => dst_url = Some(next_arg(args, &mut i, "--dst-url")?),
            "--key-file" => key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?)),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = Some(parse_byte_size(&s)?);
            }
            "--src-part-size" => {
                let s = next_arg(args, &mut i, "--src-part-size")?;
                src_part_size = parse_byte_size(&s)?;
            }
            "--store-id" => store_id_hex = Some(next_arg(args, &mut i, "--store-id")?),
            "--max-local-gib" => {
                let s = next_arg(args, &mut i, "--max-local-gib")?;
                max_local_gib = s
                    .parse::<f64>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --max-local-gib: {s}")))?;
                if !max_local_gib.is_finite() || max_local_gib <= 0.0 {
                    return Err(Error::InvalidInput(
                        "--max-local-gib must be a positive number".into(),
                    ));
                }
            }
            "--concurrency" => {
                let s = next_arg(args, &mut i, "--concurrency")?;
                concurrency = s
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --concurrency: {s}")))?;
                if concurrency == 0 {
                    return Err(Error::InvalidInput("--concurrency must be >= 1".into()));
                }
                concurrency = concurrency.min(MAX_GLOBAL_BUILD_CONCURRENCY);
            }
            "--clusters" => {
                let s = next_arg(args, &mut i, "--clusters")?;
                let k = s
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --clusters: {s}")))?;
                if k == 0 {
                    return Err(Error::InvalidInput("--clusters must be >= 1".into()));
                }
                num_clusters = Some(k);
            }
            "--nprobe" => {
                let s = next_arg(args, &mut i, "--nprobe")?;
                let p = s
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --nprobe: {s}")))?;
                if p == 0 {
                    return Err(Error::InvalidInput("--nprobe must be >= 1".into()));
                }
                default_nprobe = Some(p);
            }
            "--proj-dim" => {
                let s = next_arg(args, &mut i, "--proj-dim")?;
                proj_dim = Some(
                    s.parse::<usize>()
                        .map_err(|_| Error::InvalidInput(format!("invalid --proj-dim: {s}")))?,
                );
            }
            "--per-chunk" => pool_docs = false,
            "--kmeans-iters" => {
                let s = next_arg(args, &mut i, "--kmeans-iters")?;
                kmeans_iters = s
                    .parse::<usize>()
                    .map_err(|_| Error::InvalidInput(format!("invalid --kmeans-iters: {s}")))?;
            }
            "--seal-block-size" => {
                let s = next_arg(args, &mut i, "--seal-block-size")?;
                seal_block_size = parse_byte_size(&s)? as usize;
            }
            "--no-resume" => resume = false,
            "--no-verify" => verify_uploads = false,
            "--simulate-remote-dst" => simulate_remote_dst = true,
            other => {
                return Err(Error::InvalidInput(format!(
                    "unknown build-global-vec flag: {other}"
                )));
            }
        }
        i += 1;
    }

    let max_local_bytes = (max_local_gib * 1024.0 * 1024.0 * 1024.0).floor() as u64;
    if max_local_bytes == 0 {
        return Err(Error::InvalidInput("--max-local-gib too small".into()));
    }

    #[cfg(feature = "seal")]
    let store_id = match store_id_hex {
        Some(ref h) => Some(parse_store_id_hex(h)?),
        None => None,
    };
    #[cfg(not(feature = "seal"))]
    let store_id: Option<[u8; 16]> = {
        if store_id_hex.is_some() {
            return Err(Error::InvalidInput(
                "--store-id requires building with `seal` feature".into(),
            ));
        }
        None
    };

    let opts = GlobalVecBuildOptions {
        num_clusters,
        default_nprobe,
        kmeans_iters,
        proj_dim,
        pool_docs,
        part_size,
        seal_block_size,
        max_local_bytes,
        max_concurrency: concurrency,
        resume,
        store_id,
        ..GlobalVecBuildOptions::default()
    };

    enum BuildSrc {
        Local(PathBuf),
        Url(String),
    }
    let build_src = match (src, src_url) {
        (Some(d), None) => BuildSrc::Local(d),
        (None, Some(u)) => BuildSrc::Url(u),
        (Some(_), Some(_)) => {
            return Err(Error::InvalidInput(
                "specify either --src DIR or --src-url URL, not both".into(),
            ));
        }
        (None, None) => {
            return Err(Error::InvalidInput(
                "--src DIR or --src-url URL required".into(),
            ));
        }
    };

    enum BuildDst {
        Local(LocalDirSink),
        Url(HttpBlobSink),
    }
    let build_dst = match (dst, dst_url) {
        (Some(d), None) => {
            let sink = if simulate_remote_dst {
                LocalDirSink::simulated_remote(d)
            } else {
                LocalDirSink::new(d)
            };
            BuildDst::Local(sink)
        }
        (None, Some(u)) => {
            let http = HttpBlob::from_env(&u, &token_env)?
                .with_part_size(part_size.unwrap_or(DEFAULT_PART_SIZE))
                .with_max_concurrency(concurrency);
            BuildDst::Url(HttpBlobSink::new(Arc::new(http), verify_uploads))
        }
        (Some(_), Some(_)) => {
            return Err(Error::InvalidInput(
                "specify either --dst DIR or --dst-url URL, not both".into(),
            ));
        }
        (None, None) => {
            return Err(Error::InvalidInput(
                "--dst DIR or --dst-url URL required".into(),
            ));
        }
    };

    fn run_with_sink<S: BlobSink>(
        build_src: BuildSrc,
        sink: &S,
        key_file: Option<&Path>,
        token_env: &str,
        src_part_size: u64,
        concurrency: usize,
        opts: &GlobalVecBuildOptions,
    ) -> Result<excellentdb::GlobalVecBuildStats> {
        #[cfg(feature = "seal")]
        let key_opt = match key_file {
            Some(p) => Some(StoreKey::from_file(p)?),
            None => None,
        };
        #[cfg(not(feature = "seal"))]
        {
            if key_file.is_some() {
                return Err(seal_disabled_err());
            }
        }

        match build_src {
            BuildSrc::Local(src_dir) => {
                #[cfg(feature = "seal")]
                let src_is_sealed = src_dir.join(SEAL_META_FILE).exists();
                #[cfg(not(feature = "seal"))]
                let src_is_sealed = false;

                if src_is_sealed {
                    #[cfg(feature = "seal")]
                    {
                        let key = key_opt.as_ref().ok_or_else(|| {
                            Error::InvalidInput(
                                "source store is sealed (seal.json present); pass --key-file".into(),
                            )
                        })?;
                        let sb = SealedBlob::open(LocalBlob::open(&src_dir), key.clone())?
                            .with_coalesce_gap(0);
                        let src_meta = Some(sb.meta()?.clone());
                        build_global_vec_streaming(Arc::new(sb), src_meta, sink, Some(key), opts)
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        Err(seal_disabled_err())
                    }
                } else {
                    #[cfg(feature = "seal")]
                    {
                        build_global_vec_streaming(
                            Arc::new(LocalBlob::open(&src_dir)),
                            None,
                            sink,
                            key_opt.as_ref(),
                            opts,
                        )
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        build_global_vec_streaming(
                            Arc::new(LocalBlob::open(&src_dir)),
                            None,
                            sink,
                            None,
                            opts,
                        )
                    }
                }
            }
            BuildSrc::Url(url) => {
                let http = HttpBlob::from_env(&url, token_env)?
                    .with_part_size(src_part_size)
                    .with_max_concurrency(concurrency);
                #[cfg(feature = "seal")]
                let src_is_sealed = http.head_object_len(SEAL_META_FILE)?.is_some();
                #[cfg(not(feature = "seal"))]
                let src_is_sealed = false;

                if src_is_sealed {
                    #[cfg(feature = "seal")]
                    {
                        let key = key_opt.as_ref().ok_or_else(|| {
                            Error::InvalidInput(
                                "remote source store is sealed (seal.json present); pass --key-file"
                                    .into(),
                            )
                        })?;
                        let sb = SealedBlob::open(http, key.clone())?.with_coalesce_gap(0);
                        let src_meta = Some(sb.meta()?.clone());
                        build_global_vec_streaming(Arc::new(sb), src_meta, sink, Some(key), opts)
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        Err(seal_disabled_err())
                    }
                } else {
                    #[cfg(feature = "seal")]
                    {
                        build_global_vec_streaming(
                            Arc::new(http),
                            None,
                            sink,
                            key_opt.as_ref(),
                            opts,
                        )
                    }
                    #[cfg(not(feature = "seal"))]
                    {
                        build_global_vec_streaming(Arc::new(http), None, sink, None, opts)
                    }
                }
            }
        }
    }

    let st = match &build_dst {
        BuildDst::Local(s) => run_with_sink(
            build_src,
            s,
            key_file.as_deref(),
            &token_env,
            src_part_size,
            concurrency,
            &opts,
        )?,
        BuildDst::Url(s) => run_with_sink(
            build_src,
            s,
            key_file.as_deref(),
            &token_env,
            src_part_size,
            concurrency,
            &opts,
        )?,
    };

    let size_mib = st.plain_bytes as f64 / (1024.0 * 1024.0);
    let b_per_vec = if st.num_vecs > 0 {
        st.plain_bytes as f64 / (st.num_vecs as f64)
    } else {
        0.0
    };
    eprintln!(
        "build-global-vec done in {:.2}s | docs={} vecs={} shards={} dim={} (src={}) K={} nprobe={} | size={:.2} MiB ({:.1} B/vec) | peak_disk={:.2} MiB | peak_rss={:.2} MiB",
        st.secs,
        st.docs,
        st.num_vecs,
        st.shards,
        st.dim,
        st.src_dim,
        st.num_clusters,
        st.default_nprobe,
        size_mib,
        b_per_vec,
        st.peak_local_disk_bytes as f64 / (1024.0 * 1024.0),
        st.peak_rss_bytes as f64 / (1024.0 * 1024.0),
    );
    let out = json!({
        "docs": st.docs,
        "shards": st.shards,
        "num_vecs": st.num_vecs,
        "src_dim": st.src_dim,
        "dim": st.dim,
        "padded_dim": st.padded_dim,
        "num_clusters": st.num_clusters,
        "default_nprobe": st.default_nprobe,
        "header_bytes": st.header_bytes,
        "dir_bytes": st.dir_bytes,
        "plain_bytes": st.plain_bytes,
        "bytes_per_vec": b_per_vec,
        "sealed": st.sealed,
        "sealed_bytes": st.sealed_bytes,
        "store_id": st.store_id_hex,
        "bytes_downloaded": st.bytes_downloaded,
        "bytes_uploaded": st.bytes_uploaded,
        "parts_total": st.parts_total,
        "parts_uploaded": st.parts_uploaded,
        "parts_skipped": st.parts_skipped,
        "peak_local_disk_bytes": st.peak_local_disk_bytes,
        "peak_rss_bytes": st.peak_rss_bytes,
        "secs": st.secs,
    });
    println!("{out}");
    Ok(())
}

fn target_cache_key(target: &StoreTarget, sealed: bool) -> String {
    match target {
        StoreTarget::Local(dir) => local_target_cache_key(dir, sealed),
        StoreTarget::Http { url, .. } => {
            let pre = env::var("EXCELLENTDB_R2_PREFIX").unwrap_or_default();
            format!("http:{url}:prefix={pre}:sealed={sealed}")
        }
    }
}

fn run_global_search_with_blob<B: Blob>(
    blob: B,
    q: &str,
    k: usize,
    cold: bool,
    fetch_text: bool,
) -> Result<(Vec<GlobalHit>, BlobStats, GlobalQueryDiag, Vec<Option<String>>)> {
    if cold {
        let (hits, stats, diag) = cold_search_global(&blob, q, k)?;
        let texts = if fetch_text {
            fetch_global_hit_texts(&blob, &hits)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None; hits.len()]
        };
        Ok((hits, stats, diag, texts))
    } else {
        let gstore = GlobalStore::open_blob(blob)?;
        let hits = gstore.search_kw(q, k)?;
        let stats = gstore.blob().stats();
        let texts = if fetch_text {
            hits.iter()
                .map(|h| gstore.fetch_text(h).map(Some))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![None; hits.len()]
        };
        Ok((hits, stats, GlobalQueryDiag::default(), texts))
    }
}

fn cmd_search(args: &[String]) -> Result<()> {
    let mut store_dir: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut part_size: u64 = DEFAULT_PART_SIZE;
    #[cfg(feature = "seal")]
    let mut coalesce_gap: usize = DEFAULT_COALESCE_GAP_BYTES;
    #[cfg(not(feature = "seal"))]
    let mut coalesce_gap: usize = 0;
    let mut coalesce_gap_explicit = false;
    let mut routing_cache: Option<PathBuf> = None;
    let mut global_cache: Option<PathBuf> = None;
    let mut use_global = false;
    let mut fetch_text = false;
    let mut q: Option<String> = None;
    let mut multi_queries: Vec<String> = Vec::new();
    let mut multi_query_file: Option<PathBuf> = None;
    let mut fusion_str = String::from("calibrated");
    let mut rrf_k: f32 = 20.0;
    let mut multi_weights: Vec<f32> = Vec::new();
    let mut needle_gate = true;
    let mut use_dense_ivf = false;
    let mut dense_qvec_path: Option<PathBuf> = None;
    let mut dense_fusion_str = String::from("margin-rrf");
    let mut dense_weight: f32 = 0.50;
    let mut dense_rrf_k: f32 = 20.0;
    let mut dense_nprobe: Option<usize> = None;
    let mut dense_needle_gate = true;
    let mut mode_str = String::from("hybrid");
    let mut mode_explicit = false;
    let mut k: usize = 10;
    let mut cold = false;
    let mut as_json = false;
    let mut sealed = false;
    let mut key_file: Option<PathBuf> = None;
    let mut include_superseded = false;
    let mut ttl_days: Option<u64> = None;
    let mut project_filter: Option<String> = None;
    let mut repo_filter: Option<String> = None;
    let mut author_filter: Option<String> = None;
    let mut agent_filter: Option<String> = None;
    let mut tag_filters: Vec<String> = Vec::new();
    let mut since_raw: Option<String> = None;
    let mut until_raw: Option<String> = None;
    let mut explain = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb search (--store DIR | --url URL [--token-env VAR] [--part-size 32M]) (--q \"TEXT\" | --multi-query \"TEXT\" ...) [--mode kw|vec|hybrid] [--k 10] [--project NAME] [--repo REPO] [--author NAME] [--agent NAME] [--tag TAG]... [--since TIME] [--until TIME] [--include-superseded] [--ttl-days N] [--explain] [--cold] [--global] [--sealed --key-file FILE] [--json]"
                );
                return Ok(());
            }
            "--store" => store_dir = Some(PathBuf::from(next_arg(args, &mut i, "--store")?)),
            "--url" => url = Some(next_arg(args, &mut i, "--url")?),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = parse_byte_size(&s)?;
            }
            "--coalesce-gap" => {
                let s = next_arg(args, &mut i, "--coalesce-gap")?;
                coalesce_gap = parse_byte_size(&s)? as usize;
                coalesce_gap_explicit = true;
            }
            "--routing-cache" => {
                routing_cache = Some(PathBuf::from(next_arg(args, &mut i, "--routing-cache")?))
            }
            "--global-cache" => {
                global_cache = Some(PathBuf::from(next_arg(args, &mut i, "--global-cache")?))
            }
            "--global" => use_global = true,
            "--fetch-text" => fetch_text = true,
            "--q" => q = Some(next_arg(args, &mut i, "--q")?),
            "--multi-query" => multi_queries.push(next_arg(args, &mut i, "--multi-query")?),
            "--multi-query-file" => {
                multi_query_file = Some(PathBuf::from(next_arg(args, &mut i, "--multi-query-file")?))
            }
            "--fusion" => fusion_str = next_arg(args, &mut i, "--fusion")?,
            "--rrf-k" => {
                let s = next_arg(args, &mut i, "--rrf-k")?;
                rrf_k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --rrf-k: {s}")))?;
            }
            "--multi-weights" => {
                let s = next_arg(args, &mut i, "--multi-weights")?;
                multi_weights = parse_weights(&s)?;
            }
            "--no-needle-gate" => needle_gate = false,
            "--dense-ivf" => use_dense_ivf = true,
            "--dense-qvec" => {
                dense_qvec_path = Some(PathBuf::from(next_arg(args, &mut i, "--dense-qvec")?));
                use_dense_ivf = true;
            }
            "--dense-fusion" => dense_fusion_str = next_arg(args, &mut i, "--dense-fusion")?,
            "--dense-weight" => {
                let s = next_arg(args, &mut i, "--dense-weight")?;
                dense_weight = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --dense-weight: {s}")))?;
            }
            "--dense-rrf-k" => {
                let s = next_arg(args, &mut i, "--dense-rrf-k")?;
                dense_rrf_k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --dense-rrf-k: {s}")))?;
            }
            "--dense-nprobe" => {
                let s = next_arg(args, &mut i, "--dense-nprobe")?;
                dense_nprobe = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --dense-nprobe: {s}")))?,
                );
            }
            "--no-dense-needle-gate" => dense_needle_gate = false,
            "--mode" => {
                mode_str = next_arg(args, &mut i, "--mode")?;
                mode_explicit = true;
            }
            "--k" => {
                let s = next_arg(args, &mut i, "--k")?;
                k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --k: {s}")))?;
            }
            "--cold" => cold = true,
            "--sealed" => sealed = true,
            "--key-file" => key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?)),
            "--include-superseded" => include_superseded = true,
            "--ttl-days" => {
                let s = next_arg(args, &mut i, "--ttl-days")?;
                ttl_days = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --ttl-days: {s}")))?,
                );
            }
            "--project" => project_filter = Some(next_arg(args, &mut i, "--project")?),
            "--repo" => repo_filter = Some(next_arg(args, &mut i, "--repo")?),
            "--author" => author_filter = Some(next_arg(args, &mut i, "--author")?),
            "--agent" => agent_filter = Some(next_arg(args, &mut i, "--agent")?),
            "--tag" => tag_filters.push(next_arg(args, &mut i, "--tag")?),
            "--since" => since_raw = Some(next_arg(args, &mut i, "--since")?),
            "--until" => until_raw = Some(next_arg(args, &mut i, "--until")?),
            "--explain" => explain = true,
            "--json" => as_json = true,
            other => {
                return Err(Error::InvalidInput(format!("unknown search flag: {other}")));
            }
        }
        i += 1;
    }

    if store_dir.is_none() && url.is_none() {
        if let Ok(default_dir) = cli::log_dir(None) {
            if default_dir.join("state.json").exists() {
                store_dir = Some(default_dir);
            }
        }
    }
    let target = StoreTarget::from_opts(store_dir, url, token_env, part_size)?;
    if let Some(ref mf) = multi_query_file {
        let f = File::open(mf)?;
        for line in BufReader::new(f).lines() {
            let line = line?;
            let t = line.trim();
            if !t.is_empty() {
                multi_queries.push(t.to_owned());
            }
        }
    }
    let fusion = parse_fusion(&fusion_str)?;
    let mut all_queries: Vec<String> = Vec::with_capacity(1 + multi_queries.len());
    if let Some(primary) = q {
        all_queries.push(primary);
    }
    all_queries.extend(multi_queries);
    if all_queries.is_empty() {
        return Err(Error::InvalidInput(
            "--q or --multi-query / --multi-query-file required".into(),
        ));
    }
    let is_multi = all_queries.len() > 1;
    let q = all_queries[0].clone();
    if use_global && !mode_explicit {
        mode_str = String::from("kw");
    }
    let mode = parse_mode(&mode_str)?;
    if is_multi && (use_global || cold) {
        return Err(Error::InvalidInput(
            "--multi-query currently supports warm non-global search only".into(),
        ));
    }

    if !use_global && !cold && !sealed && !is_multi && !use_dense_ivf {
        if let StoreTarget::Local(ref dir) = target {
            if dir.join("state.json").exists() {
                let t0 = Instant::now();
                let mut log = excellentdb::log::LogStore::open(dir)?;
                let now = excellentdb::log::now_unix_ms();
                let opts = excellentdb::log::SearchOptions {
                    project: project_filter,
                    repo: repo_filter,
                    author: author_filter,
                    agent: agent_filter,
                    tags: tag_filters,
                    since_ms: since_raw
                        .as_deref()
                        .map(|s| excellentdb::log::parse_time_ms(s, now))
                        .transpose()?,
                    until_ms: until_raw
                        .as_deref()
                        .map(|s| excellentdb::log::parse_until_ms(s, now))
                        .transpose()?,
                    include_superseded,
                    ttl_days,
                    include_expired: false,
                    as_of_ms: Some(now),
                };
                if explain {
                    let res = log.explain_search(&q, mode, k, &opts)?;
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&cli::ux::explain_result_to_json(&res))?
                        );
                    } else {
                        cli::ux::print_explain_human(&res);
                    }
                    return Ok(());
                }
                let hits = log.search_with_options(&q, mode, k, &opts)?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
                if as_json {
                    let ids: Vec<&str> = hits.iter().map(|h| h.entry.id.as_str()).collect();
                    let scored: Vec<serde_json::Value> = hits
                        .iter()
                        .map(|h| {
                            let mut obj = json!({
                                "id": h.entry.id,
                                "project": h.entry.project,
                                "logged_at": excellentdb::log::format_iso_ms(h.entry.at_ms),
                                "score": h.score,
                                "role": h.role,
                                "snippet": h.snippet,
                            });
                            if let Some(ref r) = h.entry.repo {
                                obj["repo"] = json!(r);
                            }
                            if let Some(ref a) = h.entry.author {
                                obj["author"] = json!(a);
                            }
                            if let Some(ref ag) = h.entry.agent {
                                obj["agent"] = json!(ag);
                            }
                            if !h.entry.tags.is_empty() {
                                obj["tags"] = json!(h.entry.tags);
                            }
                            if let Some(ref sb) = h.superseded_by {
                                obj["superseded_by"] = json!(sb);
                            }
                            if !h.supersedes.is_empty() {
                                obj["supersedes"] = json!(h.supersedes);
                            }
                            obj
                        })
                        .collect();
                    let out = json!({
                        "mode": mode_str,
                        "include_superseded": include_superseded,
                        "elapsed_ms": elapsed_ms,
                        "ids": ids,
                        "hits": scored,
                    });
                    println!("{}", serde_json::to_string_pretty(&out)?);
                } else {
                    for (idx, hit) in hits.iter().enumerate() {
                        if let Some(ref sb) = hit.superseded_by {
                            println!(
                                "{:>2}. {} ({:.4}) [superseded by {}]",
                                idx + 1,
                                hit.entry.id,
                                hit.score,
                                sb
                            );
                        } else {
                            println!("{:>2}. {} ({:.4})", idx + 1, hit.entry.id, hit.score);
                        }
                    }
                    eprintln!(
                        "({} results, mode={mode_str}, {:.2}ms)",
                        hits.len(),
                        elapsed_ms
                    );
                }
                return Ok(());
            } else if explain {
                return cli::ux::run_archive_explain(
                    dir,
                    &q,
                    mode,
                    k,
                    repo_filter.as_deref(),
                    as_json,
                );
            }
        }
    }

    if use_global {
        if mode == Mode::Vector {
            let eff_gap = if coalesce_gap_explicit { coalesce_gap } else { 0 };
            let cdir = global_cache.unwrap_or_else(default_global_cache_dir);
            let tkey = target_cache_key(&target, sealed);
            let t0 = Instant::now();
            let (hits, stats) = if cold {
                match (&target, sealed) {
                    (StoreTarget::Local(dir), false) => {
                        let cached = GlobalVecCacheBlob::new(
                            GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey)?,
                            &cdir,
                            &tkey,
                        )?;
                        cold_search_global_vec(&cached, &q, k)?
                    }
                    (StoreTarget::Http { url, token_env, part_size }, false) => {
                        let http = HttpBlob::from_env(url, token_env)?
                            .with_part_size(*part_size)
                            .with_coalesce_gap(eff_gap);
                        let cached = GlobalVecCacheBlob::new(
                            GlobalCacheBlob::new(http, &cdir, &tkey)?,
                            &cdir,
                            &tkey,
                        )?;
                        cold_search_global_vec(&cached, &q, k)?
                    }
                    (_, true) => {
                        #[cfg(not(feature = "seal"))]
                        {
                            let _ = (key_file, eff_gap);
                            return Err(seal_disabled_err());
                        }
                        #[cfg(feature = "seal")]
                        {
                            let key = load_key_file(&key_file)?;
                            match &target {
                                StoreTarget::Local(dir) => {
                                    let cached = GlobalVecCacheBlob::new(
                                        GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey)?,
                                        &cdir,
                                        &tkey,
                                    )?;
                                    let blob =
                                        SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                                    cold_search_global_vec(&blob, &q, k)?
                                }
                                StoreTarget::Http { url, token_env, part_size } => {
                                    let http = HttpBlob::from_env(url, token_env)?
                                        .with_part_size(*part_size)
                                        .with_coalesce_gap(eff_gap);
                                    let cached = GlobalVecCacheBlob::new(
                                        GlobalCacheBlob::new(http, &cdir, &tkey)?,
                                        &cdir,
                                        &tkey,
                                    )?;
                                    let blob =
                                        SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                                    cold_search_global_vec(&blob, &q, k)?
                                }
                            }
                        }
                    }
                }
            } else {
                // Warm `--mode vec --global`: load compact `g/vec_ivf.bin` + IDs ONLY!
                fn run_warm<B: Blob>(
                    gvec: GlobalVecStore<B>,
                    q: &str,
                    dense_qvec_path: Option<&Path>,
                    k: usize,
                    dense_nprobe: Option<usize>,
                ) -> Result<(Vec<excellentdb::Hit>, BlobStats)> {
                    let hits = if let Some(qp) = dense_qvec_path {
                        let qv = load_single_qvec(qp)?;
                        gvec.search_vec(&qv, k, dense_nprobe)?
                    } else {
                        gvec.search_text(q, k, dense_nprobe)?
                    };
                    let stats = gvec.blob().stats();
                    Ok((hits, stats))
                }
                match (&target, sealed) {
                    (StoreTarget::Local(dir), false) => run_warm(
                        GlobalVecStore::open(dir)?,
                        &q,
                        dense_qvec_path.as_deref(),
                        k,
                        dense_nprobe,
                    )?,
                    (StoreTarget::Http { url, token_env, part_size }, false) => {
                        let http = HttpBlob::from_env(url, token_env)?
                            .with_part_size(*part_size)
                            .with_coalesce_gap(eff_gap);
                        let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                        run_warm(
                            GlobalVecStore::open_blob(cached)?,
                            &q,
                            dense_qvec_path.as_deref(),
                            k,
                            dense_nprobe,
                        )?
                    }
                    (_, true) => {
                        #[cfg(not(feature = "seal"))]
                        {
                            let _ = (key_file, eff_gap);
                            return Err(seal_disabled_err());
                        }
                        #[cfg(feature = "seal")]
                        {
                            let key = load_key_file(&key_file)?;
                            match &target {
                                StoreTarget::Local(dir) => {
                                    let blob = SealedBlob::new(LocalBlob::open(dir), key)
                                        .with_coalesce_gap(eff_gap);
                                    run_warm(
                                        GlobalVecStore::open_blob(blob)?,
                                        &q,
                                        dense_qvec_path.as_deref(),
                                        k,
                                        dense_nprobe,
                                    )?
                                }
                                StoreTarget::Http { url, token_env, part_size } => {
                                    let http = HttpBlob::from_env(url, token_env)?
                                        .with_part_size(*part_size)
                                        .with_coalesce_gap(eff_gap);
                                    let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                                    let blob =
                                        SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                                    run_warm(
                                        GlobalVecStore::open_blob(blob)?,
                                        &q,
                                        dense_qvec_path.as_deref(),
                                        k,
                                        dense_nprobe,
                                    )?
                                }
                            }
                        }
                    }
                }
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            if as_json {
                let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
                let scored: Vec<serde_json::Value> = hits
                    .iter()
                    .map(|h| json!({"id": h.id, "score": h.score}))
                    .collect();
                let out = json!({
                    "mode": mode_str,
                    "global": true,
                    "cold": cold,
                    "sealed": sealed,
                    "elapsed_ms": elapsed_ms,
                    "gets": stats.gets,
                    "rounds": stats.rounds,
                    "bytes": stats.bytes,
                    "ids": ids,
                    "hits": scored,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                for (idx, hit) in hits.iter().enumerate() {
                    println!("{:>2}. {} ({:.4})", idx + 1, hit.id, hit.score);
                }
                eprintln!(
                    "({} results, mode=vec, global, {} {:.2}ms, rounds={}, gets={}, bytes={})",
                    hits.len(),
                    if cold { "cold" } else { "warm" },
                    elapsed_ms,
                    stats.rounds,
                    stats.gets,
                    stats.bytes
                );
            }
            return Ok(());
        }
        if mode != Mode::Keyword {
            return Err(Error::InvalidInput(
                "--global currently supports --mode kw or --mode vec".into(),
            ));
        }
        let eff_gap = if coalesce_gap_explicit { coalesce_gap } else { 0 };
        let cdir = global_cache.unwrap_or_else(default_global_cache_dir);
        let tkey = target_cache_key(&target, sealed);
        let t0 = Instant::now();
        let (ghits, stats, diag, texts) = match (&target, sealed) {
            (StoreTarget::Local(dir), false) => {
                if cold {
                    let cached = GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey)?;
                    run_global_search_with_blob(cached, &q, k, true, fetch_text)?
                } else {
                    run_global_search_with_blob(LocalBlob::open(dir), &q, k, false, fetch_text)?
                }
            }
            (
                StoreTarget::Http {
                    url,
                    token_env,
                    part_size,
                },
                false,
            ) => {
                let http = HttpBlob::from_env(url, token_env)?
                    .with_part_size(*part_size)
                    .with_coalesce_gap(eff_gap);
                let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                run_global_search_with_blob(cached, &q, k, cold, fetch_text)?
            }
            (_, true) => {
                #[cfg(not(feature = "seal"))]
                {
                    let _ = (key_file, eff_gap);
                    return Err(seal_disabled_err());
                }
                #[cfg(feature = "seal")]
                {
                    let key = load_key_file(&key_file)?;
                    match &target {
                        StoreTarget::Local(dir) => {
                            if cold {
                                let cached =
                                    GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey)?;
                                let blob = SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                                run_global_search_with_blob(blob, &q, k, true, fetch_text)?
                            } else {
                                let blob = SealedBlob::new(LocalBlob::open(dir), key)
                                    .with_coalesce_gap(eff_gap);
                                run_global_search_with_blob(blob, &q, k, false, fetch_text)?
                            }
                        }
                        StoreTarget::Http {
                            url,
                            token_env,
                            part_size,
                        } => {
                            let http = HttpBlob::from_env(url, token_env)?
                                .with_part_size(*part_size)
                                .with_coalesce_gap(eff_gap);
                            let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                            let blob = SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                            run_global_search_with_blob(blob, &q, k, cold, fetch_text)?
                        }
                    }
                }
            }
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        if as_json {
            let ids: Vec<&str> = ghits.iter().map(|h| h.id.as_str()).collect();
            let scored: Vec<serde_json::Value> = ghits
                .iter()
                .zip(texts.iter())
                .map(|(h, txt)| {
                    let mut obj = json!({
                        "id": h.id,
                        "score": h.score,
                        "shard": h.shard_name,
                        "local_doc": h.local_doc_id,
                    });
                    if let Some(ref t) = txt {
                        obj["text"] = json!(t);
                    }
                    obj
                })
                .collect();
            let out = json!({
                "mode": mode_str,
                "global": true,
                "cold": cold,
                "sealed": sealed,
                "elapsed_ms": elapsed_ms,
                "gets": stats.gets,
                "rounds": stats.rounds,
                "bytes": stats.bytes,
                "provably_exact": diag.provably_exact,
                "ids": ids,
                "hits": scored,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            for (idx, (hit, txt)) in ghits.iter().zip(texts.iter()).enumerate() {
                println!(
                    "{:>2}. {} ({:.4}) [{}:{}]",
                    idx + 1,
                    hit.id,
                    hit.score,
                    hit.shard_name,
                    hit.local_doc_id
                );
                if let Some(ref t) = txt {
                    let preview: String = t.chars().take(160).collect();
                    println!("    {}", preview.replace('\n', " "));
                }
            }
            if cold {
                eprintln!(
                    "({} results, mode=kw, global, cold {:.2}ms, rounds={}, gets={}, bytes={})",
                    ghits.len(),
                    elapsed_ms,
                    stats.rounds,
                    stats.gets,
                    stats.bytes
                );
            } else {
                eprintln!(
                    "({} results, mode=kw, global, {:.2}ms including load)",
                    ghits.len(),
                    elapsed_ms
                );
            }
        }
        return Ok(());
    }

    let query = Query::new(q, mode, k);
    let mq_opts = MultiQueryOptions {
        mode,
        k,
        weights: multi_weights,
        fusion,
        rrf_k,
        needle_gate,
        sub_k: 0,
    };
    let mq_refs: Vec<&str> = all_queries.iter().map(|s| s.as_str()).collect();
    let dense_opts = DenseFusionOptions {
        mode: parse_dense_fusion(&dense_fusion_str)?,
        dense_weight,
        rrf_k: dense_rrf_k,
        nprobe: dense_nprobe,
        cand_k: 0,
        needle_gate: dense_needle_gate,
    };
    let dense_qvec = if use_dense_ivf {
        if cold {
            return Err(Error::InvalidInput(
                "--dense-ivf hybrid fusion currently supports warm search only".into(),
            ));
        }
        let qp = dense_qvec_path.as_ref().ok_or_else(|| {
            Error::InvalidInput("--dense-qvec FILE is required with --dense-ivf".into())
        })?;
        Some(load_single_qvec(qp)?)
    } else {
        None
    };

    let t0 = Instant::now();
    let (hits, stats) = match (&target, sealed, cold) {
        (StoreTarget::Local(dir), false, true) => {
            if let Some(ref cdir) = routing_cache {
                cold_search(&RoutingCacheBlob::new(LocalBlob::open(dir), cdir)?, &query)?
            } else {
                cold_search(&LocalBlob::open(dir), &query)?
            }
        }
        (StoreTarget::Local(dir), false, false) => {
            let store = MultiStore::open(dir)?;
            let hits = if let Some(ref qv) = dense_qvec {
                if is_multi {
                    store.search_multi_query_with_dense(
                        &mq_refs,
                        &mq_opts,
                        Some(qv.as_slice()),
                        &dense_opts,
                    )?
                } else {
                    store.search_hybrid_with_dense(&query, qv.as_slice(), &dense_opts)?
                }
            } else if is_multi {
                store.search_multi_query(&mq_refs, &mq_opts)?
            } else if let Some(ref rf) = repo_filter {
                store.search_with_repo(&query, rf)?
            } else {
                store.search(&query)?
            };
            (hits, store.blob().stats())
        }
        (
            StoreTarget::Http {
                url,
                token_env,
                part_size,
            },
            false,
            true,
        ) => {
            let http = HttpBlob::from_env(url, token_env)?
                .with_part_size(*part_size)
                .with_coalesce_gap(coalesce_gap);
            if let Some(ref cdir) = routing_cache {
                cold_search(&RoutingCacheBlob::new(http, cdir)?, &query)?
            } else {
                cold_search(&http, &query)?
            }
        }
        (
            StoreTarget::Http {
                url,
                token_env,
                part_size,
            },
            false,
            false,
        ) => {
            let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
            let store = MultiStore::open_blob(http)?;
            let hits = if let Some(ref qv) = dense_qvec {
                if is_multi {
                    store.search_multi_query_with_dense(
                        &mq_refs,
                        &mq_opts,
                        Some(qv.as_slice()),
                        &dense_opts,
                    )?
                } else {
                    store.search_hybrid_with_dense(&query, qv.as_slice(), &dense_opts)?
                }
            } else if is_multi {
                store.search_multi_query(&mq_refs, &mq_opts)?
            } else if let Some(ref rf) = repo_filter {
                store.search_with_repo(&query, rf)?
            } else {
                store.search(&query)?
            };
            (hits, store.blob().stats())
        }
        (_, true, _) => {
            #[cfg(not(feature = "seal"))]
            {
                let _ = (key_file, coalesce_gap, routing_cache);
                return Err(seal_disabled_err());
            }
            #[cfg(feature = "seal")]
            {
                let key = load_key_file(&key_file)?;
                match (&target, cold) {
                    (StoreTarget::Local(dir), true) => {
                        if let Some(ref cdir) = routing_cache {
                            let cached = RoutingCacheBlob::new(LocalBlob::open(dir), cdir)?;
                            let blob = SealedBlob::new(cached, key).with_coalesce_gap(coalesce_gap);
                            cold_search(&blob, &query)?
                        } else {
                            let blob = SealedBlob::new(LocalBlob::open(dir), key)
                                .with_coalesce_gap(coalesce_gap);
                            cold_search(&blob, &query)?
                        }
                    }
                    (StoreTarget::Local(dir), false) => {
                        let blob = SealedBlob::new(LocalBlob::open(dir), key)
                            .with_coalesce_gap(coalesce_gap);
                        let store = MultiStore::open_blob(blob)?;
                        let hits = if let Some(ref qv) = dense_qvec {
                            if is_multi {
                                store.search_multi_query_with_dense(
                                    &mq_refs,
                                    &mq_opts,
                                    Some(qv.as_slice()),
                                    &dense_opts,
                                )?
                            } else {
                                store.search_hybrid_with_dense(&query, qv.as_slice(), &dense_opts)?
                            }
                        } else if is_multi {
                            store.search_multi_query(&mq_refs, &mq_opts)?
                        } else if let Some(ref rf) = repo_filter {
                            store.search_with_repo(&query, rf)?
                        } else {
                            store.search(&query)?
                        };
                        (hits, store.blob().stats())
                    }
                    (
                        StoreTarget::Http {
                            url,
                            token_env,
                            part_size,
                        },
                        true,
                    ) => {
                        let http = HttpBlob::from_env(url, token_env)?
                            .with_part_size(*part_size)
                            .with_coalesce_gap(coalesce_gap);
                        if let Some(ref cdir) = routing_cache {
                            let cached = RoutingCacheBlob::new(http, cdir)?;
                            let blob = SealedBlob::new(cached, key).with_coalesce_gap(coalesce_gap);
                            cold_search(&blob, &query)?
                        } else {
                            let blob = SealedBlob::new(http, key).with_coalesce_gap(coalesce_gap);
                            cold_search(&blob, &query)?
                        }
                    }
                    (
                        StoreTarget::Http {
                            url,
                            token_env,
                            part_size,
                        },
                        false,
                    ) => {
                        let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                        let blob = SealedBlob::new(http, key).with_coalesce_gap(coalesce_gap);
                        let store = MultiStore::open_blob(blob)?;
                        let hits = if let Some(ref qv) = dense_qvec {
                            if is_multi {
                                store.search_multi_query_with_dense(
                                    &mq_refs,
                                    &mq_opts,
                                    Some(qv.as_slice()),
                                    &dense_opts,
                                )?
                            } else {
                                store.search_hybrid_with_dense(&query, qv.as_slice(), &dense_opts)?
                            }
                        } else if is_multi {
                            store.search_multi_query(&mq_refs, &mq_opts)?
                        } else if let Some(ref rf) = repo_filter {
                            store.search_with_repo(&query, rf)?
                        } else {
                            store.search(&query)?
                        };
                        (hits, store.blob().stats())
                    }
                }
            }
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    if as_json {
        let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
        let scored: Vec<serde_json::Value> = hits
            .iter()
            .map(|h| json!({"id": h.id, "score": h.score}))
            .collect();
        let mut out = json!({
            "mode": mode_str,
            "cold": cold,
            "sealed": sealed,
            "elapsed_ms": elapsed_ms,
            "gets": stats.gets,
            "rounds": stats.rounds,
            "bytes": stats.bytes,
            "ids": ids,
            "hits": scored,
        });
        if is_multi {
            out["fusion"] = json!(fusion_str);
            out["num_queries"] = json!(all_queries.len());
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        for (idx, hit) in hits.iter().enumerate() {
            println!("{:>2}. {} ({:.4})", idx + 1, hit.id, hit.score);
        }
        if cold {
            eprintln!(
                "({} results, mode={mode_str}, cold {:.2}ms, rounds={}, gets={}, bytes={})",
                hits.len(),
                elapsed_ms,
                stats.rounds,
                stats.gets,
                stats.bytes
            );
        } else {
            eprintln!(
                "({} results, mode={mode_str}, {:.2}ms including load)",
                hits.len(),
                elapsed_ms
            );
        }
    }
    Ok(())
}

fn print_stats_output(
    store_label: &str,
    mst: &excellentdb::MultiStoreStats,
    tombstones: usize,
    raw_doc_bytes: u64,
    compressed_doc_bytes: u64,
    as_json: bool,
) -> Result<()> {
    let compression_ratio = if compressed_doc_bytes > 0 {
        raw_doc_bytes as f64 / compressed_doc_bytes as f64
    } else {
        1.0
    };
    if !mst.is_sharded {
        let st = &mst.shards[0].1;
        if as_json {
            let mut files_map = serde_json::Map::new();
            for (name, sz) in &st.files {
                files_map.insert(name.clone(), json!(sz));
            }
            let out = json!({
                "store": store_label,
                "store_type": "archive",
                "sharded": false,
                "codec": active_codec_name(),
                "docs": st.docs,
                "tombstones": tombstones,
                "avg_weighted_doc_len": st.avg_weighted_doc_len,
                "dict_blocks": st.dict_blocks,
                "dict_block_size": st.dict_block_size,
                "inline_posting_max_df": st.inline_posting_max_df,
                "posting_skip_block": st.posting_skip_block,
                "chunk_blocks": st.chunk_blocks,
                "zstd_dict_bytes": st.zstd_dict_bytes,
                "vector_chunks": st.vector_chunks,
                "vector_dim": st.vector_dim,
                "total_bytes": st.total_bytes,
                "raw_doc_bytes": raw_doc_bytes,
                "compressed_doc_bytes": compressed_doc_bytes,
                "compression_ratio": compression_ratio,
                "files": files_map,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            println!("Store:          {store_label}");
            println!("Codec:          {}", active_codec_name());
            println!("Documents:      {} (tombstones: {})", st.docs, tombstones);
            println!(
                "Avg doc len:    {:.1} (role-weighted tokens)",
                st.avg_weighted_doc_len
            );
            println!(
                "Dictionary:     {} blocks ({} terms/block, inline df<={})",
                st.dict_blocks, st.dict_block_size, st.inline_posting_max_df
            );
            println!(
                "Chunk store:    {} compressed blocks, {}B trained zstd dict ({:.2}x compression)",
                st.chunk_blocks, st.zstd_dict_bytes, compression_ratio
            );
            println!(
                "Vectors:        {} chunk vectors x {} dims (4-bit packed + 2-bit ternary bitplanes)",
                st.vector_chunks, st.vector_dim
            );
            println!(
                "Total size:     {} bytes ({:.2} MB)",
                st.total_bytes,
                st.total_bytes as f64 / 1e6
            );
            for (name, sz) in &st.files {
                let pct = if st.total_bytes > 0 {
                    (*sz as f64 / st.total_bytes as f64) * 100.0
                } else {
                    0.0
                };
                println!("  {:<14} {:>12} bytes ({:>5.1}%)", name, sz, pct);
            }
        }
        return Ok(());
    }

    if as_json {
        let shards_json: Vec<serde_json::Value> = mst
            .shards
            .iter()
            .map(|(name, st)| {
                let mut files_map = serde_json::Map::new();
                for (f, sz) in &st.files {
                    files_map.insert(f.clone(), json!(sz));
                }
                json!({
                    "name": name,
                    "docs": st.docs,
                    "avg_weighted_doc_len": st.avg_weighted_doc_len,
                    "dict_blocks": st.dict_blocks,
                    "chunk_blocks": st.chunk_blocks,
                    "vector_chunks": st.vector_chunks,
                    "total_bytes": st.total_bytes,
                    "files": files_map,
                })
            })
            .collect();
        let out = json!({
            "store": store_label,
            "store_type": "archive",
            "sharded": true,
            "codec": active_codec_name(),
            "num_shards": mst.shards.len(),
            "docs": mst.total_docs,
            "tombstones": tombstones,
            "avg_weighted_doc_len": mst.avg_weighted_doc_len,
            "total_bytes": mst.total_bytes,
            "root_bytes": mst.root_bytes,
            "raw_doc_bytes": raw_doc_bytes,
            "compressed_doc_bytes": compressed_doc_bytes,
            "compression_ratio": compression_ratio,
            "shards": shards_json,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("Store:          {store_label} (sharded)");
        println!("Codec:          {}", active_codec_name());
        println!("Shards:         {}", mst.shards.len());
        println!("Documents:      {} (tombstones: {})", mst.total_docs, tombstones);
        println!(
            "Avg doc len:    {:.1} (role-weighted tokens)",
            mst.avg_weighted_doc_len
        );
        println!(
            "Total size:     {} bytes ({:.2} MB; root metadata/routing {} bytes; {:.2}x doc compression)",
            mst.total_bytes,
            mst.total_bytes as f64 / 1e6,
            mst.root_bytes,
            compression_ratio
        );
        for (name, st) in &mst.shards {
            println!(
                "  {:<12} {:>6} docs | {:>5} dict blks | {:>6} vecs | {:>10} bytes ({:.2} MB)",
                name,
                st.docs,
                st.dict_blocks,
                st.vector_chunks,
                st.total_bytes,
                st.total_bytes as f64 / 1e6
            );
        }
    }
    Ok(())
}

fn cmd_stats(args: &[String]) -> Result<()> {
    let mut store_dir: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut part_size: u64 = DEFAULT_PART_SIZE;
    let mut as_json = false;
    let mut sealed = false;
    let mut key_file: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb stats [--store DIR | --url URL [--token-env VAR] [--part-size 32M]] [--sealed --key-file FILE] [--json]"
                );
                return Ok(());
            }
            "--store" => store_dir = Some(PathBuf::from(next_arg(args, &mut i, "--store")?)),
            "--url" => url = Some(next_arg(args, &mut i, "--url")?),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = parse_byte_size(&s)?;
            }
            "--sealed" => sealed = true,
            "--key-file" => key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?)),
            "--json" => as_json = true,
            other => {
                return Err(Error::InvalidInput(format!("unknown stats flag: {other}")));
            }
        }
        i += 1;
    }

    if store_dir.is_none() && url.is_none() {
        store_dir = Some(cli::log_dir(None)?);
    }
    let target = StoreTarget::from_opts(store_dir, url, token_env, part_size)?;
    let label = target.label();
    if !sealed {
        if let StoreTarget::Local(ref dir) = target {
            if dir.join("state.json").exists() {
                let mut log = excellentdb::log::LogStore::open(dir)?;
                let st = log.stats(None)?;
                return cli::ux::print_log_stats(&label, &st, as_json);
            }
        }
    }

    let (mst, tombstones, raw_bytes, comp_bytes) = match (&target, sealed) {
        (StoreTarget::Local(dir), false) => {
            let ms = MultiStore::open(dir)?;
            let (raw, comp) = ms.raw_doc_bytes().unwrap_or((0, 0));
            (ms.stats()?, ms.tombstone_count().unwrap_or(0), raw, comp)
        }
        (
            StoreTarget::Http {
                url,
                token_env,
                part_size,
            },
            false,
        ) => {
            let ms =
                MultiStore::open_blob(HttpBlob::from_env(url, token_env)?.with_part_size(*part_size))?;
            let (raw, comp) = ms.raw_doc_bytes().unwrap_or((0, 0));
            (ms.stats()?, ms.tombstone_count().unwrap_or(0), raw, comp)
        }
        (_, true) => {
            #[cfg(not(feature = "seal"))]
            {
                let _ = key_file;
                return Err(seal_disabled_err());
            }
            #[cfg(feature = "seal")]
            {
                let key = load_key_file(&key_file)?;
                match &target {
                    StoreTarget::Local(dir) => {
                        let ms = MultiStore::open_sealed(dir, key)?;
                        let (raw, comp) = ms.raw_doc_bytes().unwrap_or((0, 0));
                        (ms.stats()?, ms.tombstone_count().unwrap_or(0), raw, comp)
                    }
                    StoreTarget::Http {
                        url,
                        token_env,
                        part_size,
                    } => {
                        let ms = MultiStore::open_sealed_blob(
                            HttpBlob::from_env(url, token_env)?.with_part_size(*part_size),
                            key,
                        )?;
                        let (raw, comp) = ms.raw_doc_bytes().unwrap_or((0, 0));
                        (ms.stats()?, ms.tombstone_count().unwrap_or(0), raw, comp)
                    }
                }
            }
        }
    };

    print_stats_output(&label, &mst, tombstones, raw_bytes, comp_bytes, as_json)
}

fn cmd_get(args: &[String]) -> Result<()> {
    let mut store_dir: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut part_size: u64 = DEFAULT_PART_SIZE;
    let mut id: Option<String> = None;
    let mut sealed = false;
    let mut key_file: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb get (--store DIR | --url URL [--token-env VAR] [--part-size 32M]) --id DOC_ID [--sealed --key-file FILE]"
                );
                return Ok(());
            }
            "--store" => store_dir = Some(PathBuf::from(next_arg(args, &mut i, "--store")?)),
            "--url" => url = Some(next_arg(args, &mut i, "--url")?),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = parse_byte_size(&s)?;
            }
            "--id" => id = Some(next_arg(args, &mut i, "--id")?),
            "--sealed" => sealed = true,
            "--key-file" => key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?)),
            other => {
                return Err(Error::InvalidInput(format!("unknown get flag: {other}")));
            }
        }
        i += 1;
    }

    let target = StoreTarget::from_opts(store_dir, url, token_env, part_size)?;
    let id = id.ok_or_else(|| Error::InvalidInput("--id required".into()))?;

    let got = match (&target, sealed) {
        (StoreTarget::Local(dir), false) if dir.join("state.json").exists() => {
            let mut log = excellentdb::log::LogStore::open(dir)?;
            if let Some((_, turns)) = log.get(&id)? {
                Some(
                    turns
                        .into_iter()
                        .map(|t| t.text)
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
            } else if !id.contains('#') {
                let turns = log.session_turns(&id)?;
                if turns.is_empty() {
                    None
                } else {
                    Some(
                        turns
                            .into_iter()
                            .map(|t| t.text)
                            .collect::<Vec<_>>()
                            .join("\n"),
                    )
                }
            } else {
                None
            }
        }
        (StoreTarget::Local(dir), false) => get_doc(&LocalBlob::open(dir), &id)?,
        (
            StoreTarget::Http {
                url,
                token_env,
                part_size,
            },
            false,
        ) => get_doc(
            &HttpBlob::from_env(url, token_env)?.with_part_size(*part_size),
            &id,
        )?,
        (_, true) => {
            #[cfg(not(feature = "seal"))]
            {
                let _ = key_file;
                return Err(seal_disabled_err());
            }
            #[cfg(feature = "seal")]
            {
                let key = load_key_file(&key_file)?;
                match &target {
                    StoreTarget::Local(dir) => {
                        get_doc(&SealedBlob::new(LocalBlob::open(dir), key), &id)?
                    }
                    StoreTarget::Http {
                        url,
                        token_env,
                        part_size,
                    } => {
                        let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                        get_doc(&SealedBlob::new(http, key), &id)?
                    }
                }
            }
        }
    };

    match got {
        Some(text) => {
            let mut stdout = io::stdout().lock();
            stdout.write_all(text.as_bytes())?;
            stdout.flush()?;
            Ok(())
        }
        None => Err(Error::NotFound(format!("doc id not found: {id}"))),
    }
}

fn load_queries(path: &Path, split: &str, limit: Option<usize>) -> Result<Vec<QueryItem>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(trimmed)?;
        let q_split = v.get("split").and_then(|x| x.as_str()).unwrap_or("");
        if q_split != split {
            continue;
        }
        let qid = v
            .get("qid")
            .and_then(|x| x.as_i64())
            .ok_or_else(|| Error::InvalidInput("missing qid".into()))?;
        let q = v
            .get("q")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Error::InvalidInput("missing q".into()))?
            .to_owned();
        let mut extra_queries = Vec::new();
        if let Some(arr) = v.get("queries").and_then(|x| x.as_array()) {
            // Optional full sub-query list; if it starts with q, skip duplicate index 0.
            for (idx, item) in arr.iter().enumerate() {
                if let Some(s) = item.as_str().map(str::trim) {
                    if !s.is_empty() && !(idx == 0 && s == q.trim()) {
                        extra_queries.push(s.to_owned());
                    }
                }
            }
        } else if let Some(arr) = v.get("rewrites").and_then(|x| x.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim) {
                    if !s.is_empty() {
                        extra_queries.push(s.to_owned());
                    }
                }
            }
        }
        let qvec = v.get("qvec").and_then(|x| x.as_array()).map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_f64().map(|f| f as f32))
                .collect::<Vec<f32>>()
        });
        out.push(QueryItem {
            qid,
            q,
            extra_queries,
            qvec,
        });
        if let Some(lim) = limit {
            if out.len() >= lim {
                break;
            }
        }
    }
    Ok(out)
}

fn median_u64(vals: &mut [u64]) -> u64 {
    if vals.is_empty() {
        return 0;
    }
    vals.sort_unstable();
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) / 2
    }
}

fn run_warm_batch_opts<B: Blob>(
    store: &MultiStore<B>,
    queries: &[QueryItem],
    mode: Mode,
    k: usize,
    repeat: usize,
    mq_opts: Option<&MultiQueryOptions>,
    dense_opts: Option<&DenseFusionOptions>,
    repo_filter: Option<&str>,
) -> Result<(Vec<Vec<String>>, Vec<Vec<u64>>, Vec<BlobStats>, BlobStats, f64)> {
    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    let warm_t0 = Instant::now();
    if let Some(first) = queries.first() {
        let qv = first.qvec.as_deref();
        if let Some(opts) = mq_opts {
            let mut refs: Vec<&str> = Vec::with_capacity(1 + first.extra_queries.len());
            refs.push(first.q.as_str());
            for eq in &first.extra_queries {
                refs.push(eq.as_str());
            }
            if let Some(dopts) = dense_opts {
                let _ = store.search_multi_query_with_dense(&refs, opts, qv, dopts)?;
            } else {
                let _ = store.search_multi_query(&refs, opts)?;
            }
        } else if let (Some(dopts), Some(qv_s)) = (dense_opts, qv) {
            let _ = store.search_hybrid_with_dense(
                &Query::new(first.q.clone(), mode, k),
                qv_s,
                dopts,
            )?;
        } else if let Some(rf) = repo_filter {
            let _ = store.search_with_repo(&Query::new(first.q.clone(), mode, k), rf)?;
        } else {
            let _ = store.search(&Query::new(first.q.clone(), mode, k))?;
        }
    }
    let warm_load_ms = warm_t0.elapsed().as_secs_f64() * 1e3;
    let warm_load_stats = store.blob().stats();

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let qv = item.qvec.as_deref();
            let (hits, ns) = if let Some(opts) = mq_opts {
                let mut refs: Vec<&str> = Vec::with_capacity(1 + item.extra_queries.len());
                refs.push(item.q.as_str());
                for eq in &item.extra_queries {
                    refs.push(eq.as_str());
                }
                let t0 = Instant::now();
                let h = if let Some(dopts) = dense_opts {
                    store.search_multi_query_with_dense(&refs, opts, qv, dopts)?
                } else {
                    store.search_multi_query(&refs, opts)?
                };
                (h, t0.elapsed().as_nanos() as u64)
            } else if let (Some(dopts), Some(qv_s)) = (dense_opts, qv) {
                let query = Query::new(item.q.clone(), mode, k);
                let t0 = Instant::now();
                let h = store.search_hybrid_with_dense(&query, qv_s, dopts)?;
                (h, t0.elapsed().as_nanos() as u64)
            } else if let Some(rf) = repo_filter {
                let query = Query::new(item.q.clone(), mode, k);
                let t0 = Instant::now();
                let h = store.search_with_repo(&query, rf)?;
                (h, t0.elapsed().as_nanos() as u64)
            } else {
                let query = Query::new(item.q.clone(), mode, k);
                let t0 = Instant::now();
                let h = store.search(&query)?;
                (h, t0.elapsed().as_nanos() as u64)
            };
            per_query_ns[qi].push(ns);
            if r == 0 {
                results_ids[qi] = hits.into_iter().map(|h| h.id).collect();
            }
        }
    }
    Ok((
        results_ids,
        per_query_ns,
        per_query_stats,
        warm_load_stats,
        warm_load_ms,
    ))
}

fn run_cold_batch<B, F>(
    make_blob: F,
    queries: &[QueryItem],
    mode: Mode,
    k: usize,
    repeat: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<u64>>, Vec<BlobStats>, BlobStats, f64)>
where
    B: Blob,
    F: Fn() -> Result<B>,
{
    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let mut per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let blob = make_blob()?;
            let query = Query::new(item.q.clone(), mode, k);
            let t0 = Instant::now();
            let (hits, stats) = cold_search(&blob, &query)?;
            let ns = t0.elapsed().as_nanos() as u64;
            per_query_ns[qi].push(ns);
            if r == 0 {
                results_ids[qi] = hits.into_iter().map(|h| h.id).collect();
                per_query_stats[qi] = stats;
            }
        }
    }
    Ok((
        results_ids,
        per_query_ns,
        per_query_stats,
        BlobStats::default(),
        0.0,
    ))
}

fn run_warm_global_batch<B: Blob>(
    store: &GlobalStore<B>,
    queries: &[QueryItem],
    k: usize,
    repeat: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<u64>>, Vec<BlobStats>, BlobStats, f64)> {
    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let mut per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    let warm_t0 = Instant::now();
    if let Some(first) = queries.first() {
        let _ = store.search_kw(&first.q, k)?;
    }
    let warm_load_ms = warm_t0.elapsed().as_secs_f64() * 1e3;
    let warm_load_stats = store.blob().stats();

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let b0 = if r == 0 {
                Some(store.blob().stats())
            } else {
                None
            };
            let t0 = Instant::now();
            let hits = store.search_kw(&item.q, k)?;
            let ns = t0.elapsed().as_nanos() as u64;
            per_query_ns[qi].push(ns);
            if let Some(before) = b0 {
                let after = store.blob().stats();
                results_ids[qi] = hits.into_iter().map(|h| h.id).collect();
                per_query_stats[qi] = BlobStats {
                    gets: after.gets.saturating_sub(before.gets),
                    rounds: after.rounds.saturating_sub(before.rounds),
                    bytes: after.bytes.saturating_sub(before.bytes),
                };
            }
        }
    }
    Ok((
        results_ids,
        per_query_ns,
        per_query_stats,
        warm_load_stats,
        warm_load_ms,
    ))
}

fn run_warm_global_vec_batch<B: Blob>(
    store: &GlobalVecStore<B>,
    queries: &[QueryItem],
    k: usize,
    repeat: usize,
    nprobe: Option<usize>,
    open_ms: f64,
) -> Result<(Vec<Vec<String>>, Vec<Vec<u64>>, Vec<BlobStats>, BlobStats, f64)> {
    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let mut per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    let warm_t0 = Instant::now();
    if let Some(first) = queries.first() {
        let _ = if let Some(ref qv) = first.qvec {
            store.search_vec(qv, k, nprobe)?
        } else {
            store.search_text(&first.q, k, nprobe)?
        };
    }
    let warm_load_ms = open_ms + warm_t0.elapsed().as_secs_f64() * 1e3;
    let warm_load_stats = store.blob().stats();

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let b0 = if r == 0 {
                Some(store.blob().stats())
            } else {
                None
            };
            let t0 = Instant::now();
            let hits = if let Some(ref qv) = item.qvec {
                store.search_vec(qv, k, nprobe)?
            } else {
                store.search_text(&item.q, k, nprobe)?
            };
            let ns = t0.elapsed().as_nanos() as u64;
            per_query_ns[qi].push(ns);
            if let Some(before) = b0 {
                let after = store.blob().stats();
                results_ids[qi] = hits.into_iter().map(|h| h.id).collect();
                per_query_stats[qi] = BlobStats {
                    gets: after.gets.saturating_sub(before.gets),
                    rounds: after.rounds.saturating_sub(before.rounds),
                    bytes: after.bytes.saturating_sub(before.bytes),
                };
            }
        }
    }
    Ok((
        results_ids,
        per_query_ns,
        per_query_stats,
        warm_load_stats,
        warm_load_ms,
    ))
}

fn run_cold_global_vec_batch<B, F>(
    make_blob: F,
    queries: &[QueryItem],
    k: usize,
    repeat: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<u64>>, Vec<BlobStats>, BlobStats, f64)>
where
    B: Blob,
    F: Fn() -> Result<B>,
{
    let boot_t0 = Instant::now();
    let boot_blob = make_blob()?;
    let (hdr_opt, _, mut boot_stats) = bootstrap_global_vec_cache(&boot_blob)?;
    if hdr_opt.is_none() {
        let trig_before = boot_blob.stats();
        let _ = boot_blob.read_all("trigrams.bin")?;
        let trig_after = boot_blob.stats();
        boot_stats.gets += trig_after.gets.saturating_sub(trig_before.gets);
        boot_stats.rounds += trig_after.rounds.saturating_sub(trig_before.rounds);
        boot_stats.bytes += trig_after.bytes.saturating_sub(trig_before.bytes);
    }
    let boot_ms = boot_t0.elapsed().as_secs_f64() * 1e3;

    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let mut per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let blob = make_blob()?;
            let t0 = Instant::now();
            let (hits, stats) = cold_search_global_vec(&blob, &item.q, k)?;
            let ns = t0.elapsed().as_nanos() as u64;
            per_query_ns[qi].push(ns);
            if r == 0 {
                results_ids[qi] = hits.into_iter().map(|h| h.id).collect();
                per_query_stats[qi] = stats;
            }
        }
    }
    Ok((results_ids, per_query_ns, per_query_stats, boot_stats, boot_ms))
}

fn run_cold_global_batch<B, F>(
    make_blob: F,
    queries: &[QueryItem],
    k: usize,
    repeat: usize,
) -> Result<(
    Vec<Vec<String>>,
    Vec<Vec<u64>>,
    Vec<BlobStats>,
    BlobStats,
    f64,
)>
where
    B: Blob,
    F: Fn() -> Result<B>,
{
    // Bootstrap immutable `g/ids.bin` (and `seal.json` if sealed) once into local disk cache,
    // measuring first-ever-run bootstrap separately from steady-state 2-round cold queries.
    let boot_t0 = Instant::now();
    let boot_blob = make_blob()?;
    let (_, boot_stats) = load_global_ids(&boot_blob)?;
    let boot_ms = boot_t0.elapsed().as_secs_f64() * 1e3;

    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let mut per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let blob = make_blob()?;
            let t0 = Instant::now();
            let (hits, stats, _) = cold_search_global(&blob, &item.q, k)?;
            let ns = t0.elapsed().as_nanos() as u64;
            per_query_ns[qi].push(ns);
            if r == 0 {
                results_ids[qi] = hits.into_iter().map(|h| h.id).collect();
                per_query_stats[qi] = stats;
            }
        }
    }
    Ok((
        results_ids,
        per_query_ns,
        per_query_stats,
        boot_stats,
        boot_ms,
    ))
}

fn cmd_query(args: &[String]) -> Result<()> {
    let mut store_dir: Option<PathBuf> = None;
    let mut url: Option<String> = None;
    let mut token_env = String::from(DEFAULT_TOKEN_ENV);
    let mut part_size: u64 = DEFAULT_PART_SIZE;
    #[cfg(feature = "seal")]
    let mut coalesce_gap: usize = DEFAULT_COALESCE_GAP_BYTES;
    #[cfg(not(feature = "seal"))]
    let mut coalesce_gap: usize = 0;
    let mut coalesce_gap_explicit = false;
    let mut routing_cache: Option<PathBuf> = None;
    let mut global_cache: Option<PathBuf> = None;
    let mut use_global = false;
    let mut queries_path: Option<PathBuf> = None;
    let mut split: Option<String> = None;
    let mut mode_str: Option<String> = None;
    let mut k: usize = 10;
    let mut repeat: usize = 1;
    let mut out_path: Option<PathBuf> = None;
    let mut cold = false;
    let mut limit: Option<usize> = None;
    let mut sealed = false;
    let mut key_file: Option<PathBuf> = None;
    let mut use_multi_query = false;
    let mut fusion_str = String::from("calibrated");
    let mut rrf_k: f32 = 20.0;
    let mut multi_weights: Vec<f32> = Vec::new();
    let mut needle_gate = true;
    let mut use_dense_ivf = false;
    let mut dense_qvecs_path: Option<PathBuf> = None;
    let mut dense_fusion_str = String::from("margin-rrf");
    let mut dense_weight: f32 = 0.50;
    let mut dense_rrf_k: f32 = 20.0;
    let mut dense_nprobe: Option<usize> = None;
    let mut dense_needle_gate = true;
    let mut project_filter: Option<String> = None;
    let mut repo_filter: Option<String> = None;
    let mut author_filter: Option<String> = None;
    let mut agent_filter: Option<String> = None;
    let mut tag_filters: Vec<String> = Vec::new();
    let mut since_raw: Option<String> = None;
    let mut until_raw: Option<String> = None;
    let mut include_superseded = false;
    let mut ttl_days: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb query (--store DIR | --url URL) --queries FILE --split SPLIT --mode kw|vec|hybrid --out FILE [--k 10] [--repeat 1] [--limit N] [--project NAME] [--repo REPO] [--author NAME] [--agent NAME] [--tag TAG]... [--since TIME] [--until TIME] [--include-superseded] [--ttl-days N]"
                );
                return Ok(());
            }
            "--store" => store_dir = Some(PathBuf::from(next_arg(args, &mut i, "--store")?)),
            "--url" => url = Some(next_arg(args, &mut i, "--url")?),
            "--token-env" => token_env = next_arg(args, &mut i, "--token-env")?,
            "--part-size" => {
                let s = next_arg(args, &mut i, "--part-size")?;
                part_size = parse_byte_size(&s)?;
            }
            "--coalesce-gap" => {
                let s = next_arg(args, &mut i, "--coalesce-gap")?;
                coalesce_gap = parse_byte_size(&s)? as usize;
                coalesce_gap_explicit = true;
            }
            "--routing-cache" => {
                routing_cache = Some(PathBuf::from(next_arg(args, &mut i, "--routing-cache")?))
            }
            "--global-cache" => {
                global_cache = Some(PathBuf::from(next_arg(args, &mut i, "--global-cache")?))
            }
            "--global" => use_global = true,
            "--queries" => {
                queries_path = Some(PathBuf::from(next_arg(args, &mut i, "--queries")?))
            }
            "--split" => split = Some(next_arg(args, &mut i, "--split")?),
            "--mode" => mode_str = Some(next_arg(args, &mut i, "--mode")?),
            "--k" => {
                let s = next_arg(args, &mut i, "--k")?;
                k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --k: {s}")))?;
            }
            "--repeat" => {
                let s = next_arg(args, &mut i, "--repeat")?;
                repeat = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --repeat: {s}")))?;
            }
            "--out" => out_path = Some(PathBuf::from(next_arg(args, &mut i, "--out")?)),
            "--cold" => cold = true,
            "--sealed" => sealed = true,
            "--key-file" => key_file = Some(PathBuf::from(next_arg(args, &mut i, "--key-file")?)),
            "--limit" => {
                let s = next_arg(args, &mut i, "--limit")?;
                limit = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --limit: {s}")))?,
                );
            }
            "--multi-query" => use_multi_query = true,
            "--fusion" => fusion_str = next_arg(args, &mut i, "--fusion")?,
            "--rrf-k" => {
                let s = next_arg(args, &mut i, "--rrf-k")?;
                rrf_k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --rrf-k: {s}")))?;
            }
            "--multi-weights" => {
                let s = next_arg(args, &mut i, "--multi-weights")?;
                multi_weights = parse_weights(&s)?;
            }
            "--no-needle-gate" => needle_gate = false,
            "--dense-ivf" => use_dense_ivf = true,
            "--dense-qvecs" => {
                dense_qvecs_path = Some(PathBuf::from(next_arg(args, &mut i, "--dense-qvecs")?));
                use_dense_ivf = true;
            }
            "--dense-fusion" => dense_fusion_str = next_arg(args, &mut i, "--dense-fusion")?,
            "--dense-weight" => {
                let s = next_arg(args, &mut i, "--dense-weight")?;
                dense_weight = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --dense-weight: {s}")))?;
            }
            "--dense-rrf-k" => {
                let s = next_arg(args, &mut i, "--dense-rrf-k")?;
                dense_rrf_k = s
                    .parse()
                    .map_err(|_| Error::InvalidInput(format!("invalid --dense-rrf-k: {s}")))?;
            }
            "--dense-nprobe" => {
                let s = next_arg(args, &mut i, "--dense-nprobe")?;
                dense_nprobe = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --dense-nprobe: {s}")))?,
                );
            }
            "--no-dense-needle-gate" => dense_needle_gate = false,
            "--project" => project_filter = Some(next_arg(args, &mut i, "--project")?),
            "--repo" => repo_filter = Some(next_arg(args, &mut i, "--repo")?),
            "--author" => author_filter = Some(next_arg(args, &mut i, "--author")?),
            "--agent" => agent_filter = Some(next_arg(args, &mut i, "--agent")?),
            "--tag" => tag_filters.push(next_arg(args, &mut i, "--tag")?),
            "--since" => since_raw = Some(next_arg(args, &mut i, "--since")?),
            "--until" => until_raw = Some(next_arg(args, &mut i, "--until")?),
            "--include-superseded" => include_superseded = true,
            "--ttl-days" => {
                let s = next_arg(args, &mut i, "--ttl-days")?;
                ttl_days = Some(
                    s.parse()
                        .map_err(|_| Error::InvalidInput(format!("invalid --ttl-days: {s}")))?,
                );
            }
            other => {
                return Err(Error::InvalidInput(format!("unknown query flag: {other}")));
            }
        }
        i += 1;
    }

    let target = StoreTarget::from_opts(store_dir, url, token_env, part_size)?;
    let queries_path =
        queries_path.ok_or_else(|| Error::InvalidInput("--queries required".into()))?;
    let split = split.ok_or_else(|| Error::InvalidInput("--split required".into()))?;
    let mode_str = mode_str.ok_or_else(|| Error::InvalidInput("--mode required".into()))?;
    let out_path = out_path.ok_or_else(|| Error::InvalidInput("--out required".into()))?;

    let mode = parse_mode(&mode_str)?;
    let fusion = parse_fusion(&fusion_str)?;
    let mq_opts = if use_multi_query {
        if use_global || cold {
            return Err(Error::InvalidInput(
                "--multi-query currently supports warm non-global query batches only".into(),
            ));
        }
        Some(MultiQueryOptions {
            mode,
            k,
            weights: multi_weights,
            fusion,
            rrf_k,
            needle_gate,
            sub_k: 0,
        })
    } else {
        None
    };
    let dense_opts = if use_dense_ivf {
        if use_global || cold {
            return Err(Error::InvalidInput(
                "--dense-ivf currently supports warm non-global query batches only".into(),
            ));
        }
        Some(DenseFusionOptions {
            mode: parse_dense_fusion(&dense_fusion_str)?,
            dense_weight,
            rrf_k: dense_rrf_k,
            nprobe: dense_nprobe,
            cand_k: 0,
            needle_gate: dense_needle_gate,
        })
    } else {
        None
    };
    let repeat = repeat.max(1);

    let mut queries = load_queries(&queries_path, &split, limit)?;
    let nq = queries.len();
    if let Some(ref qvp) = dense_qvecs_path {
        let qvs = load_batch_qvecs(qvp, nq)?;
        for (item, qv) in queries.iter_mut().zip(qvs.into_iter()) {
            item.qvec = Some(qv);
        }
    }

    let mut ids_bootstrap_json: Option<serde_json::Value> = None;

    let (results_ids, mut per_query_ns, per_query_stats, warm_load_stats, warm_load_ms) =
        if use_global {
            if mode != Mode::Keyword && mode != Mode::Vector {
                return Err(Error::InvalidInput(
                    "--global currently supports --mode kw or --mode vec".into(),
                ));
            }
            let eff_gap = if coalesce_gap_explicit { coalesce_gap } else { 0 };
            let cdir = global_cache.unwrap_or_else(default_global_cache_dir);
            let tkey = target_cache_key(&target, sealed);

            let (rids, pns, pstats, aux_stats, aux_ms) = if mode == Mode::Vector {
                match (&target, sealed, cold) {
                    (StoreTarget::Local(dir), false, true) => run_cold_global_vec_batch(
                        || {
                            GlobalVecCacheBlob::new(
                                GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey)?,
                                &cdir,
                                &tkey,
                            )
                        },
                        &queries,
                        k,
                        repeat,
                    )?,
                    (StoreTarget::Local(dir), false, false) => {
                        let t0 = Instant::now();
                        let store = GlobalVecStore::open(dir)?;
                        let open_ms = t0.elapsed().as_secs_f64() * 1e3;
                        run_warm_global_vec_batch(&store, &queries, k, repeat, dense_nprobe, open_ms)?
                    }
                    (StoreTarget::Http { url, token_env, part_size }, false, true) => {
                        let base = HttpBlob::from_env(url, token_env)?
                            .with_part_size(*part_size)
                            .with_coalesce_gap(eff_gap);
                        run_cold_global_vec_batch(
                            || {
                                GlobalVecCacheBlob::new(
                                    GlobalCacheBlob::new(base.fresh_handle(), &cdir, &tkey)?,
                                    &cdir,
                                    &tkey,
                                )
                            },
                            &queries,
                            k,
                            repeat,
                        )?
                    }
                    (StoreTarget::Http { url, token_env, part_size }, false, false) => {
                        let t0 = Instant::now();
                        let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                        let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                        let store = GlobalVecStore::open_blob(cached)?;
                        let open_ms = t0.elapsed().as_secs_f64() * 1e3;
                        run_warm_global_vec_batch(&store, &queries, k, repeat, dense_nprobe, open_ms)?
                    }
                    (_, true, _) => {
                        #[cfg(not(feature = "seal"))]
                        {
                            let _ = (key_file, eff_gap);
                            return Err(seal_disabled_err());
                        }
                        #[cfg(feature = "seal")]
                        {
                            let key = load_key_file(&key_file)?;
                            match (&target, cold) {
                                (StoreTarget::Local(dir), true) => run_cold_global_vec_batch(
                                    || {
                                        Ok(SealedBlob::new(
                                            GlobalVecCacheBlob::new(
                                                GlobalCacheBlob::new(
                                                    LocalBlob::open(dir),
                                                    &cdir,
                                                    &tkey,
                                                )?,
                                                &cdir,
                                                &tkey,
                                            )?,
                                            key.clone(),
                                        )
                                        .with_coalesce_gap(eff_gap))
                                    },
                                    &queries,
                                    k,
                                    repeat,
                                )?,
                                (StoreTarget::Local(dir), false) => {
                                    let t0 = Instant::now();
                                    let blob = SealedBlob::new(LocalBlob::open(dir), key)
                                        .with_coalesce_gap(eff_gap);
                                    let store = GlobalVecStore::open_blob(blob)?;
                                    let open_ms = t0.elapsed().as_secs_f64() * 1e3;
                                    run_warm_global_vec_batch(
                                        &store,
                                        &queries,
                                        k,
                                        repeat,
                                        dense_nprobe,
                                        open_ms,
                                    )?
                                }
                                (StoreTarget::Http { url, token_env, part_size }, true) => {
                                    let base = HttpBlob::from_env(url, token_env)?
                                        .with_part_size(*part_size)
                                        .with_coalesce_gap(eff_gap);
                                    run_cold_global_vec_batch(
                                        || {
                                            Ok(SealedBlob::new(
                                                GlobalVecCacheBlob::new(
                                                    GlobalCacheBlob::new(
                                                        base.fresh_handle(),
                                                        &cdir,
                                                        &tkey,
                                                    )?,
                                                    &cdir,
                                                    &tkey,
                                                )?,
                                                key.clone(),
                                            )
                                            .with_coalesce_gap(eff_gap))
                                        },
                                        &queries,
                                        k,
                                        repeat,
                                    )?
                                }
                                (StoreTarget::Http { url, token_env, part_size }, false) => {
                                    let t0 = Instant::now();
                                    let http = HttpBlob::from_env(url, token_env)?
                                        .with_part_size(*part_size);
                                    let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                                    let blob =
                                        SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                                    let store = GlobalVecStore::open_blob(blob)?;
                                    let open_ms = t0.elapsed().as_secs_f64() * 1e3;
                                    run_warm_global_vec_batch(
                                        &store,
                                        &queries,
                                        k,
                                        repeat,
                                        dense_nprobe,
                                        open_ms,
                                    )?
                                }
                            }
                        }
                    }
                }
            } else {
                match (&target, sealed, cold) {
                (StoreTarget::Local(dir), false, true) => run_cold_global_batch(
                    || GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey),
                    &queries,
                    k,
                    repeat,
                )?,
                (StoreTarget::Local(dir), false, false) => {
                    let store = GlobalStore::open(dir)?;
                    run_warm_global_batch(&store, &queries, k, repeat)?
                }
                (
                    StoreTarget::Http {
                        url,
                        token_env,
                        part_size,
                    },
                    false,
                    true,
                ) => {
                    let base = HttpBlob::from_env(url, token_env)?
                        .with_part_size(*part_size)
                        .with_coalesce_gap(eff_gap);
                    run_cold_global_batch(
                        || GlobalCacheBlob::new(base.fresh_handle(), &cdir, &tkey),
                        &queries,
                        k,
                        repeat,
                    )?
                }
                (
                    StoreTarget::Http {
                        url,
                        token_env,
                        part_size,
                    },
                    false,
                    false,
                ) => {
                    let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                    let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                    let store = GlobalStore::open_blob(cached)?;
                    run_warm_global_batch(&store, &queries, k, repeat)?
                }
                (_, true, _) => {
                    #[cfg(not(feature = "seal"))]
                    {
                        let _ = (key_file, eff_gap);
                        return Err(seal_disabled_err());
                    }
                    #[cfg(feature = "seal")]
                    {
                        let key = load_key_file(&key_file)?;
                        match (&target, cold) {
                            (StoreTarget::Local(dir), true) => run_cold_global_batch(
                                || {
                                    Ok(SealedBlob::new(
                                        GlobalCacheBlob::new(LocalBlob::open(dir), &cdir, &tkey)?,
                                        key.clone(),
                                    )
                                    .with_coalesce_gap(eff_gap))
                                },
                                &queries,
                                k,
                                repeat,
                            )?,
                            (StoreTarget::Local(dir), false) => {
                                let blob = SealedBlob::new(LocalBlob::open(dir), key)
                                    .with_coalesce_gap(eff_gap);
                                let store = GlobalStore::open_blob(blob)?;
                                run_warm_global_batch(&store, &queries, k, repeat)?
                            }
                            (
                                StoreTarget::Http {
                                    url,
                                    token_env,
                                    part_size,
                                },
                                true,
                            ) => {
                                let base = HttpBlob::from_env(url, token_env)?
                                    .with_part_size(*part_size)
                                    .with_coalesce_gap(eff_gap);
                                run_cold_global_batch(
                                    || {
                                        Ok(SealedBlob::new(
                                            GlobalCacheBlob::new(
                                                base.fresh_handle(),
                                                &cdir,
                                                &tkey,
                                            )?,
                                            key.clone(),
                                        )
                                        .with_coalesce_gap(eff_gap))
                                    },
                                    &queries,
                                    k,
                                    repeat,
                                )?
                            }
                            (
                                StoreTarget::Http {
                                    url,
                                    token_env,
                                    part_size,
                                },
                                false,
                            ) => {
                                let http =
                                    HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                                let cached = GlobalCacheBlob::new(http, &cdir, &tkey)?;
                                let blob = SealedBlob::new(cached, key).with_coalesce_gap(eff_gap);
                                let store = GlobalStore::open_blob(blob)?;
                                run_warm_global_batch(&store, &queries, k, repeat)?
                            }
                        }
                    }
                }
            }
            };

            if cold {
                ids_bootstrap_json = Some(json!({
                    "ms": aux_ms,
                    "gets": aux_stats.gets,
                    "rounds": aux_stats.rounds,
                    "bytes": aux_stats.bytes,
                    "cache_hit": aux_stats.rounds == 0,
                }));
                (rids, pns, pstats, BlobStats::default(), 0.0)
            } else {
                (rids, pns, pstats, aux_stats, aux_ms)
            }
        } else {
            match (&target, sealed, cold) {
            (StoreTarget::Local(dir), false, true) => {
                if let Some(ref cdir) = routing_cache {
                    run_cold_batch(
                        || RoutingCacheBlob::new(LocalBlob::open(dir), cdir),
                        &queries,
                        mode,
                        k,
                        repeat,
                    )?
                } else {
                    run_cold_batch(|| Ok(LocalBlob::open(dir)), &queries, mode, k, repeat)?
                }
            }
            (StoreTarget::Local(dir), false, false) if dir.join("state.json").exists() => {
                let warm_t0 = Instant::now();
                let mut log = excellentdb::log::LogStore::open(dir)?;
                let now = excellentdb::log::now_unix_ms();
                let opts = excellentdb::log::SearchOptions {
                    project: project_filter,
                    repo: repo_filter,
                    author: author_filter,
                    agent: agent_filter,
                    tags: tag_filters,
                    since_ms: since_raw
                        .as_deref()
                        .map(|s| excellentdb::log::parse_time_ms(s, now))
                        .transpose()?,
                    until_ms: until_raw
                        .as_deref()
                        .map(|s| excellentdb::log::parse_until_ms(s, now))
                        .transpose()?,
                    include_superseded,
                    ttl_days,
                    include_expired: false,
                    as_of_ms: Some(now),
                };
                if let Some(first) = queries.first() {
                    let _ = log.search_with_options(&first.q, mode, k, &opts)?;
                }
                let warm_load_ms = warm_t0.elapsed().as_secs_f64() * 1e3;
                let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
                let mut per_query_ns: Vec<Vec<u64>> =
                    (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
                let per_query_stats = vec![BlobStats::default(); nq];
                for r in 0..repeat {
                    for (qi, item) in queries.iter().enumerate() {
                        let t0 = Instant::now();
                        let hits = log.search_with_options(&item.q, mode, k, &opts)?;
                        let ns = t0.elapsed().as_nanos() as u64;
                        per_query_ns[qi].push(ns);
                        if r == 0 {
                            results_ids[qi] = hits.into_iter().map(|h| h.entry.id).collect();
                        }
                    }
                }
                (
                    results_ids,
                    per_query_ns,
                    per_query_stats,
                    BlobStats::default(),
                    warm_load_ms,
                )
            }
            (StoreTarget::Local(dir), false, false) => {
                let store = MultiStore::open(dir)?;
                run_warm_batch_opts(
                    &store,
                    &queries,
                    mode,
                    k,
                    repeat,
                    mq_opts.as_ref(),
                    dense_opts.as_ref(),
                    repo_filter.as_deref(),
                )?
            }
            (
                StoreTarget::Http {
                    url,
                    token_env,
                    part_size,
                },
                false,
                true,
            ) => {
                let base = HttpBlob::from_env(url, token_env)?
                    .with_part_size(*part_size)
                    .with_coalesce_gap(coalesce_gap);
                if let Some(ref cdir) = routing_cache {
                    run_cold_batch(
                        || RoutingCacheBlob::new(base.fresh_handle(), cdir),
                        &queries,
                        mode,
                        k,
                        repeat,
                    )?
                } else {
                    run_cold_batch(|| Ok(base.fresh_handle()), &queries, mode, k, repeat)?
                }
            }
            (
                StoreTarget::Http {
                    url,
                    token_env,
                    part_size,
                },
                false,
                false,
            ) => {
                let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                let store = MultiStore::open_blob(http)?;
                run_warm_batch_opts(
                    &store,
                    &queries,
                    mode,
                    k,
                    repeat,
                    mq_opts.as_ref(),
                    dense_opts.as_ref(),
                    repo_filter.as_deref(),
                )?
            }
            (_, true, _) => {
                #[cfg(not(feature = "seal"))]
                {
                    let _ = (key_file, coalesce_gap, routing_cache);
                    return Err(seal_disabled_err());
                }
                #[cfg(feature = "seal")]
                {
                    let key = load_key_file(&key_file)?;
                    match (&target, cold) {
                        (StoreTarget::Local(dir), true) => {
                            if let Some(ref cdir) = routing_cache {
                                run_cold_batch(
                                    || {
                                        Ok(SealedBlob::new(
                                            RoutingCacheBlob::new(LocalBlob::open(dir), cdir)?,
                                            key.clone(),
                                        )
                                        .with_coalesce_gap(coalesce_gap))
                                    },
                                    &queries,
                                    mode,
                                    k,
                                    repeat,
                                )?
                            } else {
                                run_cold_batch(
                                    || {
                                        Ok(SealedBlob::new(LocalBlob::open(dir), key.clone())
                                            .with_coalesce_gap(coalesce_gap))
                                    },
                                    &queries,
                                    mode,
                                    k,
                                    repeat,
                                )?
                            }
                        }
                        (StoreTarget::Local(dir), false) => {
                            let blob = SealedBlob::new(LocalBlob::open(dir), key)
                                .with_coalesce_gap(coalesce_gap);
                            let store = MultiStore::open_blob(blob)?;
                            run_warm_batch_opts(
                    &store,
                    &queries,
                    mode,
                    k,
                    repeat,
                    mq_opts.as_ref(),
                    dense_opts.as_ref(),
                    repo_filter.as_deref(),
                )?
                        }
                        (
                            StoreTarget::Http {
                                url,
                                token_env,
                                part_size,
                            },
                            true,
                        ) => {
                            let base = HttpBlob::from_env(url, token_env)?
                                .with_part_size(*part_size)
                                .with_coalesce_gap(coalesce_gap);
                            if let Some(ref cdir) = routing_cache {
                                run_cold_batch(
                                    || {
                                        Ok(SealedBlob::new(
                                            RoutingCacheBlob::new(base.fresh_handle(), cdir)?,
                                            key.clone(),
                                        )
                                        .with_coalesce_gap(coalesce_gap))
                                    },
                                    &queries,
                                    mode,
                                    k,
                                    repeat,
                                )?
                            } else {
                                run_cold_batch(
                                    || {
                                        Ok(SealedBlob::new(base.fresh_handle(), key.clone())
                                            .with_coalesce_gap(coalesce_gap))
                                    },
                                    &queries,
                                    mode,
                                    k,
                                    repeat,
                                )?
                            }
                        }
                        (
                            StoreTarget::Http {
                                url,
                                token_env,
                                part_size,
                            },
                            false,
                        ) => {
                            let http =
                                HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
                            let blob = SealedBlob::new(http, key).with_coalesce_gap(coalesce_gap);
                            let store = MultiStore::open_blob(blob)?;
                            run_warm_batch_opts(
                    &store,
                    &queries,
                    mode,
                    k,
                    repeat,
                    mq_opts.as_ref(),
                    dense_opts.as_ref(),
                    repo_filter.as_deref(),
                )?
                        }
                    }
                }
            }
        }
    };

    let mut json_results = Vec::with_capacity(nq);
    let mut json_timings = Vec::with_capacity(nq);
    for (qi, item) in queries.iter().enumerate() {
        let med_ns = median_u64(&mut per_query_ns[qi]);
        let st = per_query_stats[qi];
        json_results.push(json!({
            "qid": item.qid,
            "ids": results_ids[qi],
        }));
        json_timings.push(json!({
            "qid": item.qid,
            "ns": med_ns,
            "gets": st.gets,
            "rounds": st.rounds,
            "bytes": st.bytes,
        }));
    }

    let mut output = json!({
        "results": json_results,
        "timings": json_timings,
        "warm_load": {
            "ms": warm_load_ms,
            "gets": warm_load_stats.gets,
            "rounds": warm_load_stats.rounds,
            "bytes": warm_load_stats.bytes,
        },
    });
    if let Some(boot) = ids_bootstrap_json {
        output["ids_bootstrap"] = boot;
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let out_file = File::create(&out_path)?;
    serde_json::to_writer(out_file, &output)?;
    Ok(())
}

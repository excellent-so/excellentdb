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
    StoreKey, DEFAULT_COALESCE_GAP_BYTES, DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE,
    DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE, DEFAULT_INDEX_SEAL_BLOCK_SIZE, DEFAULT_SEAL_BLOCK_SIZE,
    SEAL_META_FILE,
};
use excellentdb::{
    active_codec_name, build_assoc_from_jsonl, build_global_index_streaming, cold_search,
    cold_search_global, default_global_cache_dir, fetch_global_hit_text,
    finalize_sharded_from_sidecars, get_doc, ingest_jsonl, ingest_jsonl_sharded,
    ingest_reader_sharded, ingest_reader_single_shard, load_global_ids, local_target_cache_key,
    scan_boilerplate_jsonl, scan_boilerplate_reader, upload_dir_to_http_with_options,
    AssocBuildConfig, AssocMethod, AssocModel, Blob, BlobSink, BlobStats, BoilerplateTable, Error,
    GlobalBuildOptions, GlobalCacheBlob, GlobalHit, GlobalQueryDiag, GlobalStore, HttpBlob,
    HttpBlobSink, HttpUploadOptions, IngestOptions, LocalBlob, LocalDirSink, Mode, MultiStore,
    Query, Result, RoutingCacheBlob, ShardOptions, DEFAULT_BLOOM_MAX_BYTES,
    DEFAULT_GLOBAL_PREFIX_BLOCKS, DEFAULT_MAX_LOCAL_GIB, DEFAULT_PART_SIZE, DEFAULT_SHARD_BYTES,
    DEFAULT_SLOTS_SHARD_TARGET_BYTES, DEFAULT_SLOTS_SHARD_THRESHOLD_BYTES, DEFAULT_TOKEN_ENV,
    MAX_GLOBAL_BUILD_CONCURRENCY,
};

struct QueryItem {
    qid: i64,
    q: String,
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
  mcp               The MCP server your agents write to and search

LARGE ARCHIVES:
  scan-boilerplate  Scan JSONL traces once (user turns only) to build global boilerplate.bin
  ingest            Ingest JSONL traces into a store directory (with lossless roundtrip check)
  ingest-shard      Ingest JSONL traces from FILE|- into ONE standalone shard + compact sidecar
  finalize-sharded  Build global manifest.json, routing.bin, trigrams.bin from shard sidecars
  build-global      Build global keyword index (g/slots.bin, g/post.bin, g/ids.bin) from shards
  seal-store        Create a client-side XChaCha20-Poly1305 sealed copy (32 MiB parts by default)
  r2-upload         Upload a local store or shard directory to an R2-compatible Worker (resumable)
  search            Run a single ad-hoc query against a store (kw | vec | hybrid)
  get               Retrieve a full trace losslessly by document ID
  stats             Show store metadata, index counts, and per-file size breakdown
  query             Run a batch query benchmark file (used by bench.py)
  help              Show this help message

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

OPTIONS (ingest-shard):
  --input FILE|-         JSONL file path or '-' to stream from stdin (required)
  --out DIR              Output single shard directory (required)
  --shard-name NAME      Logical shard name, e.g. shard-0001 (required)
  --sidecar FILE         Output compact sidecar metadata path (required)
  --boilerplate FILE     Precomputed global boilerplate.bin from `excellentdb scan-boilerplate` (required)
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
  --load-factor N        Slot table load factor percent 25..=60 (default: 50)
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
  --mode MODE            kw | vec | hybrid (default: hybrid)
  --k N                  Number of results to return (default: 10)
  --cold                 Run uncached cold Blob read path and print I/O stats
  --global               Use the global keyword index (g/slots.bin, g/post.bin, g/ids.bin)
  --global-cache DIR     Local disk cache dir for immutable g/ids.bin (keyed by store_id)
  --fetch-text           (search --global) Optional 3rd step: fetch hit text (not counted in rounds)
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
            print_help();
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("excellentdb {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "setup" => cli::setup::run(&args[2..]),
        "import" => cli::import::run(&args[2..]),
        "mcp" => cli::mcp::run(&args[2..]),
        "ingest" => cmd_ingest(&args[2..]),
        "scan-boilerplate" => cmd_scan_boilerplate(&args[2..]),
        "build-assoc" => cmd_build_assoc(&args[2..]),
        "ingest-shard" => cmd_ingest_shard(&args[2..]),
        "finalize-sharded" => cmd_finalize_sharded(&args[2..]),
        "build-global" => cmd_build_global(&args[2..]),
        "seal-store" => cmd_seal_store(&args[2..]),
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

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb ingest --input FILE|- --store DIR [--shard-bytes N] [--bloom-bytes N] [--boilerplate FILE] [--assoc FILE]"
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
    let ingest_opts = IngestOptions {
        boilerplate,
        assoc,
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

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb ingest-shard --input FILE|- --out DIR --shard-name NAME --sidecar FILE [--bloom-bytes 64K] [--boilerplate FILE] [--assoc FILE]"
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

    let opts = ShardOptions {
        ingest: IngestOptions {
            boilerplate,
            assoc,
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
                    "usage: excellentdb build-global (--src DIR | --src-url URL) (--dst DIR | --dst-url URL) [--key-file FILE] [--token-env {DEFAULT_TOKEN_ENV}] [--max-local-gib 3] [--part-size 32M] [--src-part-size 32M] [--concurrency 8] [--no-resume] [--no-verify] [--prefix-blocks 64] [--load-factor 50] [--slots-shard-gib 2.5] [--slots-shard-target-mib 256] [--store-id HEX]"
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
            hits.iter()
                .map(|h| fetch_global_hit_text(&blob, h).map(Some))
                .collect::<Result<Vec<_>>>()?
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
    let mut mode_str = String::from("hybrid");
    let mut mode_explicit = false;
    let mut k: usize = 10;
    let mut cold = false;
    let mut as_json = false;
    let mut sealed = false;
    let mut key_file: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: excellentdb search (--store DIR | --url URL [--token-env VAR] [--part-size 32M]) --q \"TEXT\" [--mode kw|vec|hybrid] [--k 10] [--cold] [--global [--global-cache DIR] [--fetch-text]] [--sealed --key-file FILE] [--coalesce-gap N] [--routing-cache DIR] [--json]"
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
            "--json" => as_json = true,
            other => {
                return Err(Error::InvalidInput(format!("unknown search flag: {other}")));
            }
        }
        i += 1;
    }

    let target = StoreTarget::from_opts(store_dir, url, token_env, part_size)?;
    let q = q.ok_or_else(|| Error::InvalidInput("--q required".into()))?;
    if use_global && !mode_explicit {
        mode_str = String::from("kw");
    }
    let mode = parse_mode(&mode_str)?;

    if use_global {
        if mode != Mode::Keyword {
            return Err(Error::InvalidInput(
                "--global currently supports --mode kw only (Stage 2)".into(),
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
                let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
                            let http =
                                HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
            let hits = store.search(&query)?;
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
            let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
            let hits = store.search(&query)?;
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
                        let hits = store.search(&query)?;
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
                        let http = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
                        let hits = store.search(&query)?;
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
        let out = json!({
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
    as_json: bool,
) -> Result<()> {
    if !mst.is_sharded {
        let st = &mst.shards[0].1;
        if as_json {
            let mut files_map = serde_json::Map::new();
            for (name, sz) in &st.files {
                files_map.insert(name.clone(), json!(sz));
            }
            let out = json!({
                "store": store_label,
                "sharded": false,
                "codec": active_codec_name(),
                "docs": st.docs,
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
                "files": files_map,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            println!("Store:          {store_label}");
            println!("Codec:          {}", active_codec_name());
            println!("Documents:      {}", st.docs);
            println!(
                "Avg doc len:    {:.1} (role-weighted tokens)",
                st.avg_weighted_doc_len
            );
            println!(
                "Dictionary:     {} blocks ({} terms/block, inline df<={})",
                st.dict_blocks, st.dict_block_size, st.inline_posting_max_df
            );
            println!(
                "Chunk store:    {} compressed blocks, {}B trained zstd dict",
                st.chunk_blocks, st.zstd_dict_bytes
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
            "sharded": true,
            "codec": active_codec_name(),
            "num_shards": mst.shards.len(),
            "docs": mst.total_docs,
            "avg_weighted_doc_len": mst.avg_weighted_doc_len,
            "total_bytes": mst.total_bytes,
            "root_bytes": mst.root_bytes,
            "shards": shards_json,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!("Store:          {store_label} (sharded)");
        println!("Codec:          {}", active_codec_name());
        println!("Shards:         {}", mst.shards.len());
        println!("Documents:      {}", mst.total_docs);
        println!(
            "Avg doc len:    {:.1} (role-weighted tokens)",
            mst.avg_weighted_doc_len
        );
        println!(
            "Total size:     {} bytes ({:.2} MB; root metadata/routing {} bytes)",
            mst.total_bytes,
            mst.total_bytes as f64 / 1e6,
            mst.root_bytes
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
                    "usage: excellentdb stats (--store DIR | --url URL [--token-env VAR] [--part-size 32M]) [--sealed --key-file FILE] [--json]"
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

    let target = StoreTarget::from_opts(store_dir, url, token_env, part_size)?;
    let label = target.label();
    let mst = match (&target, sealed) {
        (StoreTarget::Local(dir), false) => MultiStore::open(dir)?.stats()?,
        (
            StoreTarget::Http {
                url,
                token_env,
                part_size,
            },
            false,
        ) => MultiStore::open_blob(HttpBlob::from_env(url, token_env)?.with_part_size(*part_size))?
            .stats()?,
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
                    StoreTarget::Local(dir) => MultiStore::open_sealed(dir, key)?.stats()?,
                    StoreTarget::Http {
                        url,
                        token_env,
                        part_size,
                    } => MultiStore::open_sealed_blob(
                        HttpBlob::from_env(url, token_env)?.with_part_size(*part_size),
                        key,
                    )?
                    .stats()?,
                }
            }
        }
    };

    print_stats_output(&label, &mst, as_json)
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
        out.push(QueryItem { qid, q });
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

fn run_warm_batch<B: Blob>(
    store: &MultiStore<B>,
    queries: &[QueryItem],
    mode: Mode,
    k: usize,
    repeat: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<u64>>, Vec<BlobStats>, BlobStats, f64)> {
    let nq = queries.len();
    let mut results_ids: Vec<Vec<String>> = vec![Vec::new(); nq];
    let mut per_query_ns: Vec<Vec<u64>> = (0..nq).map(|_| Vec::with_capacity(repeat)).collect();
    let per_query_stats: Vec<BlobStats> = vec![BlobStats::default(); nq];

    let warm_t0 = Instant::now();
    if let Some(first) = queries.first() {
        let _ = store.search(&Query::new(first.q.clone(), mode, k))?;
    }
    let warm_load_ms = warm_t0.elapsed().as_secs_f64() * 1e3;
    let warm_load_stats = store.blob().stats();

    for r in 0..repeat {
        for (qi, item) in queries.iter().enumerate() {
            let query = Query::new(item.q.clone(), mode, k);
            let t0 = Instant::now();
            let hits = store.search(&query)?;
            let ns = t0.elapsed().as_nanos() as u64;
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

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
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
    let repeat = repeat.max(1);

    let queries = load_queries(&queries_path, &split, limit)?;
    let nq = queries.len();

    let mut ids_bootstrap_json: Option<serde_json::Value> = None;

    let (results_ids, mut per_query_ns, per_query_stats, warm_load_stats, warm_load_ms) =
        if use_global {
            if mode != Mode::Keyword {
                return Err(Error::InvalidInput(
                    "--global currently supports --mode kw only (Stage 2)".into(),
                ));
            }
            let eff_gap = if coalesce_gap_explicit { coalesce_gap } else { 0 };
            let cdir = global_cache.unwrap_or_else(default_global_cache_dir);
            let tkey = target_cache_key(&target, sealed);

            let (rids, pns, pstats, aux_stats, aux_ms) = match (&target, sealed, cold) {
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
                    let base = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
                                let base =
                                    HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
            (StoreTarget::Local(dir), false, false) => {
                let store = MultiStore::open(dir)?;
                run_warm_batch(&store, &queries, mode, k, repeat)?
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
                let base = HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
                run_warm_batch(&store, &queries, mode, k, repeat)?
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
                            run_warm_batch(&store, &queries, mode, k, repeat)?
                        }
                        (
                            StoreTarget::Http {
                                url,
                                token_env,
                                part_size,
                            },
                            true,
                        ) => {
                            let base =
                                HttpBlob::from_env(url, token_env)?.with_part_size(*part_size);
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
                            run_warm_batch(&store, &queries, mode, k, repeat)?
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

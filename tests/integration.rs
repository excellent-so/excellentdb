// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use excellentdb::{
    cold_search, get_doc, ingest_reader_sharded, ingest_sharded, Blob, BlobStats, IngestOptions,
    LocalBlob, Mode, MultiStore, Query, ReadReq, Result, ShardOptions, Step, Store, Trace,
};

static NEXT_TMP_ID: AtomicUsize = AtomicUsize::new(0);

fn fresh_temp_dir(prefix: &str) -> PathBuf {
    let n = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "excellentdb-it-{prefix}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct CountingBlobWrapper<B: Blob> {
    inner: B,
    batches: AtomicUsize,
}

impl<B: Blob> Blob for CountingBlobWrapper<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        self.batches.fetch_add(1, Ordering::Relaxed);
        self.inner.read_batch(reqs)
    }

    fn blob_len(&self, name: &str) -> Result<u64> {
        self.inner.blob_len(name)
    }

    fn stats(&self) -> BlobStats {
        self.inner.stats()
    }
}

fn synthetic_traces() -> Vec<Trace> {
    let sys = "You are an autonomous software engineering assistant working in a repository.";
    vec![
        Trace {
            id: "trace-oauth".into(),
            repo: "acme/auth-gateway".into(),
            steps: vec![
                Step {
                    role: "system".into(),
                    text: sys.into(),
                },
                Step {
                    role: "user".into(),
                    text: "Fix PKCE token refresh expiry jitter in oauth2_callback_handler".into(),
                },
                Step {
                    role: "assistant".into(),
                    text: "Inspecting oauth2_callback_handler and clock_skew_tolerance constants."
                        .into(),
                },
                Step {
                    role: "tool".into(),
                    text: "pytest tests/test_oauth_pkce.py -> 14 passed in 0.42s".into(),
                },
            ],
        },
        Trace {
            id: "trace-parquet".into(),
            repo: "acme/lakehouse-io".into(),
            steps: vec![
                Step {
                    role: "system".into(),
                    text: sys.into(),
                },
                Step {
                    role: "user".into(),
                    text: "Resolve dictionary page overflow when writing zstd parquet row groups"
                        .into(),
                },
                Step {
                    role: "assistant".into(),
                    text: "Switching column writer fallback to plain encoding after 1 MiB dict cap."
                        .into(),
                },
                Step {
                    role: "tool".into(),
                    text: "cargo test parquet_dict_overflow_regression -> ok".into(),
                },
            ],
        },
        Trace {
            id: "trace-sql".into(),
            repo: "acme/query-planner".into(),
            steps: vec![
                Step {
                    role: "system".into(),
                    text: sys.into(),
                },
                Step {
                    role: "user".into(),
                    text: "Eliminate cartesian product join when pushing down predicate filters"
                        .into(),
                },
                Step {
                    role: "assistant".into(),
                    text: "Rewrote predicate_pushdown_pass to preserve inner join equivalence classes."
                        .into(),
                },
                Step {
                    role: "tool".into(),
                    text: "EXPLAIN ANALYZE verified HashJoin cost dropped from 98000 to 142."
                        .into(),
                },
            ],
        },
        Trace {
            id: "trace-tls".into(),
            repo: "acme/edge-proxy".into(),
            steps: vec![
                Step {
                    role: "system".into(),
                    text: sys.into(),
                },
                Step {
                    role: "user".into(),
                    text: "Rotate expired intermediate x509 certificate chain on SNI reload".into(),
                },
                Step {
                    role: "assistant".into(),
                    text: "Updated tls_cert_reloader to atomically swap Arc<CertifiedKey>.".into(),
                },
                Step {
                    role: "tool".into(),
                    text: "openssl s_client handshake succeeded with TLSv1.3 cipher.".into(),
                },
            ],
        },
        Trace {
            id: "trace-mem".into(),
            repo: "acme/kv-engine".into(),
            steps: vec![
                Step {
                    role: "system".into(),
                    text: sys.into(),
                },
                Step {
                    role: "user".into(),
                    text: "Prevent arena allocator fragmentation during compaction tombstone sweep"
                        .into(),
                },
                Step {
                    role: "assistant".into(),
                    text: "Added slab_reclaim_watermark check before allocating new SSTable buffers."
                        .into(),
                },
                Step {
                    role: "tool".into(),
                    text: "RSS stabilized at 184 MiB across 50k compaction cycles.".into(),
                },
            ],
        },
    ]
}

#[test]
fn ingest_search_get_stats_and_custom_blob() {
    let dir = fresh_temp_dir("core");
    let traces = synthetic_traces();
    let expected_oauth = traces[0]
        .steps
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let ingest_stats = excellentdb::ingest(traces.into_iter(), &dir, &IngestOptions::default())
        .expect("ingest should succeed");
    assert_eq!(ingest_stats.docs, 5);
    assert!(ingest_stats.store_bytes > 0);

    // Warm Store API
    let store = Store::open(&dir).expect("open store");

    // 1. Keyword search (including underscore identifier splitting + rare needle)
    let kw_hits = store
        .search(&Query::new(
            "oauth2_callback_handler PKCE refresh",
            Mode::Keyword,
            3,
        ))
        .expect("kw search");
    assert!(!kw_hits.is_empty());
    assert_eq!(kw_hits[0].id, "trace-oauth");
    assert!(kw_hits[0].score > 0.0);

    // 2. Vector search
    let vec_hits = store
        .search(&Query::new(
            "parquet row groups dictionary page overflow zstd",
            Mode::Vector,
            3,
        ))
        .expect("vec search");
    assert!(!vec_hits.is_empty());
    assert_eq!(vec_hits[0].id, "trace-parquet");

    // 3. Hybrid search
    let hyb_hits = store
        .search(&Query::new(
            "predicate_pushdown_pass cartesian product HashJoin",
            Mode::Hybrid,
            3,
        ))
        .expect("hybrid search");
    assert!(!hyb_hits.is_empty());
    assert_eq!(hyb_hits[0].id, "trace-sql");
    assert!(hyb_hits[0].score > 0.0);

    // 4. Lossless get (present and missing)
    let got = store.get("trace-oauth").expect("get existing");
    assert_eq!(got.as_deref(), Some(expected_oauth.as_str()));
    assert_eq!(store.get("nonexistent-id").expect("get missing"), None);

    // 5. Store stats
    let st = store.stats().expect("stats");
    assert_eq!(st.docs, 5);
    assert!(st.total_bytes > 0);
    assert_eq!(st.files.len(), 8);
    assert!(st.files.iter().any(|(n, _)| n == excellentdb::PASSAGES_FILE));
    assert!(st.files.iter().any(|(n, _)| n == excellentdb::REPOS_FILE));

    // 6. Pluggable Blob trait + cold search
    let wrapped = CountingBlobWrapper {
        inner: LocalBlob::open(&dir),
        batches: AtomicUsize::new(0),
    };
    let (cold_hits, blob_stats) = cold_search(
        &wrapped,
        &Query::new("tls_cert_reloader SNI x509", Mode::Keyword, 3),
    )
    .expect("cold kw search");
    assert_eq!(cold_hits[0].id, "trace-tls");
    assert!(blob_stats.rounds >= 2 && blob_stats.rounds <= 3);
    assert!(blob_stats.gets >= 2);
    assert!(blob_stats.bytes > 0);
    assert_eq!(wrapped.batches.load(Ordering::Relaxed) as u64, blob_stats.rounds);

    // Also verify Store::open_blob works with custom Blob implementation
    let custom_store = Store::open_blob(wrapped).expect("open_blob");
    let got_mem = custom_store.get("trace-mem").expect("get via custom blob");
    assert!(got_mem
        .as_deref()
        .unwrap()
        .contains("slab_reclaim_watermark"));

    // MultiStore::open also accepts plain single-segment stores transparently
    let multi_plain = MultiStore::open(&dir).expect("MultiStore open plain");
    assert!(!multi_plain.is_sharded());
    assert_eq!(multi_plain.num_shards(), 1);
    let plain_hits = multi_plain
        .search(&Query::new("oauth2_callback_handler PKCE", Mode::Keyword, 3))
        .expect("plain multi kw");
    assert_eq!(plain_hits[0].id, "trace-oauth");
    assert_eq!(
        multi_plain.get("trace-oauth").expect("plain multi get").as_deref(),
        Some(expected_oauth.as_str())
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sharded_store_global_idf_bloom_cold_and_streaming() {
    let single_dir = fresh_temp_dir("single-ref");
    let sharded_dir = fresh_temp_dir("sharded");
    let stream_dir = fresh_temp_dir("stream-sharded");
    let traces = synthetic_traces();

    // Build single-segment reference store
    excellentdb::ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default())
        .expect("single ingest");
    let single_store = Store::open(&single_dir).expect("open single");

    // Build sharded store with tiny shard_bytes so every doc lands in its own shard (5 shards)
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 200,
        bloom_max_bytes: 4096,
    };
    let s_stats = ingest_sharded(traces.clone().into_iter(), &sharded_dir, &shard_opts)
        .expect("sharded ingest");
    assert_eq!(s_stats.docs, 5);
    assert!(s_stats.shards >= 4, "expected >=4 shards, got {}", s_stats.shards);
    assert!(sharded_dir.join("manifest.json").exists());
    assert!(sharded_dir.join("shard-0001").join("meta.bin").exists());

    // Each shard is a complete standalone single-segment store
    let shard1 = Store::open(sharded_dir.join("shard-0001")).expect("open standalone shard-0001");
    assert!(shard1.stats().expect("shard1 stats").docs >= 1);

    // MultiStore warm search across shards
    let multi = MultiStore::open(&sharded_dir).expect("open MultiStore");
    assert!(multi.is_sharded());
    assert_eq!(multi.num_shards(), s_stats.shards);
    assert_eq!(multi.total_docs(), 5);

    // Keyword scores with exact global IDF must match single-segment store closely
    let kw_q = Query::new("oauth2_callback_handler PKCE refresh", Mode::Keyword, 5);
    let ref_hits = single_store.search(&kw_q).expect("ref kw");
    let sh_hits = multi.search(&kw_q).expect("sharded kw");
    assert_eq!(ref_hits.len(), sh_hits.len());
    for (a, b) in ref_hits.iter().zip(sh_hits.iter()) {
        assert_eq!(a.id, b.id);
        assert!(
            (a.score - b.score).abs() < 1e-4,
            "BM25 score mismatch for {}: single={} sharded={}",
            a.id,
            a.score,
            b.score
        );
    }

    // Vector and hybrid search across shards
    let vec_hits = multi
        .search(&Query::new(
            "parquet row groups dictionary page overflow zstd",
            Mode::Vector,
            3,
        ))
        .expect("sharded vec");
    assert_eq!(vec_hits[0].id, "trace-parquet");

    let hyb_hits = multi
        .search(&Query::new(
            "predicate_pushdown_pass cartesian product HashJoin",
            Mode::Hybrid,
            3,
        ))
        .expect("sharded hybrid");
    assert_eq!(hyb_hits[0].id, "trace-sql");

    // Lossless get across every trace (both warm MultiStore and cold get_doc)
    let cold_blob = LocalBlob::open(&sharded_dir);
    for t in &traces {
        let expected = t
            .steps
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            multi.get(&t.id).expect("warm get").as_deref(),
            Some(expected.as_str())
        );
        assert_eq!(
            get_doc(&cold_blob, &t.id).expect("cold get").as_deref(),
            Some(expected.as_str())
        );
    }
    assert_eq!(multi.get("does-not-exist").expect("missing"), None);

    // Bloom filter must skip absent shards for a rare keyword query
    let diag = multi.diagnose_bloom("oauth2_callback_handler");
    assert_eq!(diag.total_shards, s_stats.shards);
    assert!(
        diag.bloom_skipped_shards >= s_stats.shards - 2,
        "expected Bloom to skip absent shards: {diag:?}"
    );

    // Cold keyword search on sharded store via Blob: <= 3 rounds, exact same ranking as warm
    let wrapped = CountingBlobWrapper {
        inner: LocalBlob::open(&sharded_dir),
        batches: AtomicUsize::new(0),
    };
    let (cold_hits, bstats) = cold_search(&wrapped, &kw_q).expect("cold sharded kw");
    assert_eq!(cold_hits.len(), sh_hits.len());
    for (a, b) in cold_hits.iter().zip(sh_hits.iter()) {
        assert_eq!(a.id, b.id);
        assert!((a.score - b.score).abs() < 1e-4);
    }
    assert!(
        bstats.rounds <= 3,
        "cold sharded kw should take <= 3 rounds, took {}",
        bstats.rounds
    );
    assert_eq!(wrapped.batches.load(Ordering::Relaxed) as u64, bstats.rounds);

    // Streaming reader (stdin simulation) produces identical searchable sharded store
    let mut jsonl = String::new();
    for t in &traces {
        let steps_json: Vec<serde_json::Value> = t
            .steps
            .iter()
            .map(|s| serde_json::json!({"r": s.role, "t": s.text}))
            .collect();
        let line = serde_json::json!({
            "id": t.id,
            "repo": t.repo,
            "steps": steps_json,
        });
        jsonl.push_str(&line.to_string());
        jsonl.push('\n');
    }
    let bp = Arc::new(
        excellentdb::scan_boilerplate_reader(Cursor::new(jsonl.as_bytes())).expect("scan boilerplate"),
    );
    let mut stream_shard_opts = shard_opts.clone();
    stream_shard_opts.ingest.boilerplate = Some(bp);
    let st_stats =
        ingest_reader_sharded(Cursor::new(jsonl.as_bytes()), &stream_dir, &stream_shard_opts)
            .expect("stream sharded ingest");
    assert_eq!(st_stats.docs, 5);
    assert!(st_stats.shards >= 4);
    let stream_multi = MultiStore::open(&stream_dir).expect("open stream MultiStore");
    let stream_hits = stream_multi.search(&kw_q).expect("stream kw");
    assert_eq!(stream_hits[0].id, "trace-oauth");
    let mst = stream_multi.stats().expect("multi stats");
    assert!(mst.is_sharded);
    assert_eq!(mst.total_docs, 5);

    let _ = fs::remove_dir_all(&single_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
    let _ = fs::remove_dir_all(&stream_dir);
}

#[cfg(feature = "seal")]
#[test]
fn sealed_store_sharded_and_single_roundtrip_tamper_moved_wrong_key() {
    use excellentdb::{
        seal_store_dir, SealOptions, SealedBlob, StoreKey, SEAL_BLOCK_OVERHEAD, SEAL_HEADER_LEN,
        SEAL_META_FILE,
    };

    let plain_dir = fresh_temp_dir("seal-plain");
    let sealed_dir = fresh_temp_dir("seal-enc");
    let single_plain = fresh_temp_dir("seal-single-plain");
    let single_sealed = fresh_temp_dir("seal-single-enc");

    // Create a multi-trace dataset with enough text per shard to cross 4 KiB block boundaries.
    let mut traces = synthetic_traces();
    for i in 0..40 {
        traces.push(Trace {
            id: format!("trace-extra-{i:02}"),
            repo: format!("acme/repo-{}", i % 4),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!(
                        "Investigate regression_{i:02} in module_alpha_{} with token_beta_{i:02}",
                        i % 7
                    ),
                },
                Step {
                    role: "tool".into(),
                    text: format!(
                        "{}\nUnique needle_{i:02}_end_marker",
                        format!("log line {i} payload_word_{i} ").repeat(120)
                    ),
                },
            ],
        });
    }

    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 25_000,
        bloom_max_bytes: 4096,
    };
    ingest_sharded(traces.clone().into_iter(), &plain_dir, &shard_opts).expect("sharded ingest");
    excellentdb::ingest(
        traces.clone().into_iter(),
        &single_plain,
        &IngestOptions::default(),
    )
    .expect("single ingest");

    let key = StoreKey::generate().expect("gen key");
    let wrong_key = StoreKey::generate().expect("gen wrong key");

    let opts = SealOptions {
        block_size: 4096,
        part_size: 0,
        store_id: None,
        object_block_sizes: std::collections::BTreeMap::new(),
    };
    let st = seal_store_dir(&plain_dir, &sealed_dir, &key, &opts).expect("seal sharded");
    assert!(st.sharded);
    assert!(st.sealed_bytes > st.plain_bytes);
    assert!(sealed_dir.join(SEAL_META_FILE).exists());
    // Ensure key material never appears in seal.json
    let seal_meta_str = fs::read_to_string(sealed_dir.join(SEAL_META_FILE)).unwrap();
    assert!(!seal_meta_str.contains(&format!("{:02x}", key.as_bytes()[0]).repeat(32)));

    let plain_multi = MultiStore::open(&plain_dir).expect("open plain");
    let sealed_multi = MultiStore::open_sealed(&sealed_dir, key.clone()).expect("open sealed");
    assert_eq!(plain_multi.num_shards(), sealed_multi.num_shards());
    assert_eq!(plain_multi.total_docs(), sealed_multi.total_docs());

    // Warm search (kw, vec, hybrid) must match plain store identically
    for (mode, qtext) in [
        (Mode::Keyword, "oauth2_callback_handler PKCE refresh"),
        (Mode::Keyword, "regression_17 token_beta_17"),
        (Mode::Vector, "parquet row groups dictionary page overflow zstd"),
        (Mode::Hybrid, "predicate_pushdown_pass cartesian product HashJoin"),
    ] {
        let q = Query::new(qtext, mode, 10);
        let p_hits = plain_multi.search(&q).expect("plain warm");
        let s_hits = sealed_multi.search(&q).expect("sealed warm");
        assert_eq!(p_hits.len(), s_hits.len(), "warm len mismatch for {mode:?} {qtext}");
        for (a, b) in p_hits.iter().zip(s_hits.iter()) {
            assert_eq!(a.id, b.id, "warm id mismatch for {mode:?} {qtext}");
            assert!((a.score - b.score).abs() < 1e-4, "warm score mismatch: {a:?} vs {b:?}");
        }

        // Cold search over SealedBlob must also match plain cold search identically in <= 3 rounds
        let plain_blob = LocalBlob::open(&plain_dir);
        let sealed_blob = SealedBlob::new(LocalBlob::open(&sealed_dir), key.clone());
        let (pc_hits, _) = cold_search(&plain_blob, &q).expect("plain cold");
        let (sc_hits, sc_stats) = cold_search(&sealed_blob, &q).expect("sealed cold");
        assert_eq!(pc_hits.len(), sc_hits.len(), "cold len mismatch for {mode:?} {qtext}");
        for (a, b) in pc_hits.iter().zip(sc_hits.iter()) {
            assert_eq!(a.id, b.id, "cold id mismatch for {mode:?} {qtext}");
            assert!((a.score - b.score).abs() < 1e-4, "cold score mismatch: {a:?} vs {b:?}");
        }
        assert!(
            sc_stats.rounds <= 3,
            "sealed cold {mode:?} should take <= 3 rounds, took {}",
            sc_stats.rounds
        );
    }

    // Lossless get through sealed store (warm + cold)
    let expected_oauth = traces[0]
        .steps
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        sealed_multi.get("trace-oauth").expect("sealed warm get").as_deref(),
        Some(expected_oauth.as_str())
    );
    let cold_sb = SealedBlob::new(LocalBlob::open(&sealed_dir), key.clone());
    assert_eq!(
        get_doc(&cold_sb, "trace-extra-35").expect("sealed cold get"),
        plain_multi.get("trace-extra-35").expect("plain get")
    );

    // Wrong key fails immediately on open_sealed and cold_search
    assert!(MultiStore::open_sealed(&sealed_dir, wrong_key.clone()).is_err());
    let wrong_sb = SealedBlob::new(LocalBlob::open(&sealed_dir), wrong_key.clone());
    assert!(cold_search(&wrong_sb, &Query::new("PKCE", Mode::Keyword, 5)).is_err());

    // Single-segment sealed store roundtrip
    let st_s = seal_store_dir(&single_plain, &single_sealed, &key, &opts).expect("seal single");
    assert!(!st_s.sharded);
    let single_ms = MultiStore::open_sealed(&single_sealed, key.clone()).expect("open single sealed");
    assert_eq!(
        single_ms
            .search(&Query::new("tls_cert_reloader SNI", Mode::Keyword, 5))
            .unwrap()[0]
            .id,
        "trace-tls"
    );

    // Tamper detection: flip 1 bit in shard-0001/docs.bin ciphertext
    let docs_path = sealed_dir.join("shard-0001").join("docs.bin");
    let orig_docs = fs::read(&docs_path).unwrap();
    let mut tampered = orig_docs.clone();
    tampered[SEAL_HEADER_LEN + 5] ^= 0x40;
    fs::write(&docs_path, &tampered).unwrap();
    let tampered_sb = SealedBlob::new(LocalBlob::open(&sealed_dir), key.clone());
    assert!(get_doc(&tampered_sb, "trace-oauth").is_err());
    fs::write(&docs_path, &orig_docs).unwrap();

    // Moved-block detection: copy shard-0001/meta.bin over shard-0002/meta.bin
    let s1_meta = fs::read(sealed_dir.join("shard-0001").join("meta.bin")).unwrap();
    let s2_meta_path = sealed_dir.join("shard-0002").join("meta.bin");
    let orig_s2_meta = fs::read(&s2_meta_path).unwrap();
    fs::write(&s2_meta_path, &s1_meta).unwrap();
    assert!(MultiStore::open_sealed(&sealed_dir, key.clone()).is_err());
    fs::write(&s2_meta_path, &orig_s2_meta).unwrap();

    // Intra-file block swap detection on a multi-block file (dict.bin or docs.bin)
    let stride = 4096 + SEAL_BLOCK_OVERHEAD;
    let dict_path = single_sealed.join("dict.bin");
    let orig_dict = fs::read(&dict_path).unwrap();
    if orig_dict.len() >= 2 * stride {
        let mut swapped = orig_dict.clone();
        swapped[0..stride].copy_from_slice(&orig_dict[stride..2 * stride]);
        swapped[stride..2 * stride].copy_from_slice(&orig_dict[0..stride]);
        fs::write(&dict_path, &swapped).unwrap();
        let swapped_ms = MultiStore::open_sealed(&single_sealed, key.clone()).unwrap();
        assert!(swapped_ms
            .search(&Query::new("PKCE", Mode::Keyword, 5))
            .is_err());
        fs::write(&dict_path, &orig_dict).unwrap();
    }

    let _ = fs::remove_dir_all(&plain_dir);
    let _ = fs::remove_dir_all(&sealed_dir);
    let _ = fs::remove_dir_all(&single_plain);
    let _ = fs::remove_dir_all(&single_sealed);
}

#[cfg(feature = "seal")]
#[test]
fn streaming_single_shard_seal_finalize_parted_and_routing_cache() {
    use std::collections::BTreeMap;
    use excellentdb::{
        finalize_sharded_from_sidecars, generate_store_id, ingest_reader_single_shard,
        seal_root_dir, seal_shard_dir, RoutingCacheBlob, SealOptions, SealedBlob, StoreKey,
    };

    let work = fresh_temp_dir("stream-parted");
    let plain_combined = work.join("plain_combined");
    let remote_dir = work.join("remote_parted");
    let cache_dir = work.join("routing_cache");
    let sidecar_dir = work.join("sidecars");
    fs::create_dir_all(&sidecar_dir).unwrap();
    fs::create_dir_all(&remote_dir).unwrap();

    // Build 2 JSONL batches representing 2 streamed shards.
    let mut traces = synthetic_traces();
    for i in 0..30 {
        traces.push(Trace {
            id: format!("trace-stream-{i:02}"),
            repo: format!("acme/svc-{}", i % 3),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Debug latency spike_{i:02} in worker_pool_{}", i % 5),
                },
                Step {
                    role: "tool".into(),
                    text: format!("trace payload_{i:02} ").repeat(80),
                },
            ],
        });
    }
    let to_jsonl = |slice: &[Trace]| -> Vec<u8> {
        let mut buf = Vec::new();
        for t in slice {
            let line = serde_json::json!({
                "id": t.id,
                "repo": t.repo,
                "steps": t.steps.iter().map(|s| serde_json::json!({"r": s.role, "t": s.text})).collect::<Vec<_>>()
            });
            buf.extend_from_slice(line.to_string().as_bytes());
            buf.push(b'\n');
        }
        buf
    };

    let split_at = traces.len() / 2;
    let jsonl1 = to_jsonl(&traces[..split_at]);
    let jsonl2 = to_jsonl(&traces[split_at..]);

    // Reference plain sharded store built in-place with the exact same shard split
    // (compare against our streaming single-shard + finalize pipeline).
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 1_000_000,
        bloom_max_bytes: 4096,
    };
    let key = StoreKey::generate().unwrap();
    let store_id = generate_store_id().unwrap();
    let seal_opts = SealOptions {
        block_size: 4096,
        part_size: 8192, // small part size forces multi-part objects
        store_id: Some(store_id),
        object_block_sizes: BTreeMap::new(),
    };

    let mut combined_jsonl = Vec::with_capacity(jsonl1.len() + jsonl2.len());
    combined_jsonl.extend_from_slice(&jsonl1);
    combined_jsonl.extend_from_slice(&jsonl2);
    let global_bp = Arc::new(
        excellentdb::scan_boilerplate_reader(Cursor::new(combined_jsonl.as_slice()))
            .expect("scan global boilerplate"),
    );
    let mut shard_opts = shard_opts;
    shard_opts.ingest.boilerplate = Some(global_bp);

    let mut all_sealed_sizes = BTreeMap::new();
    for (idx, payload) in [(1usize, &jsonl1), (2usize, &jsonl2)] {
        let sname = format!("shard-{idx:04}");
        let plain_shard = plain_combined.join(&sname);
        let sc_path = sidecar_dir.join(format!("{sname}.sc"));
        ingest_reader_single_shard(
            Cursor::new(payload.as_slice()),
            &plain_shard,
            &sname,
            &sc_path,
            &shard_opts,
        )
        .expect("ingest single shard");

        // Seal this shard into remote_dir/shard-XXXX with 8 KiB parts
        let sealed_shard = remote_dir.join(&sname);
        let st = seal_shard_dir(&plain_shard, &sealed_shard, &sname, &key, store_id, &seal_opts)
            .expect("seal shard");
        for (k, v) in st.object_sizes {
            all_sealed_sizes.insert(k, v);
        }
    }

    // Finalize global manifest.json + routing.bin + trigrams.bin from sidecars only
    let sc_paths = vec![
        sidecar_dir.join("shard-0001.sc"),
        sidecar_dir.join("shard-0002.sc"),
    ];
    finalize_sharded_from_sidecars(&sc_paths, &plain_combined, shard_opts.shard_bytes)
        .expect("finalize plain");

    let root_plain = work.join("root_plain");
    finalize_sharded_from_sidecars(&sc_paths, &root_plain, shard_opts.shard_bytes)
        .expect("finalize root only");
    seal_root_dir(
        &root_plain,
        &remote_dir,
        &key,
        store_id,
        true,
        &all_sealed_sizes,
        &seal_opts,
    )
    .expect("seal root");

    // Verify parted sealed store matches plain combined store identically on warm & cold queries!
    let plain_ms = MultiStore::open(&plain_combined).expect("open plain");
    let sealed_ms = MultiStore::open_sealed(&remote_dir, key.clone()).expect("open parted sealed");
    assert_eq!(plain_ms.total_docs(), sealed_ms.total_docs());
    assert_eq!(plain_ms.num_shards(), 2);

    for (mode, qtext) in [
        (Mode::Keyword, "oauth2_callback_handler PKCE"),
        (Mode::Keyword, "spike_22 worker_pool_2"),
        (Mode::Vector, "parquet dictionary page overflow zstd"),
        (Mode::Hybrid, "predicate_pushdown_pass HashJoin"),
    ] {
        let q = Query::new(qtext, mode, 10);
        let ph = plain_ms.search(&q).unwrap();
        let sh = sealed_ms.search(&q).unwrap();
        assert_eq!(ph.len(), sh.len());
        for (a, b) in ph.iter().zip(sh.iter()) {
            assert_eq!(a.id, b.id);
            assert!((a.score - b.score).abs() < 1e-4);
        }

        // Cold search without routing cache -> <= 3 rounds, identical to plain cold search
        let (pch, _) = cold_search(&LocalBlob::open(&plain_combined), &q).unwrap();
        let sb = SealedBlob::new(LocalBlob::open(&remote_dir), key.clone());
        let (ch, cst) = cold_search(&sb, &q).unwrap();
        assert_eq!(ch.len(), pch.len());
        for (a, b) in ch.iter().zip(pch.iter()) {
            assert_eq!(a.id, b.id);
            assert!((a.score - b.score).abs() < 1e-4);
        }
        assert!(cst.rounds <= 3);
    }

    // Verify RoutingCacheBlob eliminates Round 1 (drops 3 rounds -> 2 rounds on 2nd query!)
    let q_kw = Query::new("spike_22 worker_pool_2", Mode::Keyword, 10);
    let sb1 = SealedBlob::new(
        RoutingCacheBlob::new(LocalBlob::open(&remote_dir), &cache_dir).unwrap(),
        key.clone(),
    );
    let (h1, st1) = cold_search(&sb1, &q_kw).unwrap();
    assert_eq!(st1.rounds, 3); // 1st query populates cache

    let sb2 = SealedBlob::new(
        RoutingCacheBlob::new(LocalBlob::open(&remote_dir), &cache_dir).unwrap(),
        key.clone(),
    );
    let (h2, st2) = cold_search(&sb2, &q_kw).unwrap();
    assert_eq!(h1.len(), h2.len());
    assert_eq!(h1[0].id, h2[0].id);
    assert_eq!(st2.rounds, 2, "routing cache should eliminate Round 1");
    assert!(st2.gets < st1.gets);
    assert!(st2.bytes < st1.bytes);

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn boilerplate_suppression_and_two_field_bm25f_ranking() {
    let dir = fresh_temp_dir("boilerplate_bm25f");
    let shared_preamble = "AGENTS.md instructions for workspace rules: always follow strict \
        engineering discipline, never push to main, verify every change with tests, keep commits \
        small and readable, and record evidence before finishing.";

    let mut traces = Vec::new();
    // 25 sessions sharing the same boilerplate preamble; distractors also mention target terms
    // repeatedly inside short tool-output bodies.
    for i in 0..25 {
        let user_prompt = if i == 17 {
            format!(
                "{shared_preamble}\n\nInvestigate flaky websocket heartbeat reconnect timeout \
                 when proxy closes idle frames during canary rollout."
            )
        } else {
            format!(
                "{shared_preamble}\n\nTask_{i} alpha_{i} beta_{i} gamma_{i} delta_{i} \
                 epsilon_{i} zeta_{i} eta_{i} theta_{i} iota_{i} kappa_{i} lambda_{i}."
            )
        };
        let mut steps = vec![Step {
            role: "user".into(),
            text: user_prompt,
        }];
        if i == 17 {
            // Very long assistant/tool body (~4,000 filler tokens) that would crush whole-doc BM25.
            let long_log = "compiler output line ok status passed check ".repeat(600);
            steps.push(Step {
                role: "tool".into(),
                text: long_log,
            });
        } else if i < 6 {
            // Short distractor body mentioning the target's words inside a realistic tool log.
            steps.push(Step {
                role: "tool".into(),
                text: format!(
                    "worker_{i} diagnostic dump module_{i} trace_{i} shard_{i} queue_{i} \
                     socket_{i} handler_{i} buffer_{i} router_{i} client_{i} server_{i} \
                     websocket heartbeat reconnect timeout proxy idle frames canary rollout \
                     completed_{i} status_{i} latency_{i} digest_{i}"
                ),
            });
        } else {
            steps.push(Step {
                role: "assistant".into(),
                text: format!("Completed routine task {i} cleanly."),
            });
        }
        traces.push(Trace {
            id: format!("sess-{i:02}"),
            repo: "codex".into(),
            steps,
        });
    }

    excellentdb::ingest(traces.into_iter(), &dir, &IngestOptions::default()).expect("ingest");
    let store = Store::open(&dir).expect("open");

    let q = Query::new(
        "websocket heartbeat reconnect timeout proxy idle frames canary",
        Mode::Keyword,
        5,
    );
    let warm_hits = store.search(&q).expect("warm kw");
    assert_eq!(
        warm_hits[0].id, "sess-17",
        "distinct user prompt in long session must outrank short body distractors: {warm_hits:?}"
    );

    let (cold_hits, stats) = cold_search(&LocalBlob::open(&dir), &q).expect("cold kw");
    assert_eq!(cold_hits.len(), warm_hits.len());
    for (a, b) in warm_hits.iter().zip(cold_hits.iter()) {
        assert_eq!(a.id, b.id);
        assert!((a.score - b.score).abs() < 1e-4);
    }
    assert!(stats.rounds <= 3);

    let hyb_hits = store
        .search(&Query::new(q.text.clone(), Mode::Hybrid, 5))
        .expect("warm hybrid");
    assert_eq!(hyb_hits[0].id, "sess-17");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn global_boilerplate_detector_is_layout_and_order_independent() {
    let work = fresh_temp_dir("layout_stable");
    let shared_preamble = "AGENTS.md strict workspace charter: always verify tests, keep diffs \
        minimal, never merge directly to main, never push unreviewed commits, and log evidence.";

    // Build 40 traces where 20 carry the shared preamble and 20 have distinct tasks.
    let mut traces = Vec::new();
    for i in 0..40 {
        let has_tmpl = i % 2 == 0;
        let prefix = if has_tmpl {
            format!("{shared_preamble}\n\n")
        } else {
            String::new()
        };
        let prompt = format!(
            "{prefix}Investigate anomaly_{i:02} subsystem_{i:02} protocol_{i:02} \
             checkpoint_{i:02} replay_{i:02} verifier_{i:02}."
        );
        let body = if has_tmpl {
            format!(
                "{} trace_{i:02}",
                "verbose log filler ok status passed ".repeat(120)
            )
        } else {
            format!("short assistant reply for task {i:02} with anomaly_{i:02}")
        };
        traces.push(Trace {
            id: format!("doc-{i:02}"),
            repo: "test/repo".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: prompt,
                },
                Step {
                    role: "assistant".into(),
                    text: body,
                },
            ],
        });
    }

    let write_jsonl = |path: &std::path::Path, items: &[Trace]| {
        let mut out = String::new();
        for tr in items {
            let steps: Vec<serde_json::Value> = tr
                .steps
                .iter()
                .map(|s| serde_json::json!({"r": s.role, "t": s.text}))
                .collect();
            out.push_str(
                &serde_json::json!({"id": tr.id, "repo": tr.repo, "steps": steps}).to_string(),
            );
            out.push('\n');
        }
        fs::write(path, out).unwrap();
    };

    // 1. Original order as 1 shard
    let f_fwd = work.join("fwd.jsonl");
    write_jsonl(&f_fwd, &traces);
    let d_1sh = work.join("store_1sh");
    let st_1 = excellentdb::ingest_jsonl_sharded(
        &f_fwd,
        &d_1sh,
        &ShardOptions {
            shard_bytes: 100 * 1024 * 1024,
            ..ShardOptions::default()
        },
    )
    .expect("ingest 1 shard");
    assert_eq!(st_1.shards, 1);

    // 2. Original order as >=4 shards (each shard small enough that a per-shard detector would
    //    either miss the threshold or demote inconsistently).
    let raw_bytes = fs::metadata(&f_fwd).unwrap().len();
    let small_shard_target = (raw_bytes / 4).max(1);
    let d_4sh_fwd = work.join("store_4sh_fwd");
    let st_4f = excellentdb::ingest_jsonl_sharded(
        &f_fwd,
        &d_4sh_fwd,
        &ShardOptions {
            shard_bytes: small_shard_target,
            ..ShardOptions::default()
        },
    )
    .expect("ingest 4 shards fwd");
    assert!(st_4f.shards >= 4, "expected >=4 shards, got {}", st_4f.shards);

    // 3. Reversed/interleaved order as >=4 shards
    let mut shuffled = traces.clone();
    shuffled.reverse();
    let f_rev = work.join("rev.jsonl");
    write_jsonl(&f_rev, &shuffled);
    let d_4sh_rev = work.join("store_4sh_rev");
    let st_4r = excellentdb::ingest_jsonl_sharded(
        &f_rev,
        &d_4sh_rev,
        &ShardOptions {
            shard_bytes: small_shard_target,
            ..ShardOptions::default()
        },
    )
    .expect("ingest 4 shards rev");
    assert!(st_4r.shards >= 4, "expected >=4 shards, got {}", st_4r.shards);

    // Prove demoted shingle sets stored in root boilerplate.bin are 100% identical across all 3.
    let bp_1 = excellentdb::BoilerplateTable::load(d_1sh.join(excellentdb::BOILERPLATE_FILE)).expect("bp 1sh");
    let bp_4f =
        excellentdb::BoilerplateTable::load(d_4sh_fwd.join(excellentdb::BOILERPLATE_FILE)).expect("bp 4sh fwd");
    let bp_4r =
        excellentdb::BoilerplateTable::load(d_4sh_rev.join(excellentdb::BOILERPLATE_FILE)).expect("bp 4sh rev");
    assert!(!bp_1.is_empty(), "shared preamble must be demoted");
    assert_eq!(bp_1.total_user_docs, 40);
    assert_eq!(bp_1.sorted_shingles(), bp_4f.sorted_shingles());
    assert_eq!(bp_1.sorted_shingles(), bp_4r.sorted_shingles());

    // Prove query recall is identical across 1 shard vs 4 shards fwd vs 4 shards rev.
    let m_1 = MultiStore::open(&d_1sh).expect("open 1sh");
    let m_4f = MultiStore::open(&d_4sh_fwd).expect("open 4sh fwd");
    let m_4r = MultiStore::open(&d_4sh_rev).expect("open 4sh rev");
    for i in (0..40).step_by(2) {
        let q = Query::new(
            format!("anomaly_{i:02} subsystem_{i:02} protocol_{i:02} checkpoint_{i:02}"),
            Mode::Keyword,
            5,
        );
        let expected_id = format!("doc-{i:02}");
        let h1 = m_1.search(&q).unwrap();
        let h4f = m_4f.search(&q).unwrap();
        let h4r = m_4r.search(&q).unwrap();
        assert_eq!(h1[0].id, expected_id);
        assert_eq!(h4f[0].id, expected_id);
        assert_eq!(h4r[0].id, expected_id);
        assert!((h1[0].score - h4f[0].score).abs() < 1e-4);
        assert!((h1[0].score - h4r[0].score).abs() < 1e-4);
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn format9_and_v1_sidecar_compatibility_and_mixed_shards() {
    let work = fresh_temp_dir("compat_v9");

    // Ingest shard-0001 (will be downgraded on disk to genuine format 9 + v1 sidecar)
    // and shard-0002 (kept as format 10 + v2 sidecar).
    let s1_dir = work.join("store/shard-0001");
    let s2_dir = work.join("store/shard-0002");
    let sc1_path = work.join("meta/shard-0001.sc");
    let sc2_path = work.join("meta/shard-0002.sc");

    let s1_jsonl = [
        serde_json::json!({
            "id": "v9-doc-alpha",
            "repo": "legacy/alpha",
            "steps": [
                {"r": "user", "t": "Debug legacy_v9_token_parser overflow in ring buffer"},
                {"r": "assistant", "t": "Fixed legacy_v9_token_parser wrap-around check."}
            ]
        })
        .to_string(),
        serde_json::json!({
            "id": "v9-doc-beta",
            "repo": "legacy/beta",
            "steps": [
                {"r": "user", "t": "Investigate v9_checkpoint_compactor stall on cold boot"},
                {"r": "assistant", "t": "Raised compactor queue depth."}
            ]
        })
        .to_string(),
    ]
    .join("\n")
        + "\n";

    let s2_jsonl = [
        serde_json::json!({
            "id": "v10-doc-gamma",
            "repo": "modern/gamma",
            "steps": [
                {"r": "user", "t": "Optimize modern_v10_bm25f_scorer user field saturation"},
                {"r": "assistant", "t": "Verified Robertson BM25F scoring."}
            ]
        })
        .to_string(),
        serde_json::json!({
            "id": "v10-doc-delta",
            "repo": "modern/delta",
            "steps": [
                {"r": "user", "t": "Stabilize v10_shingle_detector across multi shard splits"},
                {"r": "assistant", "t": "Global pass persisted to boilerplate.bin."}
            ]
        })
        .to_string(),
    ]
    .join("\n")
        + "\n";

    let combined_bp_src = format!("{s1_jsonl}{s2_jsonl}");
    let compat_bp = Arc::new(
        excellentdb::scan_boilerplate_reader(Cursor::new(combined_bp_src.as_bytes()))
            .expect("scan boilerplate"),
    );
    let mut compat_opts = ShardOptions::default();
    compat_opts.ingest.boilerplate = Some(compat_bp);

    excellentdb::ingest_reader_single_shard(
        Cursor::new(s1_jsonl.as_bytes()),
        &s1_dir,
        "shard-0001",
        &sc1_path,
        &compat_opts,
    )
    .expect("ingest shard 1");
    excellentdb::ingest_reader_single_shard(
        Cursor::new(s2_jsonl.as_bytes()),
        &s2_dir,
        "shard-0002",
        &sc2_path,
        &compat_opts,
    )
    .expect("ingest shard 2");

    // Rewrite shard-0001's meta.bin as genuine FORMAT_VERSION_V9 (no user_doc_lens / avg_user_dl)
    // and stamp FORMAT_VERSION_V9 on its docs.idx, dict.bin, postings.bin, vectors.bin headers,
    // and rewrite shard-0001.sc as genuine SIDECAR_VERSION_V1.
    let meta1 = excellentdb::decode_meta(&fs::read(s1_dir.join(excellentdb::META_FILE)).unwrap()).unwrap();
    assert!(meta1.has_user_field);
    let meta1_v9_bytes = excellentdb::encode_meta_v9(&meta1).unwrap();
    fs::write(s1_dir.join(excellentdb::META_FILE), &meta1_v9_bytes).unwrap();
    for fname in ["docs.idx", "dict.bin", "postings.bin", "vectors.bin"] {
        let p = s1_dir.join(fname);
        let mut b = fs::read(&p).unwrap();
        if fname == "vectors.bin" {
            let vd = excellentdb::decode_vectors(&b).unwrap();
            b = excellentdb::encode_vectors_v11(
                vd.num_vecs,
                vd.dim,
                &vd.trigram_idf,
                &vd.vec_doc_ids,
                &vd.scales,
                &vd.vectors_i4,
            )
            .unwrap();
        }
        b[4..8].copy_from_slice(&excellentdb::FORMAT_VERSION_V9.to_le_bytes());
        fs::write(&p, &b).unwrap();
    }
    let sc1 = excellentdb::decode_shard_sidecar(&fs::read(&sc1_path).unwrap()).unwrap();
    let sc1_v1_bytes = excellentdb::encode_shard_sidecar_v1(&sc1).unwrap();
    fs::write(&sc1_path, &sc1_v1_bytes).unwrap();

    // Verify standalone v9 shard opens, decodes with has_user_field == false, and scores warm == cold.
    let decoded_v9_meta = excellentdb::decode_meta(&meta1_v9_bytes).unwrap();
    assert!(!decoded_v9_meta.has_user_field);
    assert!(decoded_v9_meta.user_doc_lens.is_empty());

    let standalone_v9 = Store::open(&s1_dir).expect("open standalone v9 store");
    let q_v9 = Query::new("legacy_v9_token_parser ring buffer", Mode::Keyword, 5);
    let w_v9 = standalone_v9.search(&q_v9).expect("warm v9 kw");
    let (c_v9, _) = cold_search(&LocalBlob::open(&s1_dir), &q_v9).expect("cold v9 kw");
    assert_eq!(w_v9[0].id, "v9-doc-alpha");
    assert_eq!(c_v9[0].id, "v9-doc-alpha");
    assert_eq!(w_v9[0].score.to_bits(), c_v9[0].score.to_bits());
    assert!(standalone_v9.get("v9-doc-alpha").unwrap().is_some());

    // Verify v1 sidecar decodes cleanly and finalizes alongside v2 sidecar into a mixed store.
    let decoded_sc1 = excellentdb::decode_shard_sidecar(&sc1_v1_bytes).expect("decode v1 sidecar");
    assert_eq!(decoded_sc1.total_user_dl, 0);
    assert_eq!(decoded_sc1.user_docs, 0);

    let root_dir = work.join("store");
    let fin = excellentdb::finalize_sharded_from_sidecars(
        &[sc1_path.clone(), sc2_path.clone()],
        &root_dir,
        1024 * 1024,
    )
    .expect("finalize mixed v1+v2 sidecars");
    assert_eq!(fin.docs, 4);
    assert_eq!(fin.shards, 2);

    // Query mixed v9 + v10 sharded store (warm MultiStore and cold_search) for both shards.
    let mixed = MultiStore::open(&root_dir).expect("open mixed v9+v10 store");
    assert!(
        mixed.has_mixed_format_versions(),
        "mixed v9+v10 store must report has_mixed_format_versions() == true"
    );
    let q_v10 = Query::new("modern_v10_bm25f_scorer saturation", Mode::Keyword, 5);
    for (q, want) in [(&q_v9, "v9-doc-alpha"), (&q_v10, "v10-doc-gamma")] {
        let wh = mixed.search(q).expect("mixed warm");
        let (ch, _) = cold_search(&LocalBlob::open(&root_dir), q).expect("mixed cold");
        assert_eq!(wh[0].id, want);
        assert_eq!(ch[0].id, want);
        assert_eq!(wh[0].score.to_bits(), ch[0].score.to_bits());
    }
    assert!(mixed.get("v9-doc-beta").unwrap().is_some());
    assert!(mixed.get("v10-doc-delta").unwrap().is_some());

    // CLI search against the mixed v9+v10 store must emit a warning to stderr on both warm and cold paths.
    let bin = env!("CARGO_BIN_EXE_excellentdb");
    for extra in [&[][..], &["--cold"][..]] {
        let mut cmd = std::process::Command::new(bin);
        cmd.args([
            "search",
            "--store",
            root_dir.to_str().unwrap(),
            "--q",
            "legacy_v9_token_parser",
            "--mode",
            "kw",
        ])
        .args(extra);
        let out = cmd.output().expect("run excellentdb search on mixed store");
        assert!(out.status.success(), "mixed search failed: {:?}", out);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("mixed format-9 and format-10") && stderr.contains("not rank-comparable"),
            "expected mixed-format warning on stderr (extra={extra:?}), got: {stderr}"
        );
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cli_refuses_stdin_ingest_and_ingest_shard_without_boilerplate() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let work = fresh_temp_dir("cli_bp_required");
    let sample_file = work.join("one.jsonl");
    let line = serde_json::json!({
        "id": "doc-1",
        "repo": "test/repo",
        "steps": [{"r": "user", "t": "hello world testing required boilerplate flag"}]
    })
    .to_string()
        + "\n";
    fs::write(&sample_file, &line).unwrap();

    let bin = env!("CARGO_BIN_EXE_excellentdb");

    // 1. `excellentdb ingest --input -` without `--boilerplate` must refuse and name `scan-boilerplate`.
    let mut child = Command::new(bin)
        .args([
            "ingest",
            "--input",
            "-",
            "--store",
            work.join("s_stdin").to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn excellentdb ingest --input -");
    let _ = child.stdin.as_mut().unwrap().write_all(line.as_bytes());
    let out = child.wait_with_output().unwrap();
    assert!(!out.status.success(), "stdin ingest without --boilerplate must fail");
    let err1 = String::from_utf8_lossy(&out.stderr);
    assert!(
        err1.contains("--boilerplate") && err1.contains("scan-boilerplate"),
        "expected error naming --boilerplate and scan-boilerplate, got: {err1}"
    );

    // 2. `excellentdb ingest-shard --input -` without `--boilerplate` must refuse and name `scan-boilerplate`.
    let mut child2 = Command::new(bin)
        .args([
            "ingest-shard",
            "--input",
            "-",
            "--out",
            work.join("sh1").to_str().unwrap(),
            "--shard-name",
            "shard-0001",
            "--sidecar",
            work.join("sh1.sc").to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn excellentdb ingest-shard --input -");
    let _ = child2.stdin.as_mut().unwrap().write_all(line.as_bytes());
    let out2 = child2.wait_with_output().unwrap();
    assert!(!out2.status.success(), "ingest-shard stdin without --boilerplate must fail");
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        err2.contains("--boilerplate") && err2.contains("scan-boilerplate"),
        "expected error naming --boilerplate and scan-boilerplate, got: {err2}"
    );

    // 3. `excellentdb ingest-shard --input FILE` without `--boilerplate` must also refuse.
    let out3 = Command::new(bin)
        .args([
            "ingest-shard",
            "--input",
            sample_file.to_str().unwrap(),
            "--out",
            work.join("sh2").to_str().unwrap(),
            "--shard-name",
            "shard-0001",
            "--sidecar",
            work.join("sh2.sc").to_str().unwrap(),
        ])
        .output()
        .expect("run excellentdb ingest-shard --input FILE");
    assert!(!out3.status.success(), "ingest-shard file without --boilerplate must fail");
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(
        err3.contains("--boilerplate") && err3.contains("scan-boilerplate"),
        "expected error naming --boilerplate and scan-boilerplate, got: {err3}"
    );

    // 4. Library streaming entry points must also refuse when boilerplate is None.
    assert!(
        excellentdb::ingest_reader_sharded(
            Cursor::new(line.as_bytes()),
            work.join("lib_sharded"),
            &ShardOptions::default(),
        )
        .is_err()
    );
    assert!(
        excellentdb::ingest_reader_single_shard(
            Cursor::new(line.as_bytes()),
            work.join("lib_single"),
            "shard-0001",
            work.join("lib_single.sc"),
            &ShardOptions::default(),
        )
        .is_err()
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn round4_assoc_keyfield_and_3way_rrf_warm_cold_parity() {
    let work = fresh_temp_dir("round4_assoc_keyfield");

    let mut traces = Vec::new();
    for i in 0..12 {
        traces.push(Trace {
            id: format!("mem-a-{i:02}"),
            repo: "acme/ingest".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Investigate memory allocation spike during shard ingest batch {i}"),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Inspecting src/ingest/buffer_pool_{i}.rs with cargo test test_pool_cap_{i}"),
                },
            ],
        });
        traces.push(Trace {
            id: format!("mem-b-{i:02}"),
            repo: "acme/ingest".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Profile peak rss heap growth during shard ingest batch {i}"),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Fixed error[E0382] in src/ingest/ring_alloc_{i:02}.rs; all tests passed and committed."),
                },
            ],
        });
        traces.push(Trace {
            id: format!("auth-{i:02}"),
            repo: "acme/gateway".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Rotate oauth jwt pkce token refresh secret for tenant {i}"),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Updated src/auth/jwt_signer_{i}.rs; HTTP 401 resolved."),
                },
            ],
        });
    }

    let jsonl = work.join("corpus.jsonl");
    let mut jbuf = String::new();
    for tr in &traces {
        let steps_json: Vec<serde_json::Value> = tr
            .steps
            .iter()
            .map(|s| serde_json::json!({"r": s.role, "t": s.text}))
            .collect();
        jbuf.push_str(
            &serde_json::json!({"id": tr.id, "repo": tr.repo, "steps": steps_json}).to_string(),
        );
        jbuf.push('\n');
    }
    fs::write(&jsonl, jbuf).unwrap();

    // 1. Sharded ingest auto-builds boilerplate.bin + assoc.bin + sem_vecs.bin + Format 11 key field.
    let s1 = work.join("sharded_1");
    let s2 = work.join("sharded_2");
    let raw_bytes = fs::metadata(&jsonl).unwrap().len();
    let opts = ShardOptions {
        shard_bytes: (raw_bytes / 2).max(1),
        ..ShardOptions::default()
    };
    let st1 = excellentdb::ingest_jsonl_sharded(&jsonl, &s1, &opts).expect("sharded ingest 1");
    let st2 = excellentdb::ingest_jsonl_sharded(&jsonl, &s2, &opts).expect("sharded ingest 2");
    assert!(st1.shards >= 2);
    assert_eq!(st1.docs, traces.len());
    assert_eq!(st2.docs, traces.len());

    // Determinism: assoc.bin bytes must be bit-identical across runs.
    let a1 = fs::read(s1.join(excellentdb::ASSOC_FILE)).expect("read assoc 1");
    let a2 = fs::read(s2.join(excellentdb::ASSOC_FILE)).expect("read assoc 2");
    assert_eq!(a1, a2, "auto-built assoc.bin must be deterministic");

    let ms = MultiStore::open(&s1).expect("open sharded store");
    assert!(ms.manifest().unwrap().has_assoc);

    // Warm vs cold bit-identical KW (Format 11 3-field BM25F key field) and 3-round cold Hybrid.
    for q_text in [
        "ring_alloc_03 E0382 committed",
        "memory allocation spike shard ingest",
        "oauth jwt pkce refresh tenant",
    ] {
        let q_kw = Query::new(q_text, Mode::Keyword, 10);
        let w_kw = ms.search(&q_kw).unwrap();
        let (c_kw, kw_stats) = cold_search(&LocalBlob::open(&s1), &q_kw).unwrap();
        assert_eq!(w_kw.len(), c_kw.len());
        for (w, c) in w_kw.iter().zip(c_kw.iter()) {
            assert_eq!(w.id, c.id);
            assert_eq!(w.score.to_bits(), c.score.to_bits());
        }
        assert!(kw_stats.rounds <= 3, "cold kw rounds {} > 3", kw_stats.rounds);

        let q_hyb = Query::new(q_text, Mode::Hybrid, 10);
        let w_hyb = ms.search(&q_hyb).unwrap();
        let (c_hyb, hyb_stats) = cold_search(&LocalBlob::open(&s1), &q_hyb).unwrap();
        assert!(!w_hyb.is_empty());
        assert!(!c_hyb.is_empty());
        assert_eq!(w_hyb[0].id, c_hyb[0].id);
        assert!(
            hyb_stats.rounds <= 3,
            "sharded cold hybrid with assoc+sem_vecs must stay <= 3 rounds, got {}",
            hyb_stats.rounds
        );
    }

    // Key-field precision check: error code + filename stem should rank mem-b-03 #1.
    let top_err = ms
        .search(&Query::new("E0382 ring_alloc_03 committed", Mode::Keyword, 5))
        .unwrap();
    assert_eq!(top_err[0].id, "mem-b-03");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cross_process_assoc_and_ingest_byte_identity_and_global_pc1() {
    use std::process::Command;

    let work = fresh_temp_dir("cross_process_determinism");
    let jsonl = work.join("corpus.jsonl");
    let mut jbuf = String::new();
    for i in 0..36 {
        let group = i % 3;
        let (user_t, asst_t) = match group {
            0 => (
                format!("Investigate memory spike and heap rss during shard ingest batch {i}"),
                format!(
                    "{{\"tool\": \"read_file\", \"path\": \"/home/ci/workspace/core/buf_{i}.rs\"}} \
                     {{\"command\": \"cargo test test_buf_{i}\"}} error[E0382] passed"
                ),
            ),
            1 => (
                format!("Fix oauth jwt pkce token rotation refresh failure for tenant {i}"),
                format!(
                    "{{\"tool\": \"edit_file\", \"path\": \"/home/ci/workspace/auth/jwt_{i}.rs\"}} \
                     {{\"command\": \"pytest tests/test_jwt_{i}.py\"}} HTTP 401 resolved"
                ),
            ),
            _ => (
                format!("Optimize sqlite fts posting varint skip block scan for shard {i}"),
                format!(
                    "{{\"tool\": \"read_file\", \"path\": \"/home/ci/workspace/idx/post_{i}.rs\"}} \
                     {{\"command\": \"cargo bench bench_post_{i}\"}} verified"
                ),
            ),
        };
        jbuf.push_str(
            &serde_json::json!({
                "id": format!("doc-{i:03}"),
                "repo": "acme/core",
                "steps": [
                    {"r": "user", "t": user_t},
                    {"r": "assistant", "t": asst_t}
                ]
            })
            .to_string(),
        );
        jbuf.push('\n');
    }
    fs::write(&jsonl, &jbuf).unwrap();

    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let bp_path = work.join("bp.bin");
    let out_bp = Command::new(bin)
        .args([
            "scan-boilerplate",
            "--input",
            jsonl.to_str().unwrap(),
            "--out",
            bp_path.to_str().unwrap(),
        ])
        .output()
        .expect("run excellentdb scan-boilerplate");
    assert!(out_bp.status.success(), "scan-boilerplate failed: {:?}", out_bp);

    // Run `excellentdb build-assoc` in TWO independent OS processes (fresh HashMap RandomState seeds).
    let assoc1 = work.join("assoc_p1.bin");
    let assoc2 = work.join("assoc_p2.bin");
    for dst in [&assoc1, &assoc2] {
        let out = Command::new(bin)
            .args([
                "build-assoc",
                "--input",
                jsonl.to_str().unwrap(),
                "--boilerplate",
                bp_path.to_str().unwrap(),
                "--out",
                dst.to_str().unwrap(),
                "--dim",
                "32",
                "--min-df",
                "2",
                "--max-df-pct",
                "90",
            ])
            .output()
            .expect("run excellentdb build-assoc");
        assert!(out.status.success(), "build-assoc failed: {:?}", out);
    }
    let b1 = fs::read(&assoc1).unwrap();
    let b2 = fs::read(&assoc2).unwrap();
    assert_eq!(b1, b2, "cross-process assoc.bin must be byte-for-byte identical");

    let decoded_assoc = excellentdb::AssocModel::from_bytes(&b1).unwrap();
    assert_eq!(decoded_assoc.pc1.len(), decoded_assoc.dim);
    assert!(
        decoded_assoc.keyfield_stats.boring_path_segs.contains(&"workspace".to_string()),
        "expected corpus-derived boring path segment `workspace`, got {:?}",
        decoded_assoc.keyfield_stats.boring_path_segs
    );
    assert!(
        decoded_assoc.keyfield_stats.learned_commands.contains(&"cargo".to_string()),
        "expected corpus-derived command `cargo`, got {:?}",
        decoded_assoc.keyfield_stats.learned_commands
    );

    // Run full `excellentdb ingest` in TWO independent processes with 2 shards; verify every shard's
    // `sem_vecs.bin` uses the exact same global `assoc.pc1` and is byte-identical across processes.
    let s1 = work.join("store_p1");
    let s2 = work.join("store_p2");
    let half_bytes = (fs::metadata(&jsonl).unwrap().len() / 2).max(1).to_string();
    for dst in [&s1, &s2] {
        let out = Command::new(bin)
            .args([
                "ingest",
                "--input",
                jsonl.to_str().unwrap(),
                "--store",
                dst.to_str().unwrap(),
                "--shard-bytes",
                &half_bytes,
                "--boilerplate",
                bp_path.to_str().unwrap(),
                "--assoc",
                assoc1.to_str().unwrap(),
            ])
            .output()
            .expect("run excellentdb ingest");
        assert!(out.status.success(), "ingest failed: {:?}", out);
    }

    let m1 = excellentdb::Manifest::from_json_bytes(&fs::read(s1.join("manifest.json")).unwrap()).unwrap();
    assert!(m1.shards.len() >= 2, "expected >= 2 shards");
    for sh in &m1.shards {
        let sv1_bytes = fs::read(s1.join(&sh.name).join(excellentdb::SEM_VECS_FILE)).unwrap();
        let sv2_bytes = fs::read(s2.join(&sh.name).join(excellentdb::SEM_VECS_FILE)).unwrap();
        assert_eq!(sv1_bytes, sv2_bytes, "cross-process sem_vecs.bin must be byte-identical");
        let sv1 = excellentdb::assoc::decode_sem_vectors(&sv1_bytes).unwrap();
        assert_eq!(sv1.pc1, decoded_assoc.pc1, "each shard must store/use global assoc.pc1");
        assert_eq!(sv1.pc1.len(), decoded_assoc.dim);
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn batch_reads_match_single_range_reads_local_and_sealed() {
    use excellentdb::{ReadRange, ReadReq};

    let work = fresh_temp_dir("batch_local_and_sealed");
    let plain_dir = work.join("plain");
    fs::create_dir_all(plain_dir.join("g")).unwrap();
    fs::create_dir_all(plain_dir.join("shard-0001")).unwrap();

    // Multi-block payloads crossing 4 KiB sealed block boundaries with non-block-aligned tails.
    let data_a: Vec<u8> = (0..22_000usize)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0xff) as u8)
        .collect();
    let data_b: Vec<u8> = (0..13_579usize)
        .map(|i| ((i.wrapping_mul(53).wrapping_add(29)) & 0xff) as u8)
        .collect();
    fs::write(plain_dir.join("g/slots.bin"), &data_a).unwrap();
    fs::write(plain_dir.join("shard-0001/post.bin"), &data_b).unwrap();

    // Build a diverse mix of ranges: single-block, cross-block, overlapping, EOF-adjacent,
    // zero-length, and >256 total ranges across both files.
    let mut tuple_reqs: Vec<(String, u64, u64)> = vec![
        ("g/slots.bin".into(), 0, 128),
        ("g/slots.bin".into(), 4000, 256),        // crosses 4 KiB block 0 -> 1
        ("g/slots.bin".into(), 8190, 4200),       // crosses block 1 -> 2 -> 3
        ("g/slots.bin".into(), 21_900, 100),      // exact EOF tail
        ("g/slots.bin".into(), 50, 0),            // empty slice
        ("shard-0001/post.bin".into(), 10, 64),
        ("shard-0001/post.bin".into(), 4090, 128),
        ("shard-0001/post.bin".into(), 13_500, 79),
    ];
    for i in 0..270u64 {
        let name = if i % 2 == 0 {
            "g/slots.bin"
        } else {
            "shard-0001/post.bin"
        };
        let max_sz = if i % 2 == 0 {
            data_a.len() as u64
        } else {
            data_b.len() as u64
        };
        let len = 32 + (i % 97);
        let off = (i * 73) % (max_sz - len);
        tuple_reqs.push((name.into(), off, len));
    }

    let read_reqs: Vec<ReadReq<'_>> = tuple_reqs
        .iter()
        .map(|(n, o, l)| ReadReq {
            name: n.as_str(),
            range: ReadRange::Slice {
                offset: *o,
                len: *l as usize,
            },
        })
        .collect();

    // 1. LocalBlob: read_batch & read_ranges must match individual read_range calls byte-for-byte.
    let local = LocalBlob::open(&plain_dir);
    let singles_local: Vec<Vec<u8>> = tuple_reqs
        .iter()
        .map(|(n, o, l)| local.read_range(n, *o, *l as usize).unwrap())
        .collect();

    let s0 = local.stats();
    let batch_local = local.read_batch(&read_reqs).unwrap();
    let s1 = local.stats();
    assert_eq!(batch_local, singles_local);
    assert_eq!(s1.rounds - s0.rounds, 1);

    let ranges_local = local.read_ranges(&tuple_reqs).unwrap();
    assert_eq!(ranges_local, singles_local);

    // 2. SealedBlob(LocalBlob): both unparted and parted stores.
    #[cfg(feature = "seal")]
    {
        use std::collections::BTreeMap;
        use excellentdb::{seal_store_dir, SealOptions, SealedBlob, StoreKey};

        let key = StoreKey::generate().unwrap();
        for (tag, part_size) in [("unparted", 0u64), ("parted", 7000u64)] {
            let sealed_dir = work.join(format!("sealed_{tag}"));
            let opts = SealOptions {
                block_size: 4096,
                part_size,
                store_id: None,
                object_block_sizes: BTreeMap::new(),
            };
            seal_store_dir(&plain_dir, &sealed_dir, &key, &opts).unwrap();

            let sb = SealedBlob::open(LocalBlob::open(&sealed_dir), key.clone())
                .unwrap()
                .with_coalesce_gap(0);

            let singles_sealed: Vec<Vec<u8>> = tuple_reqs
                .iter()
                .map(|(n, o, l)| sb.read_range(n, *o, *l as usize).unwrap())
                .collect();
            assert_eq!(singles_sealed, singles_local);

            let b0 = sb.stats();
            let batch_sealed = sb.read_batch(&read_reqs).unwrap();
            let b1 = sb.stats();
            assert_eq!(batch_sealed, singles_sealed);
            // SealedBlob translates all plain ranges and calls inner.read_batch once (1 round).
            assert_eq!(b1.rounds - b0.rounds, 1);

            let b2 = sb.stats();
            let ranges_sealed = sb.read_ranges(&tuple_reqs).unwrap();
            let b3 = sb.stats();
            assert_eq!(ranges_sealed, singles_sealed);
            assert_eq!(b3.rounds - b2.rounds, 1);
        }
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn global_keyword_index_build_warm_cold_two_rounds_sealed_and_cli() {
    use std::process::Command;
    use excellentdb::{
        build_global_index, cold_search_global, fetch_global_hit_text, local_target_cache_key,
        GlobalBuildOptions, GlobalCacheBlob, GlobalStore, GLOBAL_IDS_FILE, GLOBAL_POST_FILE,
        GLOBAL_SLOTS_FILE,
    };

    let work = fresh_temp_dir("global_kw_e2e");
    let plain_dir = work.join("sharded_plain");
    let cache_dir = work.join("global_cache");

    // Build a multi-shard corpus with 45 traces (mix of synthetic needles + distractors).
    let mut traces = synthetic_traces();
    for i in 0..40 {
        traces.push(Trace {
            id: format!("trace-glob-{i:02}"),
            repo: format!("acme/service-{}", i % 4),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!(
                        "Fix latency_regression_{i:02} in worker_handler_{} affecting cache_tier_{}",
                        i % 6,
                        i % 3
                    ),
                },
                Step {
                    role: "assistant".into(),
                    text: format!(
                        "Examining src/worker_{}.rs and token_bucket_{i:02} error[E0382].",
                        i % 6
                    ),
                },
                Step {
                    role: "tool".into(),
                    text: format!("test log output line {i} common_token_{} ", i % 5).repeat(40),
                },
            ],
        });
    }

    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 18_000,
        bloom_max_bytes: 4096,
    };
    let s_stats = ingest_sharded(traces.clone().into_iter(), &plain_dir, &shard_opts)
        .expect("sharded ingest");
    assert!(s_stats.shards >= 3, "expected >= 3 shards, got {}", s_stats.shards);

    // 1. Build plain global index into plain_dir/g/
    let bstats = build_global_index(&plain_dir, &plain_dir, None, &GlobalBuildOptions::default())
        .expect("build_global_index plain");
    assert_eq!(bstats.docs, traces.len() as u32);
    assert_eq!(bstats.shards, s_stats.shards);
    assert!(bstats.unique_terms > 50);
    assert!(bstats.peak_disk_written_bytes >= bstats.total_global_bytes);
    assert!(plain_dir.join(GLOBAL_SLOTS_FILE).exists());
    assert!(plain_dir.join(GLOBAL_POST_FILE).exists());
    assert!(plain_dir.join(GLOBAL_IDS_FILE).exists());

    let multi = MultiStore::open(&plain_dir).expect("open MultiStore");
    let gstore = GlobalStore::open(&plain_dir).expect("open GlobalStore");
    let tkey = local_target_cache_key(&plain_dir, false);

    let test_queries = [
        "oauth2_callback_handler PKCE refresh",
        "latency_regression_17 worker_handler_5",
        "token_bucket_23 E0382 cache_tier_2",
        "predicate_pushdown_pass HashJoin",
    ];

    // Warm & cold parity vs MultiStore + exact 2 rounds on steady-state cold queries.
    for (qi, &qtext) in test_queries.iter().enumerate() {
        let ref_hits = multi
            .search(&Query::new(qtext, Mode::Keyword, 10))
            .expect("ref multi kw");
        let warm_hits = gstore.search_kw(qtext, 10).expect("warm global kw");
        assert_eq!(ref_hits.len(), warm_hits.len(), "warm len mismatch on {qtext}");
        assert_eq!(ref_hits[0].id, warm_hits[0].id, "top-1 mismatch on {qtext}");
        let ref_map: std::collections::HashMap<&str, f32> =
            ref_hits.iter().map(|h| (h.id.as_str(), h.score)).collect();
        for b in &warm_hits {
            let &rscore = ref_map
                .get(b.id.as_str())
                .unwrap_or_else(|| panic!("warm hit {} not in ref top-10 for {qtext}", b.id));
            assert!(
                (rscore - b.score).abs() < 0.01,
                "warm score diff too large on {qtext} ({}): ref={rscore} vs warm={}",
                b.id,
                b.score
            );
        }

        let cached_blob =
            GlobalCacheBlob::new(LocalBlob::open(&plain_dir), &cache_dir, &tkey).unwrap();
        let (cold_hits, cstats, _diag) = cold_search_global(&cached_blob, qtext, 10).unwrap();
        assert_eq!(warm_hits.len(), cold_hits.len(), "cold len mismatch on {qtext}");
        for (a, b) in warm_hits.iter().zip(cold_hits.iter()) {
            assert_eq!(a.id, b.id, "warm vs cold global id mismatch on {qtext}");
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
        if qi == 0 {
            // First-ever query bootstraps g/ids.bin (1 round) + 1..=2 query rounds = 2..=3 rounds.
            assert!(
                (2..=3).contains(&cstats.rounds),
                "first query should be 1 bootstrap + 1..=2 rounds, got {}",
                cstats.rounds
            );
        } else {
            // Steady-state cold query: 1 round (all inline df==1) or 2 rounds!
            assert!(
                (1..=2).contains(&cstats.rounds),
                "steady-state cold global query must take 1..=2 rounds, got {}",
                cstats.rounds
            );
        }

        // Optional 3rd step: fetch hit text without altering the already-recorded 2 query rounds.
        if qi == 0 {
            let txt = fetch_global_hit_text(&cached_blob, &cold_hits[0]).unwrap();
            assert!(txt.contains("oauth2_callback_handler"));
        }
    }

    // 2. Sealed global index: build directly from sealed sharded store (parted) and verify 2 rounds!
    #[cfg(feature = "seal")]
    {
        use excellentdb::{
            seal_store_dir, SealMeta, SealOptions, SealedBlob, StoreKey,
            DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE, DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
            SEAL_META_FILE,
        };

        let sealed_dir = work.join("sharded_sealed");
        let sealed_cache = work.join("global_cache_sealed");
        let key_path = work.join("test.key");
        let key = StoreKey::generate().unwrap();
        key.write_hex_file(&key_path).unwrap();

        // First seal a plain copy (without g/) so we test building global index from a sealed src!
        let plain_no_g = work.join("sharded_plain_no_g");
        ingest_sharded(traces.clone().into_iter(), &plain_no_g, &shard_opts).unwrap();
        let seal_opts = SealOptions {
            block_size: 4096,
            part_size: 16_384,
            store_id: None,
            object_block_sizes: std::collections::BTreeMap::new(),
        };
        seal_store_dir(&plain_no_g, &sealed_dir, &key, &seal_opts).unwrap();

        let sb_stats = build_global_index(
            &sealed_dir,
            &sealed_dir,
            Some(&key),
            &GlobalBuildOptions::default(),
        )
        .expect("build_global_index on sealed src");
        assert!(sb_stats.sealed);
        assert!(sb_stats.sealed_bytes > sb_stats.total_global_bytes);

        let smeta = SealMeta::from_json_bytes(&fs::read(sealed_dir.join(SEAL_META_FILE)).unwrap())
            .unwrap();
        assert_eq!(
            smeta.block_size_for(GLOBAL_SLOTS_FILE),
            DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE
        );
        assert_eq!(
            smeta.block_size_for(GLOBAL_POST_FILE),
            DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE
        );

        let stkey = local_target_cache_key(&sealed_dir, true);
        // Query 1 populates sealed cache (seal.json + g/ids.bin); Query 2 is exact 2 rounds!
        for (qi, &qtext) in test_queries.iter().take(2).enumerate() {
            let warm_hits = gstore.search_kw(qtext, 10).unwrap();
            let cb = GlobalCacheBlob::new(LocalBlob::open(&sealed_dir), &sealed_cache, &stkey)
                .unwrap();
            let sb = SealedBlob::new(cb, key.clone()).with_coalesce_gap(0);
            let (shits, sstats, _) = cold_search_global(&sb, qtext, 10).unwrap();
            assert_eq!(warm_hits.len(), shits.len());
            for (a, b) in warm_hits.iter().zip(shits.iter()) {
                assert_eq!(a.id, b.id);
                assert_eq!(a.score.to_bits(), b.score.to_bits());
            }
            if qi > 0 {
                assert!(
                    (1..=2).contains(&sstats.rounds),
                    "sealed steady-state cold global query must take 1..=2 rounds, got {}",
                    sstats.rounds
                );
            }
        }

        // 3. CLI end-to-end check: excellentdb search --global --cold --fetch-text --json
        let bin = env!("CARGO_BIN_EXE_excellentdb");
        let out = Command::new(bin)
            .args([
                "search",
                "--store",
                sealed_dir.to_str().unwrap(),
                "--sealed",
                "--key-file",
                key_path.to_str().unwrap(),
                "--global",
                "--global-cache",
                sealed_cache.to_str().unwrap(),
                "--cold",
                "--fetch-text",
                "--json",
                "--q",
                "oauth2_callback_handler PKCE refresh",
            ])
            .output()
            .expect("run excellentdb search --global");
        assert!(
            out.status.success(),
            "excellentdb search --global failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["global"], true);
        let cli_rounds = v["rounds"].as_u64().unwrap();
        assert!((1..=2).contains(&cli_rounds), "expected 1..=2 rounds, got {cli_rounds}");
        assert_eq!(v["ids"][0], "trace-oauth");
        assert!(v["hits"][0]["text"]
            .as_str()
            .unwrap()
            .contains("oauth2_callback_handler"));
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn global_streaming_build_no_docs_vectors_resume_budget_and_sharded_slots() {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use excellentdb::{
        build_global_index_streaming, cold_search_global, global_slots_shard_file,
        local_target_cache_key, Blob, BlobSink, BlobStats, Error, GlobalBuildOptions,
        GlobalCacheBlob, GlobalManifest, GlobalStore, LocalDirSink, ReadReq, GLOBAL_IDS_FILE,
        GLOBAL_MANIFEST_FILE, GLOBAL_POST_FILE, GLOBAL_SLOTS_FILE,
    };

    /// Wrapper proving build-global NEVER touches `docs.bin` or `vectors.bin`.
    struct ForbiddenGuardBlob<B: Blob> {
        inner: B,
        seen_names: Mutex<Vec<String>>,
    }
    impl<B: Blob> ForbiddenGuardBlob<B> {
        fn new(inner: B) -> Self {
            Self {
                inner,
                seen_names: Mutex::new(Vec::new()),
            }
        }
    }
    impl<B: Blob> Blob for ForbiddenGuardBlob<B> {
        fn read_batch(&self, reqs: &[ReadReq<'_>]) -> excellentdb::Result<Vec<Vec<u8>>> {
            let mut seen = self.seen_names.lock().unwrap();
            for r in reqs {
                assert!(
                    !r.name.ends_with("docs.bin") && !r.name.ends_with("vectors.bin"),
                    "build-global must NEVER read docs.bin or vectors.bin, got {}",
                    r.name
                );
                seen.push(r.name.to_owned());
            }
            drop(seen);
            self.inner.read_batch(reqs)
        }
        fn blob_len(&self, name: &str) -> excellentdb::Result<u64> {
            assert!(
                !name.ends_with("docs.bin") && !name.ends_with("vectors.bin"),
                "build-global must NEVER stat docs.bin or vectors.bin, got {name}"
            );
            self.inner.blob_len(name)
        }
        fn stats(&self) -> BlobStats {
            self.inner.stats()
        }
        fn configure_parts(&self, part_size: u64, object_sizes: &BTreeMap<String, u64>) {
            self.inner.configure_parts(part_size, object_sizes);
        }
    }

    /// Sink wrapper simulating a mid-build kill after `fail_after_puts` successful uploads.
    struct KillAfterSink<S: BlobSink> {
        inner: S,
        fail_after_puts: usize,
        puts_so_far: AtomicUsize,
    }
    impl<S: BlobSink> BlobSink for KillAfterSink<S> {
        fn head_len(&self, raw_name: &str) -> excellentdb::Result<Option<u64>> {
            self.inner.head_len(raw_name)
        }
        fn put_object(&self, raw_name: &str, data: &[u8]) -> excellentdb::Result<()> {
            let n = self.puts_so_far.fetch_add(1, Ordering::Relaxed);
            if n >= self.fail_after_puts {
                return Err(Error::Io(std::io::Error::other(
                    "simulated mid-build kill",
                )));
            }
            self.inner.put_object(raw_name, data)
        }
        fn put_from_temp_file(
            &self,
            raw_name: &str,
            tmp_path: &std::path::Path,
            len: u64,
        ) -> excellentdb::Result<bool> {
            let n = self.puts_so_far.fetch_add(1, Ordering::Relaxed);
            if n >= self.fail_after_puts {
                return Err(Error::Io(std::io::Error::other(
                    "simulated mid-build kill",
                )));
            }
            self.inner.put_from_temp_file(raw_name, tmp_path, len)
        }
        fn read_optional(&self, raw_name: &str) -> excellentdb::Result<Option<Vec<u8>>> {
            self.inner.read_optional(raw_name)
        }
        fn is_local_fs(&self) -> bool {
            self.inner.is_local_fs()
        }
        fn bytes_uploaded(&self) -> u64 {
            self.inner.bytes_uploaded()
        }
        fn part_counts(&self) -> (u64, u64) {
            self.inner.part_counts()
        }
        fn record_skipped(&self) {
            self.inner.record_skipped()
        }
    }

    let work = fresh_temp_dir("global_stage2b");
    let plain_src = work.join("plain_src");

    // Build a 4-shard corpus with enough terms/postings to span multiple small parts.
    let mut traces = synthetic_traces();
    for i in 0..60 {
        traces.push(Trace {
            id: format!("trace-s2b-{i:03}"),
            repo: format!("acme/svc-{}", i % 5),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!(
                        "Investigate streaming_bug_{i:03} shard_cursor_{} part_upload_{}",
                        i % 7,
                        i % 4
                    ),
                },
                Step {
                    role: "assistant".into(),
                    text: format!(
                        "Checked module_{i:03}.rs and token_hash_{i:03} robin_hood_{} error[E0382]",
                        i % 9
                    ),
                },
                Step {
                    role: "tool".into(),
                    text: format!("log_entry_{i:03} common_payload_{} ", i % 6).repeat(45),
                },
            ],
        });
    }
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 16_000,
        bloom_max_bytes: 4096,
    };
    let s_stats = ingest_sharded(traces.clone().into_iter(), &plain_src, &shard_opts)
        .expect("sharded ingest");
    assert!(s_stats.shards >= 4);

    // 1. Reference local plain unparted build (with ForbiddenGuardBlob).
    let ref_dir = work.join("ref_plain");
    let ref_sink = LocalDirSink::new(&ref_dir);
    let ref_blob = Arc::new(ForbiddenGuardBlob::new(LocalBlob::open(&plain_src)));
    let ref_st = build_global_index_streaming(
        Arc::clone(&ref_blob),
        None,
        &ref_sink,
        None,
        &GlobalBuildOptions::default(),
    )
    .expect("ref plain build");
    assert_eq!(ref_st.slot_shards, 0);
    assert!(ref_st.peak_rss_bytes > 0);
    assert!(ref_st.bytes_downloaded > 0);
    assert!(ref_st.bytes_uploaded > 0);
    let ref_manifest =
        GlobalManifest::from_json_bytes(&fs::read(ref_dir.join(GLOBAL_MANIFEST_FILE)).unwrap())
            .expect("parse g/MANIFEST.json");
    assert!(!ref_manifest.slots_sharded);
    assert!(ref_manifest.objects.contains_key(GLOBAL_POST_FILE));
    assert!(ref_manifest.objects.contains_key(GLOBAL_SLOTS_FILE));
    assert!(ref_manifest.objects.contains_key(GLOBAL_IDS_FILE));

    // 2. Hard local disk budget (--max-local-gib) must abort cleanly BEFORE exceeding and clean stage_dir.
    let budget_stage = work.join("budget_stage");
    let budget_dst = work.join("budget_dst");
    let budget_sink = LocalDirSink::simulated_remote(&budget_dst);
    let budget_opts = GlobalBuildOptions {
        part_size: Some(16_384),
        max_local_bytes: 4_096, // strictly smaller than one 16 KiB part!
        stage_dir: Some(budget_stage.clone()),
        ..GlobalBuildOptions::default()
    };
    let budget_err = build_global_index_streaming(
        Arc::new(LocalBlob::open(&plain_src)),
        None,
        &budget_sink,
        None,
        &budget_opts,
    )
    .unwrap_err();
    assert!(
        budget_err.to_string().contains("local disk budget exceeded"),
        "expected budget error, got: {budget_err}"
    );
    assert!(
        !budget_stage.exists(),
        "staging directory must be cleaned up after budget abort"
    );

    // 3. Simulated remote parted plain build + kill-and-resume produces 100% byte-identical parts!
    let sim_full = work.join("sim_plain_full");
    let sim_resumed = work.join("sim_plain_resumed");
    let part_opts = GlobalBuildOptions {
        part_size: Some(4_096),
        resume: true,
        ..GlobalBuildOptions::default()
    };
    let full_sink = LocalDirSink::simulated_remote(&sim_full);
    let full_st = build_global_index_streaming(
        Arc::new(ForbiddenGuardBlob::new(LocalBlob::open(&plain_src))),
        None,
        &full_sink,
        None,
        &part_opts,
    )
    .expect("full parted plain build");
    assert!(full_st.parts_total >= 4);
    assert!(
        full_st.peak_local_disk_bytes <= 4_096,
        "remote-simulated peak local disk {} exceeded 1 part (4096 B)",
        full_st.peak_local_disk_bytes
    );

    // Kill after 2 uploaded parts, then restart and verify byte-identical output + skipped parts!
    let kill_stage = work.join("kill_stage");
    let kill_opts = GlobalBuildOptions {
        stage_dir: Some(kill_stage.clone()),
        ..part_opts.clone()
    };
    let kill_sink = KillAfterSink {
        inner: LocalDirSink::simulated_remote(&sim_resumed),
        fail_after_puts: 2,
        puts_so_far: AtomicUsize::new(0),
    };
    assert!(build_global_index_streaming(
        Arc::new(LocalBlob::open(&plain_src)),
        None,
        &kill_sink,
        None,
        &kill_opts,
    )
    .is_err());
    assert!(!kill_stage.exists(), "stage dir must clean up on kill/error");

    let resume_sink = LocalDirSink::simulated_remote(&sim_resumed);
    let resume_st = build_global_index_streaming(
        Arc::new(LocalBlob::open(&plain_src)),
        None,
        &resume_sink,
        None,
        &part_opts,
    )
    .expect("resumed plain build");
    assert_eq!(resume_st.parts_skipped, 2, "must skip the 2 already-present parts");
    assert!(resume_st.bytes_uploaded < full_st.bytes_uploaded);

    // Every single file in sim_resumed/g must be byte-for-byte identical to sim_full/g!
    let mut full_files: Vec<String> = fs::read_dir(sim_full.join("g"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let mut resumed_files: Vec<String> = fs::read_dir(sim_resumed.join("g"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    full_files.sort();
    resumed_files.sort();
    assert_eq!(full_files, resumed_files);
    for fname in &full_files {
        assert_eq!(
            fs::read(sim_full.join("g").join(fname)).unwrap(),
            fs::read(sim_resumed.join("g").join(fname)).unwrap(),
            "resumed part {fname} must be byte-identical"
        );
    }

    // Concatenating parted g/post.bin, g/slots.bin, g/ids.bin must equal ref_dir unparted files!
    let ref_post = fs::read(ref_dir.join(GLOBAL_POST_FILE)).unwrap();
    let ref_slots = fs::read(ref_dir.join(GLOBAL_SLOTS_FILE)).unwrap();
    let ref_ids = fs::read(ref_dir.join(GLOBAL_IDS_FILE)).unwrap();
    let parted_blob = LocalBlob::open(&sim_resumed).with_part_size(4_096);
    assert_eq!(parted_blob.read_all(GLOBAL_POST_FILE).unwrap(), ref_post);
    assert_eq!(parted_blob.read_all(GLOBAL_SLOTS_FILE).unwrap(), ref_slots);
    assert_eq!(parted_blob.read_all(GLOBAL_IDS_FILE).unwrap(), ref_ids);

    // 4. Sharded g/slots.NNNN.bin (both in-memory trigger AND hash-prefix disk spill trigger!).
    let queries = [
        "oauth2_callback_handler PKCE refresh",
        "streaming_bug_017 shard_cursor_3",
        "token_hash_042 robin_hood_6 E0382",
        "predicate_pushdown_pass HashJoin",
    ];
    let ref_gstore = GlobalStore::open(&ref_dir).unwrap();

    for (tag, max_inmem) in [("sharded_mem", 100_000usize), ("sharded_spill", 120usize)] {
        let sh_dir = work.join(tag);
        let sh_cache = work.join(format!("{tag}_cache"));
        let sh_opts = GlobalBuildOptions {
            part_size: Some(8_192),
            slots_shard_threshold_bytes: 1_024, // force sharding
            slots_shard_target_bytes: 8_192,    // multiple g/slots.NNNN.bin shards
            max_inmem_slot_records: max_inmem,
            ..GlobalBuildOptions::default()
        };
        let sh_sink = LocalDirSink::simulated_remote(&sh_dir);
        let sh_st = build_global_index_streaming(
            Arc::new(LocalBlob::open(&plain_src)),
            None,
            &sh_sink,
            None,
            &sh_opts,
        )
        .expect("sharded slots build");
        assert!(sh_st.slot_shards >= 2, "{tag}: expected >= 2 slot shards");
        let sh_manifest =
            GlobalManifest::from_json_bytes(&fs::read(sh_dir.join(GLOBAL_MANIFEST_FILE)).unwrap())
                .unwrap();
        assert!(sh_manifest.slots_sharded);
        assert_eq!(sh_manifest.slot_shards, sh_st.slot_shards);
        for s in 0..sh_st.slot_shards {
            assert!(sh_manifest.objects.contains_key(&global_slots_shard_file(s)));
        }

        // Warm AND Cold (exact 2 rounds) queries over sharded slots match reference bit-identically!
        let sh_gstore =
            GlobalStore::open_blob(LocalBlob::open(&sh_dir).with_part_size(8_192)).unwrap();
        let tkey = local_target_cache_key(&sh_dir, false);
        for (qi, &q) in queries.iter().enumerate() {
            let ref_hits = ref_gstore.search_kw(q, 10).unwrap();
            let warm_hits = sh_gstore.search_kw(q, 10).unwrap();
            assert_eq!(ref_hits.len(), warm_hits.len());
            for (a, b) in ref_hits.iter().zip(warm_hits.iter()) {
                assert_eq!(a.id, b.id);
                assert_eq!(a.score.to_bits(), b.score.to_bits());
            }

            let cb = GlobalCacheBlob::new(
                LocalBlob::open(&sh_dir).with_part_size(8_192),
                &sh_cache,
                &tkey,
            )
            .unwrap();
            let (cold_hits, cstats, _) = cold_search_global(&cb, q, 10).unwrap();
            assert_eq!(ref_hits.len(), cold_hits.len());
            for (a, b) in ref_hits.iter().zip(cold_hits.iter()) {
                assert_eq!(a.id, b.id);
                assert_eq!(a.score.to_bits(), b.score.to_bits());
            }
            if qi > 0 {
                assert!(
                    (1..=2).contains(&cstats.rounds),
                    "{tag}: sharded slots cold query must stay 1..=2 rounds, got {}",
                    cstats.rounds
                );
            }
        }
    }

    // 5. Sealed local-file simulation (parted + sharded slots + deterministic kill-and-resume).
    #[cfg(feature = "seal")]
    {
        use excellentdb::{seal_store_dir, SealOptions, SealedBlob, StoreKey};

        let key = StoreKey::generate().unwrap();
        let sealed_src = work.join("sealed_src");
        let seal_opts = SealOptions {
            block_size: 4096,
            part_size: 16_384,
            store_id: None,
            object_block_sizes: BTreeMap::new(),
        };
        seal_store_dir(&plain_src, &sealed_src, &key, &seal_opts).unwrap();

        // 5a. Sealed parted streaming build + kill-and-resume must be 100% byte-identical!
        let sealed_full = work.join("sealed_full");
        let sealed_resumed = work.join("sealed_resumed");
        let s_opts = GlobalBuildOptions {
            part_size: Some(4_096),
            resume: true,
            ..GlobalBuildOptions::default()
        };
        let src_sb1 = SealedBlob::open(
            ForbiddenGuardBlob::new(LocalBlob::open(&sealed_src)),
            key.clone(),
        )
        .unwrap()
        .with_coalesce_gap(0);
        let src_meta1 = Some(src_sb1.meta().unwrap().clone());
        let sf_sink = LocalDirSink::simulated_remote(&sealed_full);
        let sf_st = build_global_index_streaming(
            Arc::new(src_sb1),
            src_meta1,
            &sf_sink,
            Some(&key),
            &s_opts,
        )
        .expect("sealed full build");
        assert!(sf_st.sealed);
        assert!(sf_st.parts_total >= 4);
        assert!(sf_st.peak_local_disk_bytes <= 4_096);

        // Kill after 2 sealed parts, then resume!
        let src_sb2 = SealedBlob::open(LocalBlob::open(&sealed_src), key.clone())
            .unwrap()
            .with_coalesce_gap(0);
        let src_meta2 = Some(src_sb2.meta().unwrap().clone());
        let sk_sink = KillAfterSink {
            inner: LocalDirSink::simulated_remote(&sealed_resumed),
            fail_after_puts: 2,
            puts_so_far: AtomicUsize::new(0),
        };
        assert!(build_global_index_streaming(
            Arc::new(src_sb2),
            src_meta2,
            &sk_sink,
            Some(&key),
            &s_opts,
        )
        .is_err());

        let src_sb3 = SealedBlob::open(LocalBlob::open(&sealed_src), key.clone())
            .unwrap()
            .with_coalesce_gap(0);
        let src_meta3 = Some(src_sb3.meta().unwrap().clone());
        let sr_sink = LocalDirSink::simulated_remote(&sealed_resumed);
        let sr_st = build_global_index_streaming(
            Arc::new(src_sb3),
            src_meta3,
            &sr_sink,
            Some(&key),
            &s_opts,
        )
        .expect("sealed resumed build");
        assert_eq!(sr_st.parts_skipped, 2);
        assert!(sr_st.bytes_uploaded < sf_st.bytes_uploaded);

        // Byte-for-byte identity of EVERY sealed part + g/MANIFEST.json + seal.json!
        for sub in ["g", ""] {
            let d1 = if sub.is_empty() {
                sealed_full.clone()
            } else {
                sealed_full.join(sub)
            };
            let d2 = if sub.is_empty() {
                sealed_resumed.clone()
            } else {
                sealed_resumed.join(sub)
            };
            let mut f1: Vec<String> = fs::read_dir(&d1)
                .unwrap()
                .filter_map(|e| {
                    let e = e.unwrap();
                    e.file_type()
                        .unwrap()
                        .is_file()
                        .then(|| e.file_name().to_string_lossy().into_owned())
                })
                .collect();
            let mut f2: Vec<String> = fs::read_dir(&d2)
                .unwrap()
                .filter_map(|e| {
                    let e = e.unwrap();
                    e.file_type()
                        .unwrap()
                        .is_file()
                        .then(|| e.file_name().to_string_lossy().into_owned())
                })
                .collect();
            f1.sort();
            f2.sort();
            assert_eq!(f1, f2);
            for fname in &f1 {
                assert_eq!(
                    fs::read(d1.join(fname)).unwrap(),
                    fs::read(d2.join(fname)).unwrap(),
                    "resumed sealed file {sub}/{fname} must be byte-identical"
                );
            }
        }

        // 5b. Sealed sharded slots through SealedBlob(LocalBlob)!
        let sh_sealed_dir = work.join("sharded_sealed");
        let sh_sealed_opts = GlobalBuildOptions {
            part_size: Some(8_192),
            slots_shard_threshold_bytes: 1_024,
            slots_shard_target_bytes: 8_192,
            ..GlobalBuildOptions::default()
        };
        let src_sb = SealedBlob::open(LocalBlob::open(&sealed_src), key.clone())
            .unwrap()
            .with_coalesce_gap(0);
        let src_meta = Some(src_sb.meta().unwrap().clone());
        let sh_sealed_sink = LocalDirSink::simulated_remote(&sh_sealed_dir);
        let sh_sealed_st = build_global_index_streaming(
            Arc::new(src_sb),
            src_meta,
            &sh_sealed_sink,
            Some(&key),
            &sh_sealed_opts,
        )
        .expect("sealed sharded slots build");
        assert!(sh_sealed_st.slot_shards >= 2);
        let sh_sb =
            SealedBlob::new(LocalBlob::open(&sh_sealed_dir), key.clone()).with_coalesce_gap(0);
        let (sh_hits, _, _) = cold_search_global(&sh_sb, queries[0], 10).unwrap();
        let ref_hits = ref_gstore.search_kw(queries[0], 10).unwrap();
        assert_eq!(
            sh_hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            ref_hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>()
        );
    }

    let _ = fs::remove_dir_all(&work);
}

#[cfg(feature = "seal")]
#[test]
fn global_streaming_build_http_src_dst_prefix_and_resume() {
    use std::collections::BTreeMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;
    use excellentdb::{
        build_global_index, seal_store_dir, upload_dir_to_http_with_options, GlobalBuildOptions,
        GlobalManifest, GlobalStore, HttpBlob, HttpUploadOptions, SealOptions, StoreKey,
    };

    let work = fresh_temp_dir("global_stage2b_http");
    let plain_src = work.join("plain_src");
    let mut traces = synthetic_traces();
    for i in 0..40 {
        traces.push(Trace {
            id: format!("trace-http-{i:03}"),
            repo: format!("acme/svc-{}", i % 4),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Investigate http_stream_{i:03} worker_batch_{}", i % 5),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Verified part_resume_{i:03} error[E0382]"),
                },
            ],
        });
    }
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 16_000,
        bloom_max_bytes: 4096,
    };
    ingest_sharded(traces.into_iter(), &plain_src, &shard_opts).unwrap();

    let ref_dir = work.join("ref_plain");
    build_global_index(&plain_src, &ref_dir, None, &GlobalBuildOptions::default()).unwrap();
    let ref_gstore = GlobalStore::open(&ref_dir).unwrap();

    let key_path = work.join("s2b.key");
    let key = StoreKey::generate().unwrap();
    key.write_hex_file(&key_path).unwrap();

    let sealed_src = work.join("sealed_src");
    let seal_opts = SealOptions {
        block_size: 4096,
        part_size: 16_384,
        store_id: None,
        object_block_sizes: BTreeMap::new(),
    };
    seal_store_dir(&plain_src, &sealed_src, &key, &seal_opts).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let obj_store: Arc<Mutex<std::collections::HashMap<String, Vec<u8>>>> =
        Arc::new(Mutex::new(std::collections::HashMap::new()));
    let obj_store_bg = Arc::clone(&obj_store);
    let token = "stage2b-mock-token";

    let srv = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let st = Arc::clone(&obj_store_bg);
                    std::thread::spawn(move || handle_test_r2(stream, st, token));
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
    });

    fn handle_test_r2(
        stream: TcpStream,
        store: Arc<Mutex<std::collections::HashMap<String, Vec<u8>>>>,
        token: &str,
    ) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let mut reader = BufReader::new(stream);
        loop {
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                break;
            }
            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                break;
            }
            let (method, path) = (parts[0], parts[1]);
            let mut auth = String::new();
            let mut range: Option<String> = None;
            let mut clen: usize = 0;
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 {
                    return;
                }
                let t = h.trim();
                if t.is_empty() {
                    break;
                }
                if let Some((k, v)) = t.split_once(':') {
                    match k.trim().to_ascii_lowercase().as_str() {
                        "authorization" => auth = v.trim().to_owned(),
                        "range" => range = Some(v.trim().to_owned()),
                        "content-length" => clen = v.trim().parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            let mut body = vec![0u8; clen];
            if clen > 0 && reader.read_exact(&mut body).is_err() {
                break;
            }
            let w = reader.get_mut();
            if auth != format!("Bearer {token}") {
                let _ = w.write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                let _ = w.flush();
                continue;
            }
            if path == "/batch" && method == "POST" {
                let items: Vec<serde_json::Value> =
                    serde_json::from_slice(&body).unwrap_or_default();
                let guard = store.lock().unwrap();
                let mut concat = Vec::new();
                let mut lens = Vec::with_capacity(items.len());
                let mut not_found: Option<String> = None;
                for it in &items {
                    let name = it["name"].as_str().unwrap_or("");
                    let off = it["offset"].as_u64().unwrap_or(0) as usize;
                    let len = it["length"].as_u64().map(|x| x as usize);
                    let Some(bytes) = guard.get(name) else {
                        not_found = Some(name.to_owned());
                        break;
                    };
                    let slice = if off >= bytes.len() {
                        &[][..]
                    } else {
                        let end = match len {
                            Some(l) => off.saturating_add(l).min(bytes.len()),
                            None => bytes.len(),
                        };
                        &bytes[off..end]
                    };
                    lens.push(slice.len().to_string());
                    concat.extend_from_slice(slice);
                }
                drop(guard);
                if let Some(nf) = not_found {
                    let msg = format!("not found: {nf}");
                    let resp = format!(
                        "HTTP/1.1 404 Not Found\r\nx-batch-error: not-found\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{msg}",
                        msg.len()
                    );
                    let _ = w.write_all(resp.as_bytes());
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nx-batch-lengths: {}\r\nConnection: keep-alive\r\n\r\n",
                        concat.len(),
                        lens.join(",")
                    );
                    let _ = w.write_all(resp.as_bytes());
                    let _ = w.write_all(&concat);
                }
                let _ = w.flush();
                continue;
            }
            let Some(name) = path.strip_prefix("/o/") else {
                let _ = w.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                let _ = w.flush();
                continue;
            };
            match method {
                "PUT" => {
                    store.lock().unwrap().insert(name.to_owned(), body);
                    let _ = w.write_all(
                        b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                    );
                }
                "HEAD" => {
                    if let Some(l) = store.lock().unwrap().get(name).map(|v| v.len()) {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {l}\r\nAccept-Ranges: bytes\r\nConnection: keep-alive\r\n\r\n"
                        );
                        let _ = w.write_all(resp.as_bytes());
                    } else {
                        let _ = w.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                        );
                    }
                }
                "GET" => {
                    let data = store.lock().unwrap().get(name).cloned();
                    let Some(bytes) = data else {
                        let _ = w.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                        );
                        let _ = w.flush();
                        continue;
                    };
                    if let Some(ref r) = range {
                        let spec = r.strip_prefix("bytes=").unwrap_or("");
                        let (s_s, e_s) = spec.split_once('-').unwrap_or(("0", ""));
                        let s: usize = s_s.parse().unwrap_or(0);
                        let e = e_s
                            .parse::<usize>()
                            .unwrap_or(bytes.len().saturating_sub(1))
                            .min(bytes.len().saturating_sub(1));
                        let slice = &bytes[s..=e];
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                            bytes.len(),
                            slice.len()
                        );
                        let _ = w.write_all(resp.as_bytes());
                        let _ = w.write_all(slice);
                    } else {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                            bytes.len()
                        );
                        let _ = w.write_all(resp.as_bytes());
                        let _ = w.write_all(&bytes);
                    }
                }
                _ => {
                    let _ = w.write_all(
                        b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                    );
                }
            }
            let _ = w.flush();
        }
    }

    let url = format!("http://{addr}");
    let http_up = HttpBlob::new(&url, token).unwrap().with_part_size(16_384);
    upload_dir_to_http_with_options(
        &sealed_src,
        &http_up,
        &HttpUploadOptions {
            prefix: Some("test-pfx".into()),
            part_size: 16_384,
            resume: false,
            verify: true,
            concurrency: 4,
        },
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let out1 = Command::new(bin)
        .env("EXCELLENTDB_R2_TOKEN", token)
        .env("EXCELLENTDB_R2_PREFIX", "test-pfx")
        .args([
            "build-global",
            "--src-url",
            &url,
            "--dst-url",
            &url,
            "--key-file",
            key_path.to_str().unwrap(),
            "--part-size",
            "16K",
            "--src-part-size",
            "16K",
            "--max-local-gib",
            "1",
            "--concurrency",
            "8",
        ])
        .output()
        .expect("run excellentdb build-global remote");
    assert!(
        out1.status.success(),
        "remote build-global failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let j1: serde_json::Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(j1["sealed"], true);
    assert!(j1["peak_local_disk_bytes"].as_u64().unwrap() <= 16_384);
    assert!(j1["peak_rss_bytes"].as_u64().unwrap() > 0);
    assert!(j1["bytes_downloaded"].as_u64().unwrap() > 0);
    assert!(j1["bytes_uploaded"].as_u64().unwrap() > 0);
    assert!(j1["parts_total"].as_u64().unwrap() >= 3);
    assert_eq!(j1["parts_skipped"].as_u64().unwrap(), 0);

    let manifest_raw = obj_store
        .lock()
        .unwrap()
        .get("test-pfx/g/MANIFEST.json")
        .cloned()
        .expect("g/MANIFEST.json uploaded under prefix");
    let gm = GlobalManifest::from_json_bytes(&manifest_raw).unwrap();
    assert!(gm.sealed);
    assert_eq!(gm.part_size, 16_384);

    // Second run with resume: EVERY data part must be skipped via HEAD!
    let out2 = Command::new(bin)
        .env("EXCELLENTDB_R2_TOKEN", token)
        .env("EXCELLENTDB_R2_PREFIX", "test-pfx")
        .args([
            "build-global",
            "--src-url",
            &url,
            "--dst-url",
            &url,
            "--key-file",
            key_path.to_str().unwrap(),
            "--part-size",
            "16K",
            "--src-part-size",
            "16K",
            "--max-local-gib",
            "1",
        ])
        .output()
        .expect("run excellentdb build-global remote resume");
    assert!(out2.status.success());
    let j2: serde_json::Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(
        j2["parts_skipped"].as_u64().unwrap(),
        j2["parts_total"].as_u64().unwrap(),
        "second run must skip every part via HEAD"
    );

    let queries = [
        "oauth2_callback_handler PKCE refresh",
        "http_stream_017 worker_batch_2",
    ];
    let http_cache = work.join("http_global_cache");
    for (qi, &q) in queries.iter().enumerate() {
        let ref_hits = ref_gstore.search_kw(q, 10).unwrap();
        let s_out = Command::new(bin)
            .env("EXCELLENTDB_R2_TOKEN", token)
            .env("EXCELLENTDB_R2_PREFIX", "test-pfx")
            .args([
                "search",
                "--url",
                &url,
                "--part-size",
                "16K",
                "--sealed",
                "--key-file",
                key_path.to_str().unwrap(),
                "--global",
                "--global-cache",
                http_cache.to_str().unwrap(),
                "--cold",
                "--json",
                "--q",
                q,
            ])
            .output()
            .expect("run excellentdb search --url --global --cold");
        assert!(
            s_out.status.success(),
            "remote global search failed: {}",
            String::from_utf8_lossy(&s_out.stderr)
        );
        let sv: serde_json::Value = serde_json::from_slice(&s_out.stdout).unwrap();
        let got_ids: Vec<&str> = sv["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap())
            .collect();
        let want_ids: Vec<&str> = ref_hits.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(got_ids, want_ids);
        if qi > 0 {
            let r = sv["rounds"].as_u64().unwrap();
            assert!((1..=2).contains(&r), "expected 1..=2 rounds, got {r}");
        }
    }

    stop.store(true, Ordering::Relaxed);
    let _ = srv.join();
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn global_warm_store_demand_pages_blocks_and_reuses_cache() {
    use excellentdb::{
        build_global_index, ingest_sharded, Blob, GlobalBuildOptions, GlobalStore, IngestOptions,
        LocalBlob, Mode, MultiStore, Query, ShardOptions, GLOBAL_POST_FILE, GLOBAL_SLOTS_FILE,
    };

    let work = fresh_temp_dir("global_warm_demand");
    let store_dir = work.join("store");

    // 260 docs with rich vocabulary so g/slots.bin and g/post.bin span many blocks,
    // and prefix_blocks = 1 forces a real tail-block demand fetch on common terms!
    let mut traces = Vec::with_capacity(260);
    for i in 0..260usize {
        let extra = if i % 2 == 0 {
            "common_alpha_token shared_beta_marker"
        } else {
            "common_alpha_token"
        };
        let rare = if i == 17 {
            "needle_delta_17 rare_gamma_token"
        } else if i == 18 || i == 19 {
            "rare_gamma_token background_noise"
        } else {
            "background_noise"
        };
        let mut uniq = String::new();
        for j in 0..32usize {
            uniq.push_str(&format!(" vocab_{i}_{j}"));
        }
        // Multi-doc cohort tokens (df >= 13) so g/post.bin stays multi-block even with
        // inline df=1/2 slots and compact TF blocks.
        let cohort = i % 20;
        for j in 0..24usize {
            uniq.push_str(&format!(" cohort_{cohort}_{j}"));
        }
        traces.push(Trace {
            id: format!("00000000-0000-4000-8000-{i:012x}"),
            repo: format!("org/repo-{}", i % 5),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("{extra} {rare}"),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("step {i}{uniq}"),
                },
            ],
        });
    }

    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 32_000,
        bloom_max_bytes: 4096,
    };
    ingest_sharded(traces.into_iter(), &store_dir, &shard_opts).unwrap();

    // prefix_blocks = 1 (128 postings) guarantees common_alpha_token (df=260 > 128) has tail blocks!
    let g_opts = GlobalBuildOptions {
        prefix_blocks: 1,
        ..GlobalBuildOptions::default()
    };
    build_global_index(&store_dir, &store_dir, None, &g_opts).unwrap();

    let slots_size = fs::metadata(store_dir.join(GLOBAL_SLOTS_FILE)).unwrap().len();
    let post_size = fs::metadata(store_dir.join(GLOBAL_POST_FILE)).unwrap().len();
    assert!(
        slots_size > 16_384 && post_size > 16_384,
        "expected multi-block global files, got slots={slots_size}, post={post_size}"
    );

    let multi = MultiStore::open(&store_dir).unwrap();
    let gstore = GlobalStore::open_blob(LocalBlob::open(&store_dir)).unwrap();
    let after_open = gstore.blob().stats();

    // 1. First query must fetch only needed blocks (much smaller than whole slots + post files).
    let q1 = "needle_delta_17 rare_gamma_token";
    let h1 = gstore.search_kw(q1, 10).unwrap();
    let after_q1 = gstore.blob().stats();
    let q1_bytes = after_q1.bytes - after_open.bytes;
    assert!(
        q1_bytes < (slots_size + post_size) / 2,
        "warm GlobalStore must not prefetch whole files: read {q1_bytes} B vs total {} B",
        slots_size + post_size
    );
    assert!(gstore.cached_slot_blocks() > 0);
    assert!(gstore.cached_post_blocks() > 0);
    assert_eq!(h1[0].id, "00000000-0000-4000-8000-000000000011");

    // 2. Repeating the exact same query must do ZERO blob I/O!
    let h1_repeat = gstore.search_kw(q1, 10).unwrap();
    let after_q1_rep = gstore.blob().stats();
    assert_eq!(h1, h1_repeat);
    assert_eq!(after_q1_rep.gets, after_q1.gets, "repeat must reuse cached blocks");
    assert_eq!(after_q1_rep.bytes, after_q1.bytes, "repeat must read 0 bytes");

    // 3. Query that exercises tail blocks (df=260 with prefix_blocks=1) matches MultiStore top-10
    //    and reuses cached tail blocks on repeat!
    let q2 = "common_alpha_token shared_beta_marker";
    let ref_h2 = multi.search(&Query::new(q2, Mode::Keyword, 10)).unwrap();
    let h2 = gstore.search_kw(q2, 10).unwrap();
    let after_q2 = gstore.blob().stats();
    let h2_repeat = gstore.search_kw(q2, 10).unwrap();
    let after_q2_rep = gstore.blob().stats();
    assert_eq!(h2, h2_repeat);
    assert_eq!(after_q2_rep.gets, after_q2.gets, "tail repeat must read 0 gets");
    assert_eq!(after_q2_rep.bytes, after_q2.bytes, "tail repeat must read 0 bytes");
    assert_eq!(h2.len(), ref_h2.len());
    for (a, b) in h2.iter().zip(ref_h2.iter()) {
        assert!((a.score - b.score).abs() < 0.02, "tail score diff: {} vs {}", a.score, b.score);
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cold_vec_v12_parity_and_mixed_v11_v12_store() {
    let work = fresh_temp_dir("cold_vec_v12_mixed");
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).unwrap();

    let mut lines = Vec::new();
    for i in 0..80usize {
        let tag = match i % 4 {
            0 => "alpha_vec_kernel",
            1 => "beta_cache_index",
            2 => "gamma_shard_route",
            _ => "delta_trace_store",
        };
        lines.push(format!(
            r#"{{"id":"v12-doc-{i:03}","repo":"org/repo","steps":[{{"r":"user","t":"investigate {tag} latency item_{i:03} shared_term_common"}},{{"r":"assistant","t":"checked {tag} block directory and lossless original text payload_{i:03}"}}]}}"#
        ));
    }
    let jsonl = lines.join("\n");
    let s_v12 = work.join("store_v12");
    let bp = excellentdb::scan_boilerplate_reader(Cursor::new(jsonl.as_bytes())).unwrap();
    let opts = ShardOptions {
        shard_bytes: 6_000,
        ingest: IngestOptions {
            boilerplate: Some(Arc::new(bp)),
            ..IngestOptions::default()
        },
        ..ShardOptions::default()
    };
    let st = excellentdb::ingest_reader_sharded(Cursor::new(jsonl.as_bytes()), &s_v12, &opts).unwrap();
    assert!(st.shards >= 2, "expected >=2 shards, got {}", st.shards);

    // Default ingest must produce TSPV v12 on every shard.
    let manifest = excellentdb::Manifest::from_json_bytes(&fs::read(s_v12.join("manifest.json")).unwrap()).unwrap();
    for sh in &manifest.shards {
        let vb = fs::read(s_v12.join(&sh.name).join(excellentdb::VECTORS_FILE)).unwrap();
        assert_eq!(excellentdb::decode_vectors_version(&vb).unwrap(), excellentdb::VECTORS_VERSION_BLOCKED);
    }

    // Build all-v11 and mixed v11+v12 copies sharing everything else via copy.
    let copy_dir_recursive = |src: &std::path::Path, dst: &std::path::Path| {
        fs::create_dir_all(dst).unwrap();
        for entry in fs::read_dir(src).unwrap() {
            let e = entry.unwrap();
            let p = e.path();
            let out = dst.join(e.file_name());
            if p.is_dir() {
                fs::create_dir_all(&out).unwrap();
                for inner in fs::read_dir(&p).unwrap() {
                    let ie = inner.unwrap();
                    fs::copy(ie.path(), out.join(ie.file_name())).unwrap();
                }
            } else {
                fs::copy(&p, &out).unwrap();
            }
        }
    };
    let s_v11 = work.join("store_v11");
    let s_mix = work.join("store_mix");
    copy_dir_recursive(&s_v12, &s_v11);
    copy_dir_recursive(&s_v12, &s_mix);

    for (si, sh) in manifest.shards.iter().enumerate() {
        let vp = s_v12.join(&sh.name).join(excellentdb::VECTORS_FILE);
        let vd = excellentdb::decode_vectors(&fs::read(&vp).unwrap()).unwrap();
        let v11_bytes = excellentdb::encode_vectors_v11(
            vd.num_vecs,
            vd.dim,
            &vd.trigram_idf,
            &vd.vec_doc_ids,
            &vd.scales,
            &vd.vectors_i4,
        )
        .unwrap();
        fs::write(s_v11.join(&sh.name).join(excellentdb::VECTORS_FILE), &v11_bytes).unwrap();
        if si == 0 {
            fs::write(s_mix.join(&sh.name).join(excellentdb::VECTORS_FILE), &v11_bytes).unwrap();
        }
    }

    for dir in [&s_v11, &s_v12, &s_mix] {
        let _ = excellentdb::build_global_index(dir, dir, None, &excellentdb::GlobalBuildOptions::default()).unwrap();
    }

    // Warm parity
    let ms11 = MultiStore::open(&s_v11).unwrap();
    let ms12 = MultiStore::open(&s_v12).unwrap();
    let msm = MultiStore::open(&s_mix).unwrap();

    let c11 = work.join("cache_v11");
    let c12 = work.join("cache_v12");
    let cm = work.join("cache_mix");
    let queries = [
        "alpha_vec_kernel item_004",
        "beta_cache_index shared_term_common",
        "gamma_shard_route delta_trace_store",
        "shared_term_common payload_055",
    ];
    for q in queries {
        let w11 = ms11.search(&Query::new(q, Mode::Vector, 10)).unwrap();
        let w12 = ms12.search(&Query::new(q, Mode::Vector, 10)).unwrap();
        let wm = msm.search(&Query::new(q, Mode::Vector, 10)).unwrap();
        assert_eq!(w11.len(), w12.len());
        assert_eq!(w11.len(), wm.len());
        for ((a, b), c) in w11.iter().zip(w12.iter()).zip(wm.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.id, c.id);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
            assert_eq!(a.score.to_bits(), c.score.to_bits());
        }

        let b11 = excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s_v11), &c11, "k11").unwrap();
        let b12 = excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s_v12), &c12, "k12").unwrap();
        let bm = excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s_mix), &cm, "km").unwrap();
        let (h11, _) = excellentdb::cold_search_global_vec(&b11, q, 10).unwrap();
        let (h12, _) = excellentdb::cold_search_global_vec(&b12, q, 10).unwrap();
        let (hm, _) = excellentdb::cold_search_global_vec(&bm, q, 10).unwrap();
        assert_eq!(h11.len(), h12.len());
        assert_eq!(h11.len(), hm.len());
        for ((a, b), c) in h11.iter().zip(h12.iter()).zip(hm.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.id, c.id);
            assert_eq!(a.score.to_bits(), b.score.to_bits());
            assert_eq!(a.score.to_bits(), c.score.to_bits());
        }
    }

    // Lossless `get` parity on sampled docs across all shards
    for i in [0usize, 19, 40, 61, 79] {
        let id = format!("v12-doc-{i:03}");
        let g11 = ms11.get(&id).unwrap().unwrap();
        let g12 = ms12.get(&id).unwrap().unwrap();
        assert_eq!(g11, g12);
    }

    let _ = fs::remove_dir_all(&work);
}

#[cfg(feature = "seal")]
#[test]
fn cold_vec_v12_sealed_64k_and_16k_parity() {
    use excellentdb::{seal_store_dir, SealOptions, SealedBlob, StoreKey};
    let work = fresh_temp_dir("cold_vec_v12_sealed");
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).unwrap();

    let mut lines = Vec::new();
    for i in 0..120usize {
        lines.push(format!(
            r#"{{"id":"seal-doc-{i:03}","repo":"org/repo","steps":[{{"r":"user","t":"query_tok_{} shared_seal_term doc_{i:03}"}},{{"r":"assistant","t":"response body for sealed vector block test number_{i:03} with extra padding tokens alpha beta gamma delta epsilon"}}]}}"#,
            i % 7
        ));
    }
    let jsonl = lines.join("\n");
    let plain = work.join("plain");
    let bp = excellentdb::scan_boilerplate_reader(Cursor::new(jsonl.as_bytes())).unwrap();
    excellentdb::ingest_reader_sharded(
        Cursor::new(jsonl.as_bytes()),
        &plain,
        &ShardOptions {
            shard_bytes: 20_000,
            ingest: IngestOptions {
                boilerplate: Some(Arc::new(bp)),
                ..IngestOptions::default()
            },
            ..ShardOptions::default()
        },
    )
    .unwrap();
    let _ = excellentdb::build_global_index(&plain, &plain, None, &excellentdb::GlobalBuildOptions::default()).unwrap();

    let key = StoreKey::generate().unwrap();
    let s64 = work.join("sealed64");
    let s16 = work.join("sealed16");
    seal_store_dir(&plain, &s64, &key, &SealOptions::default()).unwrap();
    let mut opts16 = SealOptions::default();
    opts16.object_block_sizes.insert("vectors.bin".to_owned(), 16 * 1024);
    seal_store_dir(&plain, &s16, &key, &opts16).unwrap();

    let cp = work.join("cp");
    let c64 = work.join("c64");
    let c16 = work.join("c16");
    let q = "query_tok_3 shared_seal_term";

    // Bootstrap caches
    let _ = excellentdb::cold_search_global_vec(
        &excellentdb::GlobalCacheBlob::new(LocalBlob::open(&plain), &cp, "p").unwrap(),
        q,
        10,
    )
    .unwrap();
    let _ = excellentdb::cold_search_global_vec(
        &SealedBlob::new(
            excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s64), &c64, "s64").unwrap(),
            key.clone(),
        )
        .with_coalesce_gap(0),
        q,
        10,
    )
    .unwrap();
    let _ = excellentdb::cold_search_global_vec(
        &SealedBlob::new(
            excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s16), &c16, "s16").unwrap(),
            key.clone(),
        )
        .with_coalesce_gap(0),
        q,
        10,
    )
    .unwrap();

    // Steady-state cached queries
    let (hp, sp) = excellentdb::cold_search_global_vec(
        &excellentdb::GlobalCacheBlob::new(LocalBlob::open(&plain), &cp, "p").unwrap(),
        q,
        10,
    )
    .unwrap();
    let (h64, st64) = excellentdb::cold_search_global_vec(
        &SealedBlob::new(
            excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s64), &c64, "s64").unwrap(),
            key.clone(),
        )
        .with_coalesce_gap(0),
        q,
        10,
    )
    .unwrap();
    let (h16, st16) = excellentdb::cold_search_global_vec(
        &SealedBlob::new(
            excellentdb::GlobalCacheBlob::new(LocalBlob::open(&s16), &c16, "s16").unwrap(),
            key.clone(),
        )
        .with_coalesce_gap(0),
        q,
        10,
    )
    .unwrap();

    assert!(sp.rounds <= 3);
    assert!(st64.rounds <= 3);
    assert!(st16.rounds <= 3);
    assert_eq!(hp.len(), h64.len());
    assert_eq!(hp.len(), h16.len());
    for ((a, b), c) in hp.iter().zip(h64.iter()).zip(h16.iter()) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.id, c.id);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
        assert_eq!(a.score.to_bits(), c.score.to_bits());
    }

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn passage_search_and_verbatim_turn_citations_single_sharded_and_sealed() {
    let traces = synthetic_traces();
    let single_dir = fresh_temp_dir("pass-single");
    let sharded_dir = fresh_temp_dir("pass-sharded");

    excellentdb::ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default())
        .expect("single ingest");
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 200,
        bloom_max_bytes: 4096,
    };
    ingest_sharded(traces.clone().into_iter(), &sharded_dir, &shard_opts)
        .expect("sharded ingest");

    let by_id: std::collections::HashMap<&str, &Trace> =
        traces.iter().map(|t| (t.id.as_str(), t)).collect();
    let q = "oauth2_callback_handler PKCE token refresh expiry jitter";

    // Single-segment Store
    let store = Store::open(&single_dir).expect("open single");
    let sess_before = store.search(&Query::new(q, Mode::Hybrid, 5)).expect("hyb before");
    let p2 = store.search_passages(q, 2).expect("pass k=2");
    let p5 = store.search_passages(q, 5).expect("pass k=5");
    assert!(!p5.is_empty());
    assert_eq!(p5[0].doc_id, "trace-oauth");
    assert_eq!(p2, p5[..p2.len()], "single Store search_passages must be prefix-consistent");
    let cit = store
        .resolve_passage_citation(&p5[0])
        .expect("resolve citation")
        .expect("citation exists");
    let orig = by_id[p5[0].doc_id.as_str()];
    assert!(cit.step_start <= cit.step_end);
    assert_eq!(cit.num_steps as usize, orig.steps.len());
    let expected_steps: Vec<String> = orig.steps[cit.step_start as usize..=cit.step_end as usize]
        .iter()
        .map(|s| s.text.clone())
        .collect();
    assert_eq!(cit.steps, expected_steps, "citation steps must match original trace verbatim");
    assert_eq!(
        store.get_steps("trace-oauth").expect("get_steps").unwrap(),
        orig.steps.iter().map(|s| s.text.clone()).collect::<Vec<_>>()
    );
    let (ts0, ts1) = excellentdb::resolve_passage_step_span_from_trace(
        orig,
        None,
        p5[0].start_group,
        p5[0].end_group,
    )
    .expect("trace span");
    assert!(ts0 <= ts1 && (ts1 as usize) < orig.steps.len());
    assert_eq!(
        store.search(&Query::new(q, Mode::Hybrid, 5)).expect("hyb after"),
        sess_before,
        "search_passages must not alter Hybrid session ranking"
    );

    // Multi-shard MultiStore
    let ms = MultiStore::open(&sharded_dir).expect("open sharded");
    let ms_p2 = ms.search_passages(q, 2).expect("ms pass k=2");
    let ms_p5 = ms.search_passages(q, 5).expect("ms pass k=5");
    assert!(!ms_p5.is_empty());
    assert_eq!(ms_p5[0].doc_id, "trace-oauth");
    assert_eq!(ms_p2, ms_p5[..ms_p2.len()], "MultiStore search_passages must be prefix-consistent");
    let ms_cit = ms
        .resolve_passage_citation(&ms_p5[0])
        .expect("ms resolve citation")
        .expect("ms citation exists");
    assert_eq!(ms_cit.steps, expected_steps);
    assert_eq!(ms.get_steps("missing-doc").expect("missing steps"), None);

    #[cfg(feature = "seal")]
    {
        use excellentdb::{seal_store_dir, SealOptions, StoreKey};
        let sealed_dir = fresh_temp_dir("pass-sealed");
        let key = StoreKey::generate().expect("gen key");
        let opts = SealOptions {
            block_size: 4096,
            part_size: 0,
            store_id: None,
            object_block_sizes: std::collections::BTreeMap::new(),
        };
        seal_store_dir(&sharded_dir, &sealed_dir, &key, &opts).expect("seal");
        let sms = MultiStore::open_sealed(&sealed_dir, key).expect("open sealed");
        let sp5 = sms.search_passages(q, 5).expect("sealed pass k=5");
        assert_eq!(sp5[0].doc_id, ms_p5[0].doc_id);
        assert_eq!(sp5[0].start_group, ms_p5[0].start_group);
        assert_eq!(sp5[0].end_group, ms_p5[0].end_group);
        let scit = sms
            .resolve_passage_citation(&sp5[0])
            .expect("sealed citation")
            .expect("sealed citation exists");
        assert_eq!(scit, ms_cit);
        let _ = fs::remove_dir_all(&sealed_dir);
    }

    let _ = fs::remove_dir_all(&single_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
}


#[test]
fn passage_citation_alignment_exact_with_boilerplate_system_and_tools() {
    let bp_hdr =
        "Workspace environment instructions follow standard repository policy checks.";
    let mut traces = Vec::new();
    for i in 0..12 {
        traces.push(Trace {
            id: format!("bp-doc-{i:02}"),
            repo: "acme/service".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("{bp_hdr} Inspect service module component{i} settings."),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Checked service module component{i} configuration."),
                },
            ],
        });
    }
    let repeated_tool =
        "{\"status\":\"ok\",\"item\":\"repeated_value\",\"code\":\"retry_loop\"} ".repeat(35);
    let target_trace = Trace {
        id: "trace-target".into(),
        repo: "acme/service".into(),
        steps: vec![
            Step {
                role: "system".into(),
                text: "You are a helpful coding assistant operating in a sandbox.".into(),
            },
            Step {
                role: "system".into(),
                text: "<environment_context>cwd=/repo</environment_context>".into(),
            },
            Step {
                role: "system".into(),
                text: "Message Type: NEW_TASK\nTask name: lease_audit\nPayload: Review lease renewal timeouts carefully.".into(),
            },
            Step {
                role: "user".into(),
                text: format!("{bp_hdr} Investigate webhook retry backoff and lease expiry."),
            },
            Step {
                role: "system".into(),
                text: "Script completed\nWall time: 1.2s\nExit code: 0".into(),
            },
            Step {
                role: "assistant".into(),
                text: repeated_tool,
            },
            Step {
                role: "assistant".into(),
                text: "Root cause: zirconium_lease_guard skipped exponential backoff renewal during webhook retry storm.".into(),
            },
        ],
    };
    traces.push(target_trace.clone());

    let bp = excellentdb::scan_boilerplate_traces(&traces);
    assert!(!bp.is_empty(), "expected populated boilerplate table");

    let single_dir = fresh_temp_dir("pass-r8-single");
    let sharded_dir = fresh_temp_dir("pass-r8-sharded");
    excellentdb::ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default())
        .expect("single ingest");
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 2048,
        bloom_max_bytes: 4096,
    };
    ingest_sharded(traces.clone().into_iter(), &sharded_dir, &shard_opts)
        .expect("sharded ingest");

    let q = "zirconium_lease_guard exponential backoff webhook retry storm";
    let store = Store::open(&single_dir).expect("open single");
    let sess_before = store.search(&Query::new(q, Mode::Hybrid, 5)).expect("hyb before");
    let hits = store.search_passages(q, 5).expect("single search_passages");
    assert_eq!(hits[0].doc_id, "trace-target");
    let (oracle_lo, oracle_hi) = excellentdb::resolve_passage_step_span_from_trace(
        &target_trace,
        Some(&bp),
        hits[0].start_group,
        hits[0].end_group,
    )
    .expect("oracle span");
    let expected_steps: Vec<String> = target_trace.steps[oracle_lo as usize..=oracle_hi as usize]
        .iter()
        .map(|s| s.text.clone())
        .collect();
    let cit = store
        .resolve_passage_citation(&hits[0])
        .expect("single resolve")
        .expect("single citation");
    assert_eq!((cit.step_start, cit.step_end), (oracle_lo, oracle_hi));
    assert_eq!(cit.steps, expected_steps);
    assert_eq!(
        store.search(&Query::new(q, Mode::Hybrid, 5)).expect("hyb after"),
        sess_before
    );

    let ms = MultiStore::open(&sharded_dir).expect("open sharded");
    let ms_hits = ms.search_passages(q, 5).expect("ms search_passages");
    assert_eq!(ms_hits[0].doc_id, "trace-target");
    let ms_cit = ms
        .resolve_passage_citation(&ms_hits[0])
        .expect("ms resolve")
        .expect("ms citation");
    assert_eq!((ms_cit.step_start, ms_cit.step_end), (oracle_lo, oracle_hi));
    assert_eq!(ms_cit.steps, expected_steps);

    #[cfg(feature = "seal")]
    {
        use excellentdb::{seal_store_dir, SealOptions, StoreKey};
        let sealed_dir = fresh_temp_dir("pass-r8-sealed");
        let key = StoreKey::generate().expect("gen key");
        let opts = SealOptions {
            block_size: 4096,
            part_size: 0,
            store_id: None,
            object_block_sizes: std::collections::BTreeMap::new(),
        };
        seal_store_dir(&sharded_dir, &sealed_dir, &key, &opts).expect("seal");
        let sms = MultiStore::open_sealed(&sealed_dir, key).expect("open sealed");
        let sh = sms.search_passages(q, 5).expect("sealed search_passages");
        let scit = sms
            .resolve_passage_citation(&sh[0])
            .expect("sealed resolve")
            .expect("sealed citation");
        assert_eq!(scit, ms_cit);
        let _ = fs::remove_dir_all(&sealed_dir);
    }

    let _ = fs::remove_dir_all(&single_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
}

#[test]
fn dense_ivf_warm_cold_parity_and_hybrid() {
    use excellentdb::ivf::{build_dense_ivf_deduped, DenseIvfBuildOptions};
    use excellentdb::{cold_search_dense, cold_search_dense_with_nprobe, DENSE_IVF_FILE};

    let dir = fresh_temp_dir("dense-ivf-e2e");
    let traces: Vec<Trace> = (0..40)
        .map(|i| Trace {
            id: format!("doc-{i:03}"),
            repo: "org/repo".into(),
            steps: vec![Step {
                role: "user".into(),
                text: format!(
                    "session topic_{} investigating module_{} deployment bug",
                    i % 8,
                    i
                ),
            }],
        })
        .collect();
    excellentdb::ingest(traces.into_iter(), &dir, &IngestOptions::default()).expect("ingest");

    // Build a deterministic 768-dim dense_ivf.bin aligned to store doc_ids.
    let dim = 768usize;
    let mut state = 0x2026_1230_0001_CAFEu64;
    let mut next_f = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (((z as f64) / (u64::MAX as f64)) * 2.0 - 1.0) as f32
    };
    let mut uvecs = Vec::with_capacity(40 * dim);
    for _ in 0..40 {
        let mut v = vec![0.0f32; dim];
        let mut n2 = 0.0f32;
        for x in &mut v {
            let r = next_f();
            *x = r;
            n2 += r * r;
        }
        let inv = 1.0 / n2.sqrt();
        for x in &mut v {
            *x *= inv;
        }
        uvecs.extend_from_slice(&v);
    }
    let chunk_docs: Vec<u32> = (0..40).collect();
    let chunk_uids: Vec<u32> = (0..40).collect();
    let opts = DenseIvfBuildOptions {
        num_clusters: Some(4),
        kmeans_iters: 6,
        ..Default::default()
    };
    let ivf_bytes = build_dense_ivf_deduped(dim, &uvecs, &chunk_docs, &chunk_uids, &opts)
        .expect("build_dense_ivf_deduped");
    fs::write(dir.join(DENSE_IVF_FILE), &ivf_bytes).expect("write dense_ivf.bin");

    let store = Store::open(&dir).expect("open store");
    let stats = store.stats().expect("stats");
    assert!(
        stats.files.iter().any(|(name, sz)| name == DENSE_IVF_FILE && *sz > 0),
        "stats should include dense_ivf.bin"
    );

    let qvec = &uvecs[13 * dim..14 * dim];
    let warm = store.search_dense(qvec, 10).expect("warm dense");
    assert_eq!(warm[0].id, "doc-013");

    let blob = LocalBlob::open(&dir);
    let (cold, cstats) = cold_search_dense(&blob, qvec, 10).expect("cold dense");
    assert!(cstats.rounds <= 2, "cold rounds {} > 2", cstats.rounds);
    assert_eq!(warm.len(), cold.len());
    for (w, c) in warm.iter().zip(cold.iter()) {
        assert_eq!(w.id, c.id);
        assert_eq!(w.score.to_bits(), c.score.to_bits());
    }

    let (cold_np2, cstats2) =
        cold_search_dense_with_nprobe(&blob, qvec, 10, Some(2)).expect("cold np2");
    assert!(cstats2.rounds <= 2, "cold np2 rounds {} > 2", cstats2.rounds);
    assert!(cstats2.gets <= 4, "expected coalesced gets <= 4, got {}", cstats2.gets);
    let warm_np2 = store.search_dense_with_nprobe(qvec, 10, Some(2)).expect("warm np2");
    assert_eq!(warm_np2, cold_np2);

    let hyb = store
        .search_dense_hybrid("module_13 deployment bug", qvec, 5)
        .expect("dense hybrid");
    assert_eq!(hyb[0].id, "doc-013");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_query_parity_single_and_sharded() {
    use excellentdb::{fuse_multi_query_hits, MultiQueryFusion, MultiQueryOptions};

    let mut traces = Vec::new();
    let topics = [
        ("alpha", "oauth token refresh rotation pkce browser callback handler"),
        ("beta", "database migration advisory lock postgres concurrent pod startup"),
        ("gamma", "stripe webhook signature verification invoice billing retry"),
        ("delta", "macos notarization staple codesign dmg release pipeline"),
        ("epsilon", "docker container orphan cleanup watchdog timeout signal"),
        ("zeta", "sqlite schema discovery confinement journal audit receipt"),
        ("eta", "kubernetes deployment worker concurrency autoscaler metrics"),
        ("theta", "typescript symlink pnpm import resolver module boundary"),
    ];
    for (i, (tag, words)) in topics.iter().enumerate() {
        traces.push(Trace {
            id: format!("mq-{tag}-{i}"),
            repo: format!("org/{tag}"),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Help debug {words} inside our production service."),
                },
                Step {
                    role: "assistant".into(),
                    text: format!(
                        "Inspected {words} and fixed the edge case with regression tests passing cleanly."
                    ),
                },
            ],
        });
    }
    // Add a few noise docs so rankings and fusion scores are non-trivial.
    for i in 0..16 {
        traces.push(Trace {
            id: format!("mq-noise-{i:02}"),
            repo: "org/misc".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!(
                        "General maintenance task {i} checking oauth logs database retry billing deploy."
                    ),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Completed routine maintenance item {i} without code changes."),
                },
            ],
        });
    }

    let single_dir = fresh_temp_dir("mq-parity-single");
    let sharded_dir = fresh_temp_dir("mq-parity-sharded");
    excellentdb::ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default())
        .expect("single ingest");
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 600,
        bloom_max_bytes: 4096,
    };
    ingest_sharded(traces.into_iter(), &sharded_dir, &shard_opts).expect("sharded ingest");

    let queries = [
        "how do we handle login token rotation and renewal",
        "oauth browser callback pkce handler refresh",
        "session expiry renewal token rotation",
        "database advisory lock concurrent migration startup",
        "postgres pod migration lock race condition",
    ];

    let store = Store::open(&single_dir).expect("open single");
    let ms = MultiStore::open(&sharded_dir).expect("open sharded");

    for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
        // 1. Exact single-query parity.
        let opts1 = MultiQueryOptions {
            mode,
            k: 10,
            needle_gate: false,
            ..MultiQueryOptions::default()
        };
        let q1 = [queries[0]];
        assert_eq!(
            store.search_multi_query(&q1, &opts1).expect("single mq1"),
            store.search(&Query::new(queries[0], mode, 10)).expect("single q1"),
            "Store 1-query parity failed for {mode:?}"
        );
        assert_eq!(
            ms.search_multi_query(&q1, &opts1).expect("ms mq1"),
            ms.search(&Query::new(queries[0], mode, 10)).expect("ms q1"),
            "MultiStore 1-query parity failed for {mode:?}"
        );

        // 2. Exact 5-query batched parity vs 5 independent searches + fuse_multi_query_hits.
        for fusion in [
            MultiQueryFusion::Rrf,
            MultiQueryFusion::CombMnz,
            MultiQueryFusion::Calibrated,
        ] {
            let weights = vec![1.5, 1.0, 0.8, 1.0, 0.9];
            let opts = MultiQueryOptions {
                mode,
                k: 8,
                weights: weights.clone(),
                fusion,
                rrf_k: 20.0,
                needle_gate: false,
                sub_k: 100,
            };

            let single_manual: Vec<Vec<excellentdb::Hit>> = queries
                .iter()
                .map(|&q| store.search(&Query::new(q, mode, 100)).expect("ind single"))
                .collect();
            let expected_s = fuse_multi_query_hits(&single_manual, &weights, fusion, 20.0, 8);
            let actual_s = store.search_multi_query(&queries, &opts).expect("batched single");
            assert_eq!(
                actual_s.iter().map(|h| &h.id).collect::<Vec<_>>(),
                expected_s.iter().map(|h| &h.id).collect::<Vec<_>>(),
                "Store 5q ID parity failed for mode={mode:?} fusion={fusion:?}"
            );
            for (a, e) in actual_s.iter().zip(expected_s.iter()) {
                assert!(
                    (a.score - e.score).abs() < 1e-4,
                    "Store score mismatch for mode={mode:?} fusion={fusion:?}: {} vs {}",
                    a.score,
                    e.score
                );
            }

            let ms_manual: Vec<Vec<excellentdb::Hit>> = queries
                .iter()
                .map(|&q| ms.search(&Query::new(q, mode, 100)).expect("ind ms"))
                .collect();
            let expected_m = fuse_multi_query_hits(&ms_manual, &weights, fusion, 20.0, 8);
            let actual_m = ms.search_multi_query(&queries, &opts).expect("batched ms");
            assert_eq!(
                actual_m.iter().map(|h| &h.id).collect::<Vec<_>>(),
                expected_m.iter().map(|h| &h.id).collect::<Vec<_>>(),
                "MultiStore 5q ID parity failed for mode={mode:?} fusion={fusion:?}"
            );
            for (a, e) in actual_m.iter().zip(expected_m.iter()) {
                assert!(
                    (a.score - e.score).abs() < 1e-4,
                    "MultiStore score mismatch for mode={mode:?} fusion={fusion:?}: {} vs {}",
                    a.score,
                    e.score
                );
            }
        }
    }

    // 3. Structural needle gate short-circuits to queries[0] when enabled.
    let needle_qs = [
        "src/oauth_handler.rs exact_symbol_alpha",
        "database advisory lock concurrent migration startup",
    ];
    let gated = MultiQueryOptions {
        mode: Mode::Hybrid,
        k: 5,
        needle_gate: true,
        ..MultiQueryOptions::default()
    };
    assert_eq!(
        ms.search_multi_query(&needle_qs, &gated).expect("gated"),
        ms.search(&Query::new(needle_qs[0], Mode::Hybrid, 5))
            .expect("single needle")
    );

    let _ = fs::remove_dir_all(&single_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
}

#[test]
fn multi_query_passage_batch_split_over_64_terms() {
    use excellentdb::{fuse_multi_query_hits, MultiQueryFusion, MultiQueryOptions};

    let mut vocab = Vec::new();
    for i in 0..80 {
        vocab.push(format!("phenomenon{i:02}x"));
    }
    let traces: Vec<Trace> = (0..10)
        .map(|d| Trace {
            id: format!("split-doc-{d}"),
            repo: "org/split".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Investigate {} and {}.", vocab[d * 8], vocab[d * 8 + 1]),
                },
                Step {
                    role: "assistant".into(),
                    text: format!(
                        "Analyzed {} {} {} {} {} {}.",
                        vocab[d * 8 + 2],
                        vocab[d * 8 + 3],
                        vocab[d * 8 + 4],
                        vocab[d * 8 + 5],
                        vocab[d * 8 + 6],
                        vocab[d * 8 + 7]
                    ),
                },
            ],
        })
        .collect();
    let dir = fresh_temp_dir("mq-split-64");
    excellentdb::ingest(traces.into_iter(), &dir, &IngestOptions::default()).expect("ingest");
    let store = Store::open(&dir).expect("open");

    let q0 = vocab[0..20].join(" ");
    let q1 = vocab[20..40].join(" ");
    let q2 = vocab[40..60].join(" ");
    let q3 = vocab[60..80].join(" ");
    let qs = [q0.as_str(), q1.as_str(), q2.as_str(), q3.as_str()];
    let opts = MultiQueryOptions {
        mode: Mode::Hybrid,
        k: 10,
        fusion: MultiQueryFusion::Rrf,
        rrf_k: 20.0,
        needle_gate: false,
        sub_k: 100,
        ..MultiQueryOptions::default()
    };
    let manual: Vec<Vec<excellentdb::Hit>> = qs
        .iter()
        .map(|&q| store.search(&Query::new(q, Mode::Hybrid, 100)).expect("ind"))
        .collect();
    let expected = fuse_multi_query_hits(&manual, &[], MultiQueryFusion::Rrf, 20.0, 10);
    let actual = store.search_multi_query(&qs, &opts).expect("batched split");
    assert_eq!(
        actual.iter().map(|h| &h.id).collect::<Vec<_>>(),
        expected.iter().map(|h| &h.id).collect::<Vec<_>>()
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cold_vec_v12_streaming_ingest_roundtrip() {
    let work = fresh_temp_dir("cold_vec_v12_stream");
    let _ = fs::remove_dir_all(&work);
    fs::create_dir_all(&work).unwrap();

    let mut lines = Vec::new();
    for i in 0..75usize {
        lines.push(format!(
            r#"{{"id":"str-{i:03}","repo":"org/repo","steps":[{{"r":"user","t":"streaming v12 block {i} token_{}"}},{{"r":"assistant","t":"verified streaming block entry_{i:03} topic_{}"}}]}}"#,
            i % 9,
            i % 5
        ));
    }
    let jsonl = lines.join("\n");
    let store_dir = work.join("store");
    let sc_path = work.join("s0.sc");
    let bp = excellentdb::scan_boilerplate_reader(Cursor::new(jsonl.as_bytes())).unwrap();
    let shard_opts = ShardOptions {
        ingest: IngestOptions {
            boilerplate: Some(Arc::new(bp)),
            ..IngestOptions::default()
        },
        ..ShardOptions::default()
    };
    excellentdb::ingest_reader_single_shard(
        Cursor::new(jsonl.as_bytes()),
        &store_dir,
        "shard-0001",
        &sc_path,
        &shard_opts,
    )
    .unwrap();

    let vb = fs::read(store_dir.join(excellentdb::VECTORS_FILE)).unwrap();
    assert_eq!(excellentdb::decode_vectors_version(&vb).unwrap(), excellentdb::VECTORS_VERSION_BLOCKED);
    let (hdr, dir) = excellentdb::decode_vectors_dir(&vb).unwrap();
    assert_eq!(hdr.block_docs, excellentdb::DEFAULT_VEC_BLOCK_DOCS);
    assert!(!dir.is_empty());

    let decoded = excellentdb::decode_vectors(&vb).unwrap();
    let v11 = excellentdb::encode_vectors_v11(
        decoded.num_vecs,
        decoded.dim,
        &decoded.trigram_idf,
        &decoded.vec_doc_ids,
        &decoded.scales,
        &decoded.vectors_i4,
    )
    .unwrap();
    let re = excellentdb::decode_vectors(&v11).unwrap();
    assert_eq!(decoded.num_vecs, re.num_vecs);
    assert_eq!(decoded.dim, re.dim);
    assert_eq!(decoded.trigram_idf, re.trigram_idf);
    assert_eq!(decoded.vec_doc_ids, re.vec_doc_ids);
    assert_eq!(decoded.scales, re.scales);
    assert_eq!(decoded.vectors_i4, re.vectors_i4);

    let s = Store::open(&store_dir).unwrap();
    assert!(s.get("str-000").unwrap().unwrap().contains("streaming v12 block 0"));
    assert!(s.get("str-074").unwrap().unwrap().contains("streaming v12 block 74"));

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cold_vec_v12_corruption_and_bounds_rejected() {
    let dim = 32u32;
    let doc_ids: Vec<u32> = (0..10u32).collect();
    let tri = vec![1.0f32; 8];
    let scales = vec![0.5f32; doc_ids.len()];
    let vi4 = vec![0x12u8; doc_ids.len() * (dim as usize / 2)];
    let mut valid = excellentdb::encode_vectors_blocked(
        doc_ids.len() as u32,
        dim,
        &tri,
        &doc_ids,
        &scales,
        &vi4,
        4,
    )
    .unwrap();
    assert!(excellentdb::decode_vectors(&valid).is_ok());

    assert!(excellentdb::decode_vectors(&valid[..10]).is_err());
    valid[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(excellentdb::decode_vectors_version(&valid).is_err());
}

#[test]
fn session_cards_lossless_verbatim_citations_and_bridge_rescue() {
    use std::collections::HashMap;
    use std::sync::Arc;

    // Target trace uses low-level jargon; sidecar card uses plain-language description.
    let target_id = "card-target-zephyr";
    let target_trace = Trace {
        id: target_id.into(),
        repo: "acme/core".into(),
        steps: vec![
            Step {
                role: "user".into(),
                text: "Fix SIGSEGV inside ringbuf_alloc_slot under wraparound.".into(),
            },
            Step {
                role: "assistant".into(),
                text: "Patched head_idx CAS loop in ringbuf_alloc_slot and verified zero faults."
                    .into(),
            },
        ],
    };
    let mut traces = vec![target_trace.clone()];
    for i in 0..12 {
        traces.push(Trace {
            id: format!("card-dist-{i:02}"),
            repo: "acme/core".into(),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!("Routine task {i} reviewing telemetry buffers and metrics."),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Updated dashboard counters for module {i} and ran tests."),
                },
            ],
        });
    }

    let card_sentinel = "SYNTHETIC_CARD_ONLY_MARKER_9911";
    let mut cards = HashMap::new();
    cards.insert(
        target_id.to_owned(),
        format!(
            "Prevented memory crash during circular queue overflow when pointers wrapped around using atomic compare-and-swap synchronization. {card_sentinel}"
        ),
    );

    let ctrl_dir = fresh_temp_dir("cards-ctrl");
    let card_dir = fresh_temp_dir("cards-with");
    let card_sharded_dir = fresh_temp_dir("cards-sharded");

    excellentdb::ingest(traces.clone().into_iter(), &ctrl_dir, &IngestOptions::default())
        .expect("ctrl ingest");
    let card_opts = IngestOptions {
        session_cards: Some(Arc::new(cards)),
        ..IngestOptions::default()
    };
    excellentdb::ingest(traces.clone().into_iter(), &card_dir, &card_opts).expect("card ingest");
    ingest_sharded(
        traces.clone().into_iter(),
        &card_sharded_dir,
        &ShardOptions {
            ingest: card_opts,
            shard_bytes: 500,
            bloom_max_bytes: 4096,
        },
    )
    .expect("card sharded ingest");

    // 1. docs.bin must be 100% byte-identical and get/get_steps lossless.
    let ctrl_docs = fs::read(ctrl_dir.join("docs.bin")).expect("read ctrl docs.bin");
    let card_docs = fs::read(card_dir.join("docs.bin")).expect("read card docs.bin");
    assert_eq!(ctrl_docs, card_docs, "sidecar cards must not alter docs.bin bytes");

    let s_ctrl = Store::open(&ctrl_dir).expect("open ctrl");
    let s_card = Store::open(&card_dir).expect("open card");
    let ms_card = MultiStore::open(&card_sharded_dir).expect("open sharded card");
    for t in &traces {
        assert_eq!(
            s_card.get(&t.id).expect("get card"),
            s_ctrl.get(&t.id).expect("get ctrl")
        );
        assert_eq!(
            s_card.get_steps(&t.id).expect("steps card"),
            s_ctrl.get_steps(&t.id).expect("steps ctrl")
        );
        assert_eq!(
            ms_card.get_steps(&t.id).expect("ms steps card"),
            s_ctrl.get_steps(&t.id).expect("steps ctrl")
        );
    }

    // 2. Plain-language query bridged by card ranks target #1 across Hybrid/KW.
    let q_plain = "circular queue overflow memory crash atomic compare-and-swap";
    let ctrl_hits = s_ctrl.search(&Query::new(q_plain, Mode::Hybrid, 5)).expect("ctrl q");
    let card_hits = s_card.search(&Query::new(q_plain, Mode::Hybrid, 5)).expect("card q");
    assert_eq!(card_hits[0].id, target_id, "card should rescue target to rank #1");
    assert_ne!(
        ctrl_hits.first().map(|h| h.id.as_str()),
        Some(target_id),
        "control should miss jargon-only target on plain-language query"
    );

    // 3a. Pure card-only query: search_passages must NEVER leak synthetic card groups.
    let pure_phits = s_card.search_passages(q_plain, 5).expect("pure card search_passages");
    for ph in &pure_phits {
        assert_ne!(ph.doc_id, target_id, "pure card-only query must not fabricate a passage hit");
    }

    // 3b. Verbatim passage citation safety on a bridging query sharing a real trace term:
    //     search rescues target to #1, and citation resolves strictly verbatim original steps!
    let q_bridge = "circular queue overflow memory crash wraparound";
    let bridge_hits = s_card.search(&Query::new(q_bridge, Mode::Hybrid, 5)).expect("bridge search");
    assert_eq!(bridge_hits[0].id, target_id);
    let phits = s_card.search_passages(q_bridge, 5).expect("card search_passages");
    assert!(!phits.is_empty());
    assert_eq!(phits[0].doc_id, target_id);
    let cit = s_card
        .resolve_passage_citation(&phits[0])
        .expect("card resolve")
        .expect("citation present");
    assert_eq!(cit.num_steps as usize, target_trace.steps.len());
    for step in &cit.steps {
        assert!(!step.contains(card_sentinel), "card marker leaked into citation");
        assert!(
            target_trace.steps.iter().any(|os| &os.text == step),
            "cited step must exist verbatim in original trace"
        );
    }
    let ms_phits = ms_card.search_passages(q_bridge, 5).expect("ms card passages");
    assert!(!ms_phits.is_empty());
    let ms_cit = ms_card
        .resolve_passage_citation(&ms_phits[0])
        .expect("ms card resolve")
        .expect("ms citation present");
    assert_eq!(ms_cit.steps, cit.steps);

    let _ = fs::remove_dir_all(&ctrl_dir);
    let _ = fs::remove_dir_all(&card_dir);
    let _ = fs::remove_dir_all(&card_sharded_dir);
}

#[test]
fn cli_cards_and_multi_query_roundtrip() {
    use std::process::Command;

    let tmp = fresh_temp_dir("cli-trackb");
    let input_path = tmp.join("traces.jsonl");
    let cards_path = tmp.join("cards.jsonl");
    let q_path = tmp.join("queries.jsonl");
    let out_path = tmp.join("q_out.json");
    let store_dir = tmp.join("store");

    let lines = [
        r#"{"id":"d1","repo":"r/a","steps":[{"r":"user","t":"debug ringbuf_alloc_slot segfault"},{"r":"assistant","t":"fixed CAS wraparound"}]}"#,
        r#"{"id":"d2","repo":"r/b","steps":[{"r":"user","t":"update readme badge"},{"r":"assistant","t":"updated markdown"}]}"#,
    ];
    fs::write(&input_path, lines.join("\n") + "\n").expect("write traces");
    fs::write(
        &cards_path,
        r#"{"id":"d1","card":"circular queue overflow memory crash atomic synchronization"}"#,
    )
    .expect("write cards");
    fs::write(
        &q_path,
        r#"{"qid":0,"split":"tune","q":"circular queue overflow","rewrites":["memory crash atomic synchronization","ringbuf_alloc_slot"]}"#,
    )
    .expect("write queries");

    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let ing = Command::new(bin)
        .args([
            "ingest",
            "--input",
            input_path.to_str().unwrap(),
            "--store",
            store_dir.to_str().unwrap(),
            "--cards",
            cards_path.to_str().unwrap(),
            "--shard-bytes",
            "0",
        ])
        .output()
        .expect("run ingest");
    assert!(ing.status.success(), "ingest stderr: {}", String::from_utf8_lossy(&ing.stderr));

    let srch = Command::new(bin)
        .args([
            "search",
            "--store",
            store_dir.to_str().unwrap(),
            "--q",
            "circular queue overflow",
            "--multi-query",
            "memory crash atomic synchronization",
            "--fusion",
            "calibrated",
            "--json",
        ])
        .output()
        .expect("run search");
    assert!(srch.status.success(), "search stderr: {}", String::from_utf8_lossy(&srch.stderr));
    let sj: serde_json::Value = serde_json::from_slice(&srch.stdout).expect("parse search json");
    assert_eq!(sj["fusion"], "calibrated");
    assert_eq!(sj["num_queries"], 2);
    assert_eq!(sj["ids"][0], "d1");

    let qry = Command::new(bin)
        .args([
            "query",
            "--store",
            store_dir.to_str().unwrap(),
            "--queries",
            q_path.to_str().unwrap(),
            "--split",
            "tune",
            "--mode",
            "hybrid",
            "--multi-query",
            "--fusion",
            "rrf",
            "--out",
            out_path.to_str().unwrap(),
        ])
        .output()
        .expect("run query");
    assert!(qry.status.success(), "query stderr: {}", String::from_utf8_lossy(&qry.stderr));
    let qj: serde_json::Value =
        serde_json::from_slice(&fs::read(&out_path).expect("read out")).expect("parse query json");
    assert_eq!(qj["results"][0]["ids"][0], "d1");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn multi_query_dense_ivf_sharded_and_single_fusion_parity_and_needle_gate() {
    use excellentdb::ivf::{build_dense_ivf_deduped, DenseIvfBuildOptions};
    use excellentdb::{
        DenseFusionMode, DenseFusionOptions, MultiQueryFusion, MultiQueryOptions, DENSE_IVF_FILE,
    };

    let tmp = fresh_temp_dir("stage4a_dense_mq");
    let single_dir = tmp.join("single");
    let sharded_dir = tmp.join("sharded");

    // 16 synthetic traces across multiple topics, including a semantic-paraphrase target ("s-sem")
    // and an exact-needle target ("s-needle").
    let mut traces = Vec::new();
    for i in 0..14 {
        traces.push(Trace {
            id: format!("s-bg-{i:02}"),
            repo: format!("acme/svc-{}", i % 3),
            steps: vec![
                Step {
                    role: "user".into(),
                    text: format!(
                        "Investigate background queue metrics and worker shard {} latency report {i}",
                        i % 4
                    ),
                },
                Step {
                    role: "assistant".into(),
                    text: format!("Reviewed telemetry histograms for worker shard {} iteration {i}.", i % 4),
                },
            ],
        });
    }
    traces.push(Trace {
        id: "s-sem".into(),
        repo: "acme/auth".into(),
        steps: vec![
            Step {
                role: "user".into(),
                text: "Rotate ephemeral signing credentials before the gateway lease expires".into(),
            },
            Step {
                role: "assistant".into(),
                text: "Updated the key rotation daemon to refresh short-lived certificates smoothly.".into(),
            },
        ],
    });
    traces.push(Trace {
        id: "s-needle".into(),
        repo: "acme/core".into(),
        steps: vec![
            Step {
                role: "user".into(),
                text: "Fix src/engine/ringbuf_slot_alloc.rs error[E0502] borrow conflict".into(),
            },
            Step {
                role: "assistant".into(),
                text: "Split mutable borrow in ringbuf_slot_alloc.rs line 84.".into(),
            },
        ],
    });

    excellentdb::ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default())
        .expect("single ingest");
    let shard_opts = ShardOptions {
        ingest: IngestOptions::default(),
        shard_bytes: 900,
        bloom_max_bytes: 2048,
    };
    let sstats =
        ingest_sharded(traces.clone().into_iter(), &sharded_dir, &shard_opts).expect("sharded");
    assert!(sstats.shards >= 2, "expected >= 2 shards, got {}", sstats.shards);

    // Baseline single-query search BEFORE writing dense_ivf.bin
    let base_single = MultiStore::open(&single_dir)
        .unwrap()
        .search(&Query::new("credential renewal", Mode::Hybrid, 5))
        .unwrap();
    let base_sharded = MultiStore::open(&sharded_dir)
        .unwrap()
        .search(&Query::new("credential renewal", Mode::Hybrid, 5))
        .unwrap();

    // Verify graceful fallback when dense_ivf.bin is absent
    let dim = 64usize;
    let mut q_sem = vec![0.0f32; dim];
    q_sem[0] = 0.96;
    q_sem[1] = 0.28;
    let fallback_hits = MultiStore::open(&sharded_dir)
        .unwrap()
        .search_hybrid_with_dense(
            &Query::new("credential renewal", Mode::Hybrid, 5),
            &q_sem,
            &DenseFusionOptions::default(),
        )
        .unwrap();
    assert_eq!(fallback_hits, base_sharded);

    // Build deterministic unit vectors aligned with each store's global doc order (0..16)
    let make_dense_blob = |doc_ids: &[String]| -> Vec<u8> {
        let mut uvecs = Vec::with_capacity(doc_ids.len() * dim);
        let mut doc_idxs = Vec::with_capacity(doc_ids.len());
        let mut uids = Vec::with_capacity(doc_ids.len());
        for (di, id) in doc_ids.iter().enumerate() {
            let mut v = vec![0.0f32; dim];
            if id == "s-sem" {
                v[0] = 0.96;
                v[1] = 0.28;
            } else if id == "s-needle" {
                v[2] = 0.95;
                v[3] = 0.31225;
            } else {
                let slot = 4 + (di % (dim - 4));
                v[slot] = 1.0;
            }
            uvecs.extend_from_slice(&v);
            doc_idxs.push(di as u32);
            uids.push(di as u32);
        }
        let ivf_opts = DenseIvfBuildOptions {
            num_clusters: Some(4),
            ..Default::default()
        };
        build_dense_ivf_deduped(dim, &uvecs, &doc_idxs, &uids, &ivf_opts).expect("build dense ivf")
    };

    let ordered_ids: Vec<String> = traces.iter().map(|t| t.id.clone()).collect();
    let blob = make_dense_blob(&ordered_ids);
    fs::write(single_dir.join(DENSE_IVF_FILE), &blob).unwrap();
    fs::write(sharded_dir.join(DENSE_IVF_FILE), &blob).unwrap();

    for (label, dir, expected_base) in [
        ("single", &single_dir, &base_single),
        ("sharded", &sharded_dir, &base_sharded),
    ] {
        let ms = MultiStore::open(dir).unwrap();

        // 1. Flags-off single-query parity (0 diffs even when dense_ivf.bin is present)
        let after_base = ms
            .search(&Query::new("credential renewal", Mode::Hybrid, 5))
            .unwrap();
        assert_eq!(&after_base, expected_base, "{label}: flags-off single-query changed");

        // 2. Pure dense IVF search finds s-sem at rank 1
        let d_hits = ms.search_dense(&q_sem, 5).unwrap();
        assert_eq!(d_hits[0].id, "s-sem", "{label}: search_dense missed s-sem");

        // 3. Single-query + dense AND multi-query + dense rescue s-sem across all 3 fusion modes
        let mq = ["token expiry refresh", "gateway certificate rollover", "lease renewal"];
        let mq_opts = MultiQueryOptions {
            mode: Mode::Hybrid,
            k: 5,
            fusion: MultiQueryFusion::Calibrated,
            rrf_k: 20.0,
            ..Default::default()
        };
        for fmode in [
            DenseFusionMode::Rrf,
            DenseFusionMode::MarginGatedRrf,
            DenseFusionMode::Calibrated,
        ] {
            let dopts = DenseFusionOptions {
                mode: fmode,
                dense_weight: 0.65,
                ..Default::default()
            };
            let h1 = ms
                .search_hybrid_with_dense(
                    &Query::new("token expiry refresh", Mode::Hybrid, 5),
                    &q_sem,
                    &dopts,
                )
                .unwrap();
            assert_eq!(h1[0].id, "s-sem", "{label} {fmode:?}: hybrid+dense missed s-sem");

            let hm = ms
                .search_multi_query_with_dense(&mq, &mq_opts, Some(&q_sem), &dopts)
                .unwrap();
            assert_eq!(hm[0].id, "s-sem", "{label} {fmode:?}: mq+dense missed s-sem");
        }

        // 4. Needle-gate protects structural needle query against an adversarial dense vector
        let needle_q = "src/engine/ringbuf_slot_alloc.rs error[E0502]";
        let lex_needle = ms.search(&Query::new(needle_q, Mode::Hybrid, 5)).unwrap();
        assert_eq!(lex_needle[0].id, "s-needle");
        let gated_needle = ms
            .search_hybrid_with_dense(
                &Query::new(needle_q, Mode::Hybrid, 5),
                &q_sem, // adversarial vector pointing to s-sem!
                &DenseFusionOptions {
                    dense_weight: 5.0,
                    needle_gate: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            gated_needle, lex_needle,
            "{label}: needle_gate failed to preserve exact-needle lexical hits"
        );

        // 5. search_passages_for_hits parity + verbatim citation resolution
        let p_direct = ms.search_passages("key rotation daemon", 5).unwrap();
        let sess_hits = ms
            .search(&Query::new("key rotation daemon", Mode::Hybrid, 100))
            .unwrap();
        let p_for_hits = ms
            .search_passages_for_hits("key rotation daemon", &sess_hits, 5)
            .unwrap();
        assert_eq!(p_direct, p_for_hits, "{label}: search_passages_for_hits parity mismatch");
        if let Some(top_p) = p_for_hits.first() {
            let cit = ms.resolve_passage_citation(top_p).unwrap().expect("citation");
            assert_eq!(cit.doc_id, top_p.doc_id);
            assert!(!cit.steps.is_empty());
        }
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_search_and_query_dense_ivf_multi_query() {
    use std::process::Command;
    use excellentdb::ivf::{build_dense_ivf_deduped, DenseIvfBuildOptions};
    use excellentdb::DENSE_IVF_FILE;

    let tmp = fresh_temp_dir("stage4a_cli_dense");
    let store_dir = tmp.join("store");
    let qvec_json_path = tmp.join("qvec.json");
    let qvecs_bin_path = tmp.join("qvecs.f32");
    let queries_path = tmp.join("queries.jsonl");
    let out_path = tmp.join("out.json");

    let traces = vec![
        Trace {
            id: "d0".into(),
            repo: "r/a".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "alpha beta gamma telemetry logging dashboard".into(),
            }],
        },
        Trace {
            id: "d1".into(),
            repo: "r/a".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "rotate ephemeral signing keys before lease expiration".into(),
            }],
        },
        Trace {
            id: "d2".into(),
            repo: "r/b".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "delta epsilon zeta billing webhook retry queue".into(),
            }],
        },
    ];
    excellentdb::ingest(traces.into_iter(), &store_dir, &IngestOptions::default()).unwrap();

    let dim = 64usize;
    let mut uvecs = vec![0.0f32; 3 * dim];
    uvecs[0] = 1.0; // d0
    uvecs[dim + 1] = 1.0; // d1
    uvecs[2 * dim + 2] = 1.0; // d2
    let ivf_blob = build_dense_ivf_deduped(
        dim,
        &uvecs,
        &[0, 1, 2],
        &[0, 1, 2],
        &DenseIvfBuildOptions {
            num_clusters: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    fs::write(store_dir.join(DENSE_IVF_FILE), &ivf_blob).unwrap();

    let mut qv = vec![0.0f32; dim];
    qv[1] = 1.0; // points to d1
    fs::write(&qvec_json_path, serde_json::to_string(&qv).unwrap()).unwrap();
    let qv_bytes: Vec<u8> = qv.iter().flat_map(|f| f.to_le_bytes()).collect();
    fs::write(&qvecs_bin_path, &qv_bytes).unwrap();
    fs::write(
        &queries_path,
        r#"{"qid":0,"split":"tune","q":"certificate rollover","rewrites":["credential renewal","token refresh"]}"#,
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let srch = Command::new(bin)
        .args([
            "search",
            "--store",
            store_dir.to_str().unwrap(),
            "--q",
            "certificate rollover",
            "--multi-query",
            "credential renewal",
            "--dense-ivf",
            "--dense-qvec",
            qvec_json_path.to_str().unwrap(),
            "--dense-fusion",
            "margin-rrf",
            "--dense-weight",
            "0.75",
            "--json",
        ])
        .output()
        .expect("run tsp search");
    assert!(
        srch.status.success(),
        "search stderr: {}",
        String::from_utf8_lossy(&srch.stderr)
    );
    let sj: serde_json::Value = serde_json::from_slice(&srch.stdout).unwrap();
    assert_eq!(sj["ids"][0], "d1");

    let qry = Command::new(bin)
        .args([
            "query",
            "--store",
            store_dir.to_str().unwrap(),
            "--queries",
            queries_path.to_str().unwrap(),
            "--split",
            "tune",
            "--mode",
            "hybrid",
            "--multi-query",
            "--dense-ivf",
            "--dense-qvecs",
            qvecs_bin_path.to_str().unwrap(),
            "--dense-fusion",
            "calibrated",
            "--out",
            out_path.to_str().unwrap(),
        ])
        .output()
        .expect("run tsp query");
    assert!(
        qry.status.success(),
        "query stderr: {}",
        String::from_utf8_lossy(&qry.stderr)
    );
    let qj: serde_json::Value = serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
    assert_eq!(qj["results"][0]["ids"][0], "d1");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn shard_tombstone_set_hides_docs_in_store_multistore_cold_and_compact() {
    use excellentdb::{
        add_tombstones, compact_store, compact_store_in_place, write_tombstones,
        MultiQueryOptions, TombstoneSet, TOMBSTONES_FILE,
    };
    use std::process::Command;

    fn scan_bytes(root: &std::path::Path, needle: &[u8]) -> Vec<String> {
        fn walk(base: &std::path::Path, cur: &std::path::Path, needle: &[u8], hits: &mut Vec<String>) {
            let Ok(rd) = fs::read_dir(cur) else { return };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(base, &p, needle, hits);
                } else if let Ok(bytes) = fs::read(&p) {
                    if bytes.windows(needle.len()).any(|w| w == needle) {
                        hits.push(p.strip_prefix(base).unwrap_or(&p).display().to_string());
                    }
                }
            }
        }
        let mut hits = Vec::new();
        walk(root, root, needle, &mut hits);
        hits
    }

    // Build a corpus with shared words + distinct needles per trace so we verify both
    // immediate hiding, k-filling, score preservation, and physical byte purge.
    let traces = vec![
        Trace {
            id: "doc-0".into(),
            repo: "acme/core".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "deployment pipeline canary_alpha_secret_9001 rollout checklist".into(),
            }],
        },
        Trace {
            id: "doc-1".into(),
            repo: "acme/core".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "deployment pipeline canary_beta_keep_9002 rollout checklist".into(),
            }],
        },
        Trace {
            id: "doc-2".into(),
            repo: "acme/core".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "deployment pipeline canary_gamma_secret_9003 rollout checklist".into(),
            }],
        },
        Trace {
            id: "doc-3".into(),
            repo: "acme/core".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "deployment pipeline canary_delta_keep_9004 rollout checklist".into(),
            }],
        },
        Trace {
            id: "doc-4".into(),
            repo: "acme/core".into(),
            steps: vec![Step {
                role: "user".into(),
                text: "deployment pipeline canary_epsilon_keep_9005 rollout checklist".into(),
            }],
        },
    ];

    // 1. Single-segment Store: verify zero regression without tombstones, then tombstone by index + ID!
    let single_dir = fresh_temp_dir("tomb-single");
    excellentdb::ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default()).unwrap();

    let store_base = Store::open(&single_dir).unwrap();
    assert_eq!(store_base.tombstone_count().unwrap(), 0);
    assert!(
        !store_base
            .stats()
            .unwrap()
            .files
            .iter()
            .any(|(n, _)| n == TOMBSTONES_FILE)
    );
    let base_kw = store_base
        .search(&Query::new("canary_beta_keep_9002 deployment", Mode::Keyword, 3))
        .unwrap();
    assert_eq!(base_kw[0].id, "doc-1");

    // Write tombstones.bin hiding doc index 0 (doc-0) and string ID "doc-2".
    let ts = TombstoneSet::from_parts(vec![0], vec!["doc-2".into()]);
    write_tombstones(&single_dir, &ts).unwrap();

    // Live reload on existing open handle works immediately!
    assert_eq!(store_base.reload_tombstones().unwrap(), 2);
    assert!(store_base.get("doc-0").unwrap().is_none());
    assert!(store_base.get("doc-2").unwrap().is_none());
    assert!(store_base.get_steps("doc-0").unwrap().is_none());
    assert!(store_base.get("doc-1").unwrap().is_some());

    // Fresh open honors tombstones across Keyword, Vector, Hybrid, MultiQuery, Cold search, and get_doc!
    let store = Store::open(&single_dir).unwrap();
    for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
        assert!(
            store
                .search(&Query::new("canary_alpha_secret_9001", mode, 5))
                .unwrap()
                .iter()
                .all(|h| h.id != "doc-0"),
            "doc-0 leaked in {mode:?}"
        );
        let hits = store
            .search(&Query::new("deployment pipeline rollout checklist", mode, 3))
            .unwrap();
        assert_eq!(hits.len(), 3, "should still fill k=3 live hits in {mode:?}");
        assert!(hits.iter().all(|h| h.id != "doc-0" && h.id != "doc-2"));
    }
    // Live doc scoring stays identical!
    let live_kw = store
        .search(&Query::new("canary_beta_keep_9002 deployment", Mode::Keyword, 3))
        .unwrap();
    assert_eq!(live_kw[0].id, "doc-1");
    assert_eq!(live_kw[0].score.to_bits(), base_kw[0].score.to_bits());

    let mq_hits = store
        .search_multi_query(
            &["deployment pipeline", "rollout checklist"],
            &MultiQueryOptions::new(Mode::Hybrid, 3),
        )
        .unwrap();
    assert_eq!(mq_hits.len(), 3);
    assert!(mq_hits.iter().all(|h| h.id != "doc-0" && h.id != "doc-2"));

    let (cold_hits, _) = cold_search(
        &LocalBlob::open(&single_dir),
        &Query::new("deployment pipeline rollout", Mode::Keyword, 3),
    )
    .unwrap();
    assert_eq!(cold_hits.len(), 3);
    assert!(cold_hits.iter().all(|h| h.id != "doc-0" && h.id != "doc-2"));
    assert!(get_doc(&LocalBlob::open(&single_dir), "doc-0").unwrap().is_none());
    assert!(get_doc(&LocalBlob::open(&single_dir), "doc-2").unwrap().is_none());
    assert!(get_doc(&LocalBlob::open(&single_dir), "doc-1").unwrap().is_some());

    // Compact in place physically purges tombstoned docs from disk!
    let cs = compact_store_in_place(&single_dir).unwrap();
    assert_eq!((cs.docs_before, cs.docs_after, cs.docs_dropped), (5, 3, 2));
    assert!(!single_dir.join(TOMBSTONES_FILE).exists());
    assert_eq!(scan_bytes(&single_dir, b"canary_alpha_secret_9001"), Vec::<String>::new());
    assert_eq!(scan_bytes(&single_dir, b"canary_gamma_secret_9003"), Vec::<String>::new());
    let after_store = Store::open(&single_dir).unwrap();
    assert_eq!(after_store.stats().unwrap().docs, 3);
    assert!(after_store.get("doc-1").unwrap().unwrap().contains("canary_beta_keep_9002"));

    // 2. Sharded MultiStore: test BOTH per-shard tombstones.bin (by u32 index) AND root tombstones.bin (by ID)!
    let sharded_dir = fresh_temp_dir("tomb-sharded");
    let shard_opts = ShardOptions {
        shard_bytes: 120,
        ..ShardOptions::default()
    };
    let sstats = ingest_sharded(traces.into_iter(), &sharded_dir, &shard_opts).unwrap();
    assert!(sstats.shards >= 2, "need >=2 shards for sharded tombstone test");

    // Put a per-shard tombstone (local doc_idx 0 in shard-0000 => "doc-0") AND root tombstone ("doc-2")!
    let shard0_name = MultiStore::open(&sharded_dir)
        .unwrap()
        .manifest()
        .unwrap()
        .shards[0]
        .name
        .clone();
    write_tombstones(sharded_dir.join(&shard0_name), &TombstoneSet::from_indices(vec![0])).unwrap();
    add_tombstones(&sharded_dir, &[], &["doc-2".into()]).unwrap();

    let ms = MultiStore::open(&sharded_dir).unwrap();
    assert_eq!(ms.tombstone_count().unwrap(), 2);
    assert!(ms.get("doc-0").unwrap().is_none());
    assert!(ms.get("doc-2").unwrap().is_none());
    assert!(ms.get("doc-1").unwrap().is_some());

    for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
        let hits = ms
            .search(&Query::new("deployment pipeline rollout checklist", mode, 3))
            .unwrap();
        assert_eq!(hits.len(), 3, "sharded {mode:?} must fill k=3 live hits");
        assert!(hits.iter().all(|h| h.id != "doc-0" && h.id != "doc-2"));
    }
    assert!(get_doc(&LocalBlob::open(&sharded_dir), "doc-0").unwrap().is_none());
    assert!(get_doc(&LocalBlob::open(&sharded_dir), "doc-2").unwrap().is_none());

    // Compact sharded store into a fresh dir + test CLI `forget` & `compact` on archive!
    let compact_dst = fresh_temp_dir("tomb-sharded-out");
    let st = compact_store(&sharded_dir, &compact_dst).unwrap();
    assert_eq!((st.docs_before, st.docs_after, st.docs_dropped), (5, 3, 2));
    assert_eq!(scan_bytes(&compact_dst, b"canary_alpha_secret_9001"), Vec::<String>::new());
    assert_eq!(scan_bytes(&compact_dst, b"canary_gamma_secret_9003"), Vec::<String>::new());

    let bin = env!("CARGO_BIN_EXE_excellentdb");
    let fgt_out = Command::new(bin)
        .args(["forget", "--store", compact_dst.to_str().unwrap(), "--id", "doc-4"])
        .output()
        .unwrap();
    assert!(fgt_out.status.success(), "{}", String::from_utf8_lossy(&fgt_out.stderr));
    let fgt_json: serde_json::Value = serde_json::from_slice(&fgt_out.stdout).unwrap();
    assert_eq!(fgt_json["affected_docs"], 1);
    assert!(MultiStore::open(&compact_dst).unwrap().get("doc-4").unwrap().is_none());

    let cmp_out = Command::new(bin)
        .args(["compact", "--store", compact_dst.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(cmp_out.status.success(), "{}", String::from_utf8_lossy(&cmp_out.stderr));
    let cmp_json: serde_json::Value = serde_json::from_slice(&cmp_out.stdout).unwrap();
    assert_eq!(cmp_json["docs_dropped"], 1);
    assert_eq!(cmp_json["docs_after"], 2);
    assert_eq!(scan_bytes(&compact_dst, b"canary_epsilon_keep_9005"), Vec::<String>::new());

    let _ = fs::remove_dir_all(&single_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
    let _ = fs::remove_dir_all(&compact_dst);
}

#[test]
fn archive_repo_filter_explain_stats_health_and_export() {
    use excellentdb::{
        add_tombstones, compact_store, ingest, ingest_sharded, IngestOptions, Mode, MultiStore,
        Query, ShardOptions, Step, Store, Trace, META_FILE, REPOS_FILE,
    };
    use std::process::Command;

    let make_trace = |id: &str, repo: &str, text: &str| Trace {
        id: id.into(),
        repo: repo.into(),
        steps: vec![Step {
            role: "user".into(),
            text: text.into(),
        }],
    };
    let traces = vec![
        make_trace("t1", "acme/api", "kubernetes ingress tls certificate renewal issue"),
        make_trace("t2", "acme/web", "kubernetes ingress tls certificate renewal frontend"),
        make_trace("t3", "beta/cli", "kubernetes ingress tls certificate renewal cli tool"),
        make_trace("t4", "acme/api", "kubernetes ingress tls certificate tombstoned secret"),
    ];

    // 1. Single-segment archive store with repos.bin
    let single_dir = fresh_temp_dir("repo-ux-single");
    ingest(traces.clone().into_iter(), &single_dir, &IngestOptions::default()).unwrap();
    assert!(single_dir.join(REPOS_FILE).exists());
    add_tombstones(&single_dir, &[], &["t4".into()]).unwrap();

    let st = Store::open(&single_dir).unwrap();
    for mode in [Mode::Keyword, Mode::Vector, Mode::Hybrid] {
        let exact = st
            .search_with_repo(&Query::new("kubernetes ingress tls", mode, 10), "acme/api")
            .unwrap();
        assert_eq!(exact.len(), 1, "single {mode:?} exact repo + tombstone");
        assert_eq!(exact[0].id, "t1");

        let pfx = st
            .search_with_repo(&Query::new("kubernetes ingress tls", mode, 10), "acme/")
            .unwrap();
        assert_eq!(pfx.len(), 2, "single {mode:?} prefix repo");
        assert!(pfx.iter().all(|h| h.id == "t1" || h.id == "t2"));

        let none = st
            .search_with_repo(&Query::new("kubernetes ingress tls", mode, 10), "gamma/")
            .unwrap();
        assert!(none.is_empty());
    }

    // 2. Sharded archive store + CLI search/query/explain/stats/health/export + compact preserves repo!
    let sharded_dir = fresh_temp_dir("repo-ux-sharded");
    let shard_opts = ShardOptions {
        shard_bytes: 120,
        ..ShardOptions::default()
    };
    ingest_sharded(traces.into_iter(), &sharded_dir, &shard_opts).unwrap();
    add_tombstones(&sharded_dir, &[], &["t4".into()]).unwrap();

    let ms = MultiStore::open(&sharded_dir).unwrap();
    assert!(ms.num_shards() >= 2);
    let acme_hits = ms
        .search_with_repo(&Query::new("kubernetes ingress tls", Mode::Hybrid, 10), "acme")
        .unwrap();
    assert_eq!(acme_hits.len(), 2);
    assert!(acme_hits.iter().all(|h| h.id == "t1" || h.id == "t2"));

    // Compaction preserves repos.bin metadata!
    let compacted = fresh_temp_dir("repo-ux-compacted");
    compact_store(&sharded_dir, &compacted).unwrap();
    let ms_comp = MultiStore::open(&compacted).unwrap();
    assert_eq!(ms_comp.doc_repo("t3").unwrap().as_deref(), Some("beta/cli"));
    let beta_hits = ms_comp
        .search_with_repo(&Query::new("kubernetes ingress tls", Mode::Keyword, 5), "beta*")
        .unwrap();
    assert_eq!(beta_hits.len(), 1);
    assert_eq!(beta_hits[0].id, "t3");

    let bin = env!("CARGO_BIN_EXE_excellentdb");

    // CLI search --repo & explain --repo on archive
    let srch = Command::new(bin)
        .args([
            "search",
            "--store",
            sharded_dir.to_str().unwrap(),
            "--q",
            "kubernetes ingress tls",
            "--mode",
            "kw",
            "--repo",
            "beta/cli",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(srch.status.success(), "{}", String::from_utf8_lossy(&srch.stderr));
    let srch_v: serde_json::Value = serde_json::from_slice(&srch.stdout).unwrap();
    assert_eq!(srch_v["ids"], serde_json::json!(["t3"]));

    let exp = Command::new(bin)
        .args([
            "explain",
            "kubernetes ingress tls",
            "--store",
            sharded_dir.to_str().unwrap(),
            "--repo",
            "acme/web",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(exp.status.success(), "{}", String::from_utf8_lossy(&exp.stderr));
    let exp_v: serde_json::Value = serde_json::from_slice(&exp.stdout).unwrap();
    assert_eq!(exp_v["store_type"], "archive");
    assert_eq!(exp_v["ids"], serde_json::json!(["t2"]));
    assert_eq!(exp_v["hits"][0]["repo"], "acme/web");

    // CLI query --repo on archive
    let q_file = sharded_dir.join("q.jsonl");
    let q_out = sharded_dir.join("q_out.json");
    fs::write(
        &q_file,
        format!(
            "{}\n",
            serde_json::json!({"qid": 7, "split": "dev", "q": "kubernetes ingress tls"})
        ),
    )
    .unwrap();
    let q_res = Command::new(bin)
        .args([
            "query",
            "--store",
            sharded_dir.to_str().unwrap(),
            "--queries",
            q_file.to_str().unwrap(),
            "--split",
            "dev",
            "--mode",
            "kw",
            "--repo",
            "acme/api",
            "--out",
            q_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(q_res.status.success(), "{}", String::from_utf8_lossy(&q_res.stderr));
    let qv: serde_json::Value = serde_json::from_slice(&fs::read(&q_out).unwrap()).unwrap();
    assert_eq!(qv["results"][0]["ids"], serde_json::json!(["t1"]));

    // CLI stats & export on archive (export must honor tombstones + --repo!)
    let st_out = Command::new(bin)
        .args(["stats", "--store", sharded_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(st_out.status.success());
    let st_v: serde_json::Value = serde_json::from_slice(&st_out.stdout).unwrap();
    assert_eq!(st_v["store_type"], "archive");
    assert_eq!(st_v["tombstones"], 1);
    assert!(st_v["compression_ratio"].as_f64().unwrap() > 0.0);

    let exp_file = sharded_dir.join("archive_export.jsonl");
    let ex_out = Command::new(bin)
        .args([
            "export",
            "--store",
            sharded_dir.to_str().unwrap(),
            "--repo",
            "acme",
            "--out",
            exp_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(ex_out.status.success(), "{}", String::from_utf8_lossy(&ex_out.stderr));
    let exported = fs::read_to_string(&exp_file).unwrap();
    assert!(exported.contains("\"t1\"") && exported.contains("\"t2\""));
    assert!(!exported.contains("\"t3\"") && !exported.contains("\"t4\""));

    // CLI health on healthy archive -> exit 0, then corrupt meta.bin -> exit non-zero!
    let h_ok = Command::new(bin)
        .args(["health", "--store", single_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(h_ok.status.success());
    let h_ok_v: serde_json::Value = serde_json::from_slice(&h_ok.stdout).unwrap();
    assert_eq!(h_ok_v["ok"], true);

    fs::write(single_dir.join(META_FILE), b"corrupt-meta-bytes").unwrap();
    let h_bad = Command::new(bin)
        .args(["health", "--store", single_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(!h_bad.status.success());
    let h_bad_v: serde_json::Value = serde_json::from_slice(&h_bad.stdout).unwrap();
    assert_eq!(h_bad_v["ok"], false);

    let _ = fs::remove_dir_all(&single_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
    let _ = fs::remove_dir_all(&compacted);
}

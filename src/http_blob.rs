// SPDX-License-Identifier: Apache-2.0

//! HTTP/1.1 & HTTPS range-read [`Blob`] client with fixed-size part mapping (`<name>.p00000`).
//!
//! - `http://`: pure `std::net` keep-alive client restricted strictly to localhost
//!   (`127.0.0.1`, `localhost`, `[::1]`) for local Miniflare / R2 emulation.
//! - `https://` (cargo feature `https`): `ureq` 3 + `rustls` (`ring` + `webpki-roots`) for
//!   remote Cloudflare R2 Worker endpoints.
//! - Bearer tokens are read ONLY from an environment variable (`EXCELLENTDB_R2_TOKEN` by default),
//!   redacted in [`fmt::Debug`], and never printed, logged, or placed in URLs.
//! - When `part_size > 0` (default `32 MiB`), logical object ranges on any object other than
//!   `seal.json` are mapped to fixed-size part objects (`<name>.p00000`, `<name>.p00001`, ...).
//!   Consecutive parts spanned by one logical range become separate HTTP GETs (each counted in
//!   `gets` and `bytes`) executed in parallel within the same `read_batch` round trip.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::env;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use crate::blob::{
    is_part_filename, part_object_name, Blob, BlobStats, ReadRange, ReadReq, DEFAULT_PART_SIZE,
};
use crate::error::{Error, Result};

/// Default environment variable holding the bearer token for [`HttpBlob`].
pub const DEFAULT_TOKEN_ENV: &str = "EXCELLENTDB_R2_TOKEN";
/// Maximum number of ranges packed into a single `POST /batch` request.
pub const MAX_BATCH_RANGES: usize = 64;
/// Maximum response payload size (8 MiB) returned by a single `POST /batch` request.
pub const MAX_BATCH_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;

const MAX_BATCH_CONCURRENCY: usize = 16;
const MAX_CONCURRENT_BATCHES: usize = 8;
const MAX_IDLE_CONNS: usize = 32;
const IO_TIMEOUT: Duration = Duration::from_secs(90);
const PUT_TIMEOUT: Duration = Duration::from_secs(180);
const MAX_RETRIES: usize = 3;
const MAX_BATCH_RETRIES: usize = 3;
const BATCH_RETRY_BASE_MS: u64 = 100;
#[cfg(feature = "https")]
const HTTPS_BODY_LIMIT: u64 = 96 * 1024 * 1024;

#[derive(Clone)]
struct ParsedLocalEndpoint {
    addr: SocketAddr,
    host_header: String,
    base_path: String, // "" or "/prefix" without trailing slash
}

enum Transport {
    LocalHttp {
        endpoint: ParsedLocalEndpoint,
        pool: Arc<ConnPool>,
    },
    #[cfg(feature = "https")]
    Https {
        base_url: String,
        host_label: String,
        agent: ureq::Agent,
    },
}

impl Clone for Transport {
    fn clone(&self) -> Self {
        match self {
            Transport::LocalHttp { endpoint, pool } => Transport::LocalHttp {
                endpoint: endpoint.clone(),
                pool: Arc::clone(pool),
            },
            #[cfg(feature = "https")]
            Transport::Https {
                base_url,
                host_label,
                agent,
            } => Transport::Https {
                base_url: base_url.clone(),
                host_label: host_label.clone(),
                agent: agent.clone(),
            },
        }
    }
}

fn parse_localhost_http_url(raw: &str) -> Result<ParsedLocalEndpoint> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
        Error::InvalidInput(format!(
            "expected localhost http:// URL (got: {raw})"
        ))
    })?;
    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(Error::InvalidInput(format!("missing host in URL: {raw}")));
    }

    let (host, port_str) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let end = after_bracket
            .find(']')
            .ok_or_else(|| Error::InvalidInput(format!("invalid IPv6 host in URL: {raw}")))?;
        let h = &after_bracket[..end];
        let rem = &after_bracket[end + 1..];
        let port = rem.strip_prefix(':').unwrap_or("80");
        (h, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h, p)
    } else {
        (authority, "80")
    };

    let host_lower = host.to_ascii_lowercase();
    if host_lower != "127.0.0.1" && host_lower != "localhost" && host_lower != "::1" {
        return Err(Error::InvalidInput(format!(
            "plain http:// is restricted to localhost (127.0.0.1 / localhost / ::1); use https:// for remote host `{host}`"
        )));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| Error::InvalidInput(format!("invalid port `{port_str}` in URL: {raw}")))?;

    let addr = if host_lower == "localhost" {
        SocketAddr::from(([127, 0, 0, 1], port))
    } else {
        let lookup = if host_lower == "::1" {
            format!("[::1]:{port}")
        } else {
            format!("{host}:{port}")
        };
        lookup
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Error::InvalidInput(format!("could not resolve {lookup}")))?
    };

    let base_path = path_part.trim_end_matches('/').to_owned();
    let host_header = if host_lower == "::1" {
        format!("[::1]:{port}")
    } else {
        format!("{host}:{port}")
    };
    Ok(ParsedLocalEndpoint {
        addr,
        host_header,
        base_path,
    })
}

#[cfg(feature = "https")]
fn parse_https_url(raw: &str) -> Result<(String, String)> {
    let trimmed = raw.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("https://")
        .ok_or_else(|| Error::InvalidInput(format!("expected https:// URL (got: {raw})")))?;
    if rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return Err(Error::InvalidInput(
            "https:// base URL must not contain userinfo, query parameters, or fragments".into(),
        ));
    }
    let authority = match rest.find('/') {
        Some(idx) => &rest[..idx],
        None => rest,
    };
    if authority.is_empty() {
        return Err(Error::InvalidInput(format!("missing host in URL: {raw}")));
    }
    Ok((trimmed.to_owned(), authority.to_owned()))
}

#[cfg(feature = "https")]
fn build_https_agent() -> Result<ureq::Agent> {
    static RING_INIT: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    RING_INIT.get_or_init(|| {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::Rustls)
        .root_certs(ureq::tls::RootCerts::WebPki)
        .build();
    let cfg = ureq::config::Config::builder()
        .http_status_as_error(false)
        .tls_config(tls)
        .timeout_global(Some(PUT_TIMEOUT))
        .timeout_connect(Some(Duration::from_secs(30)))
        .max_idle_connections(MAX_IDLE_CONNS)
        .max_idle_connections_per_host(MAX_IDLE_CONNS)
        .build();
    Ok(ureq::Agent::new_with_config(cfg))
}

fn validate_object_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.starts_with('/')
        || name.contains("..")
        || name
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f || b == b'?' || b == b'#' || b == b'"' || b == b'\\')
    {
        return Err(Error::InvalidInput(format!(
            "invalid remote object name: `{name}`"
        )));
    }
    Ok(())
}

/// Shared idle TCP keep-alive pool (holds sockets only, never caches HTTP responses or data).
struct ConnPool {
    addr: SocketAddr,
    idle: Mutex<VecDeque<TcpStream>>,
}

impl ConnPool {
    fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            idle: Mutex::new(VecDeque::with_capacity(MAX_IDLE_CONNS)),
        }
    }

    fn checkout(&self) -> Result<(TcpStream, bool)> {
        if let Ok(mut q) = self.idle.lock() {
            if let Some(s) = q.pop_back() {
                return Ok((s, true));
            }
        }
        let s = self.connect_fresh()?;
        Ok((s, false))
    }

    fn connect_fresh(&self) -> Result<TcpStream> {
        let s = TcpStream::connect_timeout(&self.addr, IO_TIMEOUT)?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(IO_TIMEOUT));
        let _ = s.set_write_timeout(Some(PUT_TIMEOUT));
        Ok(s)
    }

    fn checkin(&self, s: TcpStream) {
        if let Ok(mut q) = self.idle.lock() {
            if q.len() < MAX_IDLE_CONNS {
                q.push_back(s);
            }
        }
    }
}

/// HTTP/1.1 & HTTPS range-read [`Blob`] client targeting an R2-compatible Worker.
///
/// Counts exact physical HTTP GET/HEAD requests (`gets`), dependent parallel batches (`rounds`),
/// and HTTP response payload bytes (`bytes`). When `part_size > 0`, maps logical ranges to
/// fixed-size part objects (`<name>.p00000`, ...) with each spanned part counted as a separate GET.
pub struct HttpBlob {
    transport: Transport,
    token: Arc<String>,
    part_size: AtomicU64,
    max_concurrency: AtomicUsize,
    coalesce_gap: AtomicUsize,
    object_sizes: Arc<RwLock<HashMap<String, u64>>>,
    gets: AtomicU64,
    rounds: AtomicU64,
    bytes: AtomicU64,
    r2_subrequests: AtomicU64,
}

impl fmt::Debug for HttpBlob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let host = match &self.transport {
            Transport::LocalHttp { endpoint, .. } => endpoint.host_header.as_str(),
            #[cfg(feature = "https")]
            Transport::Https { host_label, .. } => host_label.as_str(),
        };
        f.debug_struct("HttpBlob")
            .field("host", &host)
            .field("part_size", &self.part_size.load(Ordering::Relaxed))
            .field("token", &"[REDACTED]")
            .field("stats", &self.stats())
            .finish()
    }
}

impl HttpBlob {
    /// Construct an [`HttpBlob`] reading its bearer token from environment variable `token_env`.
    pub fn from_env(base_url: &str, token_env: &str) -> Result<Self> {
        let token = env::var(token_env).map_err(|_| {
            Error::InvalidInput(format!(
                "missing bearer token environment variable `{token_env}`"
            ))
        })?;
        Self::new(base_url, token)
    }

    /// Construct an [`HttpBlob`] with an explicit bearer token (use [`Self::from_env`] in CLIs).
    ///
    /// Defaults to `part_size = DEFAULT_PART_SIZE` (32 MiB) with automatic single-object fallback
    /// on Round 1 if a remote store uses unparted objects. Call [`Self::with_part_size`] to set
    /// an explicit part size (`0` disables part suffixes).
    pub fn new(base_url: &str, bearer_token: impl Into<String>) -> Result<Self> {
        let token = bearer_token.into();
        if token.is_empty() || token.bytes().any(|b| b == b'\r' || b == b'\n') {
            return Err(Error::InvalidInput(
                "bearer token must be non-empty and contain no CR/LF".into(),
            ));
        }
        let trimmed = base_url.trim();
        let transport = if trimmed.starts_with("http://") {
            let endpoint = parse_localhost_http_url(trimmed)?;
            let pool = Arc::new(ConnPool::new(endpoint.addr));
            Transport::LocalHttp { endpoint, pool }
        } else if trimmed.starts_with("https://") {
            #[cfg(feature = "https")]
            {
                let (clean_url, host_label) = parse_https_url(trimmed)?;
                let agent = build_https_agent()?;
                Transport::Https {
                    base_url: clean_url,
                    host_label,
                    agent,
                }
            }
            #[cfg(not(feature = "https"))]
            {
                return Err(Error::InvalidInput(
                    "https:// URLs require compiling excellentdb with the `https` cargo feature".into(),
                ));
            }
        } else {
            return Err(Error::InvalidInput(format!(
                "HttpBlob supports localhost http:// or https:// URLs only (got: {base_url})"
            )));
        };

        Ok(Self {
            transport,
            token: Arc::new(token),
            part_size: AtomicU64::new(DEFAULT_PART_SIZE),
            max_concurrency: AtomicUsize::new(MAX_BATCH_CONCURRENCY),
            coalesce_gap: AtomicUsize::new(usize::MAX),
            object_sizes: Arc::new(RwLock::new(HashMap::new())),
            gets: AtomicU64::new(0),
            rounds: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            r2_subrequests: AtomicU64::new(0),
        })
    }

    /// Override the fixed part size (`0` disables `<name>.p00000` part mapping).
    pub fn with_part_size(self, part_size: u64) -> Self {
        self.part_size.store(part_size, Ordering::Relaxed);
        self
    }

    /// Enable intra-batch range coalescing/deduplication on the same physical object for
    /// `Slice` ranges separated by at most `gap_bytes` (default: disabled / `usize::MAX`).
    /// Overlapping and adjacent ranges merge at `gap_bytes = 0`.
    pub fn with_coalesce_gap(self, gap_bytes: usize) -> Self {
        self.coalesce_gap.store(gap_bytes, Ordering::Relaxed);
        self
    }

    /// Current configured intra-batch range coalescing gap (`None` when disabled).
    pub fn coalesce_gap(&self) -> Option<usize> {
        let g = self.coalesce_gap.load(Ordering::Relaxed);
        if g == usize::MAX { None } else { Some(g) }
    }

    /// Total physical R2 subrequests issued across `POST /batch` items and fallback GETs.
    pub fn r2_subrequests(&self) -> u64 {
        self.r2_subrequests.load(Ordering::Relaxed)
    }

    /// Cap parallel HTTP connections used by this client (`1..=16`).
    pub fn with_max_concurrency(self, max_concurrency: usize) -> Self {
        self.max_concurrency
            .store(max_concurrency.clamp(1, MAX_BATCH_CONCURRENCY), Ordering::Relaxed);
        self
    }

    /// Current configured max parallel HTTP connections.
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency.load(Ordering::Relaxed)
    }

    /// Current configured fixed part size in bytes (`0` = unparted).
    pub fn part_size(&self) -> u64 {
        self.part_size.load(Ordering::Relaxed)
    }

    /// Create a fresh [`HttpBlob`] handle with zeroed I/O counters sharing only the idle
    /// connection pool (zero HTTP data or metadata caching).
    pub fn fresh_handle(&self) -> Self {
        Self {
            transport: self.transport.clone(),
            token: Arc::clone(&self.token),
            part_size: AtomicU64::new(self.part_size.load(Ordering::Relaxed)),
            max_concurrency: AtomicUsize::new(self.max_concurrency.load(Ordering::Relaxed)),
            coalesce_gap: AtomicUsize::new(self.coalesce_gap.load(Ordering::Relaxed)),
            object_sizes: Arc::new(RwLock::new(HashMap::new())),
            gets: AtomicU64::new(0),
            rounds: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            r2_subrequests: AtomicU64::new(0),
        }
    }

    fn known_size(&self, name: &str) -> Option<u64> {
        self.object_sizes
            .read()
            .ok()
            .and_then(|m| m.get(name).copied())
    }

    fn has_any_known_sizes(&self) -> bool {
        self.object_sizes
            .read()
            .map(|m| !m.is_empty())
            .unwrap_or(false)
    }

    /// Optional remote key prefix for READS (env `EXCELLENTDB_R2_PREFIX`, e.g. `own/claude/`), so several
    /// stores can share one bucket. Uploads pass their prefix explicitly (`r2-upload --prefix`).
    fn read_prefix() -> String {
        std::env::var("EXCELLENTDB_R2_PREFIX")
            .ok()
            .map(|p| {
                let p = p.trim().trim_matches('/').to_owned();
                if p.is_empty() || p.contains("..") { String::new() } else { format!("{p}/") }
            })
            .unwrap_or_default()
    }

    fn local_object_path(endpoint: &ParsedLocalEndpoint, name: &str) -> Result<String> {
        validate_object_name(name)?;
        let pre = Self::read_prefix();
        if endpoint.base_path.is_empty() {
            Ok(format!("/o/{pre}{name}"))
        } else {
            Ok(format!("{}/o/{pre}{name}", endpoint.base_path))
        }
    }

    #[cfg(feature = "https")]
    fn https_object_url(base_url: &str, name: &str) -> Result<String> {
        validate_object_name(name)?;
        let pre = Self::read_prefix();
        Ok(format!("{base_url}/o/{pre}{name}"))
    }

    fn local_batch_path(endpoint: &ParsedLocalEndpoint) -> String {
        if endpoint.base_path.is_empty() {
            "/batch".to_owned()
        } else {
            format!("{}/batch", endpoint.base_path)
        }
    }

    #[cfg(feature = "https")]
    fn https_batch_url(base_url: &str) -> String {
        format!("{base_url}/batch")
    }

    /// Issue `HEAD /o/<raw_name>` and return `Some(content_length)` on 200 or `None` on 404.
    /// Does not modify query `gets`/`rounds` counters (used for upload resume & verification).
    pub fn head_object_len(&self, raw_name: &str) -> Result<Option<u64>> {
        let mut last_err = None;
        for attempt in 0..MAX_RETRIES {
            match self.head_raw_once(raw_name) {
                Ok(resp) => match resp.status {
                    200 => return Ok(Some(resp.content_length.unwrap_or(0))),
                    404 => return Ok(None),
                    401 | 403 => {
                        return Err(Error::InvalidInput(format!(
                            "HTTP {} unauthorized on HEAD /o/{raw_name}",
                            resp.status
                        )));
                    }
                    500..=599 if attempt + 1 < MAX_RETRIES => {
                        last_err = Some(Error::Io(io::Error::other(format!(
                            "HTTP {} on HEAD /o/{raw_name}",
                            resp.status
                        ))));
                    }
                    other => {
                        return Err(Error::Io(io::Error::other(format!(
                            "HTTP {other} on HEAD /o/{raw_name}"
                        ))));
                    }
                },
                Err(e) if attempt + 1 < MAX_RETRIES => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
            std::thread::sleep(Duration::from_millis(200 * (1u64 << attempt)));
        }
        Err(last_err.unwrap_or_else(|| Error::Io(io::Error::other("HEAD failed"))))
    }

    /// Upload a raw object via `PUT /o/<raw_name>` (with retries on transient network/5xx errors).
    pub fn put_object(&self, raw_name: &str, data: &[u8]) -> Result<()> {
        let mut last_err = None;
        for attempt in 0..MAX_RETRIES {
            match self.put_raw_once(raw_name, data) {
                Ok(status) => match status {
                    200 | 201 | 204 => return Ok(()),
                    401 | 403 => {
                        return Err(Error::InvalidInput(format!(
                            "HTTP {status} unauthorized on PUT /o/{raw_name}"
                        )));
                    }
                    413 => {
                        return Err(Error::InvalidInput(format!(
                            "HTTP 413 payload too large ({} bytes) on PUT /o/{raw_name}",
                            data.len()
                        )));
                    }
                    500..=599 if attempt + 1 < MAX_RETRIES => {
                        last_err = Some(Error::Io(io::Error::other(format!(
                            "HTTP {status} on PUT /o/{raw_name}"
                        ))));
                    }
                    other => {
                        return Err(Error::Io(io::Error::other(format!(
                            "HTTP {other} on PUT /o/{raw_name}"
                        ))));
                    }
                },
                Err(e) if attempt + 1 < MAX_RETRIES => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
            std::thread::sleep(Duration::from_millis(300 * (1u64 << attempt)));
        }
        Err(last_err.unwrap_or_else(|| Error::Io(io::Error::other("PUT failed"))))
    }

    fn head_raw_once(&self, raw_name: &str) -> Result<HttpResponse> {
        match &self.transport {
            Transport::LocalHttp { endpoint, pool } => {
                let path = Self::local_object_path(endpoint, raw_name)?;
                let header = format!(
                    "HEAD {path} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Authorization: Bearer {}\r\n\
                     Connection: keep-alive\r\n\r\n",
                    endpoint.host_header,
                    self.token.as_str(),
                );
                send_local_request(pool, header.as_bytes(), None, true)
            }
            #[cfg(feature = "https")]
            Transport::Https {
                base_url, agent, ..
            } => {
                let url = Self::https_object_url(base_url, raw_name)?;
                let auth = format!("Bearer {}", self.token.as_str());
                let resp = agent
                    .head(&url)
                    .header("Authorization", &auth)
                    .call()
                    .map_err(|e| Error::Io(io::Error::other(format!("HTTPS HEAD failed: {e}"))))?;
                let status = resp.status().as_u16();
                let content_length = resp
                    .headers()
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok());
                Ok(HttpResponse {
                    status,
                    content_length,
                    batch_lengths: None,
                    batch_error: None,
                    body: Vec::new(),
                })
            }
        }
    }

    fn put_raw_once(&self, raw_name: &str, data: &[u8]) -> Result<u16> {
        match &self.transport {
            Transport::LocalHttp { endpoint, pool } => {
                let path = Self::local_object_path(endpoint, raw_name)?;
                let header = format!(
                    "PUT {path} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Authorization: Bearer {}\r\n\
                     Content-Type: application/octet-stream\r\n\
                     Content-Length: {}\r\n\
                     Connection: keep-alive\r\n\r\n",
                    endpoint.host_header,
                    self.token.as_str(),
                    data.len()
                );
                let resp = send_local_request(pool, header.as_bytes(), Some(data), false)?;
                Ok(resp.status)
            }
            #[cfg(feature = "https")]
            Transport::Https {
                base_url, agent, ..
            } => {
                let url = Self::https_object_url(base_url, raw_name)?;
                let auth = format!("Bearer {}", self.token.as_str());
                let resp = agent
                    .put(&url)
                    .header("Authorization", &auth)
                    .header("Content-Type", "application/octet-stream")
                    .send(data)
                    .map_err(|e| Error::Io(io::Error::other(format!("HTTPS PUT failed: {e}"))))?;
                Ok(resp.status().as_u16())
            }
        }
    }

    fn get_raw_once(&self, raw_name: &str, range_val: Option<&str>) -> Result<HttpResponse> {
        match &self.transport {
            Transport::LocalHttp { endpoint, pool } => {
                let path = Self::local_object_path(endpoint, raw_name)?;
                let range_hdr = match range_val {
                    Some(rv) => format!("Range: {rv}\r\n"),
                    None => String::new(),
                };
                let header = format!(
                    "GET {path} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Authorization: Bearer {}\r\n\
                     {range_hdr}\
                     Connection: keep-alive\r\n\r\n",
                    endpoint.host_header,
                    self.token.as_str(),
                );
                send_local_request(pool, header.as_bytes(), None, false)
            }
            #[cfg(feature = "https")]
            Transport::Https {
                base_url, agent, ..
            } => {
                let url = Self::https_object_url(base_url, raw_name)?;
                let auth = format!("Bearer {}", self.token.as_str());
                let mut builder = agent.get(&url).header("Authorization", &auth);
                if let Some(rv) = range_val {
                    builder = builder.header("Range", rv);
                }
                let mut resp = builder
                    .call()
                    .map_err(|e| Error::Io(io::Error::other(format!("HTTPS GET failed: {e}"))))?;
                let status = resp.status().as_u16();
                let content_length = resp
                    .headers()
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok());
                let body = resp
                    .body_mut()
                    .with_config()
                    .limit(HTTPS_BODY_LIMIT)
                    .read_to_vec()
                    .map_err(|e| {
                        Error::Io(io::Error::other(format!("HTTPS body read failed: {e}")))
                    })?;
                Ok(HttpResponse {
                    status,
                    content_length,
                    batch_lengths: None,
                    batch_error: None,
                    body,
                })
            }
        }
    }

    fn post_batch_raw_once(&self, payload: &[u8]) -> Result<HttpResponse> {
        match &self.transport {
            Transport::LocalHttp { endpoint, pool } => {
                let path = Self::local_batch_path(endpoint);
                let header = format!(
                    "POST {path} HTTP/1.1\r\n\
                     Host: {}\r\n\
                     Authorization: Bearer {}\r\n\
                     Content-Type: application/json\r\n\
                     Content-Length: {}\r\n\
                     Connection: keep-alive\r\n\r\n",
                    endpoint.host_header,
                    self.token.as_str(),
                    payload.len()
                );
                send_local_request(pool, header.as_bytes(), Some(payload), false)
            }
            #[cfg(feature = "https")]
            Transport::Https {
                base_url, agent, ..
            } => {
                let url = Self::https_batch_url(base_url);
                let auth = format!("Bearer {}", self.token.as_str());
                let mut resp = agent
                    .post(&url)
                    .header("Authorization", &auth)
                    .header("Content-Type", "application/json")
                    .send(payload)
                    .map_err(|e| {
                        Error::Io(io::Error::other(format!("HTTPS POST /batch failed: {e}")))
                    })?;
                let status = resp.status().as_u16();
                let content_length = resp
                    .headers()
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok());
                let batch_lengths = resp
                    .headers()
                    .get("x-batch-lengths")
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.to_owned());
                let batch_error = resp
                    .headers()
                    .get("x-batch-error")
                    .and_then(|v| v.to_str().ok())
                    .map(|s| s.to_owned());
                let body = resp
                    .body_mut()
                    .with_config()
                    .limit(HTTPS_BODY_LIMIT)
                    .read_to_vec()
                    .map_err(|e| {
                        Error::Io(io::Error::other(format!(
                            "HTTPS POST /batch body read failed: {e}"
                        )))
                    })?;
                Ok(HttpResponse {
                    status,
                    content_length,
                    batch_lengths,
                    batch_error,
                    body,
                })
            }
        }
    }

    /// Fetch one physical object (or range on one physical object), returning `(bytes, wire_bytes, gets)`.
    fn fetch_physical(&self, raw_name: &str, range: ReadRange) -> Result<(Vec<u8>, u64, u64)> {
        let range_val = match range {
            ReadRange::All => None,
            ReadRange::Slice { offset, len } => {
                if len == 0 {
                    return Ok((Vec::new(), 0, 0));
                }
                let end = offset
                    .checked_add(len as u64 - 1)
                    .ok_or_else(|| Error::Format("range end overflow".into()))?;
                Some(format!("bytes={offset}-{end}"))
            }
            ReadRange::Clamped { offset, max_len } => {
                if max_len == 0 {
                    return Ok((Vec::new(), 0, 0));
                }
                let end = offset
                    .checked_add(max_len as u64 - 1)
                    .ok_or_else(|| Error::Format("range end overflow".into()))?;
                Some(format!("bytes={offset}-{end}"))
            }
        };

        let mut last_err = None;
        let mut resp_opt = None;
        for attempt in 0..MAX_RETRIES {
            match self.get_raw_once(raw_name, range_val.as_deref()) {
                Ok(resp) if (500..=599).contains(&resp.status) && attempt + 1 < MAX_RETRIES => {
                    last_err = Some(Error::Io(io::Error::other(format!(
                        "HTTP {} on GET /o/{raw_name}",
                        resp.status
                    ))));
                }
                Ok(resp)
                    if matches!(resp.status, 200 | 206)
                        && resp
                            .content_length
                            .is_some_and(|cl| resp.body.len() as u64 != cl) =>
                {
                    let err = Error::Io(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "GET /o/{raw_name} truncated body {} != content-length {}",
                            resp.body.len(),
                            resp.content_length.unwrap_or(0)
                        ),
                    ));
                    if attempt + 1 < MAX_RETRIES {
                        last_err = Some(err);
                    } else {
                        return Err(err);
                    }
                }
                Ok(resp) => {
                    resp_opt = Some(resp);
                    break;
                }
                Err(e) if attempt + 1 < MAX_RETRIES => {
                    last_err = Some(e);
                }
                Err(e) => return Err(e),
            }
            std::thread::sleep(Duration::from_millis(150 * (1u64 << attempt)));
        }
        let resp = match resp_opt {
            Some(r) => r,
            None => {
                return Err(last_err.unwrap_or_else(|| {
                    Error::Io(io::Error::other(format!("GET /o/{raw_name} failed")))
                }))
            }
        };

        let wire_bytes = resp.body.len() as u64;
        match resp.status {
            200 => match range {
                ReadRange::All => Ok((resp.body, wire_bytes, 1)),
                ReadRange::Slice { offset, len } => {
                    let s = offset as usize;
                    let e = s
                        .checked_add(len)
                        .ok_or_else(|| Error::Format("range overflow on 200 response".into()))?;
                    if e > resp.body.len() {
                        return Err(Error::Format(format!(
                            "HTTP 200 body shorter than requested range [{s}..{e}) for {raw_name}"
                        )));
                    }
                    Ok((resp.body[s..e].to_vec(), wire_bytes, 1))
                }
                ReadRange::Clamped { offset, max_len } => {
                    let s = offset as usize;
                    if s > resp.body.len() {
                        return Err(Error::Format(format!(
                            "clamped range offset {s} beyond EOF ({}) for {raw_name}",
                            resp.body.len()
                        )));
                    }
                    let e = s.saturating_add(max_len).min(resp.body.len());
                    Ok((resp.body[s..e].to_vec(), wire_bytes, 1))
                }
            },
            206 => match range {
                ReadRange::All => Ok((resp.body, wire_bytes, 1)),
                ReadRange::Slice { len, .. } => {
                    if resp.body.len() != len {
                        return Err(Error::Format(format!(
                            "HTTP 206 returned {} bytes, expected {len} for {raw_name}",
                            resp.body.len()
                        )));
                    }
                    Ok((resp.body, wire_bytes, 1))
                }
                ReadRange::Clamped { max_len, .. } => {
                    if resp.body.len() > max_len {
                        return Err(Error::Format(format!(
                            "HTTP 206 returned {} bytes > max_len {max_len} for {raw_name}",
                            resp.body.len()
                        )));
                    }
                    Ok((resp.body, wire_bytes, 1))
                }
            },
            404 => Err(Error::NotFound(format!(
                "remote object not found: {raw_name}"
            ))),
            401 | 403 => Err(Error::InvalidInput(format!(
                "HTTP {} unauthorized on GET /o/{raw_name}",
                resp.status
            ))),
            other => Err(Error::Io(io::Error::other(format!(
                "HTTP {other} on GET /o/{raw_name}"
            )))),
        }
    }
}

struct HttpResponse {
    status: u16,
    content_length: Option<u64>,
    batch_lengths: Option<String>,
    batch_error: Option<String>,
    body: Vec<u8>,
}

fn send_local_request(
    pool: &ConnPool,
    header_bytes: &[u8],
    body: Option<&[u8]>,
    head_only: bool,
) -> Result<HttpResponse> {
    let (stream, reused) = pool.checkout()?;
    match exchange_http(stream, header_bytes, body, head_only) {
        Ok((resp, keep_stream)) => {
            if let Some(s) = keep_stream {
                pool.checkin(s);
            }
            Ok(resp)
        }
        Err(_) if reused => {
            let fresh = pool.connect_fresh()?;
            let (resp, keep_stream) = exchange_http(fresh, header_bytes, body, head_only)?;
            if let Some(s) = keep_stream {
                pool.checkin(s);
            }
            Ok(resp)
        }
        Err(e) => Err(e),
    }
}

fn exchange_http(
    mut stream: TcpStream,
    header_bytes: &[u8],
    body: Option<&[u8]>,
    head_only: bool,
) -> Result<(HttpResponse, Option<TcpStream>)> {
    if let Some(b) = body {
        if header_bytes.len().saturating_add(b.len()) <= 64 * 1024 {
            let mut combined = Vec::with_capacity(header_bytes.len() + b.len());
            combined.extend_from_slice(header_bytes);
            combined.extend_from_slice(b);
            stream.write_all(&combined)?;
        } else {
            stream.write_all(header_bytes)?;
            stream.write_all(b)?;
        }
    } else {
        stream.write_all(header_bytes)?;
    }
    stream.flush()?;

    let mut reader = BufReader::with_capacity(64 * 1024, stream);
    let mut status_line = String::new();
    let n = reader.read_line(&mut status_line)?;
    if n == 0 {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "connection closed before HTTP status line",
        )));
    }
    let mut parts = status_line.split_whitespace();
    let _proto = parts
        .next()
        .ok_or_else(|| Error::Format(format!("malformed HTTP status line: {status_line:?}")))?;
    let status: u16 = parts
        .next()
        .ok_or_else(|| Error::Format(format!("missing HTTP status code: {status_line:?}")))?
        .parse()
        .map_err(|_| Error::Format(format!("invalid HTTP status code: {status_line:?}")))?;

    let mut content_length: Option<u64> = None;
    let mut batch_lengths: Option<String> = None;
    let mut batch_error: Option<String> = None;
    let mut chunked = false;
    let mut close_conn = false;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF while reading HTTP response headers",
            )));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let k_low = k.trim().to_ascii_lowercase();
            let v_trim = v.trim();
            match k_low.as_str() {
                "content-length" => {
                    content_length = v_trim.parse::<u64>().ok();
                }
                "x-batch-lengths" => {
                    batch_lengths = Some(v_trim.to_owned());
                }
                "x-batch-error" => {
                    batch_error = Some(v_trim.to_owned());
                }
                "transfer-encoding" => {
                    if v_trim.to_ascii_lowercase().contains("chunked") {
                        chunked = true;
                    }
                }
                "connection" => {
                    if v_trim.to_ascii_lowercase().contains("close") {
                        close_conn = true;
                    }
                }
                _ => {}
            }
        }
    }

    let resp_body = if head_only || status == 204 || status == 304 {
        Vec::new()
    } else if chunked {
        read_chunked_body(&mut reader)?
    } else if let Some(cl) = content_length {
        let mut buf = vec![0u8; cl as usize];
        reader.read_exact(&mut buf)?;
        buf
    } else {
        close_conn = true;
        let mut buf = Vec::new();
        reader.read_to_end(&mut buf)?;
        buf
    };

    let keep_stream = if !close_conn && reader.buffer().is_empty() {
        Some(reader.into_inner())
    } else {
        None
    };

    Ok((
        HttpResponse {
            status,
            content_length,
            batch_lengths,
            batch_error,
            body: resp_body,
        },
        keep_stream,
    ))
}

fn read_chunked_body<R: BufRead>(reader: &mut R) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader.read_line(&mut size_line)?;
        if n == 0 {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "EOF in chunked HTTP body",
            )));
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| Error::Format(format!("invalid HTTP chunk size: {size_line:?}")))?;
        if chunk_len == 0 {
            loop {
                let mut tr = String::new();
                if reader.read_line(&mut tr)? == 0 || tr.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf)?;
    }
    Ok(out)
}

/// Physical GET plan item created by expanding logical `ReadReq`s across fixed-size parts.
struct PhysTask {
    logical_idx: usize,
    raw_name: String,
    range: ReadRange,
    /// If true, a 404 on this physical part means logical EOF (clamped tail past last part).
    allow_404_eof: bool,
    /// If true, a 404 on `<name>.p00000` falls back once to unparted `<name>` (legacy remote).
    fallback_unparted_name: Option<String>,
    /// If `Some((base_name, part_size))`, a full `part_size` response continues fetching `.p00001+`.
    tail_probe: Option<(String, u64)>,
}

/// Mapping from one original `PhysTask` into a (possibly coalesced) effective task buffer.
struct CoalescedMapping {
    orig_task_idx: usize,
    logical_idx: usize,
    merged_idx: usize,
    rel_offset: usize,
    len: Option<usize>, // `None` means take full merged buffer (All/passthrough)
    clamped: bool,      // If `true` with `Some(len)`, clamp slice end to fetched buffer length
}

/// Coalesce overlapping, adjacent, and `<= gap_bytes`-separated `Slice` / `Clamped` tasks and
/// deduplicate `All` tasks on the same physical object (capped at [`MAX_BATCH_RESPONSE_BYTES`]).
/// Preserves strict original task ordering across multi-part logical reads.
fn coalesce_phys_tasks(tasks: Vec<PhysTask>, gap_bytes: usize) -> (Vec<PhysTask>, Vec<CoalescedMapping>) {
    let n = tasks.len();
    if n <= 1 {
        let mappings = tasks
            .iter()
            .enumerate()
            .map(|(i, t)| CoalescedMapping {
                orig_task_idx: i,
                logical_idx: t.logical_idx,
                merged_idx: i,
                rel_offset: 0,
                len: None,
                clamped: false,
            })
            .collect();
        return (tasks, mappings);
    }

    let mut range_groups: BTreeMap<String, Vec<(u64, u64, usize, usize, bool)>> = BTreeMap::new();
    let mut all_seen: HashMap<String, usize> = HashMap::new();
    let mut merged: Vec<PhysTask> = Vec::with_capacity(n);
    let mut passthrough: Vec<(usize, PhysTask)> = Vec::new();
    let mut mappings: Vec<CoalescedMapping> = Vec::with_capacity(n);

    for (orig_idx, task) in tasks.into_iter().enumerate() {
        let eligible = !task.allow_404_eof
            && task.fallback_unparted_name.is_none()
            && task.tail_probe.is_none();
        if eligible {
            match task.range {
                ReadRange::Slice { offset, len } => {
                    let end = offset.saturating_add(len as u64);
                    range_groups
                        .entry(task.raw_name)
                        .or_default()
                        .push((offset, end, task.logical_idx, orig_idx, false));
                    continue;
                }
                ReadRange::Clamped { offset, max_len } => {
                    let end = offset.saturating_add(max_len as u64);
                    range_groups
                        .entry(task.raw_name)
                        .or_default()
                        .push((offset, end, task.logical_idx, orig_idx, true));
                    continue;
                }
                ReadRange::All => {
                    if let Some(&mi) = all_seen.get(&task.raw_name) {
                        mappings.push(CoalescedMapping {
                            orig_task_idx: orig_idx,
                            logical_idx: task.logical_idx,
                            merged_idx: mi,
                            rel_offset: 0,
                            len: None,
                            clamped: false,
                        });
                    } else {
                        let mi = merged.len();
                        let li = task.logical_idx;
                        all_seen.insert(task.raw_name.clone(), mi);
                        merged.push(task);
                        mappings.push(CoalescedMapping {
                            orig_task_idx: orig_idx,
                            logical_idx: li,
                            merged_idx: mi,
                            rel_offset: 0,
                            len: None,
                            clamped: false,
                        });
                    }
                    continue;
                }
            }
        }
        passthrough.push((orig_idx, task));
    }

    for (raw_name, mut spans) in range_groups {
        spans.sort_unstable_by_key(|&(s, e, _, _, _)| (s, e));
        let mut i = 0usize;
        while i < spans.len() {
            let cur_start = spans[i].0;
            let mut cur_end = spans[i].1;
            let mut group_clamped = spans[i].4;
            let group_begin = i;
            i += 1;
            while i < spans.len() {
                let (ns, ne, _, _, is_clamped) = spans[i];
                let new_end = cur_end.max(ne);
                if ns <= cur_end.saturating_add(gap_bytes as u64)
                    && new_end.saturating_sub(cur_start) <= MAX_BATCH_RESPONSE_BYTES
                {
                    cur_end = new_end;
                    group_clamped |= is_clamped;
                    i += 1;
                } else {
                    break;
                }
            }
            let merged_idx = merged.len();
            let span_len = (cur_end - cur_start) as usize;
            let range = if group_clamped {
                ReadRange::Clamped {
                    offset: cur_start,
                    max_len: span_len,
                }
            } else {
                ReadRange::Slice {
                    offset: cur_start,
                    len: span_len,
                }
            };
            merged.push(PhysTask {
                logical_idx: 0,
                raw_name: raw_name.clone(),
                range,
                allow_404_eof: false,
                fallback_unparted_name: None,
                tail_probe: None,
            });
            for &(s, e, li, orig_idx, is_clamped) in &spans[group_begin..i] {
                mappings.push(CoalescedMapping {
                    orig_task_idx: orig_idx,
                    logical_idx: li,
                    merged_idx,
                    rel_offset: (s - cur_start) as usize,
                    len: Some((e - s) as usize),
                    clamped: is_clamped,
                });
            }
        }
    }

    for (orig_idx, task) in passthrough {
        let merged_idx = merged.len();
        let li = task.logical_idx;
        merged.push(task);
        mappings.push(CoalescedMapping {
            orig_task_idx: orig_idx,
            logical_idx: li,
            merged_idx,
            rel_offset: 0,
            len: None,
            clamped: false,
        });
    }

    mappings.sort_unstable_by_key(|m| m.orig_task_idx);
    (merged, mappings)
}

/// Zero-overhead JSON serialization for `POST /batch` without per-item `serde_json::Value` allocs.
fn encode_batch_json(chunk: &[PhysTask], pre: &str) -> Result<Vec<u8>> {
    let mut payload = Vec::with_capacity(chunk.len() * 64 + 2);
    payload.push(b'[');
    for (i, task) in chunk.iter().enumerate() {
        validate_object_name(&task.raw_name)?;
        if i > 0 {
            payload.push(b',');
        }
        match task.range {
            ReadRange::Slice { offset, len } => {
                let _ = write!(
                    &mut payload,
                    "{{\"name\":\"{pre}{}\",\"offset\":{offset},\"length\":{}}}",
                    task.raw_name,
                    len as u64
                );
            }
            ReadRange::Clamped { offset, max_len } => {
                let _ = write!(
                    &mut payload,
                    "{{\"name\":\"{pre}{}\",\"offset\":{offset},\"length\":{}}}",
                    task.raw_name,
                    max_len as u64
                );
            }
            ReadRange::All => {
                // Omit `length` so the Worker reads the full object or replies 413 if
                // it exceeds MAX_BATCH_BYTES (preventing silent truncation at 8 MiB).
                let _ = write!(
                    &mut payload,
                    "{{\"name\":\"{pre}{}\",\"offset\":0}}",
                    task.raw_name
                );
            }
        }
    }
    payload.push(b']');
    Ok(payload)
}

impl HttpBlob {
    fn exec_single_task(&self, task: &PhysTask) -> Result<(Vec<u8>, u64, u64)> {
        match self.fetch_physical(&task.raw_name, task.range) {
            Ok((mut buf, mut wire, mut gets)) => {
                if let Some((ref base_name, ps)) = task.tail_probe {
                    if buf.len() as u64 == ps {
                        let mut p = 1u32;
                        loop {
                            let pname = part_object_name(base_name, p);
                            match self.fetch_physical(&pname, ReadRange::All) {
                                Ok((chunk, w, g)) => {
                                    wire += w;
                                    gets += g;
                                    let clen = chunk.len() as u64;
                                    buf.extend_from_slice(&chunk);
                                    if clen < ps {
                                        break;
                                    }
                                    p += 1;
                                }
                                Err(Error::NotFound(_)) => {
                                    gets += 1;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
                Ok((buf, wire, gets))
            }
            Err(Error::NotFound(_)) if task.allow_404_eof => Ok((Vec::new(), 0, 1)),
            Err(Error::NotFound(_)) if task.fallback_unparted_name.is_some() => {
                let unparted = task.fallback_unparted_name.as_deref().unwrap();
                let (buf, wire, gets) = self.fetch_physical(unparted, task.range)?;
                // Count both the failed .p00000 probe and the fallback GET honestly.
                Ok((buf, wire, gets + 1))
            }
            Err(e) => Err(e),
        }
    }

    fn exec_tasks_parallel_inner(&self, tasks: &[PhysTask]) -> Result<Vec<Vec<u8>>> {
        let nt = tasks.len();
        let raw_results: Vec<Result<(Vec<u8>, u64, u64)>> = if nt == 1 {
            vec![self.exec_single_task(&tasks[0])]
        } else {
            let max_c = self
                .max_concurrency
                .load(Ordering::Relaxed)
                .clamp(1, MAX_CONCURRENT_BATCHES);
            let workers = nt.min(max_c);
            let next_idx = AtomicUsize::new(0);
            let results: Mutex<Vec<Option<Result<(Vec<u8>, u64, u64)>>>> =
                Mutex::new((0..nt).map(|_| None).collect());

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= nt {
                            break;
                        }
                        let res = self.exec_single_task(&tasks[idx]);
                        if let Ok(mut guard) = results.lock() {
                            guard[idx] = Some(res);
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
        };

        let mut bufs = Vec::with_capacity(nt);
        let mut batch_gets = 0u64;
        let mut batch_bytes = 0u64;
        for res in raw_results {
            let (chunk, wire, gets) = res?;
            batch_gets += gets;
            batch_bytes += wire;
            bufs.push(chunk);
        }
        if batch_gets > 0 {
            self.gets.fetch_add(batch_gets, Ordering::Relaxed);
            self.r2_subrequests.fetch_add(batch_gets, Ordering::Relaxed);
            self.bytes.fetch_add(batch_bytes, Ordering::Relaxed);
        }
        Ok(bufs)
    }

    fn parse_and_validate_batch_200(
        &self,
        chunk: &[PhysTask],
        resp: HttpResponse,
    ) -> Result<Vec<Vec<u8>>> {
        if let Some(cl) = resp.content_length {
            if resp.body.len() as u64 != cl {
                return Err(Error::Format(format!(
                    "POST /batch body length {} != content-length {cl}",
                    resp.body.len()
                )));
            }
        }
        let hdr = resp.batch_lengths.as_deref().ok_or_else(|| {
            Error::Format("POST /batch 200 missing x-batch-lengths header".into())
        })?;
        let lengths: Vec<usize> = hdr
            .split(',')
            .map(|p| {
                p.trim().parse::<usize>().map_err(|_| {
                    Error::Format(format!("invalid x-batch-lengths entry `{p}` in `{hdr}`"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if lengths.len() != chunk.len() {
            return Err(Error::Format(format!(
                "x-batch-lengths count {} != batch size {}",
                lengths.len(),
                chunk.len()
            )));
        }
        let total_len = lengths
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| Error::Format("x-batch-lengths sum overflow".into()))?;
        if total_len != resp.body.len() {
            return Err(Error::Format(format!(
                "POST /batch body length {} != sum(x-batch-lengths) {total_len}",
                resp.body.len()
            )));
        }

        let mut out = Vec::with_capacity(chunk.len());
        let mut pos = 0usize;
        let mut body_opt = Some(resp.body);
        for (task, len) in chunk.iter().zip(lengths.into_iter()) {
            let slice = if chunk.len() == 1 {
                body_opt.take().unwrap()
            } else {
                let s = body_opt.as_ref().unwrap()[pos..pos + len].to_vec();
                pos += len;
                s
            };
            match task.range {
                ReadRange::Slice { len: want, .. } => {
                    if slice.len() != want {
                        return Err(Error::Format(format!(
                            "POST /batch returned {} bytes, expected {want} for {}",
                            slice.len(),
                            task.raw_name
                        )));
                    }
                }
                ReadRange::Clamped { max_len, .. } => {
                    if slice.len() > max_len {
                        return Err(Error::Format(format!(
                            "POST /batch returned {} bytes > max_len {max_len} for {}",
                            slice.len(),
                            task.raw_name
                        )));
                    }
                }
                ReadRange::All => {}
            }
            out.push(slice);
        }

        // Complete any ReadRange::All multi-part tail probes after batch payload validation succeeds.
        for (task, slice) in chunk.iter().zip(out.iter_mut()) {
            if matches!(task.range, ReadRange::All) {
                if let Some((ref base_name, ps)) = task.tail_probe {
                    if slice.len() as u64 == ps {
                        let mut p = 1u32;
                        loop {
                            let pname = part_object_name(base_name, p);
                            match self.fetch_physical(&pname, ReadRange::All) {
                                Ok((part_buf, w, g)) => {
                                    self.gets.fetch_add(g, Ordering::Relaxed);
                                    self.r2_subrequests.fetch_add(g, Ordering::Relaxed);
                                    self.rounds.fetch_add(1, Ordering::Relaxed);
                                    self.bytes.fetch_add(w, Ordering::Relaxed);
                                    let clen = part_buf.len() as u64;
                                    slice.extend_from_slice(&part_buf);
                                    if clen < ps {
                                        break;
                                    }
                                    p += 1;
                                }
                                Err(Error::NotFound(_)) => {
                                    self.gets.fetch_add(1, Ordering::Relaxed);
                                    self.r2_subrequests.fetch_add(1, Ordering::Relaxed);
                                    self.rounds.fetch_add(1, Ordering::Relaxed);
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn exec_batch_chunk_inner(&self, chunk: &[PhysTask]) -> Result<Vec<Vec<u8>>> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        if chunk.len() == 1 {
            let bypass_batch = match chunk[0].range {
                ReadRange::All => true,
                ReadRange::Slice { len, .. } => len as u64 > MAX_BATCH_RESPONSE_BYTES,
                ReadRange::Clamped { max_len, .. } => max_len as u64 > MAX_BATCH_RESPONSE_BYTES,
            };
            if bypass_batch {
                let (buf, wire, gets) = self.exec_single_task(&chunk[0])?;
                if gets > 0 {
                    self.gets.fetch_add(gets, Ordering::Relaxed);
                    self.r2_subrequests.fetch_add(gets, Ordering::Relaxed);
                    self.bytes.fetch_add(wire, Ordering::Relaxed);
                }
                return Ok(vec![buf]);
            }
        }

        let pre = Self::read_prefix();
        let payload = encode_batch_json(chunk, &pre)?;

        let mut last_err: Option<Error> = None;
        for attempt in 0..=MAX_BATCH_RETRIES {
            match self.post_batch_raw_once(&payload) {
                Ok(resp) => match resp.status {
                    200 => {
                        let wire_bytes = resp.body.len() as u64;
                        self.gets.fetch_add(1, Ordering::Relaxed);
                        self.r2_subrequests
                            .fetch_add(chunk.len() as u64, Ordering::Relaxed);
                        self.bytes.fetch_add(wire_bytes, Ordering::Relaxed);
                        match self.parse_and_validate_batch_200(chunk, resp) {
                            Ok(out) => return Ok(out),
                            Err(e) => {
                                last_err = Some(e);
                            }
                        }
                    }
                    413 => {
                        if chunk.len() > 1 {
                            let mid = chunk.len() / 2;
                            let (lres, rres) = std::thread::scope(|scope| {
                                let rhandle =
                                    scope.spawn(|| self.exec_batch_chunk_inner(&chunk[mid..]));
                                let lres = self.exec_batch_chunk_inner(&chunk[..mid]);
                                let rres = rhandle.join().unwrap_or_else(|_| {
                                    Err(Error::Io(io::Error::other("413 split worker panicked")))
                                });
                                (lres, rres)
                            });
                            let mut left = lres?;
                            let right = rres?;
                            left.extend(right);
                            return Ok(left);
                        } else {
                            let (buf, wire, gets) = self.exec_single_task(&chunk[0])?;
                            if gets > 0 {
                                self.gets.fetch_add(gets, Ordering::Relaxed);
                                self.r2_subrequests.fetch_add(gets, Ordering::Relaxed);
                                self.bytes.fetch_add(wire, Ordering::Relaxed);
                            }
                            return Ok(vec![buf]);
                        }
                    }
                    404 => {
                        let has_404_handler = chunk
                            .iter()
                            .any(|t| t.allow_404_eof || t.fallback_unparted_name.is_some());
                        if resp.batch_error.as_deref() == Some("not-found") && !has_404_handler {
                            let msg = String::from_utf8_lossy(&resp.body).into_owned();
                            return Err(Error::NotFound(if msg.is_empty() {
                                "remote object not found in POST /batch".into()
                            } else {
                                msg
                            }));
                        }
                        return self.exec_tasks_parallel_inner(chunk);
                    }
                    405 => return self.exec_tasks_parallel_inner(chunk),
                    401 | 403 => {
                        return Err(Error::InvalidInput(format!(
                            "HTTP {} unauthorized on POST /batch",
                            resp.status
                        )));
                    }
                    400 => {
                        let msg = String::from_utf8_lossy(&resp.body);
                        return Err(Error::InvalidInput(format!(
                            "HTTP 400 on POST /batch: {msg}"
                        )));
                    }
                    other => {
                        last_err = Some(Error::Io(io::Error::other(format!(
                            "HTTP {other} on POST /batch"
                        ))));
                    }
                },
                Err(e) => {
                    last_err = Some(e);
                }
            }
            if attempt < MAX_BATCH_RETRIES {
                std::thread::sleep(Duration::from_millis(BATCH_RETRY_BASE_MS * (1u64 << attempt)));
            }
        }

        let batch_err =
            last_err.unwrap_or_else(|| Error::Io(io::Error::other("POST /batch failed")));
        eprintln!(
            "excellentdb: POST /batch failed after {} retries ({}); falling back to {} single-range reads",
            MAX_BATCH_RETRIES,
            batch_err,
            chunk.len()
        );
        match self.exec_tasks_parallel_inner(chunk) {
            Ok(bufs) => {
                self.rounds.fetch_add(1, Ordering::Relaxed);
                Ok(bufs)
            }
            Err(Error::NotFound(msg)) => Err(Error::NotFound(msg)),
            Err(fallback_err) => Err(Error::Io(io::Error::other(format!(
                "POST /batch failed after {MAX_BATCH_RETRIES} retries ({batch_err}) and single-range fallback failed ({fallback_err})"
            )))),
        }
    }
}

impl Blob for HttpBlob {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        let psize = self.part_size.load(Ordering::Relaxed);
        let has_known = self.has_any_known_sizes();
        let mut tasks: Vec<PhysTask> = Vec::with_capacity(reqs.len());

        for (li, req) in reqs.iter().enumerate() {
            let parted = psize > 0 && req.name != "seal.json" && !is_part_filename(req.name);
            if !parted {
                let eff_range = match req.range {
                    ReadRange::Slice { len: 0, .. } | ReadRange::Clamped { max_len: 0, .. } => {
                        continue;
                    }
                    ReadRange::Clamped { offset, max_len } => {
                        if let Some(sz) = self.known_size(req.name) {
                            if offset == sz {
                                continue;
                            }
                            if offset > sz {
                                return Err(Error::Io(io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    format!(
                                        "clamped range offset {offset} beyond EOF ({sz}) for {}",
                                        req.name
                                    ),
                                )));
                            }
                            ReadRange::Slice {
                                offset,
                                len: (sz - offset).min(max_len as u64) as usize,
                            }
                        } else {
                            req.range
                        }
                    }
                    other => other,
                };
                tasks.push(PhysTask {
                    logical_idx: li,
                    raw_name: req.name.to_owned(),
                    range: eff_range,
                    allow_404_eof: false,
                    fallback_unparted_name: None,
                    tail_probe: None,
                });
                continue;
            }

            match req.range {
                ReadRange::All => {
                    if let Some(sz) = self.known_size(req.name) {
                        if sz == 0 {
                            tasks.push(PhysTask {
                                logical_idx: li,
                                raw_name: part_object_name(req.name, 0),
                                range: ReadRange::All,
                                allow_404_eof: false,
                                fallback_unparted_name: None,
                                tail_probe: None,
                            });
                        } else {
                            let nparts = sz.div_ceil(psize) as u32;
                            for p in 0..nparts {
                                let part_off = (p as u64) * psize;
                                let part_len = (sz - part_off).min(psize) as usize;
                                tasks.push(PhysTask {
                                    logical_idx: li,
                                    raw_name: part_object_name(req.name, p),
                                    range: ReadRange::Slice {
                                        offset: 0,
                                        len: part_len,
                                    },
                                    allow_404_eof: false,
                                    fallback_unparted_name: None,
                                    tail_probe: None,
                                });
                            }
                        }
                    } else {
                        // Round 1 (before seal.json sizes are loaded): fetch .p00000 directly.
                        // If .p00000 is 404 and no known sizes exist, fall back once to legacy unparted.
                        tasks.push(PhysTask {
                            logical_idx: li,
                            raw_name: part_object_name(req.name, 0),
                            range: ReadRange::All,
                            allow_404_eof: false,
                            fallback_unparted_name: if !has_known {
                                Some(req.name.to_owned())
                            } else {
                                None
                            },
                            tail_probe: Some((req.name.to_owned(), psize)),
                        });
                    }
                }
                ReadRange::Slice { offset, len } => {
                    if len == 0 {
                        continue;
                    }
                    let first_p = (offset / psize) as u32;
                    let last_p = ((offset + (len as u64) - 1) / psize) as u32;
                    for p in first_p..=last_p {
                        let p_start = if p == first_p { offset % psize } else { 0 };
                        let p_end_excl = if p == last_p {
                            ((offset + (len as u64) - 1) % psize) + 1
                        } else {
                            psize
                        };
                        tasks.push(PhysTask {
                            logical_idx: li,
                            raw_name: part_object_name(req.name, p),
                            range: ReadRange::Slice {
                                offset: p_start,
                                len: (p_end_excl - p_start) as usize,
                            },
                            allow_404_eof: false,
                            fallback_unparted_name: if !has_known && first_p == 0 && last_p == 0 {
                                Some(req.name.to_owned())
                            } else {
                                None
                            },
                            tail_probe: None,
                        });
                    }
                }
                ReadRange::Clamped { offset, max_len } => {
                    if max_len == 0 {
                        continue;
                    }
                    if let Some(sz) = self.known_size(req.name) {
                        if offset == sz {
                            continue;
                        }
                        if offset > sz {
                            return Err(Error::Io(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                format!(
                                    "clamped range offset {offset} beyond EOF ({sz}) for {}",
                                    req.name
                                ),
                            )));
                        }
                        let eff_len = (sz - offset).min(max_len as u64) as usize;
                        let first_p = (offset / psize) as u32;
                        let last_p = ((offset + (eff_len as u64) - 1) / psize) as u32;
                        for p in first_p..=last_p {
                            let p_start = if p == first_p { offset % psize } else { 0 };
                            let p_end_excl = if p == last_p {
                                ((offset + (eff_len as u64) - 1) % psize) + 1
                            } else {
                                psize
                            };
                            tasks.push(PhysTask {
                                logical_idx: li,
                                raw_name: part_object_name(req.name, p),
                                range: ReadRange::Slice {
                                    offset: p_start,
                                    len: (p_end_excl - p_start) as usize,
                                },
                                allow_404_eof: false,
                                fallback_unparted_name: None,
                                tail_probe: None,
                            });
                        }
                    } else {
                        let first_p = (offset / psize) as u32;
                        let last_p = ((offset + (max_len as u64) - 1) / psize) as u32;
                        for p in first_p..=last_p {
                            let p_start = if p == first_p { offset % psize } else { 0 };
                            let p_end_excl = if p == last_p {
                                ((offset + (max_len as u64) - 1) % psize) + 1
                            } else {
                                psize
                            };
                            tasks.push(PhysTask {
                                logical_idx: li,
                                raw_name: part_object_name(req.name, p),
                                range: ReadRange::Clamped {
                                    offset: p_start,
                                    max_len: (p_end_excl - p_start) as usize,
                                },
                                allow_404_eof: p > first_p,
                                fallback_unparted_name: if !has_known && first_p == 0 && last_p == 0
                                {
                                    Some(req.name.to_owned())
                                } else {
                                    None
                                },
                                tail_probe: None,
                            });
                        }
                    }
                }
            }
        }

        if tasks.is_empty() {
            return Ok(vec![Vec::new(); reqs.len()]);
        }

        let gap = self.coalesce_gap.load(Ordering::Relaxed);
        let (eff_tasks, mappings) = if gap != usize::MAX {
            coalesce_phys_tasks(tasks, gap)
        } else {
            let m = tasks
                .iter()
                .enumerate()
                .map(|(i, t)| CoalescedMapping {
                    orig_task_idx: i,
                    logical_idx: t.logical_idx,
                    merged_idx: i,
                    rel_offset: 0,
                    len: None,
                    clamped: false,
                })
                .collect();
            (tasks, m)
        };

        // Partition tasks into POST /batch calls capped at MAX_BATCH_RANGES (64) and
        // MAX_BATCH_RESPONSE_BYTES (8 MiB), issuing larger calls concurrently on up to 8 connections.
        let mut chunk_spans: Vec<(usize, usize)> = Vec::new();
        let mut idx = 0usize;
        while idx < eff_tasks.len() {
            let start = idx;
            let mut est_bytes = 0u64;
            while idx < eff_tasks.len() && (idx - start) < MAX_BATCH_RANGES {
                let task_est = match eff_tasks[idx].range {
                    ReadRange::Slice { len, .. } => len as u64,
                    ReadRange::Clamped { max_len, .. } => max_len as u64,
                    ReadRange::All => 0,
                };
                if task_est > MAX_BATCH_RESPONSE_BYTES {
                    if idx == start {
                        idx += 1;
                    }
                    break;
                }
                if idx > start && est_bytes.saturating_add(task_est) > MAX_BATCH_RESPONSE_BYTES {
                    break;
                }
                est_bytes = est_bytes.saturating_add(task_est);
                idx += 1;
            }
            chunk_spans.push((start, idx));
        }

        let n_chunks = chunk_spans.len();
        let mut fetched_bufs: Vec<Vec<u8>> = if n_chunks == 1 {
            let (s, e) = chunk_spans[0];
            let bufs = self.exec_batch_chunk_inner(&eff_tasks[s..e])?;
            self.rounds.fetch_add(1, Ordering::Relaxed);
            bufs
        } else {
            let max_c = self
                .max_concurrency
                .load(Ordering::Relaxed)
                .clamp(1, MAX_CONCURRENT_BATCHES);
            let workers = n_chunks.min(max_c);
            let next_chunk = AtomicUsize::new(0);
            let results: Mutex<Vec<Option<Result<Vec<Vec<u8>>>>>> =
                Mutex::new((0..n_chunks).map(|_| None).collect());

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if ci >= n_chunks {
                            break;
                        }
                        let (s, e) = chunk_spans[ci];
                        let res = self.exec_batch_chunk_inner(&eff_tasks[s..e]);
                        if let Ok(mut guard) = results.lock() {
                            guard[ci] = Some(res);
                        }
                    });
                }
            });

            let mut combined = Vec::with_capacity(eff_tasks.len());
            for slot in results.into_inner().unwrap_or_else(|e| e.into_inner()) {
                combined.extend(slot.expect("batch chunk worker result")?);
            }
            self.rounds
                .fetch_add(n_chunks.div_ceil(workers) as u64, Ordering::Relaxed);
            combined
        };

        let mut logical_counts = vec![0u32; reqs.len()];
        let mut merged_use = vec![0u32; fetched_bufs.len()];
        for map in &mappings {
            logical_counts[map.logical_idx] = logical_counts[map.logical_idx].saturating_add(1);
            merged_use[map.merged_idx] = merged_use[map.merged_idx].saturating_add(1);
        }

        let mut out: Vec<Vec<u8>> = vec![Vec::new(); reqs.len()];
        for map in mappings {
            let buf_len = fetched_bufs[map.merged_idx].len();
            let can_move = logical_counts[map.logical_idx] == 1
                && merged_use[map.merged_idx] == 1
                && map.rel_offset == 0
                && (map.len.is_none() || map.len == Some(buf_len));
            if can_move {
                out[map.logical_idx] = std::mem::take(&mut fetched_bufs[map.merged_idx]);
                continue;
            }
            match map.len {
                None => {
                    out[map.logical_idx].extend_from_slice(&fetched_bufs[map.merged_idx]);
                }
                Some(len) => {
                    if map.clamped {
                        let s = map.rel_offset.min(buf_len);
                        let e = s.saturating_add(len).min(buf_len);
                        out[map.logical_idx].extend_from_slice(&fetched_bufs[map.merged_idx][s..e]);
                    } else {
                        let s = map.rel_offset;
                        let e = s
                            .checked_add(len)
                            .ok_or_else(|| Error::Format("coalesced slice range overflow".into()))?;
                        if e > buf_len {
                            return Err(Error::Format(format!(
                                "coalesced response shorter than requested slice [{s}..{e}) (got {buf_len} bytes)"
                            )));
                        }
                        out[map.logical_idx].extend_from_slice(&fetched_bufs[map.merged_idx][s..e]);
                    }
                }
            }
        }
        Ok(out)
    }

    fn blob_len(&self, name: &str) -> Result<u64> {
        let psize = self.part_size.load(Ordering::Relaxed);
        if psize > 0 && name != "seal.json" && !is_part_filename(name) {
            if let Some(sz) = self.known_size(name) {
                return Ok(sz);
            }
            let mut total = 0u64;
            let mut p = 0u32;
            loop {
                let pname = part_object_name(name, p);
                let res = self.head_object_len(&pname)?;
                self.gets.fetch_add(1, Ordering::Relaxed);
                self.r2_subrequests.fetch_add(1, Ordering::Relaxed);
                self.rounds.fetch_add(1, Ordering::Relaxed);
                match res {
                    Some(l) => {
                        total += l;
                        if l < psize {
                            return Ok(total);
                        }
                        p += 1;
                    }
                    None if p == 0 => {
                        // Fallback check for unparted legacy object.
                        let unp = self.head_object_len(name)?;
                        self.gets.fetch_add(1, Ordering::Relaxed);
                        self.r2_subrequests.fetch_add(1, Ordering::Relaxed);
                        self.rounds.fetch_add(1, Ordering::Relaxed);
                        return Ok(unp.unwrap_or(0));
                    }
                    None => return Ok(total),
                }
            }
        }
        let res = self.head_object_len(name)?;
        self.gets.fetch_add(1, Ordering::Relaxed);
        self.r2_subrequests.fetch_add(1, Ordering::Relaxed);
        self.rounds.fetch_add(1, Ordering::Relaxed);
        Ok(res.unwrap_or(0))
    }

    fn stats(&self) -> BlobStats {
        BlobStats {
            gets: self.gets.load(Ordering::Relaxed),
            rounds: self.rounds.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
        }
    }

    fn prefer_sharded_probe(&self) -> bool {
        true
    }

    fn configure_parts(&self, part_size: u64, object_sizes: &BTreeMap<String, u64>) {
        self.part_size.store(part_size, Ordering::Relaxed);
        if !object_sizes.is_empty() {
            if let Ok(mut map) = self.object_sizes.write() {
                for (k, &v) in object_sizes {
                    map.insert(k.clone(), v);
                }
            }
        }
    }
}

/// Options controlling [`upload_dir_to_http_with_options`].
#[derive(Debug, Clone)]
pub struct HttpUploadOptions {
    /// Optional remote prefix (e.g. `"shard-0001"` when uploading a single shard directory).
    pub prefix: Option<String>,
    /// Fixed part size in bytes for splitting non-parted files on the fly (`0` = upload as-is).
    /// Files already ending in `.pNNNNN` or named `seal.json` are always uploaded as-is.
    pub part_size: u64,
    /// When `true` (default), HEAD each remote part first and skip PUT if remote size matches.
    pub resume: bool,
    /// When `true` (default), verify each uploaded part via HEAD size match after PUT.
    pub verify: bool,
    /// Max parallel upload worker threads (default: 4, keeping bounded RAM <= 4 * 32 MiB).
    pub concurrency: usize,
}

impl Default for HttpUploadOptions {
    fn default() -> Self {
        Self {
            prefix: None,
            part_size: DEFAULT_PART_SIZE,
            resume: true,
            verify: true,
            concurrency: 4,
        }
    }
}

/// Summary returned by [`upload_dir_to_http`] and [`upload_dir_to_http_with_options`].
#[derive(Debug, Clone)]
pub struct HttpUploadStats {
    pub files: usize,
    pub parts_total: usize,
    pub parts_uploaded: usize,
    pub parts_skipped: usize,
    pub bytes: u64,
    pub bytes_uploaded: u64,
    pub secs: f64,
}

fn collect_upload_files(root: &Path, cur: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let fname = entry.file_name();
        if fname.to_string_lossy().starts_with('.') {
            continue;
        }
        if meta.is_dir() {
            collect_upload_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| Error::InvalidInput(format!("strip_prefix failed: {e}")))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel_str);
        }
    }
    Ok(())
}

struct UploadPartTask {
    local_path: std::path::PathBuf,
    file_offset: u64,
    len: u64,
    remote_name: String,
}

/// Upload every file in a local store directory (plain or sealed) to an [`HttpBlob`] endpoint
/// with default options (32 MiB parts, resume via HEAD, verify via HEAD).
pub fn upload_dir_to_http(src_dir: impl AsRef<Path>, http: &HttpBlob) -> Result<HttpUploadStats> {
    upload_dir_to_http_with_options(src_dir, http, &HttpUploadOptions::default())
}

/// Upload every file in `src_dir` to `http` with explicit part, prefix, resume, and verify options.
pub fn upload_dir_to_http_with_options(
    src_dir: impl AsRef<Path>,
    http: &HttpBlob,
    opts: &HttpUploadOptions,
) -> Result<HttpUploadStats> {
    let root = src_dir.as_ref();
    if !root.is_dir() {
        return Err(Error::InvalidInput(format!(
            "upload source directory does not exist: {}",
            root.display()
        )));
    }
    let mut files = Vec::new();
    collect_upload_files(root, root, &mut files)?;
    files.sort();

    let clean_prefix = opts
        .prefix
        .as_deref()
        .map(|p| p.trim_matches('/'))
        .filter(|p| !p.is_empty());

    let mut tasks: Vec<UploadPartTask> = Vec::new();
    let mut total_bytes: u64 = 0;

    for rel in &files {
        let local_path = root.join(rel);
        let file_len = fs::metadata(&local_path)?.len();
        total_bytes += file_len;
        let base_remote = match clean_prefix {
            Some(p) => format!("{p}/{rel}"),
            None => rel.clone(),
        };
        let already_parted = rel == "seal.json" || is_part_filename(rel) || opts.part_size == 0;
        if already_parted {
            tasks.push(UploadPartTask {
                local_path,
                file_offset: 0,
                len: file_len,
                remote_name: base_remote,
            });
        } else if file_len == 0 {
            tasks.push(UploadPartTask {
                local_path,
                file_offset: 0,
                len: 0,
                remote_name: part_object_name(&base_remote, 0),
            });
        } else {
            let nparts = file_len.div_ceil(opts.part_size) as u32;
            for p in 0..nparts {
                let off = (p as u64) * opts.part_size;
                let plen = (file_len - off).min(opts.part_size);
                tasks.push(UploadPartTask {
                    local_path: local_path.clone(),
                    file_offset: off,
                    len: plen,
                    remote_name: part_object_name(&base_remote, p),
                });
            }
        }
    }

    let t0 = Instant::now();
    let parts_uploaded = AtomicUsize::new(0);
    let parts_skipped = AtomicUsize::new(0);
    let bytes_uploaded = AtomicU64::new(0);
    let next = AtomicUsize::new(0);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let workers = tasks.len().clamp(1, opts.concurrency.max(1));

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if first_err.lock().map(|g| g.is_some()).unwrap_or(true) {
                    break;
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= tasks.len() {
                    break;
                }
                let task = &tasks[idx];
                let res = (|| -> Result<()> {
                    if opts.resume {
                        if let Some(remote_len) = http.head_object_len(&task.remote_name)? {
                            if remote_len == task.len {
                                parts_skipped.fetch_add(1, Ordering::Relaxed);
                                return Ok(());
                            }
                        }
                    }
                    let mut buf = vec![0u8; task.len as usize];
                    if task.len > 0 {
                        let mut f = File::open(&task.local_path)?;
                        if task.file_offset > 0 {
                            f.seek(SeekFrom::Start(task.file_offset))?;
                        }
                        f.read_exact(&mut buf)?;
                    }
                    http.put_object(&task.remote_name, &buf)?;
                    if opts.verify {
                        let verified = http.head_object_len(&task.remote_name)?;
                        if verified != Some(task.len) {
                            return Err(Error::Io(io::Error::other(format!(
                                "HEAD verification failed for {}: expected {} bytes, got {:?}",
                                task.remote_name, task.len, verified
                            ))));
                        }
                    }
                    parts_uploaded.fetch_add(1, Ordering::Relaxed);
                    bytes_uploaded.fetch_add(task.len, Ordering::Relaxed);
                    Ok(())
                })();
                if let Err(e) = res {
                    if let Ok(mut g) = first_err.lock() {
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                    break;
                }
            });
        }
    });

    if let Some(e) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(e);
    }

    Ok(HttpUploadStats {
        files: files.len(),
        parts_total: tasks.len(),
        parts_uploaded: parts_uploaded.load(Ordering::Relaxed),
        parts_skipped: parts_skipped.load(Ordering::Relaxed),
        bytes: total_bytes,
        bytes_uploaded: bytes_uploaded.load(Ordering::Relaxed),
        secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicBool;

    fn start_mock_r2(
        token: &'static str,
    ) -> (
        String,
        Arc<AtomicUsize>,
        Arc<AtomicBool>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let batch_posts = Arc::new(AtomicUsize::new(0));
        let bp_bg = Arc::clone(&batch_posts);
        let store: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::new()));

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&store);
                        let bp = Arc::clone(&bp_bg);
                        std::thread::spawn(move || handle_mock_conn(stream, st, bp, token));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{addr}"), batch_posts, stop, handle)
    }

    fn handle_mock_conn(
        stream: TcpStream,
        store: Arc<Mutex<HashMap<String, Vec<u8>>>>,
        batch_posts: Arc<AtomicUsize>,
        token: &str,
    ) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut reader = BufReader::new(stream);
        loop {
            let mut req_line = String::new();
            match reader.read_line(&mut req_line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                break;
            }
            let method = parts[0];
            let path = parts[1];
            let mut auth = String::new();
            let mut range: Option<String> = None;
            let mut content_len: usize = 0;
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
                        "content-length" => content_len = v.trim().parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body).is_err() {
                break;
            }
            let writer = reader.get_mut();
            if auth != format!("Bearer {token}") {
                let _ = writer.write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                let _ = writer.flush();
                continue;
            }
            if path == "/batch" {
                if method != "POST" {
                    let _ = writer.write_all(
                        b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                    );
                    let _ = writer.flush();
                    continue;
                }
                batch_posts.fetch_add(1, Ordering::Relaxed);
                let parsed: std::result::Result<serde_json::Value, _> =
                    serde_json::from_slice(&body);
                let Ok(serde_json::Value::Array(items)) = parsed else {
                    let _ = writer.write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                    );
                    let _ = writer.flush();
                    continue;
                };
                if items.len() > MAX_BATCH_RANGES {
                    let _ = writer.write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 15\r\nConnection: keep-alive\r\n\r\ntoo many ranges",
                    );
                    let _ = writer.flush();
                    continue;
                }
                let guard = store.lock().unwrap();
                let mut concat = Vec::new();
                let mut lengths = Vec::with_capacity(items.len());
                let mut err_resp: Option<(&str, &str, String)> = None;
                for item in &items {
                    let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                        err_resp = Some(("400 Bad Request", "", "bad name".into()));
                        break;
                    };
                    let Some(offset) = item.get("offset").and_then(|v| v.as_u64()) else {
                        err_resp = Some(("400 Bad Request", "", "bad offset".into()));
                        break;
                    };
                    let length = item.get("length").and_then(|v| v.as_u64());
                    let Some(bytes) = guard.get(name) else {
                        err_resp = Some((
                            "404 Not Found",
                            "x-batch-error: not-found\r\n",
                            format!("not found: {name}"),
                        ));
                        break;
                    };
                    let s = offset as usize;
                    let slice: &[u8] = if s >= bytes.len() {
                        &[]
                    } else {
                        let e = match length {
                            Some(l) => s.saturating_add(l as usize).min(bytes.len()),
                            None => bytes.len(),
                        };
                        &bytes[s..e]
                    };
                    if (concat.len() + slice.len()) as u64 > MAX_BATCH_RESPONSE_BYTES {
                        err_resp = Some(("413 Payload Too Large", "", "too large".into()));
                        break;
                    }
                    lengths.push(slice.len().to_string());
                    concat.extend_from_slice(slice);
                }
                drop(guard);
                if let Some((status_line, extra_hdr, msg)) = err_resp {
                    let resp = format!(
                        "HTTP/1.1 {status_line}\r\n{extra_hdr}Content-Length: {}\r\nConnection: keep-alive\r\n\r\n{msg}",
                        msg.len()
                    );
                    let _ = writer.write_all(resp.as_bytes());
                } else {
                    let lens_hdr = lengths.join(",");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nx-batch-lengths: {lens_hdr}\r\nConnection: keep-alive\r\n\r\n",
                        concat.len()
                    );
                    let _ = writer.write_all(resp.as_bytes());
                    let _ = writer.write_all(&concat);
                }
                let _ = writer.flush();
                continue;
            }
            let Some(name) = path.strip_prefix("/o/") else {
                let _ = writer.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                let _ = writer.flush();
                continue;
            };
            match method {
                "PUT" => {
                    store.lock().unwrap().insert(name.to_owned(), body);
                    let _ = writer.write_all(
                        b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                    );
                }
                "HEAD" => {
                    let sz = store.lock().unwrap().get(name).map(|v| v.len());
                    if let Some(len) = sz {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nAccept-Ranges: bytes\r\nConnection: keep-alive\r\n\r\n"
                        );
                        let _ = writer.write_all(resp.as_bytes());
                    } else {
                        let _ = writer.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                        );
                    }
                }
                "GET" => {
                    let data = store.lock().unwrap().get(name).cloned();
                    let Some(bytes) = data else {
                        let _ = writer.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                        );
                        let _ = writer.flush();
                        continue;
                    };
                    if let Some(ref r) = range {
                        let spec = r.strip_prefix("bytes=").unwrap_or("");
                        let (s_str, e_str) = spec.split_once('-').unwrap_or(("0", ""));
                        let s: usize = s_str.parse().unwrap_or(0);
                        let e_req: usize = if e_str.is_empty() {
                            bytes.len().saturating_sub(1)
                        } else {
                            e_str.parse().unwrap_or(bytes.len().saturating_sub(1))
                        };
                        let e = e_req.min(bytes.len().saturating_sub(1));
                        let slice = &bytes[s..=e];
                        let resp = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                            bytes.len(),
                            slice.len()
                        );
                        let _ = writer.write_all(resp.as_bytes());
                        let _ = writer.write_all(slice);
                    } else {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                            bytes.len()
                        );
                        let _ = writer.write_all(resp.as_bytes());
                        let _ = writer.write_all(&bytes);
                    }
                }
                _ => {
                    let _ = writer.write_all(
                        b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                    );
                }
            }
            let _ = writer.flush();
        }
    }

    #[test]
    fn http_blob_url_validation() {
        assert!(HttpBlob::new("http://example.com:8787", "tok").is_err());
        assert!(HttpBlob::new("http://127.0.0.1:8787", "").is_err());
        assert!(HttpBlob::new("http://127.0.0.1:8787", "bad\r\ntok").is_err());
        assert!(HttpBlob::new("ftp://127.0.0.1:8787", "tok").is_err());
        #[cfg(feature = "https")]
        {
            let h = HttpBlob::new("https://r2-reader.example.workers.dev", "secret-tok").unwrap();
            let dbg = format!("{h:?}");
            assert!(!dbg.contains("secret-tok"));
            assert!(dbg.contains("[REDACTED]"));
            assert!(HttpBlob::new("https://user:pass@example.com", "tok").is_err());
            assert!(HttpBlob::new("https://example.com?token=abc", "tok").is_err());
        }
        #[cfg(not(feature = "https"))]
        {
            assert!(HttpBlob::new("https://r2-reader.example.workers.dev", "tok").is_err());
        }
    }

    #[test]
    fn http_blob_put_head_range_parallel_batch_and_auth() {
        let (url, batch_posts, stop, handle) = start_mock_r2("secret-test-token");
        let client = HttpBlob::new(&url, "secret-test-token")
            .unwrap()
            .with_part_size(0);
        let bad = HttpBlob::new(&url, "wrong-token")
            .unwrap()
            .with_part_size(0);

        let dbg = format!("{client:?}");
        assert!(!dbg.contains("secret-test-token"));
        assert!(dbg.contains("[REDACTED]"));

        let data_a: Vec<u8> = (0..10_000usize).map(|i| (i % 251) as u8).collect();
        let data_b = b"hello world from mock r2".to_vec();
        client.put_object("shard-0001/a.bin", &data_a).unwrap();
        client.put_object("b.txt", &data_b).unwrap();

        assert!(bad.read_all("b.txt").is_err());
        assert!(bad.blob_len("b.txt").is_err());
        assert!(bad
            .read_ranges(&[("shard-0001/a.bin".into(), 0, 10), ("b.txt".into(), 0, 5)])
            .is_err());

        assert_eq!(client.blob_len("shard-0001/a.bin").unwrap(), 10_000);
        assert_eq!(client.blob_len("missing.bin").unwrap(), 0);

        let p0 = batch_posts.load(Ordering::Relaxed);
        let b0 = client.stats();
        let out = client
            .read_batch(&[
                ReadReq {
                    name: "shard-0001/a.bin",
                    range: ReadRange::Slice {
                        offset: 100,
                        len: 500,
                    },
                },
                ReadReq {
                    name: "shard-0001/a.bin",
                    range: ReadRange::Clamped {
                        offset: 9_900,
                        max_len: 500,
                    },
                },
                ReadReq {
                    name: "b.txt",
                    range: ReadRange::All,
                },
            ])
            .unwrap();
        let b1 = client.stats();
        let p1 = batch_posts.load(Ordering::Relaxed);
        assert_eq!(out[0], data_a[100..600]);
        assert_eq!(out[1], data_a[9_900..10_000]);
        assert_eq!(out[2], data_b);
        assert_eq!(p1 - p0, 1, "expected 1 POST /batch request");
        assert_eq!(b1.rounds - b0.rounds, 1);
        assert_eq!(b1.gets - b0.gets, 1);
        assert_eq!(b1.bytes - b0.bytes, 500 + 100 + data_b.len() as u64);

        // Missing object in POST /batch returns Error::NotFound.
        assert!(matches!(
            client.read_ranges(&[("does-not-exist.bin".into(), 0, 16)]),
            Err(Error::NotFound(_))
        ));

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn http_blob_parts_cross_part_range_and_upload_resume() {
        let (url, batch_posts, stop, handle) = start_mock_r2("part-secret");
        let tmp = std::env::temp_dir().join(format!("excellentdb-http-part-ut-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("shard-0001")).unwrap();

        let payload: Vec<u8> = (0..10_500usize).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();
        fs::write(tmp.join("shard-0001/docs.bin"), &payload).unwrap();
        fs::write(tmp.join("seal.json"), b"{\"v\":1}").unwrap();

        let client = HttpBlob::new(&url, "part-secret")
            .unwrap()
            .with_part_size(4000);

        // First upload: splits docs.bin into 3 parts (4000, 4000, 2500) + seal.json = 4 parts
        let opts = HttpUploadOptions {
            prefix: None,
            part_size: 4000,
            resume: true,
            verify: true,
            concurrency: 2,
        };
        let u1 = upload_dir_to_http_with_options(&tmp, &client, &opts).unwrap();
        assert_eq!(u1.parts_total, 4);
        assert_eq!(u1.parts_uploaded, 4);
        assert_eq!(u1.parts_skipped, 0);

        // Second upload with resume: skips all 4 parts via HEAD size match!
        let u2 = upload_dir_to_http_with_options(&tmp, &client, &opts).unwrap();
        assert_eq!(u2.parts_total, 4);
        assert_eq!(u2.parts_uploaded, 0);
        assert_eq!(u2.parts_skipped, 4);
        assert_eq!(u2.bytes_uploaded, 0);

        // Configure object sizes as SealedBlob would from seal.json
        let mut sizes = BTreeMap::new();
        sizes.insert("shard-0001/docs.bin".into(), payload.len() as u64);
        client.configure_parts(4000, &sizes);

        // Cross-part range spanning all 3 parts: 1 POST /batch -> 1 round, 1 get!
        let p0 = batch_posts.load(Ordering::Relaxed);
        let b0 = client.stats();
        let res = client
            .read_batch(&[ReadReq {
                name: "shard-0001/docs.bin",
                range: ReadRange::Slice {
                    offset: 3500,
                    len: 5000, // [3500..8500): p00000[3500..4000], p00001[0..4000], p00002[0..500]
                },
            }])
            .unwrap();
        let b1 = client.stats();
        let p1 = batch_posts.load(Ordering::Relaxed);
        assert_eq!(res[0], payload[3500..8500]);
        assert_eq!(p1 - p0, 1);
        assert_eq!(b1.rounds - b0.rounds, 1);
        assert_eq!(b1.gets - b0.gets, 1);
        assert_eq!(b1.bytes - b0.bytes, 5000);

        // ReadRange::All reads all 3 parts in 1 POST /batch -> 1 round, 1 get!
        let b2 = client.stats();
        let full = client.read_all("shard-0001/docs.bin").unwrap();
        let b3 = client.stats();
        assert_eq!(full, payload);
        assert_eq!(b3.rounds - b2.rounds, 1);
        assert_eq!(b3.gets - b2.gets, 1);

        // seal.json is never parted
        assert_eq!(client.read_all("seal.json").unwrap(), b"{\"v\":1}");

        let _ = fs::remove_dir_all(&tmp);
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn http_blob_batch_splits_over_256_and_sealed_batch_is_single_post() {
        let (url, batch_posts, stop, handle) = start_mock_r2("batch-secret");
        let client = HttpBlob::new(&url, "batch-secret")
            .unwrap()
            .with_part_size(0);

        let obj_a: Vec<u8> = (0..16_000usize).map(|i| ((i * 29 + 3) & 0xff) as u8).collect();
        let obj_b: Vec<u8> = (0..12_000usize).map(|i| ((i * 41 + 7) & 0xff) as u8).collect();
        client.put_object("g/slots.bin", &obj_a).unwrap();
        client.put_object("g/post.bin", &obj_b).unwrap();

        // 300 ranges must split into 5 concurrent POST /batch calls (64+64+64+64+44 <= 8 workers),
        // completing in 1 parallel round and 5 gets.
        let mut reqs = Vec::with_capacity(300);
        let mut expected = Vec::with_capacity(300);
        for i in 0..300u64 {
            if i % 2 == 0 {
                let off = (i * 47) % (obj_a.len() as u64 - 64);
                let len = 16 + (i % 48);
                reqs.push(("g/slots.bin".to_owned(), off, len));
                expected.push(obj_a[off as usize..(off + len) as usize].to_vec());
            } else {
                let off = (i * 31) % (obj_b.len() as u64 - 64);
                let len = 12 + (i % 52);
                reqs.push(("g/post.bin".to_owned(), off, len));
                expected.push(obj_b[off as usize..(off + len) as usize].to_vec());
            }
        }
        let expected_bytes: u64 = expected.iter().map(|v| v.len() as u64).sum();

        let p0 = batch_posts.load(Ordering::Relaxed);
        let s0 = client.stats();
        let got = client.read_ranges(&reqs).unwrap();
        let s1 = client.stats();
        let p1 = batch_posts.load(Ordering::Relaxed);

        assert_eq!(got, expected);
        assert_eq!(
            p1 - p0,
            5,
            "300 ranges should split into 5 POST /batch calls at MAX_BATCH_RANGES=64"
        );
        assert_eq!(s1.rounds - s0.rounds, 1, "5 batches fit in 1 parallel wave (<=8 conns)");
        assert_eq!(s1.gets - s0.gets, 5);
        assert_eq!(s1.bytes - s0.bytes, expected_bytes);

        // SealedBlob(HttpBlob): many disjoint plain ranges across multiple sealed blocks
        // must become ONE POST /batch call, 1 round, 1 get, and decrypt identically to singles.
        #[cfg(feature = "seal")]
        {
            use crate::seal::{seal_store_dir, SealOptions, SealedBlob, StoreKey};

            let work = std::env::temp_dir()
                .join(format!("excellentdb-http-sealed-batch-ut-{}", std::process::id()));
            let _ = fs::remove_dir_all(&work);
            let plain_dir = work.join("plain");
            let sealed_dir = work.join("sealed");
            fs::create_dir_all(plain_dir.join("g")).unwrap();
            fs::write(plain_dir.join("g/slots.bin"), &obj_a).unwrap();
            fs::write(plain_dir.join("g/post.bin"), &obj_b).unwrap();

            let key = StoreKey::from_bytes([0x5Au8; 32]);
            let opts = SealOptions {
                block_size: 4096,
                part_size: 0,
                store_id: Some([0x77u8; 16]),
                object_block_sizes: BTreeMap::new(),
            };
            seal_store_dir(&plain_dir, &sealed_dir, &key, &opts).unwrap();

            let (url2, bp2, stop2, handle2) = start_mock_r2("sealed-batch-secret");
            let raw_http = HttpBlob::new(&url2, "sealed-batch-secret")
                .unwrap()
                .with_part_size(0);
            upload_dir_to_http_with_options(
                &sealed_dir,
                &raw_http,
                &HttpUploadOptions {
                    prefix: None,
                    part_size: 0,
                    resume: false,
                    verify: true,
                    concurrency: 2,
                },
            )
            .unwrap();

            let sb = SealedBlob::open(raw_http, key)
                .unwrap()
                .with_coalesce_gap(0);

            let sealed_reqs: Vec<(String, u64, u64)> = vec![
                ("g/slots.bin".into(), 10, 128),
                ("g/slots.bin".into(), 4050, 200),   // crosses block 0 -> 1
                ("g/slots.bin".into(), 12_200, 300), // disjoint block 2 -> 3
                ("g/post.bin".into(), 0, 64),
                ("g/post.bin".into(), 8190, 256),    // disjoint block 1 -> 2
                ("g/post.bin".into(), 11_900, 100),  // partial tail block
            ];

            let singles: Vec<Vec<u8>> = sealed_reqs
                .iter()
                .map(|(n, o, l)| sb.read_range(n, *o, *l as usize).unwrap())
                .collect();

            let bp_before = bp2.load(Ordering::Relaxed);
            let st_before = sb.stats();
            let batch_got = sb.read_ranges(&sealed_reqs).unwrap();
            let st_after = sb.stats();
            let bp_after = bp2.load(Ordering::Relaxed);

            assert_eq!(batch_got, singles);
            assert_eq!(batch_got[0], obj_a[10..138]);
            assert_eq!(batch_got[1], obj_a[4050..4250]);
            assert_eq!(batch_got[2], obj_a[12_200..12_500]);
            assert_eq!(batch_got[3], obj_b[0..64]);
            assert_eq!(batch_got[4], obj_b[8190..8446]);
            assert_eq!(batch_got[5], obj_b[11_900..12_000]);
            assert_eq!(bp_after - bp_before, 1, "sealed batch must be 1 POST /batch");
            assert_eq!(st_after.rounds - st_before.rounds, 1);
            assert_eq!(st_after.gets - st_before.gets, 1);

            let _ = fs::remove_dir_all(&work);
            stop2.store(true, Ordering::Relaxed);
            let _ = handle2.join();
        }

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    struct FaultMockState {
        store: Mutex<HashMap<String, Vec<u8>>>,
        truncate_budget: AtomicUsize,
        fail_single_gets: AtomicBool,
        batch_posts: AtomicUsize,
        single_gets: AtomicUsize,
        max_batch_ranges_seen: AtomicUsize,
        max_batch_bytes_seen: AtomicU64,
    }

    fn start_fault_mock_r2(
        token: &'static str,
        truncate_first_n: usize,
        fail_single_gets: bool,
    ) -> (
        String,
        Arc<FaultMockState>,
        Arc<AtomicBool>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let state = Arc::new(FaultMockState {
            store: Mutex::new(HashMap::new()),
            truncate_budget: AtomicUsize::new(truncate_first_n),
            fail_single_gets: AtomicBool::new(fail_single_gets),
            batch_posts: AtomicUsize::new(0),
            single_gets: AtomicUsize::new(0),
            max_batch_ranges_seen: AtomicUsize::new(0),
            max_batch_bytes_seen: AtomicU64::new(0),
        });
        let st_bg = Arc::clone(&state);

        let handle = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&st_bg);
                        std::thread::spawn(move || handle_fault_mock_conn(stream, st, token));
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });
        (format!("http://{addr}"), state, stop, handle)
    }

    fn handle_fault_mock_conn(stream: TcpStream, state: Arc<FaultMockState>, token: &str) {
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut reader = BufReader::new(stream);
        loop {
            let mut req_line = String::new();
            match reader.read_line(&mut req_line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let parts: Vec<&str> = req_line.split_whitespace().collect();
            if parts.len() < 2 {
                break;
            }
            let (method, path) = (parts[0], parts[1]);
            let mut auth = String::new();
            let mut range: Option<String> = None;
            let mut content_len: usize = 0;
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
                        "content-length" => content_len = v.trim().parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            let mut body = vec![0u8; content_len];
            if content_len > 0 && reader.read_exact(&mut body).is_err() {
                break;
            }
            let writer = reader.get_mut();
            if auth != format!("Bearer {token}") {
                let _ = writer.write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                );
                let _ = writer.flush();
                continue;
            }
            if path == "/batch" && method == "POST" {
                state.batch_posts.fetch_add(1, Ordering::Relaxed);
                let Ok(serde_json::Value::Array(items)) = serde_json::from_slice(&body) else {
                    let _ = writer.write_all(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                    );
                    let _ = writer.flush();
                    continue;
                };
                state
                    .max_batch_ranges_seen
                    .fetch_max(items.len(), Ordering::Relaxed);
                let guard = state.store.lock().unwrap();
                let mut concat = Vec::new();
                let mut lengths = Vec::with_capacity(items.len());
                for item in &items {
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap();
                    let offset = item.get("offset").and_then(|v| v.as_u64()).unwrap() as usize;
                    let length = item.get("length").and_then(|v| v.as_u64());
                    let bytes = guard.get(name).unwrap();
                    let slice = if offset >= bytes.len() {
                        &[][..]
                    } else {
                        let e = match length {
                            Some(l) => offset.saturating_add(l as usize).min(bytes.len()),
                            None => bytes.len(),
                        };
                        &bytes[offset..e]
                    };
                    lengths.push(slice.len().to_string());
                    concat.extend_from_slice(slice);
                }
                drop(guard);
                state
                    .max_batch_bytes_seen
                    .fetch_max(concat.len() as u64, Ordering::Relaxed);

                // Worker cap is 16 MiB.
                if concat.len() > 16 * 1024 * 1024 {
                    let msg = "batch response exceeds 16 MiB limit";
                    let resp = format!(
                        "HTTP/1.1 413 Payload Too Large\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{msg}",
                        msg.len()
                    );
                    let _ = writer.write_all(resp.as_bytes());
                    let _ = writer.flush();
                    continue;
                }

                let should_truncate = state
                    .truncate_budget
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                        if n > 0 {
                            Some(n - 1)
                        } else {
                            None
                        }
                    })
                    .is_ok();

                let lens_hdr = lengths.join(",");
                if should_truncate && concat.len() >= 2 {
                    // Mimic Cloudflare Worker mid-stream truncation: 200 OK with full
                    // x-batch-lengths header, chunked transfer encoding, but only ~half the body!
                    let half = concat.len() / 2;
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\nx-batch-lengths: {lens_hdr}\r\nConnection: keep-alive\r\n\r\n{:x}\r\n",
                        half
                    );
                    let _ = writer.write_all(hdr.as_bytes());
                    let _ = writer.write_all(&concat[..half]);
                    let _ = writer.write_all(b"\r\n0\r\n\r\n");
                } else {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nx-batch-lengths: {lens_hdr}\r\nConnection: keep-alive\r\n\r\n",
                        concat.len()
                    );
                    let _ = writer.write_all(resp.as_bytes());
                    let _ = writer.write_all(&concat);
                }
                let _ = writer.flush();
                continue;
            }
            if let Some(name) = path.strip_prefix("/o/") {
                match method {
                    "PUT" => {
                        state.store.lock().unwrap().insert(name.to_owned(), body);
                        let _ = writer.write_all(
                            b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                        );
                    }
                    "GET" => {
                        state.single_gets.fetch_add(1, Ordering::Relaxed);
                        if state.fail_single_gets.load(Ordering::Relaxed) {
                            let _ = writer.write_all(
                                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: keep-alive\r\n\r\nfail",
                            );
                            let _ = writer.flush();
                            continue;
                        }
                        let data = state.store.lock().unwrap().get(name).cloned();
                        let Some(bytes) = data else {
                            let _ = writer.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                            );
                            let _ = writer.flush();
                            continue;
                        };
                        if let Some(ref r) = range {
                            let spec = r.strip_prefix("bytes=").unwrap_or("");
                            let (s_str, e_str) = spec.split_once('-').unwrap_or(("0", ""));
                            let s: usize = s_str.parse().unwrap_or(0);
                            let e_req: usize = if e_str.is_empty() {
                                bytes.len().saturating_sub(1)
                            } else {
                                e_str.parse().unwrap_or(bytes.len().saturating_sub(1))
                            };
                            let e = e_req.min(bytes.len().saturating_sub(1));
                            let slice = &bytes[s..=e];
                            let resp = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                bytes.len(),
                                slice.len()
                            );
                            let _ = writer.write_all(resp.as_bytes());
                            let _ = writer.write_all(slice);
                        } else {
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                bytes.len()
                            );
                            let _ = writer.write_all(resp.as_bytes());
                            let _ = writer.write_all(&bytes);
                        }
                    }
                    _ => {
                        let _ = writer.write_all(
                            b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                        );
                    }
                }
                let _ = writer.flush();
                continue;
            }
            let _ = writer.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
            );
            let _ = writer.flush();
        }
    }

    #[test]
    fn http_blob_batch_truncates_once_then_retries_and_succeeds() {
        let (url, state, stop, handle) = start_fault_mock_r2("retry-tok", 1, false);
        let client = HttpBlob::new(&url, "retry-tok").unwrap().with_part_size(0);

        let data: Vec<u8> = (0..32_768usize).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        client.put_object("g/post.bin", &data).unwrap();

        let reqs = vec![
            ("g/post.bin".to_owned(), 0, 4096),
            ("g/post.bin".to_owned(), 8192, 6000),
            ("g/post.bin".to_owned(), 20_000, 5000),
        ];
        let got = client.read_ranges(&reqs).unwrap();
        assert_eq!(got[0], data[0..4096]);
        assert_eq!(got[1], data[8192..14_192]);
        assert_eq!(got[2], data[20_000..25_000]);

        assert_eq!(
            state.batch_posts.load(Ordering::Relaxed),
            2,
            "expected 1 truncated POST /batch + 1 successful retry"
        );
        assert_eq!(
            state.single_gets.load(Ordering::Relaxed),
            0,
            "should succeed on retry without single-range fallback"
        );

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn http_blob_batch_always_truncates_falls_back_to_single_range_reads() {
        let (url, state, stop, handle) = start_fault_mock_r2("fallback-tok", usize::MAX, false);
        let client = HttpBlob::new(&url, "fallback-tok")
            .unwrap()
            .with_part_size(0);

        let data: Vec<u8> = (0..32_768usize).map(|i| ((i * 53 + 19) & 0xff) as u8).collect();
        client.put_object("g/post.bin", &data).unwrap();

        let reqs = vec![
            ("g/post.bin".to_owned(), 100, 2048),
            ("g/post.bin".to_owned(), 4096, 3072),
            ("g/post.bin".to_owned(), 12_000, 4096),
            ("g/post.bin".to_owned(), 24_000, 1500),
        ];
        let got = client.read_ranges(&reqs).unwrap();
        assert_eq!(got[0], data[100..2148]);
        assert_eq!(got[1], data[4096..7168]);
        assert_eq!(got[2], data[12_000..16_096]);
        assert_eq!(got[3], data[24_000..25_500]);

        assert_eq!(
            state.batch_posts.load(Ordering::Relaxed),
            1 + MAX_BATCH_RETRIES,
            "expected 1 initial attempt + 3 retries before single-range fallback"
        );
        assert_eq!(
            state.single_gets.load(Ordering::Relaxed),
            reqs.len(),
            "expected one single-range GET /o/ per range on fallback"
        );

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn http_blob_batch_error_never_silent_and_splits_over_8mib() {
        // 1. If POST /batch always truncates AND single-range fallback fails, must return Err!
        let (url_err, st_err, stop_err, h_err) =
            start_fault_mock_r2("err-tok", usize::MAX, true);
        let c_err = HttpBlob::new(&url_err, "err-tok")
            .unwrap()
            .with_part_size(0);
        c_err.put_object("a.bin", &vec![0xABu8; 4096]).unwrap();
        let err = c_err
            .read_ranges(&[("a.bin".into(), 0, 1024), ("a.bin".into(), 1024, 1024)])
            .expect_err("truncated batch + failing single-range fallback must error");
        let msg = err.to_string();
        assert!(
            msg.contains("single-range fallback failed"),
            "unexpected error message: {msg}"
        );
        assert_eq!(st_err.batch_posts.load(Ordering::Relaxed), 1 + MAX_BATCH_RETRIES);
        stop_err.store(true, Ordering::Relaxed);
        let _ = h_err.join();

        // 2. Requesting > 8 MiB across multiple ranges splits into concurrent <= 8 MiB batches.
        let (url_big, st_big, stop_big, h_big) = start_fault_mock_r2("big-tok", 0, false);
        let c_big = HttpBlob::new(&url_big, "big-tok")
            .unwrap()
            .with_part_size(0);
        let big: Vec<u8> = (0..(12 * 1024 * 1024))
            .map(|i| ((i * 17 + 3) & 0xff) as u8)
            .collect();
        c_big.put_object("big.bin", &big).unwrap();

        // 4 ranges of 3 MiB each = 12 MiB total -> must split into 2 batches (6 MiB + 6 MiB <= 8 MiB).
        let chunk_len = 3 * 1024 * 1024u64;
        let reqs: Vec<(String, u64, u64)> = (0..4u64)
            .map(|i| ("big.bin".to_owned(), i * chunk_len, chunk_len))
            .collect();
        let s0 = c_big.stats();
        let got = c_big.read_ranges(&reqs).unwrap();
        let s1 = c_big.stats();
        for i in 0..4usize {
            let lo = i * (chunk_len as usize);
            assert_eq!(got[i], big[lo..lo + (chunk_len as usize)]);
        }
        assert_eq!(st_big.batch_posts.load(Ordering::Relaxed), 2);
        assert!(
            st_big.max_batch_bytes_seen.load(Ordering::Relaxed) <= MAX_BATCH_RESPONSE_BYTES,
            "client sent batch larger than 8 MiB cap"
        );
        assert_eq!(s1.rounds - s0.rounds, 1, "2 split batches run concurrently in 1 round");
        stop_big.store(true, Ordering::Relaxed);
        let _ = h_big.join();
    }

    #[test]
    fn http_blob_coalesce_phys_tasks_and_batch_json_pure() {
        let mk = |li: usize, name: &str, range: ReadRange| PhysTask {
            logical_idx: li,
            raw_name: name.to_owned(),
            range,
            allow_404_eof: false,
            fallback_unparted_name: None,
            tail_probe: None,
        };
        let tasks = vec![
            mk(0, "g/post.bin.p00000", ReadRange::Slice { offset: 100, len: 50 }),
            mk(1, "g/post.bin.p00000", ReadRange::Slice { offset: 120, len: 60 }), // overlaps
            mk(2, "g/post.bin.p00000", ReadRange::Slice { offset: 180, len: 20 }), // adjacent
            mk(3, "g/post.bin.p00000", ReadRange::Slice { offset: 600, len: 40 }), // gap=400
            mk(4, "g/post.bin.p00000", ReadRange::Slice { offset: 5000, len: 30 }), // gap=4360 > 512
            mk(5, "g/slots.bin.p00000", ReadRange::Slice { offset: 100, len: 10 }), // different object
            mk(6, "seal.json", ReadRange::All),
            mk(7, "seal.json", ReadRange::All), // duplicate All -> deduped
            mk(8, "g/ids.bin.p00000", ReadRange::Clamped { offset: 0, max_len: 100 }),
            mk(9, "g/ids.bin.p00000", ReadRange::Clamped { offset: 300, max_len: 200 }), // gap=200 <= 512, EOF at 420
            mk(11, "g/ids.bin.p00000", ReadRange::Slice { offset: 150, len: 50 }), // mixed Slice inside Clamped gap!
            // Multi-part logical_idx=10: part 0 (passthrough) then part 1 (coalesced slice)
            PhysTask {
                logical_idx: 10,
                raw_name: "multi.bin.p00000".to_owned(),
                range: ReadRange::Slice { offset: 0, len: 10 },
                allow_404_eof: true, // forces passthrough
                fallback_unparted_name: None,
                tail_probe: None,
            },
            mk(10, "multi.bin.p00001", ReadRange::Slice { offset: 20, len: 10 }),
        ];
        let (merged, mappings) = coalesce_phys_tasks(tasks, 512);
        // Expected merged: post[100..640], post[5000..5030], slots[100..110], seal.json(All),
        //                  ids[0..500](Clamped covering Slice 150..200), multi.p00001[20..30], multi.p00000[0..10](passthrough)
        assert_eq!(merged.len(), 7);
        let fake: Vec<Vec<u8>> = merged
            .iter()
            .map(|t| match t.range {
                ReadRange::Slice { offset, len } => {
                    if t.raw_name == "multi.bin.p00000" {
                        (0u8..10).collect()
                    } else if t.raw_name == "multi.bin.p00001" {
                        (10u8..20).collect()
                    } else {
                        (offset..offset + len as u64).map(|x| (x & 0xff) as u8).collect()
                    }
                }
                ReadRange::Clamped { offset, max_len } => {
                    // Simulate EOF at 420 for g/ids.bin.p00000
                    let end = (offset + max_len as u64).min(420);
                    (offset..end).map(|x| (x & 0xff) as u8).collect()
                }
                ReadRange::All => b"{\"v\":1}".to_vec(),
            })
            .collect();
        let mut out: Vec<Vec<u8>> = vec![Vec::new(); 12];
        for m in mappings {
            let buf_len = fake[m.merged_idx].len();
            match m.len {
                None => out[m.logical_idx].extend_from_slice(&fake[m.merged_idx]),
                Some(len) if m.clamped => {
                    let s = m.rel_offset.min(buf_len);
                    let e = s.saturating_add(len).min(buf_len);
                    out[m.logical_idx].extend_from_slice(&fake[m.merged_idx][s..e]);
                }
                Some(len) => out[m.logical_idx]
                    .extend_from_slice(&fake[m.merged_idx][m.rel_offset..m.rel_offset + len]),
            }
        }
        assert_eq!(out[0], (100u64..150).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[1], (120u64..180).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[2], (180u64..200).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[3], (600u64..640).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[4], (5000u64..5030).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[5], (100u64..110).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[6], b"{\"v\":1}");
        assert_eq!(out[7], b"{\"v\":1}");
        assert_eq!(out[8], (0u64..100).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[9], (300u64..420).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        assert_eq!(out[11], (150u64..200).map(|x| (x & 0xff) as u8).collect::<Vec<_>>());
        // Strict part ordering: part 0 (0..10) BEFORE part 1 (10..20)!
        assert_eq!(out[10], (0u8..20).collect::<Vec<_>>());

        // encode_batch_json matches serde_json structure identically.
        let post_merged: Vec<PhysTask> = merged
            .into_iter()
            .filter(|t| t.raw_name == "g/post.bin.p00000")
            .collect();
        assert_eq!(post_merged.len(), 2);
        let json_bytes = encode_batch_json(&post_merged, "pfx/").unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        let arr = parsed.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["name"], "pfx/g/post.bin.p00000");
        assert_eq!(arr[0]["offset"], 100);
        assert_eq!(arr[0]["length"], 540);
        assert_eq!(arr[1]["name"], "pfx/g/post.bin.p00000");
        assert_eq!(arr[1]["offset"], 5000);
        assert_eq!(arr[1]["length"], 30);
    }
}

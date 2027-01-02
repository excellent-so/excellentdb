// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::error::{Error, Result};
use crate::format::MANIFEST_FILE;

/// Default fixed object part size for remote object storage (32 MiB; well under Workers' 100 MB body limit).
pub const DEFAULT_PART_SIZE: u64 = 32 * 1024 * 1024;

/// Format the part object name for logical object `name` and 0-based `part_idx`: `<name>.p00000`.
pub fn part_object_name(name: &str, part_idx: u32) -> String {
    format!("{name}.p{part_idx:05}")
}

/// Return `true` if `name` already ends with a `.pNNNNN` fixed-part suffix (5 ASCII digits).
pub fn is_part_filename(name: &str) -> bool {
    let b = name.as_bytes();
    if b.len() < 7 {
        return false;
    }
    let tail = &b[b.len() - 7..];
    tail[0] == b'.' && tail[1] == b'p' && tail[2..].iter().all(|c| c.is_ascii_digit())
}

/// I/O counters recorded by a [`Blob`] backend.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlobStats {
    pub gets: u64,
    pub rounds: u64,
    pub bytes: u64,
}

/// Byte range requested from a named blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadRange {
    /// Read the entire object from offset 0 to EOF.
    All,
    /// Read an exact slice `[offset, offset + len)`; fails if the object is shorter.
    Slice { offset: u64, len: usize },
    /// Read up to `max_len` bytes starting at `offset`, clamping cleanly at EOF
    /// (maps directly to RFC 9110 `Range: bytes=offset-(offset+max_len-1)`).
    Clamped { offset: u64, max_len: usize },
}

/// Single read request within a batched round trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadReq<'a> {
    pub name: &'a str,
    pub range: ReadRange,
}

/// Pluggable object-storage-style read abstraction.
///
/// Each call to [`Blob::read_batch`] models one dependent sequential round trip whose
/// constituent requests can execute in parallel on remote object storage (e.g. R2/S3).
pub trait Blob: Send + Sync {
    /// Execute a batch of independent reads as a single round trip.
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>>;

    /// Read an entire named blob in one round trip.
    fn read_all(&self, name: &str) -> Result<Vec<u8>> {
        let mut res = self.read_batch(&[ReadReq {
            name,
            range: ReadRange::All,
        }])?;
        Ok(res.pop().unwrap_or_default())
    }

    /// Read a byte range from a named blob in one round trip.
    fn read_range(&self, name: &str, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut res = self.read_batch(&[ReadReq {
            name,
            range: ReadRange::Slice { offset, len },
        }])?;
        Ok(res.pop().unwrap_or_default())
    }

    /// Execute a batch of `(name, offset, length)` byte-range reads.
    ///
    /// Delegates to [`Blob::read_batch`] so `HttpBlob` sends one `POST /batch` per
    /// <=256-range chunk and `SealedBlob` translates to sealed block ranges, calls
    /// `read_batch` once on its inner blob, then decrypts.
    fn read_ranges(&self, reqs: &[(String, u64, u64)]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mapped: Vec<ReadReq<'_>> = reqs
            .iter()
            .map(|(name, offset, len)| {
                let len_usize = usize::try_from(*len)
                    .map_err(|_| Error::Format(format!("range length overflow: {len}")))?;
                Ok(ReadReq {
                    name: name.as_str(),
                    range: ReadRange::Slice {
                        offset: *offset,
                        len: len_usize,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.read_batch(&mapped)
    }

    /// Return the total byte length of a named blob, or 0 if absent.
    fn blob_len(&self, name: &str) -> Result<u64>;

    /// Cumulative I/O counters observed by this blob handle.
    fn stats(&self) -> BlobStats {
        BlobStats::default()
    }

    /// Optional zero-I/O hint for whether the store rooted at this blob is sharded
    /// (`Some(true)` = sharded, `Some(false)` = single-segment, `None` = unknown).
    fn sharded_hint(&self) -> Option<bool> {
        None
    }

    /// When `true` and [`Blob::sharded_hint`] is `None`, cold queries attempt Round 1 of the
    /// sharded path directly (falling back to single-segment on `NotFound`) instead of issuing
    /// an extra `HEAD manifest.json` round trip.
    fn prefer_sharded_probe(&self) -> bool {
        false
    }

    /// Inform the backend of a parted object layout (`part_size > 0` means objects other than
    /// `seal.json` are stored as `<name>.p00000`, `<name>.p00001`, ... of up to `part_size`
    /// bytes each, with optional known logical byte lengths in `object_sizes`).
    fn configure_parts(&self, _part_size: u64, _object_sizes: &BTreeMap<String, u64>) {}

    /// Return `true` when `g/ids.bin` is already cached on local disk and range reads on it
    /// incur zero remote I/O (enables lazy header + top-K UUID lookups on cold queries).
    fn is_ids_locally_cached(&self) -> bool {
        false
    }
}

/// Local-filesystem [`Blob`] implementation backed by a directory of segment files.
///
/// Counts range reads (`gets`), dependent sequential round trips (`rounds`), and `bytes`.
/// Never caches file handles or data across calls. Supports both direct files and fixed-size
/// part files (`<name>.p00000`, ...).
pub struct LocalBlob {
    dir: PathBuf,
    gets: AtomicU64,
    rounds: AtomicU64,
    bytes: AtomicU64,
    part_size: AtomicU64,
    object_sizes: RwLock<HashMap<String, u64>>,
}

/// Backwards-compatible alias for [`LocalBlob`].
pub type BlobStore = LocalBlob;

impl LocalBlob {
    pub fn open(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            gets: AtomicU64::new(0),
            rounds: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            part_size: AtomicU64::new(0),
            object_sizes: RwLock::new(HashMap::new()),
        }
    }

    /// Construct a [`LocalBlob`] pre-configured for fixed-size part files (`<name>.p00000`, ...).
    pub fn with_part_size(mut self, part_size: u64) -> Self {
        self.part_size = AtomicU64::new(part_size);
        self
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn known_size(&self, name: &str) -> Option<u64> {
        self.object_sizes
            .read()
            .ok()
            .and_then(|m| m.get(name).copied())
    }

    fn read_physical_file(&self, rel: &str, range: ReadRange) -> Result<Vec<u8>> {
        let mut file = match File::open(self.dir.join(rel)) {
            Ok(f) => f,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(Error::NotFound(format!("blob not found: {rel}")));
            }
            Err(err) => return Err(err.into()),
        };
        let file_len = file.metadata()?.len();
        match range {
            ReadRange::All => {
                let mut b = Vec::with_capacity(file_len as usize);
                file.read_to_end(&mut b)?;
                Ok(b)
            }
            ReadRange::Slice { offset, len } => {
                file.seek(SeekFrom::Start(offset))?;
                let mut b = vec![0u8; len];
                file.read_exact(&mut b)?;
                Ok(b)
            }
            ReadRange::Clamped { offset, max_len } => {
                if max_len == 0 || offset == file_len {
                    Ok(Vec::new())
                } else if offset > file_len {
                    Err(Error::Io(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("clamped range offset {offset} beyond EOF ({file_len}) for {rel}"),
                    )))
                } else {
                    let avail = (file_len - offset).min(max_len as u64) as usize;
                    file.seek(SeekFrom::Start(offset))?;
                    let mut b = vec![0u8; avail];
                    file.read_exact(&mut b)?;
                    Ok(b)
                }
            }
        }
    }

    fn read_parted(&self, name: &str, range: ReadRange, psize: u64) -> Result<(Vec<u8>, u64)> {
        match range {
            ReadRange::All => {
                if let Some(sz) = self.known_size(name) {
                    let nparts = if sz == 0 { 1 } else { sz.div_ceil(psize) as u32 };
                    let mut out = Vec::with_capacity(sz as usize);
                    for p in 0..nparts {
                        let pname = part_object_name(name, p);
                        let chunk = self.read_physical_file(&pname, ReadRange::All)?;
                        out.extend_from_slice(&chunk);
                    }
                    return Ok((out, nparts as u64));
                }
                let mut out = Vec::new();
                let mut p = 0u32;
                let mut gets = 0u64;
                loop {
                    let pname = part_object_name(name, p);
                    match self.read_physical_file(&pname, ReadRange::All) {
                        Ok(chunk) => {
                            gets += 1;
                            let clen = chunk.len() as u64;
                            out.extend_from_slice(&chunk);
                            if clen < psize {
                                break;
                            }
                            p += 1;
                        }
                        Err(Error::NotFound(_)) if p > 0 => break,
                        Err(e) => return Err(e),
                    }
                }
                Ok((out, gets))
            }
            ReadRange::Slice { offset, len } => {
                if len == 0 {
                    return Ok((Vec::new(), 0));
                }
                let first_p = (offset / psize) as u32;
                let last_p = ((offset + (len as u64) - 1) / psize) as u32;
                let mut out = Vec::with_capacity(len);
                let mut gets = 0u64;
                for p in first_p..=last_p {
                    let p_start = if p == first_p { offset % psize } else { 0 };
                    let p_end_excl = if p == last_p {
                        ((offset + (len as u64) - 1) % psize) + 1
                    } else {
                        psize
                    };
                    let pname = part_object_name(name, p);
                    let chunk = self.read_physical_file(
                        &pname,
                        ReadRange::Slice {
                            offset: p_start,
                            len: (p_end_excl - p_start) as usize,
                        },
                    )?;
                    gets += 1;
                    out.extend_from_slice(&chunk);
                }
                Ok((out, gets))
            }
            ReadRange::Clamped { offset, max_len } => {
                if max_len == 0 {
                    return Ok((Vec::new(), 0));
                }
                if let Some(sz) = self.known_size(name) {
                    if offset == sz {
                        return Ok((Vec::new(), 0));
                    }
                    if offset > sz {
                        return Err(Error::Io(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("clamped range offset {offset} beyond EOF ({sz}) for {name}"),
                        )));
                    }
                    let eff_len = (sz - offset).min(max_len as u64) as usize;
                    return self.read_parted(
                        name,
                        ReadRange::Slice {
                            offset,
                            len: eff_len,
                        },
                        psize,
                    );
                }
                let first_p = (offset / psize) as u32;
                let last_p = ((offset + (max_len as u64) - 1) / psize) as u32;
                let mut out = Vec::with_capacity(max_len.min(4 * 1024 * 1024));
                let mut gets = 0u64;
                for p in first_p..=last_p {
                    let p_start = if p == first_p { offset % psize } else { 0 };
                    let p_end_excl = if p == last_p {
                        ((offset + (max_len as u64) - 1) % psize) + 1
                    } else {
                        psize
                    };
                    let pname = part_object_name(name, p);
                    match self.read_physical_file(
                        &pname,
                        ReadRange::Clamped {
                            offset: p_start,
                            max_len: (p_end_excl - p_start) as usize,
                        },
                    ) {
                        Ok(chunk) => {
                            gets += 1;
                            let want = (p_end_excl - p_start) as usize;
                            let got = chunk.len();
                            out.extend_from_slice(&chunk);
                            if got < want {
                                break;
                            }
                        }
                        Err(Error::NotFound(_)) if p > first_p => break,
                        Err(e) => return Err(e),
                    }
                }
                Ok((out, gets))
            }
        }
    }
}

impl Blob for LocalBlob {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let psize = self.part_size.load(Ordering::Relaxed);
        let mut files: HashMap<&str, (File, u64)> = HashMap::new();
        let mut out = Vec::with_capacity(reqs.len());
        let mut total_bytes: u64 = 0;
        let mut total_gets: u64 = 0;

        for req in reqs {
            let use_parts = req.name != "seal.json"
                && !is_part_filename(req.name)
                && (psize > 0
                    || (!self.dir.join(req.name).exists()
                        && self.dir.join(part_object_name(req.name, 0)).exists()));
            if use_parts {
                let eff_psize = if psize > 0 { psize } else { DEFAULT_PART_SIZE };
                let (buf, gets) = self.read_parted(req.name, req.range, eff_psize)?;
                total_bytes += buf.len() as u64;
                total_gets += gets;
                out.push(buf);
                continue;
            }
            let (file, file_len) = match files.entry(req.name) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let f = match File::open(self.dir.join(req.name)) {
                        Ok(f) => f,
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {
                            return Err(Error::NotFound(format!("blob not found: {}", req.name)));
                        }
                        Err(err) => return Err(err.into()),
                    };
                    let len = f.metadata()?.len();
                    e.insert((f, len))
                }
            };
            let buf = match req.range {
                ReadRange::All => {
                    file.seek(SeekFrom::Start(0))?;
                    let mut b = Vec::with_capacity(*file_len as usize);
                    file.read_to_end(&mut b)?;
                    b
                }
                ReadRange::Slice { offset, len } => {
                    file.seek(SeekFrom::Start(offset))?;
                    let mut b = vec![0u8; len];
                    file.read_exact(&mut b)?;
                    b
                }
                ReadRange::Clamped { offset, max_len } => {
                    if max_len == 0 || offset == *file_len {
                        Vec::new()
                    } else if offset > *file_len {
                        return Err(Error::Io(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "clamped range offset {offset} beyond EOF ({}) for {}",
                                *file_len, req.name
                            ),
                        )));
                    } else {
                        let avail = (*file_len - offset).min(max_len as u64) as usize;
                        file.seek(SeekFrom::Start(offset))?;
                        let mut b = vec![0u8; avail];
                        file.read_exact(&mut b)?;
                        b
                    }
                }
            };
            total_bytes += buf.len() as u64;
            total_gets += 1;
            out.push(buf);
        }

        if total_gets > 0 {
            self.gets.fetch_add(total_gets, Ordering::Relaxed);
            self.rounds.fetch_add(1, Ordering::Relaxed);
            self.bytes.fetch_add(total_bytes, Ordering::Relaxed);
        }
        Ok(out)
    }

    fn blob_len(&self, name: &str) -> Result<u64> {
        let psize = self.part_size.load(Ordering::Relaxed);
        if name != "seal.json" && !is_part_filename(name) {
            if let Some(sz) = self.known_size(name) {
                return Ok(sz);
            }
            if psize > 0
                || (!self.dir.join(name).exists()
                    && self.dir.join(part_object_name(name, 0)).exists())
            {
                let eff_psize = if psize > 0 { psize } else { DEFAULT_PART_SIZE };
                let mut total = 0u64;
                let mut p = 0u32;
                loop {
                    let pname = part_object_name(name, p);
                    match fs::metadata(self.dir.join(&pname)) {
                        Ok(m) => {
                            let l = m.len();
                            total += l;
                            if l < eff_psize {
                                break;
                            }
                            p += 1;
                        }
                        Err(e) if e.kind() == io::ErrorKind::NotFound => break,
                        Err(e) => return Err(e.into()),
                    }
                }
                return Ok(total);
            }
        }
        match fs::metadata(self.dir.join(name)) {
            Ok(m) => Ok(m.len()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
            Err(e) => Err(e.into()),
        }
    }

    fn stats(&self) -> BlobStats {
        BlobStats {
            gets: self.gets.load(Ordering::Relaxed),
            rounds: self.rounds.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
        }
    }

    fn sharded_hint(&self) -> Option<bool> {
        Some(
            self.dir.join(MANIFEST_FILE).exists()
                || self.dir.join(part_object_name(MANIFEST_FILE, 0)).exists(),
        )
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

/// Shared [`Arc`]-backed wrapper implementing [`Blob`] so multiple handles (e.g. shards)
/// can share one underlying [`Blob`] backend cleanly.
#[derive(Clone)]
pub struct ArcBlob<B: Blob> {
    inner: Arc<B>,
}

impl<B: Blob> ArcBlob<B> {
    pub fn new(inner: Arc<B>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &Arc<B> {
        &self.inner
    }
}

impl<B: Blob> Blob for ArcBlob<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        self.inner.read_batch(reqs)
    }

    fn is_ids_locally_cached(&self) -> bool {
        self.inner.is_ids_locally_cached()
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

/// Prefixing [`Blob`] adapter that maps `<name>` to `<prefix>/<name>` on an underlying [`Blob`].
///
/// Used by `MultiStore` to expose each shard (`shard-0001/...`) through any root `Blob`
/// (including `LocalBlob`, `SealedBlob`, and `HttpBlob`).
#[derive(Clone)]
pub struct PrefixedBlob<B: Blob> {
    inner: Arc<B>,
    prefix: String,
}

impl<B: Blob> PrefixedBlob<B> {
    pub fn new(inner: Arc<B>, prefix: impl Into<String>) -> Self {
        let p = prefix.into();
        let clean = p.trim_matches('/').to_owned();
        Self {
            inner,
            prefix: clean,
        }
    }

    fn full_name(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{}/{}", self.prefix, name)
        }
    }
}

impl<B: Blob> Blob for PrefixedBlob<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let names: Vec<String> = reqs.iter().map(|r| self.full_name(r.name)).collect();
        let mapped: Vec<ReadReq<'_>> = reqs
            .iter()
            .zip(names.iter())
            .map(|(r, full)| ReadReq {
                name: full.as_str(),
                range: r.range,
            })
            .collect();
        self.inner.read_batch(&mapped)
    }

    fn blob_len(&self, name: &str) -> Result<u64> {
        let full = self.full_name(name);
        self.inner.blob_len(&full)
    }

    fn stats(&self) -> BlobStats {
        self.inner.stats()
    }
}

/// Client-side disk cache wrapper for immutable store root/routing objects (`seal.json`,
/// `manifest.json`, `routing.bin`, `trigrams.bin`).
///
/// When placed underneath [`SealedBlob`], only ciphertext bytes are cached on disk (zero
/// plaintext touches the cache directory), and Round 1 of subsequent cold queries hits the
/// local cache with 0 remote HTTP GETs, 0 remote rounds, and 0 remote bytes.
pub struct RoutingCacheBlob<B: Blob> {
    inner: B,
    cache_dir: PathBuf,
}

impl<B: Blob> RoutingCacheBlob<B> {
    pub fn new(inner: B, cache_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = cache_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            inner,
            cache_dir: dir,
        })
    }

    pub fn inner(&self) -> &B {
        &self.inner
    }

    fn is_cacheable(name: &str, range: ReadRange) -> bool {
        matches!(range, ReadRange::All)
            && matches!(
                name,
                "seal.json" | "manifest.json" | "routing.bin" | "trigrams.bin"
            )
    }

    fn cache_path(&self, name: &str) -> PathBuf {
        self.cache_dir.join(name)
    }
}

impl<B: Blob> Blob for RoutingCacheBlob<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<Option<Vec<u8>>> = vec![None; reqs.len()];
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_reqs: Vec<ReadReq<'_>> = Vec::new();

        for (i, req) in reqs.iter().enumerate() {
            if Self::is_cacheable(req.name, req.range) {
                if let Ok(bytes) = fs::read(self.cache_path(req.name)) {
                    out[i] = Some(bytes);
                    continue;
                }
            }
            miss_indices.push(i);
            miss_reqs.push(*req);
        }

        if !miss_reqs.is_empty() {
            let fetched = self.inner.read_batch(&miss_reqs)?;
            for ((idx, req), buf) in miss_indices
                .into_iter()
                .zip(miss_reqs.into_iter())
                .zip(fetched.into_iter())
            {
                if Self::is_cacheable(req.name, req.range) {
                    let target = self.cache_path(req.name);
                    let tmp = self.cache_dir.join(format!(
                        ".{}.{}.tmp",
                        req.name,
                        std::process::id()
                    ));
                    if fs::write(&tmp, &buf).is_ok() {
                        let _ = fs::rename(&tmp, &target);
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
}

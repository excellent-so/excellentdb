// SPDX-License-Identifier: Apache-2.0

//! Client-side per-block AEAD-encrypted [`Blob`] wrapper (`TSB1` format).
//!
//! Each stored object is partitioned into fixed-size plaintext blocks (default 64 KiB)
//! and each block is sealed independently with XChaCha20-Poly1305:
//!
//! ```text
//! "TSB1" (4B) | version=1 (1B) | key_id (8B) | nonce (24B) | ciphertext (P_i B) | tag (16B)
//! ```
//!
//! - **Keys** are derived via HKDF-SHA256 from a caller-supplied 32-byte store key and a
//!   random 16-byte public `store_id` recorded in `seal.json` (the key itself is never stored
//!   in the store and stays on the client device).
//! - **Per-block nonces** (24 bytes) are derived deterministically via SHA-256 from
//!   `store_id || object_name || block_index`, so range reads require zero extra per-object
//!   metadata while ensuring nonces are never reused across stores, objects, or blocks.
//! - **AAD** binds `header (37B) || object_name || block_index (u64 LE)` so blocks cannot be
//!   tampered with, reordered, moved across objects, or replayed under another key.
//! - **Range reads** on logical plaintext map directly to the covering ciphertext block range,
//!   deduplicating and coalescing overlapping or adjacent block spans within a batch into single
//!   HTTP/object-store range GETs.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use chacha20poly1305::aead::{Aead, AeadInPlace, KeyInit, Payload};
use chacha20poly1305::{Tag, XChaCha20Poly1305, XNonce};
use hkdf::Hkdf;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::blob::{part_object_name, Blob, BlobStats, ReadRange, ReadReq, DEFAULT_PART_SIZE};
use crate::error::{Error, Result};
use crate::format::MANIFEST_FILE;

/// Magic bytes prefixing every sealed block.
pub const SEAL_MAGIC: &[u8; 4] = b"TSB1";
/// Current `TSB1` block format version.
pub const SEAL_VERSION: u8 = 1;
/// Length of the caller-supplied root store key in bytes.
pub const SEAL_KEY_LEN: usize = 32;
/// Length of the public random store identifier in bytes.
pub const SEAL_STORE_ID_LEN: usize = 16;
/// Length of the HKDF-derived key identifier stored in each block header.
pub const SEAL_KEY_ID_LEN: usize = 8;
/// Length of the XChaCha20-Poly1305 nonce in bytes.
pub const SEAL_NONCE_LEN: usize = 24;
/// Length of the Poly1305 authentication tag in bytes.
pub const SEAL_TAG_LEN: usize = 16;
/// Fixed header size per block: `"TSB1"(4) + version(1) + key_id(8) + nonce(24) = 37`.
pub const SEAL_HEADER_LEN: usize = 4 + 1 + SEAL_KEY_ID_LEN + SEAL_NONCE_LEN;
/// Total per-block ciphertext overhead: header (37) + tag (16) = 53 bytes.
pub const SEAL_BLOCK_OVERHEAD: usize = SEAL_HEADER_LEN + SEAL_TAG_LEN;
/// Public store-level metadata object describing the sealed store (no secrets).
pub const SEAL_META_FILE: &str = "seal.json";
/// Default plaintext block size: 64 KiB (`docs.bin`, `vectors.bin`, `meta.bin`, etc.).
pub const DEFAULT_SEAL_BLOCK_SIZE: usize = 64 * 1024;
/// Default plaintext block size for small random-access index objects (`dict.bin`, `postings.bin`).
pub const DEFAULT_INDEX_SEAL_BLOCK_SIZE: usize = 16 * 1024;
/// Default plaintext block size for `g/slots.bin` (1 KiB so a 176B slot probe avoids 23x over-read).
pub const DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE: usize = 1024;
/// Default plaintext block size for `g/post.bin` (4 KiB to minimize cold prefix over-read).
pub const DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE: usize = 4 * 1024;
/// Default plaintext block size for `g/ids.bin` (1 KiB so cold queries decrypt only the header
/// + top-K UUID blocks instead of the entire ID table — 18.3 MiB at 1.14M traces).
pub const DEFAULT_GLOBAL_IDS_SEAL_BLOCK_SIZE: usize = 1024;
/// Default plaintext block size for `g/fwd.bin` (1 KiB = 16 docs of 64-byte forward bitmaps).
pub const DEFAULT_GLOBAL_FWD_SEAL_BLOCK_SIZE: usize = 1024;
/// Default skipped-gap coalescing window for [`SealedBlob::read_batch`] (128 KiB).
pub const DEFAULT_COALESCE_GAP_BYTES: usize = 128 * 1024;
/// Minimum supported plaintext block size (1 KiB; supports compact sealed global slot probes).
pub const MIN_SEAL_BLOCK_SIZE: usize = 1024;
/// Maximum supported plaintext block size (4 MiB).
pub const MAX_SEAL_BLOCK_SIZE: usize = 4 * 1024 * 1024;

/// 32-byte client-side root key for sealing and reading a sealed store.
///
/// The key is never persisted inside the store and is redacted in [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct StoreKey([u8; SEAL_KEY_LEN]);

impl StoreKey {
    pub fn from_bytes(bytes: [u8; SEAL_KEY_LEN]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; SEAL_KEY_LEN] {
        &self.0
    }

    /// Parse a key from either 32 raw bytes or 64 ASCII hex characters (whitespace trimmed).
    pub fn from_slice_or_hex(raw: &[u8]) -> Result<Self> {
        if raw.len() == SEAL_KEY_LEN {
            let mut out = [0u8; SEAL_KEY_LEN];
            out.copy_from_slice(raw);
            return Ok(Self(out));
        }
        if let Ok(s) = std::str::from_utf8(raw) {
            let trimmed = s.trim();
            if trimmed.len() == SEAL_KEY_LEN * 2 {
                let decoded = hex_decode(trimmed)?;
                if decoded.len() == SEAL_KEY_LEN {
                    let mut out = [0u8; SEAL_KEY_LEN];
                    out.copy_from_slice(&decoded);
                    return Ok(Self(out));
                }
            }
        }
        Err(Error::InvalidInput(format!(
            "store key must be exactly {} raw bytes or {} hex characters (got {} bytes)",
            SEAL_KEY_LEN,
            SEAL_KEY_LEN * 2,
            raw.len()
        )))
    }

    /// Read a 32-byte key (raw or 64-char hex) from a local key file on disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path.as_ref())?;
        Self::from_slice_or_hex(&bytes)
    }

    /// Generate a fresh random 32-byte key from the operating system's random source.
    pub fn generate() -> Result<Self> {
        let mut buf = [0u8; SEAL_KEY_LEN];
        fill_random_bytes(&mut buf)?;
        Ok(Self(buf))
    }

    /// Write this key as 64 lowercase hex characters (+ newline) to `path` (0600 on Unix).
    pub fn write_hex_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut s = hex_encode(&self.0);
        s.push('\n');
        fs::write(p, s.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }
}

impl fmt::Debug for StoreKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoreKey([REDACTED])")
    }
}

impl Drop for StoreKey {
    fn drop(&mut self) {
        for b in &mut self.0 {
            // Best-effort volatile scrub on drop.
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Public store-level metadata written to `seal.json` at the root of a sealed store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealMeta {
    pub version: u8,
    pub store_id: [u8; SEAL_STORE_ID_LEN],
    pub key_id: [u8; SEAL_KEY_ID_LEN],
    pub block_size: usize,
    pub sharded: bool,
    /// Fixed part size in bytes for `<name>.p00000` remote objects (`0` = unparted single files).
    pub part_size: u64,
    /// Optional per-object block-size overrides keyed by exact name or basename (e.g. `"dict.bin"`).
    pub object_block_sizes: BTreeMap<String, usize>,
    /// Optional map of logical object name -> total sealed ciphertext byte length.
    pub object_sizes: BTreeMap<String, u64>,
}

impl SealMeta {
    /// Return the plaintext block size used to seal `object_name`.
    pub fn block_size_for(&self, object_name: &str) -> usize {
        if let Some(&bs) = self.object_block_sizes.get(object_name) {
            return bs;
        }
        if object_name.starts_with("g/slots.") && object_name.ends_with(".bin") {
            if let Some(&bs) = self.object_block_sizes.get("g/slots.bin") {
                return bs;
            }
        }
        if let Some(base) = object_name.rsplit('/').next() {
            if let Some(&bs) = self.object_block_sizes.get(base) {
                return bs;
            }
        }
        self.block_size
    }

    pub fn to_json_pretty(&self) -> Result<String> {
        let mut obj = serde_json::Map::new();
        obj.insert("v".into(), serde_json::json!(self.version));
        obj.insert("store_id".into(), serde_json::json!(hex_encode(&self.store_id)));
        obj.insert("key_id".into(), serde_json::json!(hex_encode(&self.key_id)));
        obj.insert("block_size".into(), serde_json::json!(self.block_size));
        obj.insert("sharded".into(), serde_json::json!(self.sharded));
        if self.part_size > 0 {
            obj.insert("part_size".into(), serde_json::json!(self.part_size));
        }
        if !self.object_block_sizes.is_empty() {
            obj.insert(
                "object_block_sizes".into(),
                serde_json::json!(self.object_block_sizes),
            );
        }
        if !self.object_sizes.is_empty() {
            obj.insert("object_sizes".into(), serde_json::json!(self.object_sizes));
        }
        Ok(serde_json::to_string_pretty(&serde_json::Value::Object(obj))?)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes)?;
        let version = v
            .get("v")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::Format("seal.json missing `v`".into()))?
            as u8;
        if version != SEAL_VERSION {
            return Err(Error::Format(format!(
                "unsupported seal.json version {version} (expected {SEAL_VERSION})"
            )));
        }
        let store_id_hex = v
            .get("store_id")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Error::Format("seal.json missing `store_id`".into()))?;
        let store_id_vec = hex_decode(store_id_hex)?;
        if store_id_vec.len() != SEAL_STORE_ID_LEN {
            return Err(Error::Format("seal.json `store_id` must be 16 bytes".into()));
        }
        let mut store_id = [0u8; SEAL_STORE_ID_LEN];
        store_id.copy_from_slice(&store_id_vec);

        let key_id_hex = v
            .get("key_id")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Error::Format("seal.json missing `key_id`".into()))?;
        let key_id_vec = hex_decode(key_id_hex)?;
        if key_id_vec.len() != SEAL_KEY_ID_LEN {
            return Err(Error::Format("seal.json `key_id` must be 8 bytes".into()));
        }
        let mut key_id = [0u8; SEAL_KEY_ID_LEN];
        key_id.copy_from_slice(&key_id_vec);

        let block_size = v
            .get("block_size")
            .and_then(|x| x.as_u64())
            .ok_or_else(|| Error::Format("seal.json missing `block_size`".into()))?
            as usize;
        validate_block_size(block_size)?;

        let sharded = v.get("sharded").and_then(|x| x.as_bool()).unwrap_or(false);
        let part_size = v.get("part_size").and_then(|x| x.as_u64()).unwrap_or(0);

        let mut object_block_sizes = BTreeMap::new();
        if let Some(map) = v.get("object_block_sizes").and_then(|x| x.as_object()) {
            for (k, val) in map {
                let bs = val.as_u64().ok_or_else(|| {
                    Error::Format(format!("invalid object_block_sizes entry for {k}"))
                })? as usize;
                validate_block_size(bs)?;
                object_block_sizes.insert(k.clone(), bs);
            }
        }

        let mut object_sizes = BTreeMap::new();
        if let Some(map) = v.get("object_sizes").and_then(|x| x.as_object()) {
            for (k, val) in map {
                let sz = val.as_u64().ok_or_else(|| {
                    Error::Format(format!("invalid object_sizes entry for {k}"))
                })?;
                object_sizes.insert(k.clone(), sz);
            }
        }

        Ok(Self {
            version,
            store_id,
            key_id,
            block_size,
            sharded,
            part_size,
            object_block_sizes,
            object_sizes,
        })
    }
}

/// Options controlling [`seal_store_dir`], [`seal_shard_dir`], and [`seal_root_dir`].
#[derive(Debug, Clone)]
pub struct SealOptions {
    /// Default plaintext block size in bytes (default: 64 KiB).
    pub block_size: usize,
    /// Fixed part size in bytes for `<name>.p00000` files (default: 32 MiB; `0` = single files).
    pub part_size: u64,
    /// Optional deterministic `store_id` (random 16 bytes when `None`).
    pub store_id: Option<[u8; SEAL_STORE_ID_LEN]>,
    /// Optional per-object block-size overrides (e.g. `"dict.bin" -> 256 KiB`).
    pub object_block_sizes: BTreeMap<String, usize>,
}

impl Default for SealOptions {
    fn default() -> Self {
        let mut object_block_sizes = BTreeMap::new();
        object_block_sizes.insert("dict.bin".to_owned(), DEFAULT_INDEX_SEAL_BLOCK_SIZE);
        object_block_sizes.insert("postings.bin".to_owned(), DEFAULT_INDEX_SEAL_BLOCK_SIZE);
        object_block_sizes.insert(
            "g/slots.bin".to_owned(),
            DEFAULT_GLOBAL_SLOTS_SEAL_BLOCK_SIZE,
        );
        object_block_sizes.insert(
            "g/post.bin".to_owned(),
            DEFAULT_GLOBAL_POST_SEAL_BLOCK_SIZE,
        );
        object_block_sizes.insert(
            "g/ids.bin".to_owned(),
            DEFAULT_GLOBAL_IDS_SEAL_BLOCK_SIZE,
        );
        object_block_sizes.insert(
            "g/fwd.bin".to_owned(),
            DEFAULT_GLOBAL_FWD_SEAL_BLOCK_SIZE,
        );
        Self {
            block_size: DEFAULT_SEAL_BLOCK_SIZE,
            part_size: DEFAULT_PART_SIZE,
            store_id: None,
            object_block_sizes,
        }
    }
}

/// Summary returned by [`seal_store_dir`], [`seal_shard_dir`], and [`seal_root_dir`].
#[derive(Debug, Clone)]
pub struct SealStoreStats {
    pub files: usize,
    pub parts: u64,
    pub blocks: u64,
    pub block_size: usize,
    pub part_size: u64,
    pub plain_bytes: u64,
    pub sealed_bytes: u64,
    pub seal_meta_bytes: u64,
    pub store_id_hex: String,
    pub key_id_hex: String,
    pub sharded: bool,
    pub object_sizes: BTreeMap<String, u64>,
}

impl SealStoreStats {
    pub fn overhead_bytes(&self) -> u64 {
        self.sealed_bytes.saturating_sub(self.plain_bytes)
    }

    pub fn overhead_pct(&self) -> f64 {
        if self.plain_bytes == 0 {
            0.0
        } else {
            (self.overhead_bytes() as f64 / self.plain_bytes as f64) * 100.0
        }
    }
}

struct DerivedKeys {
    enc_key: [u8; 32],
    key_id: [u8; SEAL_KEY_ID_LEN],
}

impl Drop for DerivedKeys {
    fn drop(&mut self) {
        for b in &mut self.enc_key {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

fn derive_keys(store_key: &StoreKey, store_id: &[u8; SEAL_STORE_ID_LEN]) -> Result<DerivedKeys> {
    let hk = Hkdf::<Sha256>::new(Some(store_id), store_key.as_bytes());
    let mut enc_key = [0u8; 32];
    hk.expand(b"tsb1/enc", &mut enc_key)
        .map_err(|_| Error::Codec("hkdf expand tsb1/enc failed".into()))?;
    let mut key_id = [0u8; SEAL_KEY_ID_LEN];
    hk.expand(b"tsb1/key-id", &mut key_id)
        .map_err(|_| Error::Codec("hkdf expand tsb1/key-id failed".into()))?;
    Ok(DerivedKeys { enc_key, key_id })
}

fn nonce_prefix_hasher(store_id: &[u8; SEAL_STORE_ID_LEN], object_name: &str) -> Sha256 {
    let mut h = Sha256::new();
    h.update(b"tsb1/nonce\0");
    h.update(store_id);
    h.update((object_name.len() as u32).to_le_bytes());
    h.update(object_name.as_bytes());
    h
}

#[inline]
fn derive_block_nonce_from_prefix(prefix: &Sha256, block_index: u64) -> [u8; SEAL_NONCE_LEN] {
    let mut h = prefix.clone();
    h.update(block_index.to_le_bytes());
    let digest = h.finalize();
    let mut nonce = [0u8; SEAL_NONCE_LEN];
    nonce.copy_from_slice(&digest[..SEAL_NONCE_LEN]);
    nonce
}

/// Deterministic 24-byte XChaCha20 nonce from `(store_id, object_name, block_index)`.
pub fn derive_block_nonce(
    store_id: &[u8; SEAL_STORE_ID_LEN],
    object_name: &str,
    block_index: u64,
) -> [u8; SEAL_NONCE_LEN] {
    let prefix = nonce_prefix_hasher(store_id, object_name);
    derive_block_nonce_from_prefix(&prefix, block_index)
}

fn build_aad(header: &[u8; SEAL_HEADER_LEN], object_name: &str, block_index: u64) -> Vec<u8> {
    let mut aad = Vec::with_capacity(SEAL_HEADER_LEN + object_name.len() + 8);
    aad.extend_from_slice(header);
    aad.extend_from_slice(object_name.as_bytes());
    aad.extend_from_slice(&block_index.to_le_bytes());
    aad
}

fn validate_block_size(block_size: usize) -> Result<()> {
    if !(MIN_SEAL_BLOCK_SIZE..=MAX_SEAL_BLOCK_SIZE).contains(&block_size) {
        return Err(Error::InvalidInput(format!(
            "seal block_size {block_size} out of range [{MIN_SEAL_BLOCK_SIZE}..={MAX_SEAL_BLOCK_SIZE}]"
        )));
    }
    Ok(())
}

/// Seal one plaintext block into `out`, appending `37 + plaintext.len() + 16` bytes.
fn seal_one_block(
    cipher: &XChaCha20Poly1305,
    key_id: &[u8; SEAL_KEY_ID_LEN],
    store_id: &[u8; SEAL_STORE_ID_LEN],
    object_name: &str,
    block_index: u64,
    plaintext: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let nonce = derive_block_nonce(store_id, object_name, block_index);
    let mut header = [0u8; SEAL_HEADER_LEN];
    header[0..4].copy_from_slice(SEAL_MAGIC);
    header[4] = SEAL_VERSION;
    header[5..13].copy_from_slice(key_id);
    header[13..37].copy_from_slice(&nonce);

    let aad = build_aad(&header, object_name, block_index);
    let ct_and_tag = cipher
        .encrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|_| Error::Codec(format!("AEAD seal failed for {object_name}#{block_index}")))?;

    out.extend_from_slice(&header);
    out.extend_from_slice(&ct_and_tag);
    Ok(())
}

/// Unseal and authenticate one sealed block directly into `dst`, using stack AAD and a
/// pre-hashed nonce prefix to eliminate per-block heap allocations.
fn unseal_one_block_into(
    cipher: &XChaCha20Poly1305,
    expected_key_id: &[u8; SEAL_KEY_ID_LEN],
    nonce_prefix: &Sha256,
    object_name: &str,
    block_index: u64,
    sealed_block: &[u8],
    dst: &mut [u8],
) -> Result<usize> {
    if sealed_block.len() < SEAL_BLOCK_OVERHEAD {
        return Err(Error::Format(format!(
            "truncated sealed block for {object_name}#{block_index}: {} bytes",
            sealed_block.len()
        )));
    }
    if &sealed_block[0..4] != SEAL_MAGIC {
        return Err(Error::Format(format!(
            "bad sealed block magic for {object_name}#{block_index}"
        )));
    }
    if sealed_block[4] != SEAL_VERSION {
        return Err(Error::Format(format!(
            "unsupported sealed block version {} for {object_name}#{block_index}",
            sealed_block[4]
        )));
    }
    if &sealed_block[5..13] != expected_key_id {
        return Err(Error::Codec(format!(
            "key id mismatch for {object_name}#{block_index} (wrong store key?)"
        )));
    }
    let expected_nonce = derive_block_nonce_from_prefix(nonce_prefix, block_index);
    if &sealed_block[13..37] != &expected_nonce {
        return Err(Error::Codec(format!(
            "nonce mismatch for {object_name}#{block_index} (moved or tampered block)"
        )));
    }
    let pt_len = sealed_block.len() - SEAL_BLOCK_OVERHEAD;
    if dst.len() != pt_len {
        return Err(Error::Format(format!(
            "destination length mismatch for {object_name}#{block_index}: {} != {pt_len}",
            dst.len()
        )));
    }
    let header = &sealed_block[0..SEAL_HEADER_LEN];
    let ct_end = SEAL_HEADER_LEN + pt_len;
    dst.copy_from_slice(&sealed_block[SEAL_HEADER_LEN..ct_end]);
    let tag = Tag::from_slice(&sealed_block[ct_end..]);

    const STACK_AAD_CAP: usize = 160;
    let aad_len = SEAL_HEADER_LEN + object_name.len() + 8;
    let dec_res = if aad_len <= STACK_AAD_CAP {
        let mut aad_buf = [0u8; STACK_AAD_CAP];
        aad_buf[0..SEAL_HEADER_LEN].copy_from_slice(header);
        aad_buf[SEAL_HEADER_LEN..SEAL_HEADER_LEN + object_name.len()]
            .copy_from_slice(object_name.as_bytes());
        aad_buf[SEAL_HEADER_LEN + object_name.len()..aad_len]
            .copy_from_slice(&block_index.to_le_bytes());
        cipher.decrypt_in_place_detached(
            XNonce::from_slice(&expected_nonce),
            &aad_buf[..aad_len],
            dst,
            tag,
        )
    } else {
        let mut hdr_arr = [0u8; SEAL_HEADER_LEN];
        hdr_arr.copy_from_slice(header);
        let aad = build_aad(&hdr_arr, object_name, block_index);
        cipher.decrypt_in_place_detached(
            XNonce::from_slice(&expected_nonce),
            &aad,
            dst,
            tag,
        )
    };
    dec_res.map_err(|_| {
        Error::Codec(format!(
            "AEAD authentication failed for {object_name}#{block_index} (tampered, moved, or wrong key)"
        ))
    })?;
    Ok(pt_len)
}

/// Unseal a contiguous run of sealed blocks into one contiguous plaintext buffer, with
/// zero per-block allocations and intra-run Rayon parallelism for runs >= 128 KiB.
#[allow(clippy::too_many_arguments)]
fn unseal_block_run_with_prefix(
    cipher: &XChaCha20Poly1305,
    expected_key_id: &[u8; SEAL_KEY_ID_LEN],
    nonce_prefix: &Sha256,
    object_name: &str,
    bsize: usize,
    start_blk: u64,
    expected_max_blks: Option<usize>,
    buf: &[u8],
) -> Result<Vec<u8>> {
    if buf.len() < SEAL_BLOCK_OVERHEAD {
        return Err(Error::Format(match expected_max_blks {
            Some(max_b) => {
                let end_blk = start_blk + (max_b.saturating_sub(1) as u64);
                format!(
                    "truncated sealed block run {object_name}[{start_blk}..={end_blk}]: {} bytes",
                    buf.len()
                )
            }
            None => format!("truncated sealed object {object_name}: {} bytes", buf.len()),
        }));
    }
    let stride = bsize + SEAL_BLOCK_OVERHEAD;
    let full_blks = buf.len() / stride;
    let rem = buf.len() % stride;
    if rem > 0 && rem < SEAL_BLOCK_OVERHEAD {
        let bi = start_blk + (full_blks as u64);
        return Err(Error::Format(format!(
            "truncated sealed block for {object_name}#{bi}: {rem} bytes"
        )));
    }
    let num_blks = full_blks + usize::from(rem > 0);
    if let Some(max_b) = expected_max_blks {
        if num_blks > max_b {
            let end_blk = start_blk + (max_b.saturating_sub(1) as u64);
            return Err(Error::Format(format!(
                "unexpected extra blocks returned for {object_name}[{start_blk}..={end_blk}]"
            )));
        }
    }
    let last_pt_len = if rem > 0 { rem - SEAL_BLOCK_OVERHEAD } else { bsize };
    let total_plain_len = if rem > 0 {
        full_blks * bsize + last_pt_len
    } else {
        full_blks * bsize
    };
    if total_plain_len == 0 {
        unseal_one_block_into(
            cipher,
            expected_key_id,
            nonce_prefix,
            object_name,
            start_blk,
            buf,
            &mut [],
        )?;
        return Ok(Vec::new());
    }

    let mut plain = vec![0u8; total_plain_len];
    #[cfg(feature = "parallel")]
    {
        const PARALLEL_RUN_MIN_CT_BYTES: usize = 128 * 1024;
        let blocks_per_task = (64 * 1024 / bsize).max(1);
        if buf.len() >= PARALLEL_RUN_MIN_CT_BYTES
            && num_blks >= 2 * blocks_per_task
            && (rem == 0 || last_pt_len > 0)
        {
            let ct_chunk_len = blocks_per_task * stride;
            let pt_chunk_len = blocks_per_task * bsize;
            buf.par_chunks(ct_chunk_len)
                .zip(plain.par_chunks_mut(pt_chunk_len))
                .enumerate()
                .try_for_each(|(ti, (ct_grp, pt_grp))| -> Result<()> {
                    let base_bi = start_blk + (ti * blocks_per_task) as u64;
                    let mut pt_off = 0usize;
                    for (local_i, ct_blk) in ct_grp.chunks(stride).enumerate() {
                        let pt_len = ct_blk.len() - SEAL_BLOCK_OVERHEAD;
                        unseal_one_block_into(
                            cipher,
                            expected_key_id,
                            nonce_prefix,
                            object_name,
                            base_bi + (local_i as u64),
                            ct_blk,
                            &mut pt_grp[pt_off..pt_off + pt_len],
                        )?;
                        pt_off += pt_len;
                    }
                    Ok(())
                })?;
            return Ok(plain);
        }
    }

    let mut pt_off = 0usize;
    for (local_i, ct_blk) in buf.chunks(stride).enumerate() {
        let pt_len = ct_blk.len() - SEAL_BLOCK_OVERHEAD;
        unseal_one_block_into(
            cipher,
            expected_key_id,
            nonce_prefix,
            object_name,
            start_blk + (local_i as u64),
            ct_blk,
            &mut plain[pt_off..pt_off + pt_len],
        )?;
        pt_off += pt_len;
    }
    Ok(plain)
}

#[allow(clippy::too_many_arguments)]
fn unseal_block_run(
    cipher: &XChaCha20Poly1305,
    expected_key_id: &[u8; SEAL_KEY_ID_LEN],
    store_id: &[u8; SEAL_STORE_ID_LEN],
    object_name: &str,
    bsize: usize,
    start_blk: u64,
    expected_max_blks: Option<usize>,
    buf: &[u8],
) -> Result<Vec<u8>> {
    let nonce_prefix = nonce_prefix_hasher(store_id, object_name);
    unseal_block_run_with_prefix(
        cipher,
        expected_key_id,
        &nonce_prefix,
        object_name,
        bsize,
        start_blk,
        expected_max_blks,
        buf,
    )
}

/// Seal a complete object's plaintext bytes into fixed-size `TSB1` blocks.
pub fn seal_bytes(
    store_key: &StoreKey,
    store_id: &[u8; SEAL_STORE_ID_LEN],
    block_size: usize,
    object_name: &str,
    plaintext: &[u8],
) -> Result<(Vec<u8>, u64)> {
    validate_block_size(block_size)?;
    let keys = derive_keys(store_key, store_id)?;
    let cipher = XChaCha20Poly1305::new((&keys.enc_key).into());
    seal_bytes_with_cipher(&cipher, &keys.key_id, store_id, block_size, object_name, plaintext)
}

fn seal_bytes_with_cipher(
    cipher: &XChaCha20Poly1305,
    key_id: &[u8; SEAL_KEY_ID_LEN],
    store_id: &[u8; SEAL_STORE_ID_LEN],
    block_size: usize,
    object_name: &str,
    plaintext: &[u8],
) -> Result<(Vec<u8>, u64)> {
    let num_blocks = if plaintext.is_empty() {
        1usize
    } else {
        plaintext.len().div_ceil(block_size)
    };
    let mut out = Vec::with_capacity(plaintext.len() + num_blocks * SEAL_BLOCK_OVERHEAD);
    if plaintext.is_empty() {
        seal_one_block(cipher, key_id, store_id, object_name, 0, &[], &mut out)?;
        return Ok((out, 1));
    }
    for (bi, chunk) in plaintext.chunks(block_size).enumerate() {
        seal_one_block(cipher, key_id, store_id, object_name, bi as u64, chunk, &mut out)?;
    }
    Ok((out, num_blocks as u64))
}

/// Unseal a complete object's ciphertext bytes.
pub fn unseal_bytes(
    store_key: &StoreKey,
    store_id: &[u8; SEAL_STORE_ID_LEN],
    block_size: usize,
    object_name: &str,
    sealed: &[u8],
) -> Result<Vec<u8>> {
    validate_block_size(block_size)?;
    let keys = derive_keys(store_key, store_id)?;
    let cipher = XChaCha20Poly1305::new((&keys.enc_key).into());
    unseal_bytes_with_cipher(&cipher, &keys.key_id, store_id, block_size, object_name, sealed)
}

fn unseal_bytes_with_cipher(
    cipher: &XChaCha20Poly1305,
    expected_key_id: &[u8; SEAL_KEY_ID_LEN],
    store_id: &[u8; SEAL_STORE_ID_LEN],
    block_size: usize,
    object_name: &str,
    sealed: &[u8],
) -> Result<Vec<u8>> {
    unseal_block_run(
        cipher,
        expected_key_id,
        store_id,
        object_name,
        block_size,
        0,
        None,
        sealed,
    )
}

/// Convert sealed ciphertext byte length to exact logical plaintext byte length.
pub fn sealed_len_to_plain_len(sealed_len: u64, block_size: usize) -> Result<u64> {
    if sealed_len == 0 {
        return Ok(0);
    }
    let stride = (block_size + SEAL_BLOCK_OVERHEAD) as u64;
    let full_blocks = sealed_len / stride;
    let rem = sealed_len % stride;
    if rem == 0 {
        Ok(full_blocks * (block_size as u64))
    } else if rem >= SEAL_BLOCK_OVERHEAD as u64 {
        Ok(full_blocks * (block_size as u64) + (rem - SEAL_BLOCK_OVERHEAD as u64))
    } else {
        Err(Error::Format(format!(
            "invalid sealed object length {sealed_len} for block_size {block_size}"
        )))
    }
}

struct SealedState {
    meta: SealMeta,
    cipher: XChaCha20Poly1305,
}

/// Client-side per-block AEAD-decrypting [`Blob`] wrapper over any underlying [`Blob`].
///
/// Maps logical plaintext range reads to minimal covering ciphertext blocks, deduplicating and
/// coalescing overlapping, adjacent, or nearby (up to `coalesce_gap_bytes`) block spans within
/// each `read_batch` call.
///
/// When created lazily via [`SealedBlob::new`], `seal.json` is automatically piggybacked onto the
/// first whole-object `read_batch` (e.g., Round 1 `[manifest.json, routing.bin]`) so cold queries
/// incur zero extra round trips.
pub struct SealedBlob<B: Blob> {
    inner: B,
    store_key: StoreKey,
    coalesce_gap_bytes: usize,
    state_guard: Mutex<()>,
    state: OnceLock<SealedState>,
}

impl<B: Blob> SealedBlob<B> {
    /// Wrap `inner` lazily; `seal.json` will be fetched on first access (piggybacked on
    /// whole-object batches to avoid an extra round trip).
    pub fn new(inner: B, store_key: StoreKey) -> Self {
        Self {
            inner,
            store_key,
            coalesce_gap_bytes: DEFAULT_COALESCE_GAP_BYTES,
            state_guard: Mutex::new(()),
            state: OnceLock::new(),
        }
    }

    /// Set the maximum skipped byte gap between two block spans on the same object that will
    /// be merged into a single range GET (`0` = merge overlapping/adjacent blocks only).
    pub fn with_coalesce_gap(mut self, gap_bytes: usize) -> Self {
        self.coalesce_gap_bytes = gap_bytes;
        self
    }

    /// Wrap `inner` and eagerly read and validate `seal.json` against `store_key`.
    pub fn open(inner: B, store_key: StoreKey) -> Result<Self> {
        let sb = Self::new(inner, store_key);
        let _ = sb.ensure_state()?;
        Ok(sb)
    }

    /// Wrap `inner` with an already-known [`SealMeta`], validating `key_id` immediately.
    pub fn with_meta(inner: B, store_key: StoreKey, meta: SealMeta) -> Result<Self> {
        inner.configure_parts(meta.part_size, &meta.object_sizes);
        let st = init_state(&store_key, meta)?;
        let cell = OnceLock::new();
        let _ = cell.set(st);
        Ok(Self {
            inner,
            store_key,
            coalesce_gap_bytes: DEFAULT_COALESCE_GAP_BYTES,
            state_guard: Mutex::new(()),
            state: cell,
        })
    }

    /// Access the underlying raw ciphertext [`Blob`].
    pub fn inner(&self) -> &B {
        &self.inner
    }

    /// Return the validated [`SealMeta`], loading `seal.json` if not yet fetched.
    pub fn meta(&self) -> Result<&SealMeta> {
        Ok(&self.ensure_state()?.meta)
    }

    fn ensure_state(&self) -> Result<&SealedState> {
        if let Some(st) = self.state.get() {
            return Ok(st);
        }
        let _g = self.state_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = self.state.get() {
            return Ok(st);
        }
        let raw = self.inner.read_all(SEAL_META_FILE)?;
        let meta = SealMeta::from_json_bytes(&raw)?;
        self.inner
            .configure_parts(meta.part_size, &meta.object_sizes);
        let st = init_state(&self.store_key, meta)?;
        let _ = self.state.set(st);
        Ok(self.state.get().expect("sealed state initialized"))
    }

    fn install_meta_bytes(&self, raw: &[u8]) -> Result<&SealedState> {
        if let Some(st) = self.state.get() {
            return Ok(st);
        }
        let _g = self.state_guard.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(st) = self.state.get() {
            return Ok(st);
        }
        let meta = SealMeta::from_json_bytes(raw)?;
        self.inner
            .configure_parts(meta.part_size, &meta.object_sizes);
        let st = init_state(&self.store_key, meta)?;
        let _ = self.state.set(st);
        Ok(self.state.get().expect("sealed state initialized"))
    }
}

fn init_state(store_key: &StoreKey, meta: SealMeta) -> Result<SealedState> {
    let keys = derive_keys(store_key, &meta.store_id)?;
    if keys.key_id != meta.key_id {
        return Err(Error::Codec(
            "store key does not match seal.json key_id (wrong key)".into(),
        ));
    }
    let cipher = XChaCha20Poly1305::new((&keys.enc_key).into());
    Ok(SealedState { meta, cipher })
}

impl<B: Blob> Blob for SealedBlob<B> {
    fn read_batch(&self, reqs: &[ReadReq<'_>]) -> Result<Vec<Vec<u8>>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }

        // Fast zero-extra-round path: if seal.json isn't loaded yet and all requests are
        // ReadRange::All (e.g., Round 1 of cold search), piggyback seal.json into the SAME batch.
        if self.state.get().is_none() && reqs.iter().all(|r| matches!(r.range, ReadRange::All)) {
            let mut inner_reqs = Vec::with_capacity(reqs.len() + 1);
            inner_reqs.push(ReadReq {
                name: SEAL_META_FILE,
                range: ReadRange::All,
            });
            inner_reqs.extend_from_slice(reqs);
            let inner_bufs = self.inner.read_batch(&inner_reqs)?;
            let st = self.install_meta_bytes(&inner_bufs[0])?;

            // If any piggybacked object spanned multiple parts before seal.json configured
            // part_size/object_sizes on `self.inner`, re-read just those objects now.
            let mut refetch_indices: Vec<usize> = Vec::new();
            let mut refetch_reqs: Vec<ReadReq<'_>> = Vec::new();
            for (i, (req, buf)) in reqs.iter().zip(inner_bufs[1..].iter()).enumerate() {
                if let Some(&expected_sz) = st.meta.object_sizes.get(req.name) {
                    if buf.len() as u64 != expected_sz {
                        refetch_indices.push(i);
                        refetch_reqs.push(*req);
                    }
                }
            }
            let mut effective_bufs: Vec<Vec<u8>> = inner_bufs.into_iter().skip(1).collect();
            if !refetch_reqs.is_empty() {
                let refetched = self.inner.read_batch(&refetch_reqs)?;
                for (idx, buf) in refetch_indices.into_iter().zip(refetched.into_iter()) {
                    effective_bufs[idx] = buf;
                }
            }

            let mut out = Vec::with_capacity(reqs.len());
            for (req, buf) in reqs.iter().zip(effective_bufs.iter()) {
                let bsize = st.meta.block_size_for(req.name);
                let plain = unseal_bytes_with_cipher(
                    &st.cipher,
                    &st.meta.key_id,
                    &st.meta.store_id,
                    bsize,
                    req.name,
                    buf,
                )?;
                out.push(plain);
            }
            return Ok(out);
        }

        let st = self.ensure_state()?;

        // Plan deduplicated whole-object fetches and coalesced block-range runs per object.
        enum ReqPlan {
            Empty,
            Whole {
                fetch_idx: usize,
            },
            Range {
                fetch_idx: usize,
                run_start_blk: u64,
                bsize: u64,
                plain_offset: u64,
                plain_len: usize,
                clamped: bool,
            },
        }

        let mut whole_map: BTreeMap<&str, usize> = BTreeMap::new();
        let mut range_spans: BTreeMap<&str, Vec<(u64, u64, usize, u64, usize, bool)>> =
            BTreeMap::new();
        let mut inner_reqs: Vec<ReadReq<'_>> = Vec::new();
        let mut plans: Vec<ReqPlan> = Vec::with_capacity(reqs.len());

        for (ri, req) in reqs.iter().enumerate() {
            let bsize_u64 = st.meta.block_size_for(req.name) as u64;
            match req.range {
                ReadRange::All => {
                    let fetch_idx = *whole_map.entry(req.name).or_insert_with(|| {
                        let idx = inner_reqs.len();
                        inner_reqs.push(ReadReq {
                            name: req.name,
                            range: ReadRange::All,
                        });
                        idx
                    });
                    plans.push(ReqPlan::Whole { fetch_idx });
                }
                ReadRange::Slice { offset, len } => {
                    if len == 0 {
                        plans.push(ReqPlan::Empty);
                    } else {
                        let first_blk = offset / bsize_u64;
                        let last_blk = (offset + (len as u64) - 1) / bsize_u64;
                        range_spans
                            .entry(req.name)
                            .or_default()
                            .push((first_blk, last_blk, ri, offset, len, false));
                        plans.push(ReqPlan::Empty); // filled after coalescing
                    }
                }
                ReadRange::Clamped { offset, max_len } => {
                    if max_len == 0 {
                        plans.push(ReqPlan::Empty);
                    } else {
                        let first_blk = offset / bsize_u64;
                        let last_blk = (offset + (max_len as u64) - 1) / bsize_u64;
                        range_spans
                            .entry(req.name)
                            .or_default()
                            .push((first_blk, last_blk, ri, offset, max_len, true));
                        plans.push(ReqPlan::Empty); // filled after coalescing
                    }
                }
            }
        }

        // Metadata for each inner fetch so we know how to decrypt it once returned.
        enum InnerFetch<'a> {
            Whole {
                name: &'a str,
                bsize: usize,
            },
            BlockRun {
                name: &'a str,
                bsize: usize,
                start_blk: u64,
                end_blk: u64,
            },
        }
        let mut inner_meta: Vec<InnerFetch<'_>> = inner_reqs
            .iter()
            .map(|r| InnerFetch::Whole {
                name: r.name,
                bsize: st.meta.block_size_for(r.name),
            })
            .collect();

        for (name, mut spans) in range_spans {
            let bsize = st.meta.block_size_for(name);
            let bsize_u64 = bsize as u64;
            let stride = bsize + SEAL_BLOCK_OVERHEAD;
            let stride_u64 = stride as u64;
            // Never bridge unrelated gaps on locally cached `g/ids.bin` (zero network RTT,
            // so decrypting extra gap blocks between random top-K UUIDs is pure waste).
            let max_gap_blks = if (name == "g/ids.bin" && self.inner.is_ids_locally_cached())
                || name == "g/fwd.bin"
            {
                0
            } else {
                (self.coalesce_gap_bytes / bsize) as u64
            };

            spans.sort_unstable_by_key(|&(fb, lb, _, _, _, _)| (fb, lb));
            let mut idx = 0;
            while idx < spans.len() {
                let run_start = spans[idx].0;
                let mut run_end = spans[idx].1;
                let group_begin = idx;
                idx += 1;
                while idx < spans.len() && spans[idx].0 <= run_end + 1 + max_gap_blks {
                    if spans[idx].1 > run_end {
                        run_end = spans[idx].1;
                    }
                    idx += 1;
                }
                let fetch_idx = inner_reqs.len();
                let ct_offset = run_start
                    .checked_mul(stride_u64)
                    .ok_or_else(|| Error::Format("ciphertext offset overflow".into()))?;
                let num_blks = (run_end - run_start + 1) as usize;
                let ct_max_len = num_blks
                    .checked_mul(stride)
                    .ok_or_else(|| Error::Format("ciphertext length overflow".into()))?;
                inner_reqs.push(ReadReq {
                    name,
                    range: ReadRange::Clamped {
                        offset: ct_offset,
                        max_len: ct_max_len,
                    },
                });
                inner_meta.push(InnerFetch::BlockRun {
                    name,
                    bsize,
                    start_blk: run_start,
                    end_blk: run_end,
                });
                for &(_, _, ri, plain_offset, plain_len, clamped) in &spans[group_begin..idx] {
                    plans[ri] = ReqPlan::Range {
                        fetch_idx,
                        run_start_blk: run_start,
                        bsize: bsize_u64,
                        plain_offset,
                        plain_len,
                        clamped,
                    };
                }
            }
        }

        if inner_reqs.is_empty() {
            return Ok(vec![Vec::new(); reqs.len()]);
        }

        let inner_bufs = self.inner.read_batch(&inner_reqs)?;

        // Precompute SHA-256 nonce prefix once per unique object name in this batch
        // (avoids hashing the object name 700x for sparse `g/ids.bin` or `g/fwd.bin` fetches).
        let mut prefix_map: BTreeMap<&str, usize> = BTreeMap::new();
        let mut prefixes: Vec<Sha256> = Vec::new();
        let mut meta_prefix_idx: Vec<usize> = Vec::with_capacity(inner_meta.len());
        for m in &inner_meta {
            let obj_name = match *m {
                InnerFetch::Whole { name, .. } | InnerFetch::BlockRun { name, .. } => name,
            };
            let pi = *prefix_map.entry(obj_name).or_insert_with(|| {
                let idx = prefixes.len();
                prefixes.push(nonce_prefix_hasher(&st.meta.store_id, obj_name));
                idx
            });
            meta_prefix_idx.push(pi);
        }

        // Decrypt each unique inner fetch once (coarse-chunked in parallel across cores when beneficial).
        let decrypt_item = |i: usize| -> Result<Vec<u8>> {
            let prefix = &prefixes[meta_prefix_idx[i]];
            let buf = &inner_bufs[i];
            match inner_meta[i] {
                InnerFetch::Whole { name, bsize } => unseal_block_run_with_prefix(
                    &st.cipher,
                    &st.meta.key_id,
                    prefix,
                    name,
                    bsize,
                    0,
                    None,
                    buf,
                ),
                InnerFetch::BlockRun {
                    name,
                    bsize,
                    start_blk,
                    end_blk,
                } => {
                    let expected_max_blks = (end_blk - start_blk + 1) as usize;
                    unseal_block_run_with_prefix(
                        &st.cipher,
                        &st.meta.key_id,
                        prefix,
                        name,
                        bsize,
                        start_blk,
                        Some(expected_max_blks),
                        buf,
                    )
                }
            }
        };

        let mut decrypted: Vec<Vec<u8>> = {
            #[cfg(feature = "parallel")]
            {
                const PARALLEL_DECRYPT_MIN_CT_BYTES: usize = 128 * 1024;
                let total_ct_bytes: usize = inner_bufs.iter().map(|b| b.len()).sum();
                let n_items = inner_meta.len();
                if n_items >= 16 && total_ct_bytes >= PARALLEL_DECRYPT_MIN_CT_BYTES {
                    let chunk_sz = (n_items / 8).max(8);
                    let n_chunks = n_items.div_ceil(chunk_sz);
                    let nested: Vec<Vec<Vec<u8>>> = (0..n_chunks)
                        .into_par_iter()
                        .map(|ci| {
                            let s = ci * chunk_sz;
                            let e = (s + chunk_sz).min(n_items);
                            let mut local = Vec::with_capacity(e - s);
                            for idx in s..e {
                                local.push(decrypt_item(idx)?);
                            }
                            Ok(local)
                        })
                        .collect::<Result<Vec<Vec<Vec<u8>>>>>()?;
                    let mut flat = Vec::with_capacity(n_items);
                    for grp in nested {
                        flat.extend(grp);
                    }
                    flat
                } else if n_items >= 2 && total_ct_bytes >= PARALLEL_DECRYPT_MIN_CT_BYTES {
                    (0..n_items)
                        .into_par_iter()
                        .map(decrypt_item)
                        .collect::<Result<Vec<Vec<u8>>>>()?
                } else {
                    (0..n_items)
                        .map(decrypt_item)
                        .collect::<Result<Vec<Vec<u8>>>>()?
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                (0..inner_meta.len())
                    .map(decrypt_item)
                    .collect::<Result<Vec<Vec<u8>>>>()?
            }
        };

        // Count references per decrypted inner buffer so single-consumer fetches move in place
        // instead of allocating and copying (e.g. 2.28 MB `q_s1` at 1.14M traces).
        let mut use_count = vec![0u32; inner_meta.len()];
        for plan in &plans {
            match *plan {
                ReqPlan::Empty => {}
                ReqPlan::Whole { fetch_idx } | ReqPlan::Range { fetch_idx, .. } => {
                    use_count[fetch_idx] = use_count[fetch_idx].saturating_add(1);
                }
            }
        }

        // Assemble outputs for each original request in order.
        let mut out = Vec::with_capacity(reqs.len());
        for (req, plan) in reqs.iter().zip(plans.into_iter()) {
            match plan {
                ReqPlan::Empty => out.push(Vec::new()),
                ReqPlan::Whole { fetch_idx } => {
                    if use_count[fetch_idx] == 1 {
                        out.push(std::mem::take(&mut decrypted[fetch_idx]));
                    } else {
                        out.push(decrypted[fetch_idx].clone());
                    }
                }
                ReqPlan::Range {
                    fetch_idx,
                    run_start_blk,
                    bsize,
                    plain_offset,
                    plain_len,
                    clamped,
                } => {
                    let run_len = decrypted[fetch_idx].len();
                    let rel_start = (plain_offset - run_start_blk * bsize) as usize;
                    let end_opt = if clamped {
                        if rel_start >= run_len {
                            None
                        } else {
                            Some(rel_start.saturating_add(plain_len).min(run_len))
                        }
                    } else {
                        let end = rel_start.checked_add(plain_len).ok_or_else(|| {
                            Error::Format("plaintext range overflow".into())
                        })?;
                        if end > run_len {
                            return Err(Error::Format(format!(
                                "range [{plain_offset}..{}) exceeds decrypted plaintext length for {}",
                                plain_offset + plain_len as u64,
                                req.name
                            )));
                        }
                        Some(end)
                    };
                    if let Some(end) = end_opt {
                        if use_count[fetch_idx] == 1 {
                            let mut v = std::mem::take(&mut decrypted[fetch_idx]);
                            if rel_start > 0 {
                                v.copy_within(rel_start..end, 0);
                            }
                            v.truncate(end - rel_start);
                            out.push(v);
                        } else {
                            out.push(decrypted[fetch_idx][rel_start..end].to_vec());
                        }
                    } else {
                        out.push(Vec::new());
                    }
                }
            }
        }
        Ok(out)
    }

    fn blob_len(&self, name: &str) -> Result<u64> {
        let st = self.ensure_state()?;
        let ct_len = self.inner.blob_len(name)?;
        if ct_len == 0 {
            return Ok(0);
        }
        sealed_len_to_plain_len(ct_len, st.meta.block_size_for(name))
    }

    fn stats(&self) -> BlobStats {
        // Honest underlying ciphertext I/O counters (gets, rounds, ciphertext bytes).
        self.inner.stats()
    }

    fn sharded_hint(&self) -> Option<bool> {
        if let Some(st) = self.state.get() {
            return Some(st.meta.sharded);
        }
        self.inner.sharded_hint()
    }

    fn prefer_sharded_probe(&self) -> bool {
        self.inner.prefer_sharded_probe()
    }

    fn is_ids_locally_cached(&self) -> bool {
        self.inner.is_ids_locally_cached()
    }
}

/// Generate a fresh random 16-byte `store_id`.
pub fn generate_store_id() -> Result<[u8; SEAL_STORE_ID_LEN]> {
    let mut id = [0u8; SEAL_STORE_ID_LEN];
    fill_random_bytes(&mut id)?;
    Ok(id)
}

/// Parse a 32-char hex string into a 16-byte `store_id`.
pub fn parse_store_id_hex(hex: &str) -> Result<[u8; SEAL_STORE_ID_LEN]> {
    let bytes = hex_decode(hex.trim())?;
    if bytes.len() != SEAL_STORE_ID_LEN {
        return Err(Error::InvalidInput(format!(
            "store_id must be {} hex characters ({} bytes)",
            SEAL_STORE_ID_LEN * 2,
            SEAL_STORE_ID_LEN
        )));
    }
    let mut out = [0u8; SEAL_STORE_ID_LEN];
    out.copy_from_slice(&bytes);
    Ok(out)
}

/// Format a 16-byte `store_id` as lowercase hex.
pub fn format_store_id_hex(store_id: &[u8; SEAL_STORE_ID_LEN]) -> String {
    hex_encode(store_id)
}

/// Collect relative object paths (sorted, forward-slash separated) of a plain store directory.
fn collect_store_files(root: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    collect_store_files_rec(root, root, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_store_files_rec(root: &Path, cur: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let fname = entry.file_name();
        let fname_str = fname.to_string_lossy();
        if fname_str.starts_with('.') || fname_str == SEAL_META_FILE {
            continue;
        }
        if meta.is_dir() {
            collect_store_files_rec(root, &path, out)?;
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

/// Streaming helper that writes ciphertext bytes either to a single file (`part_size == 0`)
/// or to fixed-size part files `<dst_rel>.p00000`, `<dst_rel>.p00001`, ... (`part_size > 0`).
struct PartWriter<'a> {
    dst_root: &'a Path,
    dst_rel: &'a str,
    part_size: u64,
    cur_part_idx: u32,
    cur_part_written: u64,
    total_written: u64,
    parts_created: u64,
    writer: Option<BufWriter<File>>,
}

impl<'a> PartWriter<'a> {
    fn new(dst_root: &'a Path, dst_rel: &'a str, part_size: u64) -> Self {
        Self {
            dst_root,
            dst_rel,
            part_size,
            cur_part_idx: 0,
            cur_part_written: 0,
            total_written: 0,
            parts_created: 0,
            writer: None,
        }
    }

    fn open_current(&mut self) -> Result<()> {
        let path = if self.part_size == 0 {
            self.dst_root.join(self.dst_rel)
        } else {
            self.dst_root
                .join(part_object_name(self.dst_rel, self.cur_part_idx))
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let f = File::create(path)?;
        self.writer = Some(BufWriter::with_capacity(256 * 1024, f));
        self.cur_part_written = 0;
        self.parts_created += 1;
        Ok(())
    }

    fn write_bytes(&mut self, mut data: &[u8]) -> Result<()> {
        if self.writer.is_none() {
            self.open_current()?;
        }
        if self.part_size == 0 {
            self.writer.as_mut().unwrap().write_all(data)?;
            self.cur_part_written += data.len() as u64;
            self.total_written += data.len() as u64;
            return Ok(());
        }
        while !data.is_empty() {
            if self.cur_part_written >= self.part_size {
                if let Some(mut w) = self.writer.take() {
                    w.flush()?;
                }
                self.cur_part_idx += 1;
                self.open_current()?;
            }
            let room = (self.part_size - self.cur_part_written) as usize;
            let take = data.len().min(room);
            self.writer.as_mut().unwrap().write_all(&data[..take])?;
            self.cur_part_written += take as u64;
            self.total_written += take as u64;
            data = &data[take..];
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(u64, u64)> {
        if self.writer.is_none() {
            self.open_current()?;
        }
        if let Some(mut w) = self.writer.take() {
            w.flush()?;
        }
        Ok((self.total_written, self.parts_created))
    }
}

/// Stream-seal one plaintext file `src_path` into `dst_root/dst_rel[.pNNNNN]` with bounded RAM.
fn seal_file_streaming(
    src_path: &Path,
    dst_root: &Path,
    dst_rel: &str,
    aad_object_name: &str,
    cipher: &XChaCha20Poly1305,
    key_id: &[u8; SEAL_KEY_ID_LEN],
    store_id: &[u8; SEAL_STORE_ID_LEN],
    block_size: usize,
    part_size: u64,
) -> Result<(u64, u64, u64, u64)> {
    let f = File::open(src_path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let mut pw = PartWriter::new(dst_root, dst_rel, part_size);
    let mut plain_buf = vec![0u8; block_size];
    let mut sealed_blk = Vec::with_capacity(block_size + SEAL_BLOCK_OVERHEAD);
    let mut plain_total = 0u64;
    let mut blocks = 0u64;

    loop {
        let mut filled = 0usize;
        while filled < block_size {
            let n = reader.read(&mut plain_buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled == 0 {
            if blocks == 0 {
                // Empty file -> 1 authenticated empty block.
                sealed_blk.clear();
                seal_one_block(cipher, key_id, store_id, aad_object_name, 0, &[], &mut sealed_blk)?;
                pw.write_bytes(&sealed_blk)?;
                blocks = 1;
            }
            break;
        }
        plain_total += filled as u64;
        sealed_blk.clear();
        seal_one_block(
            cipher,
            key_id,
            store_id,
            aad_object_name,
            blocks,
            &plain_buf[..filled],
            &mut sealed_blk,
        )?;
        pw.write_bytes(&sealed_blk)?;
        blocks += 1;
        if filled < block_size {
            break;
        }
    }

    let (sealed_total, parts) = pw.finish()?;
    Ok((plain_total, sealed_total, blocks, parts))
}

fn validate_seal_options(opts: &SealOptions) -> Result<()> {
    validate_block_size(opts.block_size)?;
    for &bs in opts.object_block_sizes.values() {
        validate_block_size(bs)?;
    }
    Ok(())
}

fn resolve_block_size(opts: &SealOptions, object_name: &str) -> usize {
    if let Some(&bs) = opts.object_block_sizes.get(object_name) {
        return bs;
    }
    if let Some(base) = object_name.rsplit('/').next() {
        if let Some(&bs) = opts.object_block_sizes.get(base) {
            return bs;
        }
    }
    opts.block_size
}

fn seal_dir_inner(
    src: &Path,
    dst: &Path,
    aad_prefix: Option<&str>,
    key: &StoreKey,
    store_id: [u8; SEAL_STORE_ID_LEN],
    sharded: bool,
    write_seal_meta: bool,
    extra_object_sizes: Option<&BTreeMap<String, u64>>,
    opts: &SealOptions,
) -> Result<SealStoreStats> {
    validate_seal_options(opts)?;
    if !src.is_dir() {
        return Err(Error::InvalidInput(format!(
            "source store directory does not exist: {}",
            src.display()
        )));
    }
    if src.join(SEAL_META_FILE).exists() {
        return Err(Error::InvalidInput(format!(
            "source directory already contains {SEAL_META_FILE}: {}",
            src.display()
        )));
    }

    let rel_files = collect_store_files(src)?;
    if rel_files.is_empty() {
        return Err(Error::InvalidInput(format!(
            "source store directory is empty: {}",
            src.display()
        )));
    }

    let keys = derive_keys(key, &store_id)?;
    fs::create_dir_all(dst)?;
    for rel in &rel_files {
        if let Some(parent) = dst.join(rel).parent() {
            fs::create_dir_all(parent)?;
        }
    }

    let clean_prefix = aad_prefix.map(|p| p.trim_matches('/')).filter(|p| !p.is_empty());

    let seal_one = |rel: &String| -> Result<(String, u64, u64, u64, u64)> {
        let aad_name = match clean_prefix {
            Some(p) => format!("{p}/{rel}"),
            None => rel.clone(),
        };
        let bsize = resolve_block_size(opts, &aad_name);
        let cipher = XChaCha20Poly1305::new((&keys.enc_key).into());
        let (p, s, b, parts) = seal_file_streaming(
            &src.join(rel),
            dst,
            rel,
            &aad_name,
            &cipher,
            &keys.key_id,
            &store_id,
            bsize,
            opts.part_size,
        )?;
        Ok((aad_name, p, s, b, parts))
    };

    #[cfg(feature = "parallel")]
    let per_file: Vec<Result<(String, u64, u64, u64, u64)>> =
        rel_files.par_iter().map(seal_one).collect();
    #[cfg(not(feature = "parallel"))]
    let per_file: Vec<Result<(String, u64, u64, u64, u64)>> =
        rel_files.iter().map(seal_one).collect();

    let mut plain_bytes = 0u64;
    let mut sealed_bytes = 0u64;
    let mut blocks = 0u64;
    let mut parts_total = 0u64;
    let mut object_sizes: BTreeMap<String, u64> = extra_object_sizes
        .cloned()
        .unwrap_or_default();

    for r in per_file {
        let (aad_name, p, s, b, parts) = r?;
        plain_bytes += p;
        sealed_bytes += s;
        blocks += b;
        parts_total += parts;
        object_sizes.insert(aad_name, s);
    }

    let mut seal_meta_bytes = 0u64;
    if write_seal_meta {
        let meta = SealMeta {
            version: SEAL_VERSION,
            store_id,
            key_id: keys.key_id,
            block_size: opts.block_size,
            sharded,
            part_size: opts.part_size,
            object_block_sizes: opts.object_block_sizes.clone(),
            object_sizes: if opts.part_size > 0 {
                object_sizes.clone()
            } else {
                BTreeMap::new()
            },
        };
        let meta_json = meta.to_json_pretty()?;
        fs::write(dst.join(SEAL_META_FILE), meta_json.as_bytes())?;
        seal_meta_bytes = meta_json.len() as u64;
        sealed_bytes += seal_meta_bytes;
        parts_total += 1;
    }

    Ok(SealStoreStats {
        files: rel_files.len() + usize::from(write_seal_meta),
        parts: parts_total,
        blocks,
        block_size: opts.block_size,
        part_size: opts.part_size,
        plain_bytes,
        sealed_bytes,
        seal_meta_bytes,
        store_id_hex: hex_encode(&store_id),
        key_id_hex: hex_encode(&keys.key_id),
        sharded,
        object_sizes,
    })
}

/// Incremental per-block `TSB1` AEAD sealer for streaming objects without staging a full
/// plaintext file on disk. Produces byte-identical ciphertext to [`seal_single_file`].
pub struct StreamBlockSealer {
    cipher: XChaCha20Poly1305,
    key_id: [u8; SEAL_KEY_ID_LEN],
    store_id: [u8; SEAL_STORE_ID_LEN],
    object_name: String,
    block_size: usize,
    next_block_index: u64,
}

impl StreamBlockSealer {
    pub fn new(
        key: &StoreKey,
        store_id: [u8; SEAL_STORE_ID_LEN],
        block_size: usize,
        object_name: impl Into<String>,
    ) -> Result<Self> {
        validate_block_size(block_size)?;
        let keys = derive_keys(key, &store_id)?;
        let cipher = XChaCha20Poly1305::new((&keys.enc_key).into());
        Ok(Self {
            cipher,
            key_id: keys.key_id,
            store_id,
            object_name: object_name.into(),
            block_size,
            next_block_index: 0,
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn blocks_sealed(&self) -> u64 {
        self.next_block_index
    }

    /// Seal the next plaintext block (`<= block_size` bytes) and append `TSB1` bytes to `out`.
    pub fn seal_next_block(&mut self, plaintext: &[u8], out: &mut Vec<u8>) -> Result<()> {
        if plaintext.len() > self.block_size {
            return Err(Error::InvalidInput(format!(
                "plaintext block {} exceeds configured block_size {}",
                plaintext.len(),
                self.block_size
            )));
        }
        seal_one_block(
            &self.cipher,
            &self.key_id,
            &self.store_id,
            &self.object_name,
            self.next_block_index,
            plaintext,
            out,
        )?;
        self.next_block_index += 1;
        Ok(())
    }
}

/// Seal a single plain file `src_path` into `dst_root/rel_name[.pNNNNN]` using `TSB1` blocks.
///
/// Returns `(plain_bytes, sealed_bytes, num_blocks, num_parts)`.
pub fn seal_single_file(
    src_path: impl AsRef<Path>,
    dst_root: impl AsRef<Path>,
    rel_name: &str,
    key: &StoreKey,
    store_id: [u8; SEAL_STORE_ID_LEN],
    block_size: usize,
    part_size: u64,
) -> Result<(u64, u64, u64, u64)> {
    validate_block_size(block_size)?;
    let keys = derive_keys(key, &store_id)?;
    let cipher = XChaCha20Poly1305::new((&keys.enc_key).into());
    seal_file_streaming(
        src_path.as_ref(),
        dst_root.as_ref(),
        rel_name,
        rel_name,
        &cipher,
        &keys.key_id,
        &store_id,
        block_size,
        part_size,
    )
}

/// Derive the 8-byte `key_id` for `(key, store_id)` (used when writing `seal.json`).
pub fn derive_key_id(key: &StoreKey, store_id: &[u8; SEAL_STORE_ID_LEN]) -> Result<[u8; SEAL_KEY_ID_LEN]> {
    Ok(derive_keys(key, store_id)?.key_id)
}

/// Create an encrypted (`TSB1`) copy of a plain store directory (sharded or single-segment).
///
/// The store key is never written to `dst`; only the public `seal.json` (`store_id`, `key_id`,
/// `block_size`, `part_size`, `sharded`, `object_sizes`) is written alongside the sealed objects.
pub fn seal_store_dir(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    key: &StoreKey,
    opts: &SealOptions,
) -> Result<SealStoreStats> {
    let src = src.as_ref();
    let sharded = src.join(MANIFEST_FILE).exists();
    let store_id = match opts.store_id {
        Some(id) => id,
        None => generate_store_id()?,
    };
    seal_dir_inner(src, dst.as_ref(), None, key, store_id, sharded, true, None, opts)
}

/// Seal a single standalone shard directory (`src`) under a store-wide `store_id` and logical
/// prefix (e.g. `"shard-0001"`), without writing `seal.json`. Returns `object_sizes` to merge
/// into the root `seal.json` once all shards have been uploaded.
pub fn seal_shard_dir(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    prefix: &str,
    key: &StoreKey,
    store_id: [u8; SEAL_STORE_ID_LEN],
    opts: &SealOptions,
) -> Result<SealStoreStats> {
    seal_dir_inner(
        src.as_ref(),
        dst.as_ref(),
        Some(prefix),
        key,
        store_id,
        true,
        false,
        None,
        opts,
    )
}

/// Seal finalized sharded root files (`manifest.json`, `routing.bin`, `trigrams.bin`) under
/// `store_id` and write `seal.json` merging `extra_object_sizes` from previously uploaded shards.
pub fn seal_root_dir(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    key: &StoreKey,
    store_id: [u8; SEAL_STORE_ID_LEN],
    sharded: bool,
    extra_object_sizes: &BTreeMap<String, u64>,
    opts: &SealOptions,
) -> Result<SealStoreStats> {
    seal_dir_inner(
        src.as_ref(),
        dst.as_ref(),
        None,
        key,
        store_id,
        sharded,
        true,
        Some(extra_object_sizes),
        opts,
    )
}

/// Random bytes from the operating system, on every platform. Keys come from here, so there's no weaker fallback.
fn fill_random_bytes(out: &mut [u8]) -> Result<()> {
    getrandom::getrandom(out)
        .map_err(|e| Error::Io(std::io::Error::other(format!("no random bytes from the system: {e}"))))
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn hex_decode(s: &str) -> Result<Vec<u8>> {
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return Err(Error::InvalidInput("odd hex string length".into()));
    }
    let val = |c: u8| -> Result<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(Error::InvalidInput(format!(
                "invalid hex byte: {}",
                c as char
            ))),
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for pair in b.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blob::LocalBlob;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_TMP_ID: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let n = TEST_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("excellentdb-seal-ut-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn keys_come_from_the_systems_random_source() {
        // The old fallback built every byte from one hash of the clock, so longer requests repeated every 32 bytes.
        let mut b = [0u8; 96];
        fill_random_bytes(&mut b).unwrap();
        assert!(b[..32] != b[32..64] && b[32..64] != b[64..]);
        assert_ne!(StoreKey::generate().unwrap().0, StoreKey::generate().unwrap().0);
    }

    #[test]
    fn seal_roundtrip_and_cross_block_ranges() {
        let dir = temp_dir("ranges");
        let key = StoreKey::from_bytes([0x42u8; 32]);
        let store_id = [0x11u8; 16];
        let bsize = 4096usize;

        // Build a 15,000-byte payload spanning 4 blocks (4096, 4096, 4096, 2712).
        let payload: Vec<u8> = (0..15_000usize).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let (sealed, nblks) = seal_bytes(&key, &store_id, bsize, "shard-0001/dict.bin", &payload)
            .expect("seal_bytes");
        assert_eq!(nblks, 4);
        assert_eq!(sealed.len(), payload.len() + 4 * SEAL_BLOCK_OVERHEAD);
        assert_eq!(
            sealed_len_to_plain_len(sealed.len() as u64, bsize).unwrap(),
            payload.len() as u64
        );

        let keys = derive_keys(&key, &store_id).unwrap();
        let meta = SealMeta {
            version: SEAL_VERSION,
            store_id,
            key_id: keys.key_id,
            block_size: bsize,
            sharded: false,
            part_size: 0,
            object_block_sizes: BTreeMap::new(),
            object_sizes: BTreeMap::new(),
        };
        fs::create_dir_all(dir.join("shard-0001")).unwrap();
        fs::write(dir.join(SEAL_META_FILE), meta.to_json_pretty().unwrap()).unwrap();
        fs::write(dir.join("shard-0001/dict.bin"), &sealed).unwrap();

        let sb = SealedBlob::new(LocalBlob::open(&dir), key.clone()).with_coalesce_gap(0);
        assert_eq!(sb.blob_len("shard-0001/dict.bin").unwrap(), payload.len() as u64);

        // Full read
        let all = sb.read_all("shard-0001/dict.bin").unwrap();
        assert_eq!(all, payload);

        // Single-block, cross-boundary, final partial block, and coalesced multi-range reads
        let reqs = [
            ReadReq {
                name: "shard-0001/dict.bin",
                range: ReadRange::Slice { offset: 100, len: 250 },
            },
            ReadReq {
                name: "shard-0001/dict.bin",
                range: ReadRange::Slice { offset: 4000, len: 500 }, // crosses block 0->1
            },
            ReadReq {
                name: "shard-0001/dict.bin",
                range: ReadRange::Slice { offset: 8190, len: 4200 }, // crosses block 1->2->3
            },
            ReadReq {
                name: "shard-0001/dict.bin",
                range: ReadRange::Slice { offset: 14_900, len: 100 }, // end of partial last block
            },
            ReadReq {
                name: "shard-0001/dict.bin",
                range: ReadRange::Slice { offset: 200, len: 100 }, // same block 0 as req 0 (dedup)
            },
        ];
        let before = sb.stats();
        let bufs = sb.read_batch(&reqs).unwrap();
        let after = sb.stats();
        assert_eq!(bufs[0], payload[100..350]);
        assert_eq!(bufs[1], payload[4000..4500]);
        assert_eq!(bufs[2], payload[8190..12_390]);
        assert_eq!(bufs[3], payload[14_900..15_000]);
        assert_eq!(bufs[4], payload[200..300]);
        // All 5 slices span contiguous blocks 0..=3, so coalescing issues ONLY 1 inner GET in 1 round!
        assert_eq!(after.rounds - before.rounds, 1);
        assert_eq!(after.gets - before.gets, 1);

        // Disjoint block read: only block 0 and block 3 (skips blocks 1 and 2!)
        let b2 = sb.stats();
        let disj = sb
            .read_batch(&[
                ReadReq {
                    name: "shard-0001/dict.bin",
                    range: ReadRange::Slice { offset: 10, len: 20 },
                },
                ReadReq {
                    name: "shard-0001/dict.bin",
                    range: ReadRange::Slice { offset: 14_000, len: 50 },
                },
            ])
            .unwrap();
        let a2 = sb.stats();
        assert_eq!(disj[0], payload[10..30]);
        assert_eq!(disj[1], payload[14_000..14_050]);
        assert_eq!(a2.gets - b2.gets, 2);
        // Bytes read must be strictly less than full object (blocks 1 & 2 were NOT fetched!)
        assert!(a2.bytes - b2.bytes < sealed.len() as u64);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tamper_moved_block_and_wrong_key_fail() {
        let key = StoreKey::from_bytes([0xAAu8; 32]);
        let wrong_key = StoreKey::from_bytes([0xBBu8; 32]);
        let store_id = [0x22u8; 16];
        let bsize = 4096usize;
        let payload = vec![0x55u8; bsize * 2 + 123];

        let (sealed, _) = seal_bytes(&key, &store_id, bsize, "obj_a.bin", &payload).unwrap();
        assert_eq!(
            unseal_bytes(&key, &store_id, bsize, "obj_a.bin", &sealed).unwrap(),
            payload
        );

        // 1. Wrong key fails
        assert!(unseal_bytes(&wrong_key, &store_id, bsize, "obj_a.bin", &sealed).is_err());

        // 2. Tamper detection: flip 1 bit in ciphertext
        let mut tampered = sealed.clone();
        tampered[SEAL_HEADER_LEN + 10] ^= 0x01;
        assert!(unseal_bytes(&key, &store_id, bsize, "obj_a.bin", &tampered).is_err());

        // 3. Tamper detection: flip 1 bit in tag
        let mut bad_tag = sealed.clone();
        let stride = bsize + SEAL_BLOCK_OVERHEAD;
        bad_tag[stride - 1] ^= 0x80;
        assert!(unseal_bytes(&key, &store_id, bsize, "obj_a.bin", &bad_tag).is_err());

        // 4. Moved-block detection: swap block 0 and block 1 inside the same object
        let mut swapped = sealed.clone();
        let blk0 = sealed[0..stride].to_vec();
        let blk1 = sealed[stride..2 * stride].to_vec();
        swapped[0..stride].copy_from_slice(&blk1);
        swapped[stride..2 * stride].copy_from_slice(&blk0);
        assert!(unseal_bytes(&key, &store_id, bsize, "obj_a.bin", &swapped).is_err());

        // 5. Moved-object detection: rename object from obj_a.bin to obj_b.bin
        assert!(unseal_bytes(&key, &store_id, bsize, "obj_b.bin", &sealed).is_err());

        // 6. Empty file roundtrip + bijective length
        let (empty_sealed, nblks) = seal_bytes(&key, &store_id, bsize, "empty", &[]).unwrap();
        assert_eq!(nblks, 1);
        assert_eq!(empty_sealed.len(), SEAL_BLOCK_OVERHEAD);
        assert_eq!(sealed_len_to_plain_len(empty_sealed.len() as u64, bsize).unwrap(), 0);
        assert_eq!(unseal_bytes(&key, &store_id, bsize, "empty", &empty_sealed).unwrap(), b"");
    }

    #[test]
    fn parted_seal_cross_part_and_gap_coalescing() {
        let src = temp_dir("part-src");
        let dst = temp_dir("part-dst");
        let key = StoreKey::from_bytes([0x77u8; 32]);
        let payload: Vec<u8> = (0..25_000usize).map(|i| ((i * 19 + 3) & 0xff) as u8).collect();
        fs::create_dir_all(src.join("shard-0001")).unwrap();
        fs::write(src.join("shard-0001/docs.bin"), &payload).unwrap();

        let opts = SealOptions {
            block_size: 4096,
            part_size: 7000, // forces 4 parts (~25,371 sealed bytes)
            store_id: Some([0x33u8; 16]),
            object_block_sizes: BTreeMap::new(),
        };
        let st = seal_store_dir(&src, &dst, &key, &opts).unwrap();
        assert!(dst.join("shard-0001/docs.bin.p00000").exists());
        assert!(dst.join("shard-0001/docs.bin.p00001").exists());
        assert!(dst.join("shard-0001/docs.bin.p00002").exists());
        assert!(dst.join("shard-0001/docs.bin.p00003").exists());
        assert_eq!(st.parts, 5); // 4 parts + seal.json

        // Read full object + range crossing part boundary + gap coalescing
        let sb = SealedBlob::new(LocalBlob::open(&dst), key.clone()).with_coalesce_gap(5000);
        assert_eq!(sb.read_all("shard-0001/docs.bin").unwrap(), payload);
        assert_eq!(sb.blob_len("shard-0001/docs.bin").unwrap(), payload.len() as u64);

        // Two reads separated by 1 block (4096 B < 5000 B gap) coalesce into 1 run spanning parts!
        let b0 = sb.stats();
        let res = sb
            .read_batch(&[
                ReadReq {
                    name: "shard-0001/docs.bin",
                    range: ReadRange::Slice { offset: 100, len: 500 },
                },
                ReadReq {
                    name: "shard-0001/docs.bin",
                    range: ReadRange::Slice { offset: 8300, len: 600 },
                },
            ])
            .unwrap();
        let b1 = sb.stats();
        assert_eq!(res[0], payload[100..600]);
        assert_eq!(res[1], payload[8300..8900]);
        assert_eq!(b1.rounds - b0.rounds, 1);
        // Spans 3 blocks (~12,447 bytes) across 2 parts -> 2 part GETs!
        assert_eq!(b1.gets - b0.gets, 2);

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }
}

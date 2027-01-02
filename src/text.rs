// SPDX-License-Identifier: Apache-2.0

pub const VEC_DIM: usize = 2048;
pub const VEC_WORD_DIM: usize = 1536;
pub const VEC_TRI_DIM: usize = 512;
pub const VEC_CHUNKS_PER_DOC: usize = 8;
pub const TRIGRAM_SLOTS: usize = 16384;
pub const MAX_TOKEN_BYTES: usize = 128;

/// Tokenize text into primary lowercase word tokens (`[alnum | '_']+` containing at least
/// one alphanumeric char, length <= MAX_TOKEN_BYTES), without emitting `_`-split subparts.
pub fn tokenize_primary(text: &str, mut emit: impl FnMut(&str)) {
    if text.is_ascii() {
        let mut buf = [0u8; MAX_TOKEN_BYTES];
        let mut len = 0usize;
        let mut has_alnum = false;
        let mut too_long = false;

        let flush_ascii = |buf: &[u8; MAX_TOKEN_BYTES],
                           len: &mut usize,
                           has_alnum: &mut bool,
                           too_long: &mut bool,
                           emit: &mut dyn FnMut(&str)| {
            if *has_alnum && !*too_long && *len > 0 {
                let tok = std::str::from_utf8(&buf[..*len]).unwrap();
                emit(tok);
            }
            *len = 0;
            *has_alnum = false;
            *too_long = false;
        };

        for &b in text.as_bytes() {
            if b.is_ascii_alphanumeric() {
                if !too_long {
                    if len < MAX_TOKEN_BYTES {
                        buf[len] = b.to_ascii_lowercase();
                        len += 1;
                    } else {
                        too_long = true;
                    }
                }
                has_alnum = true;
            } else if b == b'_' {
                if !too_long {
                    if len < MAX_TOKEN_BYTES {
                        buf[len] = b'_';
                        len += 1;
                    } else {
                        too_long = true;
                    }
                }
            } else if len > 0 || too_long {
                flush_ascii(&buf, &mut len, &mut has_alnum, &mut too_long, &mut emit);
            }
        }
        if len > 0 || too_long {
            flush_ascii(&buf, &mut len, &mut has_alnum, &mut too_long, &mut emit);
        }
        return;
    }

    let mut buf = String::with_capacity(64);
    let mut has_alnum = false;
    let mut too_long = false;
    let flush = |buf: &mut String,
                 has_alnum: &mut bool,
                 too_long: &mut bool,
                 emit: &mut dyn FnMut(&str)| {
        if *has_alnum && !*too_long && !buf.is_empty() {
            emit(buf.as_str());
        }
        buf.clear();
        *has_alnum = false;
        *too_long = false;
    };
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if !too_long {
                if ch.is_ascii() {
                    buf.push(ch.to_ascii_lowercase());
                } else {
                    for lc in ch.to_lowercase() {
                        buf.push(lc);
                    }
                }
                if buf.len() > MAX_TOKEN_BYTES {
                    too_long = true;
                }
            }
            has_alnum = true;
        } else if ch == '_' {
            if !too_long {
                buf.push('_');
                if buf.len() > MAX_TOKEN_BYTES {
                    too_long = true;
                }
            }
        } else if !buf.is_empty() || too_long {
            flush(&mut buf, &mut has_alnum, &mut too_long, &mut emit);
        }
    }
    if !buf.is_empty() || too_long {
        flush(&mut buf, &mut has_alnum, &mut too_long, &mut emit);
    }
}

const ASCII_TOK_MAP: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        if b.is_ascii_alphanumeric() {
            t[i] = b.to_ascii_lowercase();
        } else if b == b'_' {
            t[i] = b'_';
        }
        i += 1;
    }
    t
};

/// Tokenize text into lowercase word tokens.
/// Splits on non-alphanumeric characters except `_`, keeping underscore-joined
/// identifiers like `foo_bar` as both the whole token and its `_`-separated parts.
#[inline]
pub fn tokenize(text: &str, mut emit: impl FnMut(&str)) {
    if text.is_ascii() {
        let mut buf = [0u8; MAX_TOKEN_BYTES];
        let mut len = 0usize;
        let mut has_alnum = false;
        let mut has_underscore = false;
        let mut too_long = false;

        #[inline(always)]
        fn flush_ascii<F: FnMut(&str)>(
            buf: &[u8; MAX_TOKEN_BYTES],
            len: &mut usize,
            has_alnum: &mut bool,
            has_underscore: &mut bool,
            too_long: &mut bool,
            emit: &mut F,
        ) {
            if *has_alnum && !*too_long && *len > 0 {
                // SAFETY: every byte pushed into `buf[..*len]` is ASCII alphanumeric or `_`.
                let tok = unsafe { std::str::from_utf8_unchecked(&buf[..*len]) };
                emit(tok);
                if *has_underscore {
                    let bytes = &buf[..*len];
                    let mut start = 0usize;
                    let mut p = 0usize;
                    while p < bytes.len() {
                        if bytes[p] == b'_' {
                            if p > start && (p - start) < bytes.len() {
                                let part = unsafe { std::str::from_utf8_unchecked(&bytes[start..p]) };
                                emit(part);
                            }
                            start = p + 1;
                        }
                        p += 1;
                    }
                    if bytes.len() > start && (bytes.len() - start) < bytes.len() {
                        let part = unsafe { std::str::from_utf8_unchecked(&bytes[start..]) };
                        emit(part);
                    }
                }
            }
            *len = 0;
            *has_alnum = false;
            *has_underscore = false;
            *too_long = false;
        }

        for &b in text.as_bytes() {
            let mapped = ASCII_TOK_MAP[b as usize];
            if mapped != 0 {
                if !too_long {
                    if len < MAX_TOKEN_BYTES {
                        buf[len] = mapped;
                        len += 1;
                    } else {
                        too_long = true;
                    }
                }
                if mapped == b'_' {
                    has_underscore = true;
                } else {
                    has_alnum = true;
                }
            } else if len > 0 || too_long {
                flush_ascii(
                    &buf,
                    &mut len,
                    &mut has_alnum,
                    &mut has_underscore,
                    &mut too_long,
                    &mut emit,
                );
            }
        }
        if len > 0 || too_long {
            flush_ascii(
                &buf,
                &mut len,
                &mut has_alnum,
                &mut has_underscore,
                &mut too_long,
                &mut emit,
            );
        }
        return;
    }

    let mut buf = String::with_capacity(64);
    let mut has_alnum = false;
    let mut has_underscore = false;
    let mut too_long = false;

    let flush = |buf: &mut String,
                 has_alnum: &mut bool,
                 has_underscore: &mut bool,
                 too_long: &mut bool,
                 emit: &mut dyn FnMut(&str)| {
        if *has_alnum && !*too_long && !buf.is_empty() {
            emit(buf.as_str());
            if *has_underscore {
                for part in buf.split('_') {
                    if !part.is_empty() && part != buf.as_str() {
                        emit(part);
                    }
                }
            }
        }
        buf.clear();
        *has_alnum = false;
        *has_underscore = false;
        *too_long = false;
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if !too_long {
                if ch.is_ascii() {
                    buf.push(ch.to_ascii_lowercase());
                } else {
                    for lc in ch.to_lowercase() {
                        buf.push(lc);
                    }
                }
                if buf.len() > MAX_TOKEN_BYTES {
                    too_long = true;
                }
            }
            has_alnum = true;
        } else if ch == '_' {
            if !too_long {
                buf.push('_');
                if buf.len() > MAX_TOKEN_BYTES {
                    too_long = true;
                }
            }
            has_underscore = true;
        } else if !buf.is_empty() || too_long {
            flush(
                &mut buf,
                &mut has_alnum,
                &mut has_underscore,
                &mut too_long,
                &mut emit,
            );
        }
    }
    if !buf.is_empty() || too_long {
        flush(
            &mut buf,
            &mut has_alnum,
            &mut has_underscore,
            &mut too_long,
            &mut emit,
        );
    }
}

/// Deterministic 64-bit hash (seeded FNV-1a + Murmur3 fmix64 avalanche).
#[inline]
pub fn hash64(seed: u64, bytes: &[u8]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;
    let mut h = FNV_OFFSET ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    h
}

#[inline(always)]
pub fn hash64_3(seed: u64, b0: u8, b1: u8, b2: u8) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001b3;
    let mut h = (FNV_OFFSET ^ seed) ^ (b0 as u64);
    h = h.wrapping_mul(FNV_PRIME) ^ (b1 as u64);
    h = h.wrapping_mul(FNV_PRIME) ^ (b2 as u64);
    h = h.wrapping_mul(FNV_PRIME);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    h
}

#[inline]
pub fn hash_word_bucket(term: &str) -> (usize, f32) {
    let h = hash64(0x1111_2222_3333_4444, term.as_bytes());
    let idx = (h as usize) % VEC_WORD_DIM;
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    (idx, sign)
}

#[inline]
pub fn hash_word_bucket_bytes(term: &[u8]) -> (usize, f32) {
    let h = hash64(0x1111_2222_3333_4444, term);
    let idx = (h as usize) % VEC_WORD_DIM;
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    (idx, sign)
}

#[inline]
pub fn hash_trigram_slot(tri: &[u8]) -> usize {
    (hash64(0x5555_6666_7777_8888, tri) as usize) & (TRIGRAM_SLOTS - 1)
}

#[inline]
pub fn hash_trigram_bucket(tri: &[u8]) -> (usize, f32) {
    let h = hash64(0x9999_aaaa_bbbb_cccc, tri);
    let idx = VEC_WORD_DIM + ((h as usize) & (VEC_TRI_DIM - 1));
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    (idx, sign)
}

#[inline(always)]
pub fn hash_trigram_slot_and_bucket_3(b0: u8, b1: u8, b2: u8) -> (usize, usize, f32) {
    let hs = hash64_3(0x5555_6666_7777_8888, b0, b1, b2);
    let hb = hash64_3(0x9999_aaaa_bbbb_cccc, b0, b1, b2);
    let slot = (hs as usize) & (TRIGRAM_SLOTS - 1);
    let idx = VEC_WORD_DIM + ((hb as usize) & (VEC_TRI_DIM - 1));
    let sign = if (hb >> 63) == 0 { 1.0 } else { -1.0 };
    (slot, idx, sign)
}

/// Emit boundary-padded character trigrams (`^` + term + `$`) for a token.
/// Returns the number of trigrams emitted.
pub fn for_each_trigram(term: &str, mut emit: impl FnMut(&[u8])) -> usize {
    if term.is_empty() {
        return 0;
    }
    if term.is_ascii() && term.len() <= MAX_TOKEN_BYTES {
        let mut buf = [0u8; MAX_TOKEN_BYTES + 2];
        let b = term.as_bytes();
        buf[0] = b'^';
        buf[1..1 + b.len()].copy_from_slice(b);
        buf[1 + b.len()] = b'$';
        let n = b.len() + 2;
        let count = n - 2;
        for i in 0..count {
            emit(&buf[i..i + 3]);
        }
        return count;
    }

    let mut chars = Vec::with_capacity(term.len() + 2);
    chars.push('^');
    chars.extend(term.chars());
    chars.push('$');
    if chars.len() < 3 {
        return 0;
    }
    let mut enc = [0u8; 16];
    let mut count = 0usize;
    for w in chars.windows(3) {
        let mut pos = 0;
        for &c in w {
            let s = c.encode_utf8(&mut enc[pos..]);
            pos += s.len();
        }
        emit(&enc[..pos]);
        count += 1;
    }
    count
}

/// Lucene-style non-negative BM25 IDF.
#[inline]
pub fn idf(num_docs: u32, df: u32) -> f32 {
    let n = num_docs as f64;
    let d = df.min(num_docs) as f64;
    (1.0 + (n - d + 0.5) / (d + 0.5)).ln() as f32
}

#[inline]
pub fn l2_normalize_slice(v: &mut [f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v.iter() {
        sum += x * x;
    }
    let norm = sum.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

#[inline]
pub fn quantize_i4_packed(v: &[f32], out_packed: &mut [u8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &x in v {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        out_packed.fill(0);
        return 0.0;
    }
    let scale = max_abs / 7.0;
    let inv = 7.0 / max_abs;
    for (i, dst) in out_packed.iter_mut().enumerate() {
        let q0 = (v[2 * i] * inv).round().clamp(-7.0, 7.0) as i8;
        let q1 = (v[2 * i + 1] * inv).round().clamp(-7.0, 7.0) as i8;
        *dst = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
    }
    scale
}

#[inline]
pub fn quantize_i8(v: &[f32], out: &mut [i8]) -> f32 {
    let mut max_abs = 0.0f32;
    for &x in v {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 {
        for o in out.iter_mut() {
            *o = 0;
        }
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for (o, &x) in out.iter_mut().zip(v.iter()) {
        *o = (x * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

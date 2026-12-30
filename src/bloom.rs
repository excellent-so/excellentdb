// SPDX-License-Identifier: Apache-2.0

use crate::error::{Error, Result};
use crate::text::hash64;

pub const MAGIC_BLOOM: &[u8; 4] = b"TSPB";
pub const BLOOM_VERSION: u32 = 1;

/// Compact deterministic Bloom filter for skipping absent `(segment, term)` lookups
/// on cold queries before issuing dictionary block range reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomFilter {
    pub num_bits: u32,
    pub num_hashes: u8,
    pub bits: Vec<u8>,
}

impl BloomFilter {
    /// Create a Bloom filter sized for `expected_items` with target `bits_per_item`
    /// (clamped to a power-of-two bit count for fast masking).
    pub fn new(expected_items: usize, bits_per_item: usize, num_hashes: u8) -> Self {
        let min_bits = 1024usize;
        let max_bits = 1 << 20; // cap at 128 KB per segment
        let target = (expected_items.saturating_mul(bits_per_item)).clamp(min_bits, max_bits);
        let num_bits = target.next_power_of_two().min(max_bits);
        Self {
            num_bits: num_bits as u32,
            num_hashes: num_hashes.max(1),
            bits: vec![0u8; num_bits / 8],
        }
    }

    /// Create a Bloom filter capped at `max_bytes` with optimal hash count `k = round(ln(2) * m / n)`.
    /// Returns an empty pass-through filter if `max_bytes == 0`.
    pub fn optimal(expected_items: usize, bits_per_item: usize, max_bytes: usize) -> Self {
        if max_bytes == 0 {
            return Self {
                num_bits: 0,
                num_hashes: 0,
                bits: Vec::new(),
            };
        }
        let min_bits = 1024usize;
        let raw_max_bits = max_bytes.saturating_mul(8).max(min_bits);
        // Largest power of two <= raw_max_bits.
        let max_bits = if raw_max_bits.is_power_of_two() {
            raw_max_bits
        } else {
            raw_max_bits.next_power_of_two() >> 1
        }
        .max(min_bits);
        let target = (expected_items.saturating_mul(bits_per_item)).clamp(min_bits, max_bits);
        let num_bits = target.next_power_of_two().min(max_bits);
        let m_over_n = (num_bits as f64) / (expected_items.max(1) as f64);
        let num_hashes = (m_over_n * std::f64::consts::LN_2)
            .round()
            .clamp(1.0, 7.0) as u8;
        Self {
            num_bits: num_bits as u32,
            num_hashes,
            bits: vec![0u8; num_bits / 8],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.num_bits == 0 || self.bits.is_empty()
    }

    #[inline]
    pub fn insert(&mut self, item: &[u8]) {
        if self.num_bits == 0 || self.bits.is_empty() {
            return;
        }
        let mask = (self.num_bits - 1) as u64;
        let h1 = hash64(0x6a09_e667_f3bc_c908, item);
        let h2 = hash64(0xbb67_ae85_84ca_a73b, item) | 1;
        for i in 0..self.num_hashes as u64 {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) & mask) as usize;
            self.bits[bit >> 3] |= 1u8 << (bit & 7);
        }
    }

    #[inline]
    pub fn may_contain(&self, item: &[u8]) -> bool {
        if self.num_bits == 0 || self.bits.is_empty() {
            return true;
        }
        let mask = (self.num_bits - 1) as u64;
        let h1 = hash64(0x6a09_e667_f3bc_c908, item);
        let h2 = hash64(0xbb67_ae85_84ca_a73b, item) | 1;
        for i in 0..self.num_hashes as u64 {
            let bit = (h1.wrapping_add(i.wrapping_mul(h2)) & mask) as usize;
            if (self.bits[bit >> 3] & (1u8 << (bit & 7))) == 0 {
                return false;
            }
        }
        true
    }

    /// Encode into raw payload bytes (without file header) for embedding inside `routing.bin`.
    pub fn encode_raw(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.num_bits.to_le_bytes());
        out.push(self.num_hashes);
        out.extend_from_slice(&(self.bits.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.bits);
    }

    /// Decode from raw payload bytes, advancing `pos`.
    pub fn decode_raw(buf: &[u8], pos: &mut usize) -> Result<Self> {
        if *pos + 9 > buf.len() {
            return Err(Error::Format("truncated bloom header".into()));
        }
        let num_bits = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
        let num_hashes = buf[*pos + 4];
        let byte_len = u32::from_le_bytes(buf[*pos + 5..*pos + 9].try_into().unwrap()) as usize;
        *pos += 9;
        if byte_len > buf.len().saturating_sub(*pos) {
            return Err(Error::Format("truncated bloom payload".into()));
        }
        if num_bits > 0 && (!num_bits.is_power_of_two() || (num_bits as usize) / 8 != byte_len) {
            return Err(Error::Format("invalid bloom dimensions".into()));
        }
        let bits = buf[*pos..*pos + byte_len].to_vec();
        *pos += byte_len;
        Ok(Self {
            num_bits,
            num_hashes,
            bits,
        })
    }

    /// Encode as a standalone `bloom.bin` file.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(17 + self.bits.len());
        out.extend_from_slice(MAGIC_BLOOM);
        out.extend_from_slice(&BLOOM_VERSION.to_le_bytes());
        self.encode_raw(&mut out);
        out
    }

    /// Decode a standalone `bloom.bin` file.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(Error::Format("truncated bloom file".into()));
        }
        if &bytes[0..4] != MAGIC_BLOOM {
            return Err(Error::Format("bad bloom file magic".into()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != BLOOM_VERSION {
            return Err(Error::Format(format!("unsupported bloom version {ver}")));
        }
        let mut pos = 8;
        Self::decode_raw(bytes, &mut pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloom_no_false_negatives() {
        let mut bf = BloomFilter::new(1000, 10, 3);
        for i in 0..500 {
            bf.insert(format!("term_{i}").as_bytes());
        }
        for i in 0..500 {
            assert!(bf.may_contain(format!("term_{i}").as_bytes()));
        }
        let mut fp = 0;
        for i in 500..1500 {
            if bf.may_contain(format!("absent_{i}").as_bytes()) {
                fp += 1;
            }
        }
        assert!(fp < 100, "unexpectedly high FP rate: {fp}/1000");
    }

    #[test]
    fn bloom_encode_decode_roundtrip() {
        let mut bf = BloomFilter::optimal(5000, 8, 64 * 1024);
        for i in 0..1000 {
            bf.insert(format!("sym_{i}").as_bytes());
        }
        let bytes = bf.encode();
        let decoded = BloomFilter::decode(&bytes).expect("decode bloom");
        assert_eq!(bf, decoded);
        for i in 0..1000 {
            assert!(decoded.may_contain(format!("sym_{i}").as_bytes()));
        }
    }
}

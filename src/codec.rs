// SPDX-License-Identifier: Apache-2.0

use crate::error::{Error, Result};

#[cfg(not(any(feature = "zstd-c", feature = "ruzstd")))]
compile_error!("excellentdb requires at least one codec feature: enable `zstd-c` or `ruzstd`");

/// Compress `raw` into a standalone zstd frame.
pub fn compress(raw: &[u8], level: i32) -> Result<Vec<u8>> {
    #[cfg(feature = "zstd-c")]
    {
        zstd::bulk::compress(raw, level).map_err(|e| Error::Codec(e.to_string()))
    }
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    {
        let _ = level;
        Ok(ruzstd::encoding::compress_to_vec(
            raw,
            ruzstd::encoding::CompressionLevel::Fastest,
        ))
    }
}

/// Decompress a standalone zstd frame whose uncompressed size is `expected_raw_len`.
pub fn decompress(comp: &[u8], expected_raw_len: usize) -> Result<Vec<u8>> {
    #[cfg(feature = "zstd-c")]
    {
        zstd::bulk::decompress(comp, expected_raw_len).map_err(|e| Error::Codec(e.to_string()))
    }
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    {
        use std::io::Read;
        let mut decoder = ruzstd::decoding::StreamingDecoder::new(comp)
            .map_err(|e| Error::Codec(format!("ruzstd init: {e}")))?;
        let mut out = Vec::with_capacity(expected_raw_len);
        decoder
            .read_to_end(&mut out)
            .map_err(|e| Error::Codec(format!("ruzstd read: {e}")))?;
        Ok(out)
    }
}

/// Train a zstd dictionary of at most `max_size` bytes from `samples`.
/// Returns an empty vector when dictionary training is disabled or unsupported by the active codec.
pub fn train_dictionary(samples: &[&[u8]], max_size: usize) -> Vec<u8> {
    if max_size == 0 || samples.is_empty() {
        return Vec::new();
    }
    #[cfg(feature = "zstd-c")]
    {
        zstd::dict::from_samples(samples, max_size).unwrap_or_default()
    }
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    {
        let _ = (samples, max_size);
        Vec::new()
    }
}

/// Prepared encoder state that digests a zstd dictionary ONCE and hands out reusable
/// per-worker compressors across parallel block compression jobs.
pub struct PreparedEncoder {
    #[cfg(feature = "zstd-c")]
    level: i32,
    #[cfg(feature = "zstd-c")]
    dict: Option<zstd::dict::EncoderDictionary<'static>>,
}

pub struct BlockCompressor<'a> {
    #[cfg(feature = "zstd-c")]
    inner: zstd::bulk::Compressor<'a>,
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl PreparedEncoder {
    pub fn new(level: i32, dict: &[u8]) -> Self {
        #[cfg(feature = "zstd-c")]
        {
            let prepared = if dict.is_empty() {
                None
            } else {
                Some(zstd::dict::EncoderDictionary::copy(dict, level))
            };
            Self {
                level,
                dict: prepared,
            }
        }
        #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
        {
            let _ = (level, dict);
            Self {}
        }
    }

    pub fn compressor(&self) -> Result<BlockCompressor<'_>> {
        #[cfg(feature = "zstd-c")]
        {
            let inner = match &self.dict {
                Some(d) => zstd::bulk::Compressor::with_prepared_dictionary(d)
                    .map_err(|e| Error::Codec(e.to_string()))?,
                None => zstd::bulk::Compressor::new(self.level)
                    .map_err(|e| Error::Codec(e.to_string()))?,
            };
            Ok(BlockCompressor { inner })
        }
        #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
        {
            Ok(BlockCompressor {
                _marker: std::marker::PhantomData,
            })
        }
    }
}

impl<'a> BlockCompressor<'a> {
    pub fn compress(&mut self, raw: &[u8]) -> Result<Vec<u8>> {
        #[cfg(feature = "zstd-c")]
        {
            self.inner
                .compress(raw)
                .map_err(|e| Error::Codec(e.to_string()))
        }
        #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
        {
            Ok(ruzstd::encoding::compress_to_vec(
                raw,
                ruzstd::encoding::CompressionLevel::Fastest,
            ))
        }
    }
}

/// Decompress `comp` using an optional zstd dictionary (works across both `zstd-c` and `ruzstd`).
pub fn decompress_with_dict(comp: &[u8], expected_raw_len: usize, dict: &[u8]) -> Result<Vec<u8>> {
    if dict.is_empty() {
        return decompress(comp, expected_raw_len);
    }
    #[cfg(feature = "zstd-c")]
    {
        let mut d = zstd::bulk::Decompressor::with_dictionary(dict)
            .map_err(|e| Error::Codec(e.to_string()))?;
        d.decompress(comp, expected_raw_len)
            .map_err(|e| Error::Codec(e.to_string()))
    }
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    {
        use std::io::Read;
        let parsed = ruzstd::decoding::Dictionary::decode_dict(dict)
            .map_err(|e| Error::Codec(format!("ruzstd dict: {e}")))?;
        let mut frame = ruzstd::decoding::FrameDecoder::new();
        frame
            .add_dict(parsed)
            .map_err(|e| Error::Codec(format!("ruzstd add_dict: {e}")))?;
        let mut decoder = ruzstd::decoding::StreamingDecoder::new_with_decoder(comp, frame)
            .map_err(|e| Error::Codec(format!("ruzstd init: {e}")))?;
        let mut out = Vec::with_capacity(expected_raw_len);
        decoder
            .read_to_end(&mut out)
            .map_err(|e| Error::Codec(format!("ruzstd read: {e}")))?;
        Ok(out)
    }
}

/// Name of the active zstd codec feature.
pub fn active_codec_name() -> &'static str {
    #[cfg(feature = "zstd-c")]
    {
        "zstd-c"
    }
    #[cfg(all(feature = "ruzstd", not(feature = "zstd-c")))]
    {
        "ruzstd"
    }
}

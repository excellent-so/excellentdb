// SPDX-License-Identifier: Apache-2.0
//
// Astra passage voting: compact sparse inverted index over small consecutive groups of
// folded content words from user and assistant turns (no passage strings stored).
//
// At query time:
//   - Fold query terms deterministically (camelCase/underscore identifier splitting +
//     lightweight English inflection folding).
//   - Score only the query's delta-varint group posting lists (binary coverage per group,
//     immune to repeated tool dumps).
//   - Reward multiple distinct query words in the same or adjacent group (exact u64 bitmask
//     union, zero double-counting).
//   - Aggregate per session: best local passage gets most of the vote, with smaller credit
//     for non-adjacent independent support elsewhere and for matches in user turns.

use std::cell::RefCell;
use std::cmp::Ordering;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[derive(Default)]
struct IdentityU64Hasher(u64);

impl Hasher for IdentityU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(b as u64);
        }
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type FpMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityU64Hasher>>;

use crate::assoc::SemVectorsData;
use crate::codec;
use crate::error::{Error, Result};
use crate::format::{
    read_varint_u32, read_varint_u32_checked, read_varint_u64_checked, write_varint_u32,
    write_varint_u64, StoreMeta,
};
use crate::query::{dot_i8_slice, Hit};
use crate::text::hash64;

pub const PASSAGES_FILE: &str = "passages.bin";
pub const MAGIC_PASSAGES: &[u8; 4] = b"TSPV";
pub const PASSAGES_VERSION: u32 = 3;
/// Fixed power-of-two bucket table for adjacent folded content-word bigrams (`PASSAGES_VERSION=3`).
/// Using a single constant across all shards guarantees identical bucket IDs for global multi-shard DF.
pub const BG_BUCKETS: u32 = 131_072;
const BG_FP_SEED: u64 = 0x4249_4752_414d_5056; // "BIGRAMPV"
const MAX_BIGRAMS_PER_DOC: usize = 1024;
const BG_OMIT_DF_PCT: u64 = 10;
const BG_QUERY_MAX_DF_PCT: u64 = 15;
const BG_PROSE_HEAD_BYTES: usize = 6000;
const BG_PROSE_TAIL_BYTES: usize = 4000;
/// Omit posting lists for ultra-common terms (`shard_df > 90%`, `num_docs >= 64`).
/// Dictionary `(fp, doc_df)` is still retained for exact global IDF; `compute_passage_term_weights`
/// already skips `global_df > 75%` whenever >= 2 rarer terms match.
const PV_OMIT_POSTING_DF_PCT: u64 = 90;
/// Store packed 4-bit quarter-position masks (2 postings/byte) for substantive terms
/// (`shard_df <= 42%`, `num_docs >= 64`) so rare/domain terms get ~10-content-word resolution
/// within each 40-word group without bloating index size on high-DF terms.
const PV_QMASK_MAX_DF_PCT: u64 = 42;

pub const GROUP_FLAG_TOOL: u8 = 0;
pub const GROUP_FLAG_USER: u8 = 1;
pub const GROUP_FLAG_PROSE: u8 = 2;
/// Optional sidecar session-card group appended strictly AFTER real trace groups in `passages.bin`.
/// Never eligible for `search_passages` localization or verbatim step-span citation resolution.
pub const GROUP_FLAG_CARD: u8 = 3;
const MAX_CARD_GROUPS_PER_DOC: usize = 8;

const PASSAGE_FP_SEED: u64 = 0x5041_5353_564f_5445; // "PASSVOTE"
const MIN_GROUP_WORDS: usize = 40;
const MAX_TARGET_WORDS: usize = 52;
const MAX_GROUPS_PER_DOC: usize = 384;
const HARD_MAX_GROUPS_PER_DOC: usize = 4096;
const NON_USER_STEP_HEAD_BYTES: usize = 5000;
const NON_USER_STEP_MID_BYTES: usize = 4000;
const NON_USER_STEP_TAIL_BYTES: usize = 3000;
const NON_USER_STEP_MAX_BYTES: usize =
    NON_USER_STEP_HEAD_BYTES + 2 * NON_USER_STEP_MID_BYTES + NON_USER_STEP_TAIL_BYTES;
const MAX_PASSAGES_RAW_BYTES: usize = 512 * 1024 * 1024;

// Scoring weights for Astra passage voting v2 (query-side).
const PV_ADJ1_WEIGHT: f32 = 0.75;
const PV_ADJ2_WEIGHT: f32 = 0.45;
const PV_COORD_ALPHA: f32 = 0.45;
const PV_IDF_POWER: f32 = 1.15;
// Poisson length-normalized passage-DF rescue for mega-sessions (`avg_dg >> 24`):
// terms with `doc_df > 75%` (not omitted in any shard) whose passage-level frequency
// `1 - exp(-(group_df / total_groups) * 24)` is <= 65% are rescued at 0.50x Poisson IDF
// so long-session `doc_df` saturation never deletes domain terms or their bigrams.
const PV_POISSON_REF_GROUPS: f64 = 24.0;
const PV_POISSON_RESCUE_MAX_FRAC: f64 = 0.65;
const PV_POISSON_RESCUE_WEIGHT: f32 = 0.50;
const PV_USER_MULT: f32 = 1.25;
const PV_PROSE_MULT: f32 = 1.05;
const PV_TOOL_MULT: f32 = 0.90;
const PV_SECOND_WEIGHT: f32 = 0.25;
const PV_THIRD_WEIGHT: f32 = 0.10;
const PV_USER_EXTRA_WEIGHT: f32 = 0.15;
const PV_USER_NOVEL_WEIGHT: f32 = 0.35;
const PV_DOC_NOVEL_WEIGHT: f32 = 0.35;
// IDF-weighted coordination multiplier for cross-session non-user novel query terms outside
// the winning passage (`top_bits[0]`): leaves single stray term matches at 1.0x while
// rewarding multi-part sessions that cover multiple distinct missing query terms elsewhere.
const PV_DOC_NOVEL_COORD: f32 = 0.35;
// Quadratic log extreme-value scope normalization for mega-sessions:
// scale `avg_doc_groups` by 0.75 (robust median estimator for heavy-tailed sessions) and
// clamp to [64, 200] so extreme mega-session tails cannot drag the reference upward and
// disarm hub damping, while leaving normal short sessions untouched.
const PV_SCOPE_ALPHA: f32 = 0.11;
const PV_SCOPE_REF_SCALE: f32 = 0.75;
const PV_SCOPE_MIN_REF_GROUPS: f32 = 64.0;
const PV_SCOPE_MAX_REF_GROUPS: f32 = 200.0;
// Bounded tight sub-group (quarter = ~10 content words, adjacent 2-quarter = ~20 content words)
// proximity bonus for multi-term co-location (`>= 2` distinct terms within <= 20-30 content words).
// Capped at `PV_TIGHT_CAP_RATIO * base_score` so a 2-word tight hit breaks ties cleanly without
// ever overriding a higher-coverage 3-group paragraph match.
const PV_TIGHT_ADJ1_WEIGHT: f32 = 0.70;
const PV_TIGHT_ADJ2_WEIGHT: f32 = 0.30;
const PV_TIGHT_COORD_ALPHA: f32 = 0.75;
const PV_TIGHT_SECOND_WEIGHT: f32 = 0.20;
const PV_TIGHT_USER_EXTRA_WEIGHT: f32 = 0.15;
const PV_TIGHT_IN_PASS: f32 = 0.30;
const PV_TIGHT_CAP_RATIO: f32 = 0.20;
// Scale-invariant sustained multi-term (>=3 / >=4 distinct query terms in non-adjacent
// 3-group windows) topical support: rewards sessions genuinely focused on the query topic
// across multiple passages while normalizing by session length (`dg / max(16, 0.5*avg_dg)`).
const PV_SUSTAINED_WEIGHT: f32 = 0.22;
const PV_SUSTAINED_REF_SCALE: f32 = 0.50;
const PV_SUSTAINED_MIN_REF_GROUPS: f32 = 16.0;
const PV_SUSTAINED_LEN_EXP: f32 = 0.85;
const PV_SUSTAINED_4TERM_BONUS: f32 = 0.75;

/// Sorted ASCII stopword list for passage content-word filtering.
const PASSAGE_STOPWORDS: &[&str] = &[
    "about", "above", "after", "again", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can",
    "could", "did", "do", "does", "doing", "done", "during", "each", "etc", "even", "false",
    "few", "for", "from", "get", "got", "had", "has", "have", "he", "her", "here", "him", "his",
    "how", "if", "in", "into", "is", "it", "its", "just", "like", "made", "make", "may", "me",
    "might", "more", "most", "much", "must", "my", "need", "new", "nil", "no", "none", "nor",
    "not", "now", "of", "off", "ok", "on", "one", "only", "onto", "or", "other", "our", "out",
    "over", "own", "per", "same", "shall", "she", "should", "so", "some", "still", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "true", "two", "under", "up", "us", "use", "used", "using", "very", "via",
    "want", "was", "way", "we", "well", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "yes", "you", "your",
];

#[inline]
pub fn is_passage_stopword(w: &str) -> bool {
    PASSAGE_STOPWORDS.binary_search(&w).is_ok()
}

#[inline]
fn is_double_consonant_undouble(b: &[u8]) -> bool {
    let n = b.len();
    if n < 3 {
        return false;
    }
    let last = b[n - 1];
    last == b[n - 2]
        && matches!(
            last,
            b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't'
        )
}

/// Deterministic lightweight English inflection folder for ASCII lowercase tokens.
/// Collapses regular plurals (`-s/-es/-ies`), verb tenses (`-ed/-ied/-ing`), `-ly`, `-er`,
/// `-ment`, `-ness`, `-ation`, and final silent `-e` so e.g. `deploy/deployed/deploying/deployment`,
/// `cache/caches/cached/caching`, `retry/retries/retried/retrying`, `validate/validated/validation`
/// share a single deterministic root without over-stemming short words.
pub fn fold_inflection(word: &str) -> String {
    if word.len() <= 3 || !word.is_ascii() {
        return word.to_owned();
    }
    let mut w = word.to_owned();

    // 1. Plural / 3rd-person singular / -ied normalization.
    if w.len() > 4 && w.ends_with("ies") {
        w.truncate(w.len() - 3);
        w.push('y');
    } else if w.len() > 4 && w.ends_with("ied") {
        w.truncate(w.len() - 3);
        w.push('y');
    } else if w.len() > 4
        && (w.ends_with("ches")
            || w.ends_with("shes")
            || w.ends_with("sses")
            || w.ends_with("xes")
            || w.ends_with("zes"))
    {
        w.truncate(w.len() - 2);
    } else if w.len() > 3
        && w.ends_with('s')
        && !(w.ends_with("ss")
            || w.ends_with("us")
            || w.ends_with("is")
            || w.ends_with("as")
            || w.ends_with("os"))
    {
        w.truncate(w.len() - 1);
    }

    // 2. One pass of regular derivational / verb suffixes.
    if w.len() > 7 && w.ends_with("ation") {
        // validation -> validat (matches validate/validated/validating)
        w.truncate(w.len() - 3);
    } else if w.len() > 6 && w.ends_with("ment") {
        w.truncate(w.len() - 4);
    } else if w.len() > 6 && w.ends_with("ness") {
        w.truncate(w.len() - 4);
    } else if w.len() > 5 && w.ends_with("ing") {
        w.truncate(w.len() - 3);
        if is_double_consonant_undouble(w.as_bytes()) {
            w.pop();
        }
    } else if w.len() > 4 && w.ends_with("ed") {
        w.truncate(w.len() - 2);
        if is_double_consonant_undouble(w.as_bytes()) {
            w.pop();
        }
    } else if w.len() > 5 && w.ends_with("ly") {
        w.truncate(w.len() - 2);
    } else if w.len() > 5 && w.ends_with("er") && !(w.ends_with("eer") || w.ends_with("ter")) {
        w.truncate(w.len() - 2);
        if is_double_consonant_undouble(w.as_bytes()) {
            w.pop();
        }
    }

    // 3. Final silent -e normalization so cache/cached/caching and parse/parsed/parsing align.
    if w.len() >= 4
        && w.ends_with('e')
        && !(w.ends_with("ee") || w.ends_with("ie") || w.ends_with("ye"))
    {
        w.pop();
    }

    w
}

#[inline]
pub fn passage_term_fp(folded_term: &str) -> u64 {
    hash64(PASSAGE_FP_SEED, folded_term.as_bytes())
}

#[inline]
fn is_pure_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

#[inline]
fn is_long_hex(s: &str) -> bool {
    s.len() >= 10
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Split an ASCII identifier segment on camelCase / PascalCase / acronym boundaries.
/// Example: `parseJsonlTrace` -> `["parse", "Jsonl", "Trace"]`, `HTTPServer` -> `["HTTP", "Server"]`.
fn emit_camel_parts<'a>(seg: &'a str, mut emit: impl FnMut(&'a str)) -> usize {
    let b = seg.as_bytes();
    let n = b.len();
    if n == 0 {
        return 0;
    }
    let mut start = 0usize;
    let mut count = 0usize;
    for i in 1..n {
        let prev = b[i - 1];
        let cur = b[i];
        let next = if i + 1 < n { b[i + 1] } else { 0 };
        let split = (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
            || (prev.is_ascii_uppercase()
                && cur.is_ascii_uppercase()
                && next.is_ascii_lowercase());
        if split {
            emit(&seg[start..i]);
            count += 1;
            start = i;
        }
    }
    emit(&seg[start..n]);
    count + 1
}

/// Emit deterministic folded content-word fingerprints for one raw token (preserving case for
/// camelCase splitting before lowercasing and inflection folding).
fn emit_raw_token_fps(raw: &str, emit: &mut impl FnMut(u64)) {
    if raw.len() < 2 || raw.len() > 64 {
        return;
    }
    if !raw.bytes().any(|b| b.is_ascii_alphabetic() || !b.is_ascii()) {
        return;
    }
    if raw.is_ascii() {
        let low = raw.to_ascii_lowercase();
        if is_pure_digits(&low) || is_long_hex(&low) {
            return;
        }
        let has_underscore = raw.contains('_');
        let mut emitted_part = false;
        for seg in raw.split('_') {
            if seg.len() < 2 {
                continue;
            }
            let seg_low = seg.to_ascii_lowercase();
            if is_pure_digits(&seg_low) || is_long_hex(&seg_low) {
                continue;
            }
            // Split camelCase parts if present.
            let mut n_camel = 0usize;
            emit_camel_parts(seg, |_| n_camel += 1);
            if n_camel > 1 {
                emit_camel_parts(seg, |cp| {
                    if cp.len() >= 2 {
                        let cl = cp.to_ascii_lowercase();
                        if !is_pure_digits(&cl) && !is_passage_stopword(&cl) {
                            let folded = fold_inflection(&cl);
                            if folded.len() >= 2 && !is_passage_stopword(&folded) {
                                emit(passage_term_fp(&folded));
                                emitted_part = true;
                            }
                        }
                    }
                });
            }
            // Also emit the segment itself (and alpha prefix if alpha+digit like `stage0`).
            if !is_passage_stopword(&seg_low) {
                let folded = fold_inflection(&seg_low);
                if folded.len() >= 2 && !is_passage_stopword(&folded) {
                    emit(passage_term_fp(&folded));
                    emitted_part = true;
                }
            }
            if seg_low.bytes().any(|b| b.is_ascii_digit()) {
                let alpha_prefix_len = seg_low
                    .bytes()
                    .take_while(|b| b.is_ascii_alphabetic())
                    .count();
                if alpha_prefix_len >= 3 && alpha_prefix_len < seg_low.len() {
                    let ap = &seg_low[..alpha_prefix_len];
                    if !is_passage_stopword(ap) {
                        let folded = fold_inflection(ap);
                        if folded.len() >= 2 && !is_passage_stopword(&folded) {
                            emit(passage_term_fp(&folded));
                            emitted_part = true;
                        }
                    }
                }
            }
        }
        // Keep compact snake_case identifiers whole as well so exact multi-part identifiers match.
        if has_underscore && low.len() <= 36 && !is_passage_stopword(&low) {
            emit(passage_term_fp(&low));
        } else if !has_underscore && !emitted_part && !is_passage_stopword(&low) {
            let folded = fold_inflection(&low);
            if folded.len() >= 2 && !is_passage_stopword(&folded) {
                emit(passage_term_fp(&folded));
            }
        }
        return;
    }

    // Unicode fallback.
    let low = raw.to_lowercase();
    if low.len() >= 2 && !is_passage_stopword(&low) {
        emit(passage_term_fp(&low));
    }
}

/// Scan raw text and emit folded content-word fingerprints in chronological order.
pub fn extract_text_folded_fps(text: &str, mut emit: impl FnMut(u64)) {
    if text.is_ascii() {
        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        while i < n {
            while i < n && !(b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if i > start {
                let raw = &text[start..i];
                emit_raw_token_fps(raw, &mut emit);
            }
        }
        return;
    }

    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() || ch == '_' {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            emit_raw_token_fps(&text[s..idx], &mut emit);
        }
    }
    if let Some(s) = start {
        emit_raw_token_fps(&text[s..], &mut emit);
    }
}

/// Extract folded content-word fingerprints from a user turn while skipping boilerplate tokens
/// flagged in `is_tmpl` (aligned 1-to-1 with `tokenize_primary`).
fn extract_user_text_folded_fps(text: &str, is_tmpl: &[bool], mut emit: impl FnMut(u64)) {
    let mut tok_idx = 0usize;
    if text.is_ascii() {
        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        while i < n {
            while i < n && !(b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let start = i;
            let mut has_alnum = false;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                if b[i].is_ascii_alphanumeric() {
                    has_alnum = true;
                }
                i += 1;
            }
            if i > start && has_alnum && (i - start) <= crate::text::MAX_TOKEN_BYTES {
                let skip = is_tmpl.get(tok_idx).copied().unwrap_or(false);
                tok_idx += 1;
                if !skip {
                    emit_raw_token_fps(&text[start..i], &mut emit);
                }
            }
        }
        return;
    }

    let mut start: Option<usize> = None;
    let mut has_alnum = false;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() || ch == '_' {
            if start.is_none() {
                start = Some(idx);
            }
            if ch.is_alphanumeric() {
                has_alnum = true;
            }
        } else if let Some(s) = start.take() {
            let raw = &text[s..idx];
            if has_alnum && raw.len() <= crate::text::MAX_TOKEN_BYTES {
                let skip = is_tmpl.get(tok_idx).copied().unwrap_or(false);
                tok_idx += 1;
                if !skip {
                    emit_raw_token_fps(raw, &mut emit);
                }
            }
            has_alnum = false;
        }
    }
    if let Some(s) = start {
        let raw = &text[s..];
        if has_alnum && raw.len() <= crate::text::MAX_TOKEN_BYTES {
            let skip = is_tmpl.get(tok_idx).copied().unwrap_or(false);
            if !skip {
                emit_raw_token_fps(raw, &mut emit);
            }
        }
    }
}

/// Hash an ordered adjacent folded content-word pair `(fp_a, fp_b)` into `[0, num_buckets)`.
#[inline]
pub fn bigram_bucket(fp_a: u64, fp_b: u64, num_buckets: u32) -> u32 {
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&fp_a.to_le_bytes());
    buf[8..].copy_from_slice(&fp_b.to_le_bytes());
    (hash64(BG_FP_SEED, &buf) as u32) & (num_buckets - 1)
}

/// Emit ordered leaf content-word fingerprints for one raw token (strict subset of
/// `emit_raw_token_fps` without duplicating compound whole tokens after their parts).
fn emit_bigram_leaf_fps(raw: &str, emit: &mut impl FnMut(u64)) {
    if raw.len() < 2 || raw.len() > 64 {
        return;
    }
    if !raw.bytes().any(|b| b.is_ascii_alphabetic() || !b.is_ascii()) {
        return;
    }
    if raw.is_ascii() {
        let low = raw.to_ascii_lowercase();
        if is_pure_digits(&low) || is_long_hex(&low) {
            return;
        }
        for seg in raw.split('_') {
            if seg.len() < 2 {
                continue;
            }
            let seg_low = seg.to_ascii_lowercase();
            if is_pure_digits(&seg_low) || is_long_hex(&seg_low) {
                continue;
            }
            let mut n_camel = 0usize;
            emit_camel_parts(seg, |_| n_camel += 1);
            if n_camel > 1 {
                emit_camel_parts(seg, |cp| {
                    if cp.len() >= 2 {
                        let cl = cp.to_ascii_lowercase();
                        if !is_pure_digits(&cl) && !is_passage_stopword(&cl) {
                            let folded = fold_inflection(&cl);
                            if folded.len() >= 2 && !is_passage_stopword(&folded) {
                                emit(passage_term_fp(&folded));
                            }
                        }
                    }
                });
            } else if !is_passage_stopword(&seg_low) {
                let folded = fold_inflection(&seg_low);
                if folded.len() >= 2 && !is_passage_stopword(&folded) {
                    emit(passage_term_fp(&folded));
                }
            }
        }
        return;
    }
    let low = raw.to_lowercase();
    if low.len() >= 2 && !is_passage_stopword(&low) {
        emit(passage_term_fp(&low));
    }
}

fn emit_token_into_bigrams(raw: &str, prev: &mut u64, out: &mut Vec<u32>) {
    emit_bigram_leaf_fps(raw, &mut |fp| {
        if *prev != 0 && fp != *prev {
            out.push(bigram_bucket(*prev, fp, BG_BUCKETS));
        }
        *prev = fp;
    });
}

fn scan_text_bigram_buckets(text: &str, out: &mut Vec<u32>) {
    let mut prev: u64 = 0;
    if text.is_ascii() {
        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        while i < n {
            while i < n && !(b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                if matches!(b[i], b'\n' | b'.' | b'?' | b'!' | b';') {
                    prev = 0;
                }
                i += 1;
            }
            let start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if i > start {
                emit_token_into_bigrams(&text[start..i], &mut prev, out);
            }
        }
        return;
    }
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() || ch == '_' {
            if start.is_none() {
                start = Some(idx);
            }
        } else {
            if let Some(s) = start.take() {
                emit_token_into_bigrams(&text[s..idx], &mut prev, out);
            }
            if matches!(ch, '\n' | '.' | '?' | '!' | ';') {
                prev = 0;
            }
        }
    }
    if let Some(s) = start {
        emit_token_into_bigrams(&text[s..], &mut prev, out);
    }
}

fn scan_user_bigram_buckets(text: &str, is_tmpl: &[bool], out: &mut Vec<u32>) {
    let mut tok_idx = 0usize;
    let mut prev: u64 = 0;
    if text.is_ascii() {
        let b = text.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        while i < n {
            while i < n && !(b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                if matches!(b[i], b'\n' | b'.' | b'?' | b'!' | b';') {
                    prev = 0;
                }
                i += 1;
            }
            let start = i;
            let mut has_alnum = false;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                if b[i].is_ascii_alphanumeric() {
                    has_alnum = true;
                }
                i += 1;
            }
            if i > start && has_alnum && (i - start) <= crate::text::MAX_TOKEN_BYTES {
                let skip = is_tmpl.get(tok_idx).copied().unwrap_or(false);
                tok_idx += 1;
                if skip {
                    prev = 0;
                } else {
                    emit_token_into_bigrams(&text[start..i], &mut prev, out);
                }
            }
        }
        return;
    }
    let mut start: Option<usize> = None;
    let mut has_alnum = false;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() || ch == '_' {
            if start.is_none() {
                start = Some(idx);
            }
            if ch.is_alphanumeric() {
                has_alnum = true;
            }
        } else {
            if let Some(s) = start.take() {
                let raw = &text[s..idx];
                if has_alnum && raw.len() <= crate::text::MAX_TOKEN_BYTES {
                    let skip = is_tmpl.get(tok_idx).copied().unwrap_or(false);
                    tok_idx += 1;
                    if skip {
                        prev = 0;
                    } else {
                        emit_token_into_bigrams(raw, &mut prev, out);
                    }
                }
                has_alnum = false;
            }
            if matches!(ch, '\n' | '.' | '?' | '!' | ';') {
                prev = 0;
            }
        }
    }
    if let Some(s) = start {
        let raw = &text[s..];
        if has_alnum && raw.len() <= crate::text::MAX_TOKEN_BYTES {
            let skip = is_tmpl.get(tok_idx).copied().unwrap_or(false);
            if !skip {
                emit_token_into_bigrams(raw, &mut prev, out);
            }
        }
    }
}

/// Extract sorted, deduplicated query term fingerprints (capped at 64 distinct terms).
pub fn extract_query_fps(q: &str) -> Vec<u64> {
    let mut fps = Vec::with_capacity(24);
    extract_text_folded_fps(q, |fp| fps.push(fp));
    fps.sort_unstable();
    fps.dedup();
    if fps.len() > 64 {
        fps.truncate(64);
    }
    fps
}

/// Extract ordered deduplicated query content-word bigrams `(ti_a, ti_b, bucket)` where
/// `ti_a` and `ti_b` index into `term_weights` (so bigram hits can be gated by exact unigram
/// presence in `doc_bits`, eliminating bucket hash collisions).
pub fn extract_query_bigrams(
    q: &str,
    term_weights: &[(u64, f32)],
    num_buckets: u32,
) -> Vec<(u8, u8, u32)> {
    if num_buckets == 0 || term_weights.len() < 2 {
        return Vec::new();
    }
    let active = term_weights.len().min(64);
    let mut seq: Vec<u64> = Vec::with_capacity(24);
    let mut push_leaf = |fp: u64| seq.push(fp);
    if q.is_ascii() {
        let b = q.as_bytes();
        let n = b.len();
        let mut i = 0usize;
        while i < n {
            while i < n && !(b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if i > start {
                emit_bigram_leaf_fps(&q[start..i], &mut push_leaf);
            }
        }
    } else {
        let mut start: Option<usize> = None;
        for (idx, ch) in q.char_indices() {
            if ch.is_alphanumeric() || ch == '_' {
                if start.is_none() {
                    start = Some(idx);
                }
            } else if let Some(s) = start.take() {
                emit_bigram_leaf_fps(&q[s..idx], &mut push_leaf);
            }
        }
        if let Some(s) = start {
            emit_bigram_leaf_fps(&q[s..], &mut push_leaf);
        }
    }
    if seq.len() < 2 {
        return Vec::new();
    }
    let find_ti = |fp: u64| -> Option<u8> {
        for i in 0..active {
            if term_weights[i].0 == fp {
                return Some(i as u8);
            }
        }
        None
    };
    let mut out: Vec<(u8, u8, u32)> = Vec::with_capacity(seq.len());
    for pair in seq.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if a == b {
            continue;
        }
        if let (Some(ta), Some(tb)) = (find_ti(a), find_ti(b)) {
            let bk = bigram_bucket(a, b, num_buckets);
            if !out.iter().any(|&(_, _, existing)| existing == bk) {
                out.push((ta, tb, bk));
            }
        }
    }
    out
}

/// Compute global IDF weights for query bigrams across one or more shards.
pub fn compute_bigram_weights(
    q_bgs: &[(u8, u8, u32)],
    global_bg_dfs: &[u32],
    total_docs: u32,
) -> Vec<(u8, u8, u32, f32)> {
    if total_docs == 0 || q_bgs.is_empty() || q_bgs.len() != global_bg_dfs.len() {
        return Vec::new();
    }
    let max_df = if total_docs >= 64 {
        ((total_docs as u64) * BG_QUERY_MAX_DF_PCT / 100).max(20) as u32
    } else {
        u32::MAX
    };
    let mut out = Vec::with_capacity(q_bgs.len());
    for (&(ta, tb, bk), &df) in q_bgs.iter().zip(global_bg_dfs.iter()) {
        if df == 0 || df > max_df {
            continue;
        }
        let w = crate::text::idf(total_docs, df);
        if w > 0.0 {
            out.push((ta, tb, bk, w));
        }
    }
    out
}

#[inline]
fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[inline]
fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Per-document extracted compact passage groups ready to append to a shard's `PassageIndexBuilder`.
#[derive(Debug, Clone, Default)]
pub struct DocPassageGroups {
    /// One byte per group: bits 0..2 = role flag (`USER`/`PROSE`/`TOOL`), bits 2..8 = unique term count (`1..=63`).
    pub group_meta: Vec<u8>,
    /// Sorted deduplicated `(folded_fp, qmask)` per group (`qmask` bits `0..4` = quarters `0..4`).
    pub group_fps: Vec<Vec<(u64, u8)>>,
    /// Sorted deduplicated adjacent content-word bigram bucket IDs (`USER` + `PROSE`, capped).
    pub doc_bigrams: Vec<u32>,
}

/// Segment one trace chronologically into small consecutive groups of folded content words
/// from user and assistant turns (capping giant non-user dumps and smoothly scaling group size
/// only on extreme mega-sessions so head, middle, and tail stay bounded within `MAX_GROUPS_PER_DOC`).
pub fn extract_doc_passage_groups(
    step_roles: &[String],
    step_texts: &[String],
    user_masks: &[Option<Vec<bool>>],
    repo: &str,
    is_tool_fn: impl Fn(&str, &str) -> bool,
) -> DocPassageGroups {
    extract_doc_passage_groups_with_card(step_roles, step_texts, user_masks, repo, None, is_tool_fn)
}

/// Same as [`extract_doc_passage_groups`], optionally appending synthetic sidecar session-card
/// groups tagged with [`GROUP_FLAG_CARD`] strictly AFTER all real trace groups (and adding card
/// bigrams at USER priority). Real trace groups `0..real_len` are 100% byte-identical.
pub fn extract_doc_passage_groups_with_card(
    step_roles: &[String],
    step_texts: &[String],
    user_masks: &[Option<Vec<bool>>],
    repo: &str,
    session_card: Option<&str>,
    is_tool_fn: impl Fn(&str, &str) -> bool,
) -> DocPassageGroups {
    // Estimate content-word count to pick a bounded group target size.
    let mut est_content_words: usize = 0;
    for (si, (role, text)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if text.is_empty()
            || (role == "system" && !crate::ingest::is_operational_system_prose_step(role, text))
        {
            continue;
        }
        if role == "user" {
            let distinct = user_masks[si]
                .as_deref()
                .map(|m| m.iter().filter(|&&b| !b).count())
                .unwrap_or(0);
            est_content_words += (distinct * 2) / 3;
        } else {
            let capped_len = text.len().min(NON_USER_STEP_MAX_BYTES);
            est_content_words += capped_len / 10;
        }
    }
    let target_words = (est_content_words / MAX_GROUPS_PER_DOC)
        .clamp(MIN_GROUP_WORDS, MAX_TARGET_WORDS);

    let mut group_meta: Vec<u8> = Vec::new();
    let mut group_fps: Vec<Vec<(u64, u8)>> = Vec::new();
    let mut cur_fps: Vec<(u64, u8)> = Vec::with_capacity(target_words + 16);
    let mut cur_flag: u8 = GROUP_FLAG_USER;
    let mut cur_raw_words: usize = 0;

    let dedup_fp_qmasks = |v: &mut Vec<(u64, u8)>| {
        v.sort_unstable_by_key(|&(fp, _)| fp);
        let mut w = 0usize;
        for r in 0..v.len() {
            let (fp, qm) = v[r];
            if w > 0 && v[w - 1].0 == fp {
                v[w - 1].1 |= qm;
            } else {
                v[w] = (fp, qm);
                w += 1;
            }
        }
        v.truncate(w);
    };

    let flush_group = |cur_fps: &mut Vec<(u64, u8)>,
                       cur_raw_words: &mut usize,
                       flag: u8,
                       group_meta: &mut Vec<u8>,
                       group_fps: &mut Vec<Vec<(u64, u8)>>| {
        if cur_fps.is_empty() {
            *cur_raw_words = 0;
            return;
        }
        dedup_fp_qmasks(cur_fps);
        let uniq_cnt = cur_fps.len().clamp(1, 63) as u8;
        let meta = (flag & 0x03) | (uniq_cnt << 2);
        group_meta.push(meta);
        group_fps.push(std::mem::take(cur_fps));
        *cur_raw_words = 0;
    };

    for (si, (role, text)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if text.is_empty()
            || (role == "system" && !crate::ingest::is_operational_system_prose_step(role, text))
        {
            continue;
        }
        let step_flag = if role == "user" || crate::ingest::is_operational_system_task_step(role, text) {
            GROUP_FLAG_USER
        } else if is_tool_fn(role, text) {
            GROUP_FLAG_TOOL
        } else {
            GROUP_FLAG_PROSE
        };

        // Flush on role transition (always isolate user turns cleanly; for prose<->tool flush if >=12 words).
        if !cur_fps.is_empty()
            && step_flag != cur_flag
            && (step_flag == GROUP_FLAG_USER
                || cur_flag == GROUP_FLAG_USER
                || cur_raw_words >= 12)
        {
            flush_group(
                &mut cur_fps,
                &mut cur_raw_words,
                cur_flag,
                &mut group_meta,
                &mut group_fps,
            );
        }
        if cur_fps.is_empty() {
            cur_flag = step_flag;
        }

        if role == "user" {
            let mask = user_masks[si].as_deref().unwrap_or(&[]);
            extract_user_text_folded_fps(text, mask, |fp| {
                let q_idx = ((cur_raw_words * 4) / target_words).min(3);
                cur_fps.push((fp, 1u8 << q_idx));
                cur_raw_words += 1;
                if cur_raw_words >= target_words && group_meta.len() < HARD_MAX_GROUPS_PER_DOC {
                    flush_group(
                        &mut cur_fps,
                        &mut cur_raw_words,
                        cur_flag,
                        &mut group_meta,
                        &mut group_fps,
                    );
                    cur_flag = step_flag;
                }
            });
        } else if text.len() > NON_USER_STEP_MAX_BYTES {
            let len = text.len();
            let head_end = floor_char_boundary(text, NON_USER_STEP_HEAD_BYTES);
            let tail_start = ceil_char_boundary(text, len - NON_USER_STEP_TAIL_BYTES);
            let m1_raw = (len / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m1_start = ceil_char_boundary(text, m1_raw.max(head_end));
            let m1_end = floor_char_boundary(
                text,
                (m1_start + NON_USER_STEP_MID_BYTES).min(tail_start),
            );
            let m2_raw = ((2 * len) / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m2_start = ceil_char_boundary(text, m2_raw.max(m1_end));
            let m2_end = floor_char_boundary(
                text,
                (m2_start + NON_USER_STEP_MID_BYTES).min(tail_start),
            );
            let windows: [&str; 4] = [
                &text[..head_end],
                if m1_end > m1_start { &text[m1_start..m1_end] } else { "" },
                if m2_end > m2_start { &text[m2_start..m2_end] } else { "" },
                &text[tail_start..],
            ];
            for (wi, slice) in windows.iter().enumerate() {
                if slice.is_empty() {
                    continue;
                }
                if wi > 0 && cur_raw_words >= 12 {
                    flush_group(
                        &mut cur_fps,
                        &mut cur_raw_words,
                        cur_flag,
                        &mut group_meta,
                        &mut group_fps,
                    );
                    cur_flag = step_flag;
                }
                extract_text_folded_fps(slice, |fp| {
                    let q_idx = ((cur_raw_words * 4) / target_words).min(3);
                    cur_fps.push((fp, 1u8 << q_idx));
                    cur_raw_words += 1;
                    if cur_raw_words >= target_words && group_meta.len() < HARD_MAX_GROUPS_PER_DOC
                    {
                        flush_group(
                            &mut cur_fps,
                            &mut cur_raw_words,
                            cur_flag,
                            &mut group_meta,
                            &mut group_fps,
                        );
                        cur_flag = step_flag;
                    }
                });
            }
        } else {
            let sys_cleaned;
            let eff_text: &str = if role == "system" && text.trim_start().starts_with("Message Type:") {
                sys_cleaned = crate::ingest::strip_system_message_labels(text);
                sys_cleaned.as_str()
            } else {
                text.as_str()
            };
            extract_text_folded_fps(eff_text, |fp| {
                let q_idx = ((cur_raw_words * 4) / target_words).min(3);
                cur_fps.push((fp, 1u8 << q_idx));
                cur_raw_words += 1;
                if cur_raw_words >= target_words && group_meta.len() < HARD_MAX_GROUPS_PER_DOC {
                    flush_group(
                        &mut cur_fps,
                        &mut cur_raw_words,
                        cur_flag,
                        &mut group_meta,
                        &mut group_fps,
                    );
                    cur_flag = step_flag;
                }
            });
        }
    }

    flush_group(
        &mut cur_fps,
        &mut cur_raw_words,
        cur_flag,
        &mut group_meta,
        &mut group_fps,
    );

    // Attach repo fingerprints to group 0 quarter 0 (or create a small group 0 if doc only has repo).
    if !repo.is_empty() {
        let mut repo_fps: Vec<(u64, u8)> = Vec::new();
        extract_text_folded_fps(repo, |fp| repo_fps.push((fp, 0x01)));
        if !repo_fps.is_empty() {
            if let Some(first) = group_fps.first_mut() {
                first.extend_from_slice(&repo_fps);
                dedup_fp_qmasks(first);
                let flag = group_meta[0] & 0x03;
                let uniq_cnt = first.len().clamp(1, 63) as u8;
                group_meta[0] = flag | (uniq_cnt << 2);
            } else {
                dedup_fp_qmasks(&mut repo_fps);
                let uniq_cnt = repo_fps.len().clamp(1, 63) as u8;
                group_meta.push(GROUP_FLAG_USER | (uniq_cnt << 2));
                group_fps.push(repo_fps);
            }
        }
    }

    // Extract adjacent folded content-word bigrams from USER (boilerplate-stripped) + PROSE turns,
    // prioritizing USER turns first and keeping head+tail of PROSE when capping at MAX_BIGRAMS_PER_DOC.
    let mut u_bgs: Vec<u32> = Vec::new();
    let mut p_bgs: Vec<u32> = Vec::new();
    for (si, (role, text)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if text.is_empty()
            || (role == "system" && !crate::ingest::is_operational_system_prose_step(role, text))
        {
            continue;
        }
        if role == "user" {
            let mask = user_masks[si].as_deref().unwrap_or(&[]);
            scan_user_bigram_buckets(text, mask, &mut u_bgs);
        } else if crate::ingest::is_operational_system_task_step(role, text) {
            let cleaned = crate::ingest::strip_system_message_labels(text);
            scan_text_bigram_buckets(&cleaned, &mut u_bgs);
        } else if !is_tool_fn(role, text) {
            if text.len() > BG_PROSE_HEAD_BYTES + BG_PROSE_TAIL_BYTES {
                let h_end = floor_char_boundary(text, BG_PROSE_HEAD_BYTES);
                let t_start = ceil_char_boundary(text, text.len() - BG_PROSE_TAIL_BYTES);
                scan_text_bigram_buckets(&text[..h_end], &mut p_bgs);
                if t_start > h_end {
                    scan_text_bigram_buckets(&text[t_start..], &mut p_bgs);
                }
            } else {
                scan_text_bigram_buckets(text, &mut p_bgs);
            }
        }
    }
    if !repo.is_empty() {
        scan_text_bigram_buckets(repo, &mut u_bgs);
    }
    if let Some(card) = session_card.map(str::trim).filter(|s| !s.is_empty()) {
        // Append up to MAX_CARD_GROUPS_PER_DOC synthetic GROUP_FLAG_CARD groups strictly
        // AFTER all real trace groups so real group indices and verbatim citations never shift.
        let mut card_fps: Vec<(u64, u8)> = Vec::with_capacity(MIN_GROUP_WORDS + 16);
        let mut card_raw_words: usize = 0;
        let mut card_groups_added: usize = 0;
        extract_text_folded_fps(card, |fp| {
            if card_groups_added >= MAX_CARD_GROUPS_PER_DOC {
                return;
            }
            let q_idx = ((card_raw_words * 4) / MIN_GROUP_WORDS).min(3);
            card_fps.push((fp, 1u8 << q_idx));
            card_raw_words += 1;
            if card_raw_words >= MIN_GROUP_WORDS {
                flush_group(
                    &mut card_fps,
                    &mut card_raw_words,
                    GROUP_FLAG_CARD,
                    &mut group_meta,
                    &mut group_fps,
                );
                card_groups_added += 1;
            }
        });
        if card_groups_added < MAX_CARD_GROUPS_PER_DOC && !card_fps.is_empty() {
            flush_group(
                &mut card_fps,
                &mut card_raw_words,
                GROUP_FLAG_CARD,
                &mut group_meta,
                &mut group_fps,
            );
        }
        scan_text_bigram_buckets(card, &mut u_bgs);
    }
    // Preserve head + tail if either stream exceeds budget before deduping.
    let cap_head_tail = |v: &mut Vec<u32>, cap: usize| {
        if v.len() <= cap {
            return;
        }
        // First deduplicate while preserving chronological order? Fast hash/sort or keep head+tail!
        // Keep first half + last half so both early (r4) and late (r5) passages are preserved.
        let half = cap / 2;
        let tail_start = v.len() - (cap - half);
        v.copy_within(tail_start.., half);
        v.truncate(cap);
    };
    // Deduplicate user bigrams preserving order? Sorting user bigrams (usually <=300) is clean.
    u_bgs.sort_unstable();
    u_bgs.dedup();
    if u_bgs.len() > MAX_BIGRAMS_PER_DOC {
        u_bgs.truncate(MAX_BIGRAMS_PER_DOC);
    }
    let rem = MAX_BIGRAMS_PER_DOC.saturating_sub(u_bgs.len());
    let mut doc_bigrams = u_bgs;
    if rem > 0 && !p_bgs.is_empty() {
        cap_head_tail(&mut p_bgs, rem * 2);
        p_bgs.sort_unstable();
        p_bgs.dedup();
        if p_bgs.len() > rem {
            // Even stride over unique prose bigrams if still > rem.
            let step_len = p_bgs.len();
            let mut strided = Vec::with_capacity(rem);
            for k in 0..rem {
                strided.push(p_bgs[(k * step_len) / rem]);
            }
            p_bgs = strided;
        }
        doc_bigrams.extend_from_slice(&p_bgs);
        doc_bigrams.sort_unstable();
        doc_bigrams.dedup();
    }

    DocPassageGroups {
        group_meta,
        group_fps,
        doc_bigrams,
    }
}

/// Compact per-shard sparse passage-voting index (`passages.bin`).
#[derive(Debug, Clone)]
pub struct PassageIndex {
    pub num_docs: u32,
    pub num_groups: u32,
    pub avg_group_len: f32,
    /// `len == num_docs + 1`, non-decreasing group index bounds per doc.
    pub doc_group_starts: Vec<u32>,
    /// `len == num_groups`, owning `doc_idx` for each `gid` (reconstructed on load).
    pub group_doc_ids: Vec<u32>,
    /// `len == num_groups`, packed `(flag & 0x03) | ((uniq_len.clamp(1,63) as u8) << 2)`.
    pub group_meta: Vec<u8>,
    /// Sorted ascending 64-bit folded term fingerprints.
    pub fps: Vec<u64>,
    /// Per-fingerprint document frequency within this shard.
    pub doc_dfs: Vec<u32>,
    /// `len == fps.len() + 1`, byte ranges into `postings`.
    pub post_offsets: Vec<u32>,
    /// Concatenated delta-varint `gid` posting lists (1 posting per `(fp, gid)`).
    pub postings: Vec<u8>,
    /// `len == fps.len() + 1` for v2+ (empty for v1), byte ranges into `qmasks`.
    pub qmask_offsets: Vec<u32>,
    /// Concatenated nibble-packed 4-bit quarter-position masks (2 postings/byte) for v2+.
    pub qmasks: Vec<u8>,
    /// Number of bigram hash buckets for v3 (0 for v1/v2).
    pub bg_buckets: u32,
    /// Per-doc indexed bigram count for v3 (`len == num_docs`).
    pub bg_doc_lens: Vec<u16>,
    /// Per-bucket doc frequency for v3 (`len == bg_buckets`).
    pub bg_bucket_dfs: Vec<u32>,
    /// Per-bucket byte offsets into `bg_postings` (`len == bg_buckets + 1`).
    pub bg_post_offsets: Vec<u32>,
    /// Concatenated delta-varint `doc_id` posting lists for v3 bigrams.
    pub bg_postings: Vec<u8>,
}

impl PassageIndex {
    #[inline]
    pub fn term_doc_df(&self, fp: u64) -> u32 {
        match self.fps.binary_search(&fp) {
            Ok(idx) => self.doc_dfs[idx],
            Err(_) => 0,
        }
    }

    /// Return `(doc_df, group_df, posting_omitted)` for folded fingerprint `fp`.
    /// `group_df` is the exact count of varint-encoded passage postings (each varint ends with
    /// a byte whose MSB is 0), computed directly from `postings` at zero extra storage.
    #[inline]
    pub fn term_doc_and_group_df(&self, fp: u64) -> (u32, u32, bool) {
        match self.fps.binary_search(&fp) {
            Ok(idx) => {
                let ddf = self.doc_dfs[idx];
                let lo = self.post_offsets[idx] as usize;
                let hi = self.post_offsets[idx + 1] as usize;
                let sl = self.postings.get(lo..hi).unwrap_or(&[]);
                if sl.is_empty() {
                    (ddf, 0, ddf > 0)
                } else {
                    let gdf = sl.iter().filter(|&&b| (b & 0x80) == 0).count() as u32;
                    (ddf, gdf, false)
                }
            }
            Err(_) => (0, 0, false),
        }
    }

    #[inline]
    pub fn has_qmasks(&self) -> bool {
        !self.qmasks.is_empty() && self.qmask_offsets.len() == self.fps.len() + 1
    }

    #[inline]
    pub fn has_bigrams(&self) -> bool {
        self.bg_buckets > 0 && self.bg_post_offsets.len() == (self.bg_buckets as usize) + 1
    }

    #[inline]
    pub fn bg_bucket_df(&self, bucket: u32) -> u32 {
        self.bg_bucket_dfs.get(bucket as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn bg_posting_slice(&self, bucket: u32) -> Option<&[u8]> {
        let b = bucket as usize;
        if b + 1 >= self.bg_post_offsets.len() {
            return None;
        }
        let lo = self.bg_post_offsets[b] as usize;
        let hi = self.bg_post_offsets[b + 1] as usize;
        let sl = self.bg_postings.get(lo..hi)?;
        if sl.is_empty() { None } else { Some(sl) }
    }

    #[inline]
    pub fn posting_slice(&self, fp: u64) -> Option<&[u8]> {
        let idx = self.fps.binary_search(&fp).ok()?;
        let lo = self.post_offsets[idx] as usize;
        let hi = self.post_offsets[idx + 1] as usize;
        let sl = self.postings.get(lo..hi)?;
        if sl.is_empty() { None } else { Some(sl) }
    }

    #[inline]
    pub fn posting_and_qmask_slices(&self, fp: u64) -> Option<(&[u8], Option<&[u8]>)> {
        let idx = self.fps.binary_search(&fp).ok()?;
        let lo = self.post_offsets[idx] as usize;
        let hi = self.post_offsets[idx + 1] as usize;
        let sl = self.postings.get(lo..hi)?;
        if sl.is_empty() {
            return None;
        }
        let qm = if self.qmask_offsets.len() == self.fps.len() + 1 {
            let qlo = self.qmask_offsets[idx] as usize;
            let qhi = self.qmask_offsets[idx + 1] as usize;
            let qsl = self.qmasks.get(qlo..qhi)?;
            if qsl.is_empty() { None } else { Some(qsl) }
        } else {
            None
        };
        Some((sl, qm))
    }
}

struct TermBuildEntry {
    doc_df: u32,
    last_doc: u32,
    gids: Vec<u32>,
    qmasks: Vec<u8>,
}

/// Incremental builder for a shard's `PassageIndex`.
pub struct PassageIndexBuilder {
    doc_group_starts: Vec<u32>,
    group_meta: Vec<u8>,
    total_group_len: u64,
    terms: FpMap<TermBuildEntry>,
    bg_doc_lens: Vec<u16>,
    bg_lists: Vec<Vec<u32>>,
}

impl PassageIndexBuilder {
    pub fn new() -> Self {
        Self {
            doc_group_starts: vec![0],
            group_meta: Vec::new(),
            total_group_len: 0,
            terms: FpMap::default(),
            bg_doc_lens: Vec::new(),
            bg_lists: Vec::new(),
        }
    }

    pub fn push_doc(&mut self, doc_idx: u32, doc_groups: DocPassageGroups) {
        let doc_bigrams = doc_groups.doc_bigrams;
        self.bg_doc_lens.push(doc_bigrams.len().min(u16::MAX as usize) as u16);
        if !doc_bigrams.is_empty() {
            if self.bg_lists.is_empty() {
                self.bg_lists = vec![Vec::new(); BG_BUCKETS as usize];
            }
            for bk in doc_bigrams {
                let list = &mut self.bg_lists[bk as usize];
                if list.last().copied() != Some(doc_idx) {
                    list.push(doc_idx);
                }
            }
        }
        let base_gid = self.group_meta.len() as u32;
        for (local_g, (meta, fps)) in doc_groups
            .group_meta
            .into_iter()
            .zip(doc_groups.group_fps.into_iter())
            .enumerate()
        {
            let gid = base_gid + local_g as u32;
            self.group_meta.push(meta);
            self.total_group_len += (meta >> 2) as u64;
            for (fp, qm) in fps {
                self.terms
                    .entry(fp)
                    .and_modify(|e| {
                        if e.last_doc != doc_idx {
                            e.doc_df += 1;
                            e.last_doc = doc_idx;
                        }
                        e.gids.push(gid);
                        e.qmasks.push(qm);
                    })
                    .or_insert_with(|| TermBuildEntry {
                        doc_df: 1,
                        last_doc: doc_idx,
                        gids: vec![gid],
                        qmasks: vec![qm],
                    });
            }
        }
        self.doc_group_starts.push(self.group_meta.len() as u32);
    }

    pub fn finish(self, num_docs: u32) -> PassageIndex {
        let num_groups = self.group_meta.len() as u32;
        let avg_group_len = if num_groups > 0 && self.total_group_len > 0 {
            self.total_group_len as f32 / num_groups as f32
        } else {
            24.0
        };
        let max_group_df = if num_groups >= 128 {
            num_groups / 2
        } else {
            num_groups
        };

        let mut entries: Vec<(u64, u32, Vec<u32>, Vec<u8>)> = self
            .terms
            .into_iter()
            .filter(|(_, e)| !e.gids.is_empty() && (e.gids.len() as u32) <= max_group_df)
            .map(|(fp, e)| (fp, e.doc_df, e.gids, e.qmasks))
            .collect();
        entries.sort_unstable_by_key(|e| e.0);

        let num_terms = entries.len();
        let mut fps = Vec::with_capacity(num_terms);
        let mut doc_dfs = Vec::with_capacity(num_terms);
        let mut post_offsets = Vec::with_capacity(num_terms + 1);
        let mut postings = Vec::new();
        let mut qmask_offsets = Vec::with_capacity(num_terms + 1);
        let mut qmasks_packed = Vec::new();
        post_offsets.push(0u32);
        qmask_offsets.push(0u32);

        let omit_df_thresh = if num_docs >= 64 {
            ((num_docs as u64) * PV_OMIT_POSTING_DF_PCT / 100) as u32
        } else {
            u32::MAX
        };
        let qmask_df_thresh = if num_docs >= 64 {
            ((num_docs as u64) * PV_QMASK_MAX_DF_PCT / 100) as u32
        } else {
            u32::MAX
        };

        for (fp, doc_df, gids, qms) in entries {
            fps.push(fp);
            doc_dfs.push(doc_df);
            if doc_df > omit_df_thresh {
                post_offsets.push(postings.len() as u32);
                qmask_offsets.push(qmasks_packed.len() as u32);
                continue;
            }
            let mut prev = 0u32;
            for (i, g) in gids.into_iter().enumerate() {
                let delta = if i == 0 { g } else { g - prev };
                prev = g;
                write_varint_u32(delta, &mut postings);
            }
            if doc_df <= qmask_df_thresh {
                let mut qi = 0usize;
                while qi + 1 < qms.len() {
                    qmasks_packed.push((qms[qi] & 0x0F) | ((qms[qi + 1] & 0x0F) << 4));
                    qi += 2;
                }
                if qi < qms.len() {
                    qmasks_packed.push(qms[qi] & 0x0F);
                }
            }
            post_offsets.push(postings.len() as u32);
            qmask_offsets.push(qmasks_packed.len() as u32);
        }

        let group_doc_ids = build_group_doc_ids(&self.doc_group_starts, num_groups as usize);

        let (bg_buckets, bg_doc_lens, bg_bucket_dfs, bg_post_offsets, bg_postings) =
            if !self.bg_lists.is_empty() && num_docs > 0 {
                let nb = BG_BUCKETS as usize;
                let max_bg_df = if num_docs >= 64 {
                    ((num_docs as u64) * BG_OMIT_DF_PCT / 100).max(20) as u32
                } else {
                    u32::MAX
                };
                let mut dfs = vec![0u32; nb];
                let mut offs = Vec::with_capacity(nb + 1);
                let mut posts = Vec::new();
                offs.push(0u32);
                for (bk, list) in self.bg_lists.into_iter().enumerate() {
                    let df = list.len() as u32;
                    dfs[bk] = df;
                    if df > 0 && df <= max_bg_df {
                        let mut prev = 0u32;
                        for (i, d) in list.into_iter().enumerate() {
                            let delta = if i == 0 { d } else { d - prev };
                            prev = d;
                            write_varint_u32(delta, &mut posts);
                        }
                    }
                    offs.push(posts.len() as u32);
                }
                (BG_BUCKETS, self.bg_doc_lens, dfs, offs, posts)
            } else {
                (0u32, Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };

        PassageIndex {
            num_docs,
            num_groups,
            avg_group_len,
            doc_group_starts: self.doc_group_starts,
            group_doc_ids,
            group_meta: self.group_meta,
            fps,
            doc_dfs,
            post_offsets,
            postings,
            qmask_offsets,
            qmasks: qmasks_packed,
            bg_buckets,
            bg_doc_lens,
            bg_bucket_dfs,
            bg_post_offsets,
            bg_postings,
        }
    }
}

fn build_group_doc_ids(doc_group_starts: &[u32], num_groups: usize) -> Vec<u32> {
    let mut out = vec![0u32; num_groups];
    let nd = doc_group_starts.len().saturating_sub(1);
    for di in 0..nd {
        let lo = (doc_group_starts[di] as usize).min(num_groups);
        let hi = (doc_group_starts[di + 1] as usize).min(num_groups);
        for slot in &mut out[lo..hi] {
            *slot = di as u32;
        }
    }
    out
}

pub fn encode_passage_index(pidx: &PassageIndex) -> Result<Vec<u8>> {
    let num_terms = pidx.fps.len() as u32;
    let mut raw = Vec::with_capacity(
        pidx.doc_group_starts.len() * 2
            + pidx.group_meta.len()
            + pidx.fps.len() * 12
            + pidx.postings.len()
            + 64,
    );

    // 1. doc_group_starts (delta-varint u32, len = num_docs + 1)
    let mut prev_s = 0u32;
    for (i, &s) in pidx.doc_group_starts.iter().enumerate() {
        let delta = if i == 0 { s } else { s - prev_s };
        prev_s = s;
        write_varint_u32(delta, &mut raw);
    }

    // 2. group_meta (num_groups raw bytes)
    raw.extend_from_slice(&pidx.group_meta);

    // 3. Sorted fps (delta-varint u64)
    let mut prev_fp = 0u64;
    for (i, &fp) in pidx.fps.iter().enumerate() {
        let delta = if i == 0 { fp } else { fp - prev_fp };
        prev_fp = fp;
        write_varint_u64(delta, &mut raw);
    }

    // 4. doc_dfs (varint u32)
    for &df in &pidx.doc_dfs {
        write_varint_u32(df, &mut raw);
    }

    // 5. posting byte lengths (varint u32)
    for i in 0..pidx.fps.len() {
        let len = pidx.post_offsets[i + 1] - pidx.post_offsets[i];
        write_varint_u32(len, &mut raw);
    }

    // 6. postings blob length + bytes
    write_varint_u32(pidx.postings.len() as u32, &mut raw);
    raw.extend_from_slice(&pidx.postings);

    // 7. v2+ quarter-position nibble stream + v3 bucketed adjacent bigram stream
    let ver = if pidx.has_qmasks() || pidx.has_bigrams() {
        for i in 0..pidx.fps.len() {
            let len = if pidx.qmask_offsets.len() == pidx.fps.len() + 1 {
                pidx.qmask_offsets[i + 1] - pidx.qmask_offsets[i]
            } else {
                0
            };
            write_varint_u32(len, &mut raw);
        }
        write_varint_u32(pidx.qmasks.len() as u32, &mut raw);
        raw.extend_from_slice(&pidx.qmasks);
        if pidx.has_bigrams() {
            write_varint_u32(pidx.bg_buckets, &mut raw);
            for &dl in &pidx.bg_doc_lens {
                write_varint_u32(dl as u32, &mut raw);
            }
            let nb = pidx.bg_buckets as usize;
            for b in 0..nb {
                write_varint_u32(pidx.bg_bucket_dfs[b], &mut raw);
            }
            for b in 0..nb {
                let blen = pidx.bg_post_offsets[b + 1] - pidx.bg_post_offsets[b];
                write_varint_u32(blen, &mut raw);
            }
            write_varint_u32(pidx.bg_postings.len() as u32, &mut raw);
            raw.extend_from_slice(&pidx.bg_postings);
            PASSAGES_VERSION
        } else {
            2u32
        }
    } else {
        1u32
    };

    let comp = codec::compress(&raw, 9)?;
    let mut out = Vec::with_capacity(28 + comp.len());
    out.extend_from_slice(MAGIC_PASSAGES);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&pidx.num_docs.to_le_bytes());
    out.extend_from_slice(&pidx.num_groups.to_le_bytes());
    out.extend_from_slice(&num_terms.to_le_bytes());
    out.extend_from_slice(&pidx.avg_group_len.to_le_bytes());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

pub fn decode_passage_index(bytes: &[u8]) -> Result<PassageIndex> {
    if bytes.len() < 28 {
        return Err(Error::Format("truncated passages.bin header".into()));
    }
    if &bytes[0..4] != MAGIC_PASSAGES {
        return Err(Error::Format("bad passages.bin magic".into()));
    }
    let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if ver == 0 || ver > PASSAGES_VERSION {
        return Err(Error::Format(format!("unsupported passages.bin version {ver}")));
    }
    let num_docs = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let num_groups = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let num_terms = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let avg_group_len = f32::from_le_bytes(bytes[20..24].try_into().unwrap());
    let raw_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    if raw_len > MAX_PASSAGES_RAW_BYTES {
        return Err(Error::Format("passages.bin raw_len exceeds limit".into()));
    }
    let raw = codec::decompress(&bytes[28..], raw_len)?;
    let mut pos = 0usize;

    let starts_len = (num_docs as usize) + 1;
    let mut doc_group_starts = Vec::with_capacity(starts_len);
    let mut acc_s = 0u32;
    for i in 0..starts_len {
        let d = read_varint_u32_checked(&raw, &mut pos)?;
        acc_s = if i == 0 { d } else { acc_s.saturating_add(d) };
        doc_group_starts.push(acc_s);
    }

    let ng = num_groups as usize;
    if pos + ng > raw.len() {
        return Err(Error::Format("truncated passages.bin group_meta".into()));
    }
    let group_meta = raw[pos..pos + ng].to_vec();
    pos += ng;

    let mut fps = Vec::with_capacity(num_terms);
    let mut acc_fp = 0u64;
    for i in 0..num_terms {
        let d = read_varint_u64_checked(&raw, &mut pos)?;
        acc_fp = if i == 0 { d } else { acc_fp.wrapping_add(d) };
        fps.push(acc_fp);
    }

    let mut doc_dfs = Vec::with_capacity(num_terms);
    for _ in 0..num_terms {
        doc_dfs.push(read_varint_u32_checked(&raw, &mut pos)?);
    }

    let mut post_offsets = Vec::with_capacity(num_terms + 1);
    let mut off = 0u32;
    post_offsets.push(0u32);
    for _ in 0..num_terms {
        let len = read_varint_u32_checked(&raw, &mut pos)?;
        off = off.saturating_add(len);
        post_offsets.push(off);
    }

    let post_bytes_len = read_varint_u32_checked(&raw, &mut pos)? as usize;
    if pos + post_bytes_len > raw.len() {
        return Err(Error::Format("truncated passages.bin postings".into()));
    }
    let postings = raw[pos..pos + post_bytes_len].to_vec();
    pos += post_bytes_len;

    let (qmask_offsets, qmasks) = if ver >= 2 {
        let mut qoffs = Vec::with_capacity(num_terms + 1);
        let mut qoff = 0u32;
        qoffs.push(0u32);
        for _ in 0..num_terms {
            let len = read_varint_u32_checked(&raw, &mut pos)?;
            qoff = qoff.saturating_add(len);
            qoffs.push(qoff);
        }
        let qm_len = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if pos + qm_len > raw.len() {
            return Err(Error::Format("truncated passages.bin qmasks".into()));
        }
        let qm_vec = raw[pos..pos + qm_len].to_vec();
        pos += qm_len;
        (qoffs, qm_vec)
    } else {
        (Vec::new(), Vec::new())
    };
    let (bg_buckets, bg_doc_lens, bg_bucket_dfs, bg_post_offsets, bg_postings) = if ver >= 3 {
        let nb = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if nb > 1 << 20 {
            return Err(Error::Format("passages.bin bg_buckets exceeds limit".into()));
        }
        let mut dlens = Vec::with_capacity(num_docs as usize);
        for _ in 0..num_docs {
            dlens.push(read_varint_u32_checked(&raw, &mut pos)?.min(u16::MAX as u32) as u16);
        }
        let mut bdfs = Vec::with_capacity(nb);
        for _ in 0..nb {
            bdfs.push(read_varint_u32_checked(&raw, &mut pos)?);
        }
        let mut boffs = Vec::with_capacity(nb + 1);
        let mut boff = 0u32;
        boffs.push(0u32);
        for _ in 0..nb {
            let blen = read_varint_u32_checked(&raw, &mut pos)?;
            boff = boff.saturating_add(blen);
            boffs.push(boff);
        }
        let bplen = read_varint_u32_checked(&raw, &mut pos)? as usize;
        if pos + bplen > raw.len() {
            return Err(Error::Format("truncated passages.bin bg_postings".into()));
        }
        let bposts = raw[pos..pos + bplen].to_vec();
        (nb as u32, dlens, bdfs, boffs, bposts)
    } else {
        (0u32, Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };
    let group_doc_ids = build_group_doc_ids(&doc_group_starts, ng);

    Ok(PassageIndex {
        num_docs,
        num_groups,
        avg_group_len,
        doc_group_starts,
        group_doc_ids,
        group_meta,
        fps,
        doc_dfs,
        post_offsets,
        postings,
        qmask_offsets,
        qmasks,
        bg_buckets,
        bg_doc_lens,
        bg_bucket_dfs,
        bg_post_offsets,
        bg_postings,
    })
}

#[derive(Clone, Copy)]
struct DocVoteAcc {
    /// Top 3 non-adjacent (`|g_a - g_b| >= 2`) window scores `(score, gid)` sorted DESC.
    top: [(f32, u32); 3],
    /// Matched 3-group window bitmasks corresponding to `top[0..3]`.
    top_bits: [u64; 3],
    /// Best window score anchored at a `GROUP_FLAG_USER` group.
    best_user: f32,
    /// Union of query-term bits matched anywhere in the document.
    doc_bits: u64,
    /// Union of query-term bits matched in `GROUP_FLAG_USER` groups of the document.
    user_bits: u64,
    /// Top 2 non-adjacent tight-quarter multi-term proximity scores `(score, gid)` sorted DESC.
    tight_top: [(f32, u32); 2],
    /// Best tight-quarter multi-term score anchored at a `GROUP_FLAG_USER` group.
    tight_best_user: f32,
    /// Non-adjacent (`gid` gap >= 2) window counts with >= 3 and >= 4 distinct query terms.
    multi3_cnt: u32,
    multi4_cnt: u32,
    last_m3_gid: u32,
    last_m4_gid: u32,
}

impl Default for DocVoteAcc {
    #[inline]
    fn default() -> Self {
        Self {
            top: [(0.0, 0); 3],
            top_bits: [0; 3],
            best_user: 0.0,
            doc_bits: 0,
            user_bits: 0,
            tight_top: [(0.0, 0); 2],
            tight_best_user: 0.0,
            multi3_cnt: 0,
            multi4_cnt: 0,
            last_m3_gid: u32::MAX,
            last_m4_gid: u32::MAX,
        }
    }
}

impl DocVoteAcc {
    #[inline]
    fn clear(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn record(&mut self, gid: u32, sc: f32, b0: u64, win_bits: u64, is_user: bool) {
        self.doc_bits |= b0;
        let pop = win_bits.count_ones();
        if pop >= 3 {
            if self.last_m3_gid == u32::MAX || gid.abs_diff(self.last_m3_gid) >= 2 {
                self.multi3_cnt += 1;
                self.last_m3_gid = gid;
            }
            if pop >= 4 && (self.last_m4_gid == u32::MAX || gid.abs_diff(self.last_m4_gid) >= 2) {
                self.multi4_cnt += 1;
                self.last_m4_gid = gid;
            }
        }
        if is_user {
            self.user_bits |= b0;
            if sc > self.best_user {
                self.best_user = sc;
            }
        }
        // If adjacent (distance <= 1) to an existing slot, only upgrade that slot in-place
        // so one hot local passage never double-counts into `top[1]` or `top[2]`.
        for i in 0..3 {
            if self.top[i].0 > 0.0 && gid.abs_diff(self.top[i].1) <= 1 {
                if sc > self.top[i].0 {
                    self.top[i] = (sc, gid);
                    self.top_bits[i] = win_bits;
                    let mut j = i;
                    while j > 0 && self.top[j].0 > self.top[j - 1].0 {
                        self.top.swap(j, j - 1);
                        self.top_bits.swap(j, j - 1);
                        j -= 1;
                    }
                }
                return;
            }
        }
        if sc > self.top[2].0 {
            self.top[2] = (sc, gid);
            self.top_bits[2] = win_bits;
            if self.top[2].0 > self.top[1].0 {
                self.top.swap(2, 1);
                self.top_bits.swap(2, 1);
                if self.top[1].0 > self.top[0].0 {
                    self.top.swap(1, 0);
                    self.top_bits.swap(1, 0);
                }
            }
        }
    }

    #[inline]
    fn record_tight(&mut self, gid: u32, tsc: f32, is_user: bool) {
        if tsc <= 0.0 {
            return;
        }
        if is_user && tsc > self.tight_best_user {
            self.tight_best_user = tsc;
        }
        for i in 0..2 {
            if self.tight_top[i].0 > 0.0 && gid.abs_diff(self.tight_top[i].1) <= 1 {
                if tsc > self.tight_top[i].0 {
                    self.tight_top[i] = (tsc, gid);
                    if i == 1 && self.tight_top[1].0 > self.tight_top[0].0 {
                        self.tight_top.swap(1, 0);
                    }
                }
                return;
            }
        }
        if tsc > self.tight_top[1].0 {
            self.tight_top[1] = (tsc, gid);
            if self.tight_top[1].0 > self.tight_top[0].0 {
                self.tight_top.swap(1, 0);
            }
        }
    }

    #[inline]
    fn final_score(&self, w_idfs: &[f32; 64], doc_groups: u32, eff_avg_dg: f32) -> f32 {
        let dg = doc_groups.max(1) as f32;
        let mut s = self.top[0].0
            + PV_SECOND_WEIGHT * self.top[1].0
            + PV_THIRD_WEIGHT * self.top[2].0
            + PV_USER_EXTRA_WEIGHT * self.best_user;
        let top0 = self.top_bits[0];
        let novel_user = self.user_bits & !top0;
        if novel_user != 0 {
            let (su, _) = sum_max_bits_weight(novel_user, w_idfs);
            s += PV_USER_NOVEL_WEIGHT * su;
        }
        let novel_doc = (self.doc_bits & !top0) & !self.user_bits;
        if novel_doc != 0 {
            let (sd, md) = sum_max_bits_weight(novel_doc, w_idfs);
            let damp = 1.0 / (1.0 + 0.20 * (dg / 16.0).ln().max(0.0));
            let coord_d = if md > 1e-6 {
                1.0 + PV_DOC_NOVEL_COORD * ((sd / md).max(1.0) - 1.0)
            } else {
                1.0
            };
            s += PV_DOC_NOVEL_WEIGHT * sd * coord_d * damp;
        }
        let mut ts = if self.tight_top[0].0 > 0.0 {
            self.tight_top[0].0
                + PV_TIGHT_SECOND_WEIGHT * self.tight_top[1].0
                + PV_TIGHT_USER_EXTRA_WEIGHT * self.tight_best_user
        } else {
            0.0
        };
        if self.multi3_cnt > 1 && self.top[0].0 > 1e-6 {
            let extra3 = (self.multi3_cnt - 1) as f32;
            let extra4 = self.multi4_cnt.saturating_sub(1) as f32;
            let len_ref = (eff_avg_dg * PV_SUSTAINED_REF_SCALE).max(PV_SUSTAINED_MIN_REF_GROUPS);
            let len_fac = (dg / len_ref).max(1.0).powf(PV_SUSTAINED_LEN_EXP);
            let eff_extra = extra3 + PV_SUSTAINED_4TERM_BONUS * extra4;
            let sus_bonus = (PV_SUSTAINED_WEIGHT * self.top[0].0 * (1.0 + eff_extra / len_fac).ln())
                .min(s);
            s += sus_bonus;
        }
        let ref_dg = (eff_avg_dg * PV_SCOPE_REF_SCALE)
            .clamp(PV_SCOPE_MIN_REF_GROUPS, PV_SCOPE_MAX_REF_GROUPS);
        let excess_ln = (dg / ref_dg).max(1.0).ln();
        if excess_ln > 0.0 {
            let denom = 1.0 + PV_SCOPE_ALPHA * excess_ln * excess_ln;
            s /= denom;
            ts /= denom;
        }
        if ts > 0.0 {
            s += (PV_TIGHT_IN_PASS * ts).min(PV_TIGHT_CAP_RATIO * s);
        }
        s
    }
}

struct PassageVoteScratch {
    g_bits: Vec<u64>,
    g_bits16: Vec<u16>,
    g_q64: Vec<u64>,
    g_qbits: Vec<[u64; 4]>,
    touched_gids: Vec<u32>,
    scored: Vec<(u32, f32)>,
    doc_bits: Vec<u64>,
    touched_docs: Vec<u32>,
    bg_scores: Vec<f32>,
    bg_counts: Vec<u16>,
    bg_touched: Vec<u32>,
    bg_scored: Vec<(u32, f32)>,
    dirty: bool,
}

thread_local! {
    static PV_SCRATCH: RefCell<PassageVoteScratch> = const {
        RefCell::new(PassageVoteScratch {
            g_bits: Vec::new(),
            g_bits16: Vec::new(),
            g_q64: Vec::new(),
            g_qbits: Vec::new(),
            touched_gids: Vec::new(),
            scored: Vec::new(),
            doc_bits: Vec::new(),
            touched_docs: Vec::new(),
            bg_scores: Vec::new(),
            bg_counts: Vec::new(),
            bg_touched: Vec::new(),
            bg_scored: Vec::new(),
            dirty: false,
        })
    };
}

/// Compute query-side passage-voting term weights from global document frequencies.
/// Skips near-universal terms (`df > 75%`) when `>= 2` rarer terms exist, and sharpens
/// IDF via `PV_IDF_POWER`.
pub fn compute_passage_term_weights(
    q_fps: &[u64],
    global_dfs: &[u32],
    total_docs: u32,
) -> Vec<(u64, f32)> {
    if total_docs == 0 || q_fps.is_empty() || q_fps.len() != global_dfs.len() {
        return Vec::new();
    }
    let df_75 = ((total_docs as u64) * 75 / 100) as u32;
    let count_le_75 = global_dfs.iter().filter(|&&df| df > 0 && df <= df_75).count();
    let max_df = if count_le_75 >= 2 { df_75 } else { u32::MAX };
    const META_WORDS: &[&str] = &[
        "session",
        "conversation",
        "chat",
        "transcript",
        "whether",
        "across",
        "against",
        "instead",
        "earlier",
        "without",
    ];
    let mut meta_fps = [0u64; 10];
    for (i, &mw) in META_WORDS.iter().enumerate() {
        meta_fps[i] = passage_term_fp(&fold_inflection(mw));
    }
    let is_meta = |fp: u64| meta_fps.contains(&fp);

    let mut non_meta_matched = 0usize;
    for (&fp, &df) in q_fps.iter().zip(global_dfs.iter()) {
        if df > 0 && df <= max_df && !is_meta(fp) {
            non_meta_matched += 1;
        }
    }
    let damp_meta = non_meta_matched >= 3;

    let mut out = Vec::with_capacity(q_fps.len());
    for (&fp, &df) in q_fps.iter().zip(global_dfs.iter()) {
        if df == 0 || df > max_df {
            continue;
        }
        let mut w = crate::text::idf(total_docs, df).powf(PV_IDF_POWER);
        if damp_meta && is_meta(fp) {
            w *= 0.25;
        }
        out.push((fp, w));
    }
    out
}

/// Compute query-side passage-voting term weights from global document and passage frequencies.
///
/// Preserves exact `doc_df <= 75%` weighting (`doc_idf^1.15`) on all stores, and rescues
/// `doc_df > 75%` terms (whose postings were not omitted in any shard) when their Poisson
/// length-normalized passage frequency `1 - exp(-(group_df / total_groups) * 24)` is `<= 65%`.
/// Zero storage overhead: `group_df` is counted directly from existing `passages.bin` postings.
pub fn compute_passage_term_weights_with_groups(
    q_fps: &[u64],
    global_doc_dfs: &[u32],
    global_group_dfs: &[u32],
    any_omitted: &[bool],
    total_docs: u32,
    total_groups: u64,
) -> Vec<(u64, f32)> {
    if total_docs == 0
        || total_groups == 0
        || q_fps.is_empty()
        || q_fps.len() != global_doc_dfs.len()
        || q_fps.len() != global_group_dfs.len()
        || q_fps.len() != any_omitted.len()
    {
        return Vec::new();
    }

    let df_75 = ((total_docs as u64) * 75 / 100) as u32;
    let td_f = total_docs as f64;
    let tg_f = total_groups as f64;
    let poisson_eff_frac = |i: usize| -> f64 {
        let df_f = (global_doc_dfs[i] as f64) / td_f;
        let p_g = (global_group_dfs[i] as f64) / tg_f;
        let pois_f = 1.0 - (-p_g * PV_POISSON_REF_GROUPS).exp();
        df_f.min(pois_f)
    };
    let term_passes = |i: usize, strict_filter: bool| -> bool {
        if any_omitted[i] || global_doc_dfs[i] == 0 || global_group_dfs[i] == 0 {
            return false;
        }
        if !strict_filter {
            return true;
        }
        global_doc_dfs[i] <= df_75 || poisson_eff_frac(i) <= PV_POISSON_RESCUE_MAX_FRAC
    };
    let count_ok = (0..q_fps.len()).filter(|&i| term_passes(i, true)).count();
    let use_strict = count_ok >= 2;

    const META_WORDS: &[&str] = &[
        "session",
        "conversation",
        "chat",
        "transcript",
        "whether",
        "across",
        "against",
        "instead",
        "earlier",
        "without",
    ];
    let mut meta_fps = [0u64; 10];
    for (i, &mw) in META_WORDS.iter().enumerate() {
        meta_fps[i] = passage_term_fp(&fold_inflection(mw));
    }
    let is_meta = |fp: u64| meta_fps.contains(&fp);

    let mut non_meta_matched = 0usize;
    for i in 0..q_fps.len() {
        if term_passes(i, use_strict) && !is_meta(q_fps[i]) {
            non_meta_matched += 1;
        }
    }
    let damp_meta = non_meta_matched >= 3;

    let mut out = Vec::with_capacity(q_fps.len());
    for i in 0..q_fps.len() {
        if !term_passes(i, use_strict) {
            continue;
        }
        let ddf = global_doc_dfs[i];
        let mut w = if ddf <= df_75 {
            crate::text::idf(total_docs, ddf).powf(PV_IDF_POWER)
        } else {
            let ef = poisson_eff_frac(i);
            let eff_df = (ef * td_f).max(0.5);
            let p_idf = (1.0 + (td_f - eff_df + 0.5) / (eff_df + 0.5)).ln() as f32;
            PV_POISSON_RESCUE_WEIGHT * p_idf.powf(PV_IDF_POWER)
        };
        if damp_meta && is_meta(q_fps[i]) {
            w *= 0.25;
        }
        if w > 0.0 {
            out.push((q_fps[i], w));
        }
    }
    out
}

#[inline(always)]
fn sum_max_bits_weight(mut bits: u64, w_idfs: &[f32]) -> (f32, f32) {
    let mut sum = 0.0f32;
    let mut mx = 0.0f32;
    while bits != 0 {
        let tz = bits.trailing_zeros() as usize;
        let w = w_idfs[tz];
        sum += w;
        if w > mx {
            mx = w;
        }
        bits &= bits - 1;
    }
    (sum, mx)
}

#[inline(always)]
fn eval_group_window(
    b0: u64,
    b_left: u64,
    b_right: u64,
    gm: u8,
    inv_avg_gl: f32,
    w_idfs: &[f32; 64],
) -> (f32, bool) {
    let raw_sc = if (b0 & (b0 - 1)) == 0 && (b_left | b_right) == 0 {
        w_idfs[b0.trailing_zeros() as usize]
    } else {
        let (s0, m0) = sum_max_bits_weight(b0, w_idfs);
        let (s_adj1, m_adj1, s_adj2, m_adj2) = match (b_left != 0, b_right != 0) {
            (false, false) => (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            (true, false) => {
                let (sl, ml) = sum_max_bits_weight(b_left, w_idfs);
                (sl, ml, 0.0, 0.0)
            }
            (false, true) => {
                let (sr, mr) = sum_max_bits_weight(b_right, w_idfs);
                (sr, mr, 0.0, 0.0)
            }
            (true, true) => {
                let (sl, ml) = sum_max_bits_weight(b_left, w_idfs);
                let (sr, mr) = sum_max_bits_weight(b_right, w_idfs);
                if sr > sl {
                    let b_other = b_left & !b_right;
                    let (so, mo) = if b_other != 0 {
                        sum_max_bits_weight(b_other, w_idfs)
                    } else {
                        (0.0, 0.0)
                    };
                    (sr, mr, so, mo)
                } else {
                    let b_other = b_right & !b_left;
                    let (so, mo) = if b_other != 0 {
                        sum_max_bits_weight(b_other, w_idfs)
                    } else {
                        (0.0, 0.0)
                    };
                    (sl, ml, so, mo)
                }
            }
        };
        let s_tot = s0 + PV_ADJ1_WEIGHT * s_adj1 + PV_ADJ2_WEIGHT * s_adj2;
        let max_w = m0.max(m_adj1).max(m_adj2).max(1e-6);
        let eff_c = (s_tot / max_w).max(1.0);
        let coord = 1.0 + PV_COORD_ALPHA * (eff_c - 1.0);
        s_tot * coord
    };

    let flag = gm & 0x03;
    let g_len = ((gm >> 2) as f32).max(1.0);
    let role_mult = match flag {
        GROUP_FLAG_USER | GROUP_FLAG_CARD => PV_USER_MULT,
        GROUP_FLAG_PROSE => PV_PROSE_MULT,
        _ => PV_TOOL_MULT,
    };
    let len_norm = 0.60 + g_len * inv_avg_gl;
    (
        raw_sc * role_mult / len_norm,
        flag == GROUP_FLAG_USER || flag == GROUP_FLAG_CARD,
    )
}

/// Score tight multi-term (`>= 2` distinct terms) co-location across the 4 ~10-content-word
/// quarters of group `g` (and immediate cross-boundary quarters `prev_q3`, `next_q0`).
#[inline(always)]
fn eval_group_tight(
    qs: [u64; 4],
    b0: u64,
    prev_q3: u64,
    next_q0: u64,
    gm: u8,
    inv_avg_gl: f32,
    w_idfs: &[f32; 64],
) -> f32 {
    if (b0 & (b0 - 1)) == 0 && ((prev_q3 | next_q0) & !b0) == 0 {
        return 0.0;
    }

    let mut best_raw = 0.0f32;
    for qi in 0..4 {
        let c = qs[qi];
        if c == 0 {
            continue;
        }
        let ql = (if qi == 0 { prev_q3 } else { qs[qi - 1] }) & !c;
        let qr = (if qi == 3 { next_q0 } else { qs[qi + 1] }) & !c;
        if (c & (c - 1)) == 0 && (ql | qr) == 0 {
            continue;
        }
        let (s0, m0) = sum_max_bits_weight(c, w_idfs);
        let (s_a1, m_a1, s_a2, m_a2) = match (ql != 0, qr != 0) {
            (false, false) => (0.0f32, 0.0f32, 0.0f32, 0.0f32),
            (true, false) => {
                let (sl, ml) = sum_max_bits_weight(ql, w_idfs);
                (sl, ml, 0.0, 0.0)
            }
            (false, true) => {
                let (sr, mr) = sum_max_bits_weight(qr, w_idfs);
                (sr, mr, 0.0, 0.0)
            }
            (true, true) => {
                let (sl, ml) = sum_max_bits_weight(ql, w_idfs);
                let (sr, mr) = sum_max_bits_weight(qr, w_idfs);
                if sr > sl {
                    let b_o = ql & !qr;
                    let (so, mo) = if b_o != 0 {
                        sum_max_bits_weight(b_o, w_idfs)
                    } else {
                        (0.0, 0.0)
                    };
                    (sr, mr, so, mo)
                } else {
                    let b_o = qr & !ql;
                    let (so, mo) = if b_o != 0 {
                        sum_max_bits_weight(b_o, w_idfs)
                    } else {
                        (0.0, 0.0)
                    };
                    (sl, ml, so, mo)
                }
            }
        };
        let s_tot = s0 + PV_TIGHT_ADJ1_WEIGHT * s_a1 + PV_TIGHT_ADJ2_WEIGHT * s_a2;
        let max_w = m0.max(m_a1).max(m_a2).max(1e-6);
        let eff_c = (s_tot / max_w).max(1.0);
        let coord = 1.0 + PV_TIGHT_COORD_ALPHA * (eff_c - 1.0);
        let raw = s_tot * coord;
        if raw > best_raw {
            best_raw = raw;
        }
    }
    if best_raw <= 0.0 {
        return 0.0;
    }
    let flag = gm & 0x03;
    let g_len = ((gm >> 2) as f32).max(1.0);
    let role_mult = match flag {
        GROUP_FLAG_USER | GROUP_FLAG_CARD => PV_USER_MULT,
        GROUP_FLAG_PROSE => PV_PROSE_MULT,
        _ => PV_TOOL_MULT,
    };
    let len_norm = 0.70 + 0.75 * g_len * inv_avg_gl;
    best_raw * role_mult / len_norm
}

/// Score Astra passage votes on a single shard using precomputed global `(fp, w_idf)` weights
/// (at most 64 distinct folded query terms), global `avg_group_len`, and global `avg_doc_groups`.
///
/// Exact warm == cold bit parity and `dense16 == sparse` parity: zero-alloc thread-local scratch,
/// panic-safe reset, deterministic `(score DESC, doc_id ASC)` ordering.
pub fn score_passage_votes(
    meta: &StoreMeta,
    pidx: &PassageIndex,
    term_weights: &[(u64, f32)],
    global_avg_group_len: f32,
    global_avg_doc_groups: f32,
    k: usize,
) -> Vec<Hit> {
    score_passage_votes_and_bigrams(
        meta, pidx, term_weights, &[], global_avg_group_len, global_avg_doc_groups, k, 0
    ).0
}

#[allow(clippy::too_many_arguments)]
pub fn score_passage_votes_and_bigrams(
    meta: &StoreMeta,
    pidx: &PassageIndex,
    term_weights: &[(u64, f32)],
    bigram_weights: &[(u8, u8, u32, f32)],
    global_avg_group_len: f32,
    global_avg_doc_groups: f32,
    k: usize,
    bg_k: usize,
) -> (Vec<Hit>, Vec<Hit>) {
    let n_docs = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(pidx.num_docs as usize);
    let ng = (pidx.num_groups as usize)
        .min(pidx.group_doc_ids.len())
        .min(pidx.group_meta.len());
    if k == 0 || n_docs == 0 || ng == 0 || term_weights.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let active_terms = term_weights.len().min(64);
    let eff_avg_gl = if global_avg_group_len > 0.0 {
        global_avg_group_len
    } else {
        pidx.avg_group_len.max(1.0)
    };
    let eff_avg_dg = if global_avg_doc_groups > 0.0 {
        global_avg_doc_groups
    } else {
        (pidx.num_groups as f32 / pidx.num_docs.max(1) as f32).max(1.0)
    };
    let inv_avg_gl = 0.40f32 / eff_avg_gl.max(1.0);
    let has_qmasks = pidx.has_qmasks();

    let mut w_idfs = [0.0f32; 64];
    let mut slices: [Option<&[u8]>; 64] = [None; 64];
    let mut qm_slices: [Option<&[u8]>; 64] = [None; 64];
    let mut total_post_bytes: usize = 0;
    for i in 0..active_terms {
        w_idfs[i] = term_weights[i].1;
        if let Some((sl, qmsl)) = pidx.posting_and_qmask_slices(term_weights[i].0) {
            total_post_bytes += sl.len();
            slices[i] = Some(sl);
            qm_slices[i] = qmsl;
        }
    }
    if total_post_bytes == 0 {
        return (Vec::new(), Vec::new());
    }

    let use_dense16 = active_terms <= 16
        && total_post_bytes >= (ng / 6).max(16384)
        && pidx.doc_group_starts.len() > n_docs;

    PV_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.dirty {
            sc.g_bits.fill(0);
            sc.g_bits16.fill(0);
            sc.g_q64.fill(0);
            sc.g_qbits.fill([0u64; 4]);
            sc.touched_gids.clear();
            sc.doc_bits.fill(0);
            sc.touched_docs.clear();
            sc.bg_scores.fill(0.0);
            sc.bg_counts.fill(0);
            sc.bg_touched.clear();
            sc.dirty = false;
        }
        sc.scored.clear();
        sc.bg_scored.clear();
        let want_bg = bg_k > 0 && !bigram_weights.is_empty() && pidx.has_bigrams();
        if want_bg && sc.doc_bits.len() < n_docs {
            sc.doc_bits.resize(n_docs, 0);
        }
        sc.dirty = true;

        if use_dense16 && has_qmasks {
            if sc.g_q64.len() < ng {
                sc.g_q64.resize(ng, 0);
            }
            let PassageVoteScratch {
                g_q64,
                scored,
                doc_bits,
                touched_docs,
                dirty,
                ..
            } = &mut *sc;

            for ti in 0..active_terms {
                let Some(slice) = slices[ti] else {
                    continue;
                };
                let mut lut = [0u64; 16];
                for qm in 0..16usize {
                    let mut v = 0u64;
                    if (qm & 1) != 0 { v |= 1u64 << ti; }
                    if (qm & 2) != 0 { v |= 1u64 << (16 + ti); }
                    if (qm & 4) != 0 { v |= 1u64 << (32 + ti); }
                    if (qm & 8) != 0 { v |= 1u64 << (48 + ti); }
                    lut[qm] = v;
                }
                let qmsl = qm_slices[ti];
                let mut pos = 0usize;
                let mut gid = 0u32;
                let mut first = true;
                let mut pi = 0usize;
                while pos < slice.len() {
                    let delta = read_varint_u32(slice, &mut pos);
                    gid = if first {
                        first = false;
                        delta
                    } else {
                        gid.saturating_add(delta)
                    };
                    let g = gid as usize;
                    if g >= ng {
                        break;
                    }
                    let qm = if let Some(qbytes) = qmsl {
                        let byte = qbytes.get(pi >> 1).copied().unwrap_or(0xFF);
                        if (pi & 1) == 0 { byte & 0x0F } else { byte >> 4 }
                    } else {
                        0x0F
                    };
                    g_q64[g] |= lut[qm as usize];
                    pi += 1;
                }
            }

            let starts = &pidx.doc_group_starts;
            let gmeta = &pidx.group_meta;
            #[inline(always)]
            fn unpack_b0(w: u64) -> u64 {
                (w | (w >> 16) | (w >> 32) | (w >> 48)) & 0xFFFF
            }
            for di in 0..n_docs {
                let lo = (starts[di] as usize).min(ng);
                let hi = (starts[di + 1] as usize).min(ng);
                if lo >= hi {
                    continue;
                }
                let mut acc = DocVoteAcc::default();
                let mut touched = false;
                let mut g = lo;
                while g + 4 <= hi {
                    if (g_q64[g] | g_q64[g + 1] | g_q64[g + 2] | g_q64[g + 3]) == 0 {
                        g += 4;
                        continue;
                    }
                    let end = g + 4;
                    while g < end {
                        let w = g_q64[g];
                        if w != 0 {
                            touched = true;
                            let qs = [
                                w & 0xFFFF,
                                (w >> 16) & 0xFFFF,
                                (w >> 32) & 0xFFFF,
                                (w >> 48) & 0xFFFF,
                            ];
                            let b0 = qs[0] | qs[1] | qs[2] | qs[3];
                            let is_card = (gmeta[g] & 0x03) == GROUP_FLAG_CARD;
                            let (b_left, prev_q3) = if g > lo
                                && ((gmeta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                            {
                                let wl = g_q64[g - 1];
                                if wl != 0 {
                                    (unpack_b0(wl) & !b0, (wl >> 48) & 0xFFFF)
                                } else {
                                    (0, 0)
                                }
                            } else {
                                (0, 0)
                            };
                            let (b_right, next_q0) = if g + 1 < hi
                                && ((gmeta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                            {
                                let wr = g_q64[g + 1];
                                if wr != 0 {
                                    (unpack_b0(wr) & !b0, wr & 0xFFFF)
                                } else {
                                    (0, 0)
                                }
                            } else {
                                (0, 0)
                            };
                            let (win_sc, is_u) =
                                eval_group_window(b0, b_left, b_right, gmeta[g], inv_avg_gl, &w_idfs);
                            acc.record(g as u32, win_sc, b0, b0 | b_left | b_right, is_u);
                            let tsc = eval_group_tight(
                                qs,
                                b0,
                                prev_q3,
                                next_q0,
                                gmeta[g],
                                inv_avg_gl,
                                &w_idfs,
                            );
                            acc.record_tight(g as u32, tsc, is_u);
                        }
                        g += 1;
                    }
                }
                while g < hi {
                    let w = g_q64[g];
                    if w != 0 {
                        touched = true;
                        let qs = [
                            w & 0xFFFF,
                            (w >> 16) & 0xFFFF,
                            (w >> 32) & 0xFFFF,
                            (w >> 48) & 0xFFFF,
                        ];
                        let b0 = qs[0] | qs[1] | qs[2] | qs[3];
                        let is_card = (gmeta[g] & 0x03) == GROUP_FLAG_CARD;
                        let (b_left, prev_q3) = if g > lo
                            && ((gmeta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                        {
                            let wl = g_q64[g - 1];
                            if wl != 0 {
                                (unpack_b0(wl) & !b0, (wl >> 48) & 0xFFFF)
                            } else {
                                (0, 0)
                            }
                        } else {
                            (0, 0)
                        };
                        let (b_right, next_q0) = if g + 1 < hi
                            && ((gmeta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                        {
                            let wr = g_q64[g + 1];
                            if wr != 0 {
                                (unpack_b0(wr) & !b0, wr & 0xFFFF)
                            } else {
                                (0, 0)
                            }
                        } else {
                            (0, 0)
                        };
                        let (win_sc, is_u) =
                            eval_group_window(b0, b_left, b_right, gmeta[g], inv_avg_gl, &w_idfs);
                        acc.record(g as u32, win_sc, b0, b0 | b_left | b_right, is_u);
                        let tsc = eval_group_tight(
                            qs,
                            b0,
                            prev_q3,
                            next_q0,
                            gmeta[g],
                            inv_avg_gl,
                            &w_idfs,
                        );
                        acc.record_tight(g as u32, tsc, is_u);
                    }
                    g += 1;
                }
                if touched {
                    g_q64[lo..hi].fill(0);
                    if want_bg {
                        doc_bits[di] = acc.top_bits[0];
                        touched_docs.push(di as u32);
                    }
                    let mut real_hi = hi;
                    while real_hi > lo && (gmeta[real_hi - 1] & 0x03) == GROUP_FLAG_CARD {
                        real_hi -= 1;
                    }
                    let real_dg = (real_hi - lo).max(1) as u32;
                    let fs = acc.final_score(&w_idfs, real_dg, eff_avg_dg);
                    if fs > 0.0 {
                        scored.push((di as u32, fs));
                    }
                }
            }
            *dirty = false;
        } else if use_dense16 {
            if sc.g_bits16.len() < ng {
                sc.g_bits16.resize(ng, 0);
            }
            let PassageVoteScratch {
                g_bits16,
                scored,
                doc_bits,
                touched_docs,
                dirty,
                ..
            } = &mut *sc;

            for ti in 0..active_terms {
                let Some(slice) = slices[ti] else {
                    continue;
                };
                let bit = 1u16 << ti;
                let mut pos = 0usize;
                let mut gid = 0u32;
                let mut first = true;
                while pos < slice.len() {
                    let delta = read_varint_u32(slice, &mut pos);
                    gid = if first {
                        first = false;
                        delta
                    } else {
                        gid.saturating_add(delta)
                    };
                    let g = gid as usize;
                    if g >= ng {
                        break;
                    }
                    g_bits16[g] |= bit;
                }
            }

            let starts = &pidx.doc_group_starts;
            let gmeta = &pidx.group_meta;
            for di in 0..n_docs {
                let lo = (starts[di] as usize).min(ng);
                let hi = (starts[di + 1] as usize).min(ng);
                if lo >= hi {
                    continue;
                }
                let mut acc = DocVoteAcc::default();
                let mut touched = false;
                let mut g = lo;
                while g + 4 <= hi {
                    if (g_bits16[g] | g_bits16[g + 1] | g_bits16[g + 2] | g_bits16[g + 3]) == 0 {
                        g += 4;
                        continue;
                    }
                    let end = g + 4;
                    while g < end {
                        let b0 = g_bits16[g] as u64;
                        if b0 != 0 {
                            touched = true;
                            let is_card = (gmeta[g] & 0x03) == GROUP_FLAG_CARD;
                            let b_left = if g > lo
                                && ((gmeta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                            {
                                (g_bits16[g - 1] as u64) & !b0
                            } else {
                                0
                            };
                            let b_right = if g + 1 < hi
                                && ((gmeta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                            {
                                (g_bits16[g + 1] as u64) & !b0
                            } else {
                                0
                            };
                            let (win_sc, is_u) =
                                eval_group_window(b0, b_left, b_right, gmeta[g], inv_avg_gl, &w_idfs);
                            acc.record(g as u32, win_sc, b0, b0 | b_left | b_right, is_u);
                        }
                        g += 1;
                    }
                }
                while g < hi {
                    let b0 = g_bits16[g] as u64;
                    if b0 != 0 {
                        touched = true;
                        let is_card = (gmeta[g] & 0x03) == GROUP_FLAG_CARD;
                        let b_left = if g > lo
                            && ((gmeta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                        {
                            (g_bits16[g - 1] as u64) & !b0
                        } else {
                            0
                        };
                        let b_right = if g + 1 < hi
                            && ((gmeta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                        {
                            (g_bits16[g + 1] as u64) & !b0
                        } else {
                            0
                        };
                        let (win_sc, is_u) =
                            eval_group_window(b0, b_left, b_right, gmeta[g], inv_avg_gl, &w_idfs);
                        acc.record(g as u32, win_sc, b0, b0 | b_left | b_right, is_u);
                    }
                    g += 1;
                }
                if touched {
                    g_bits16[lo..hi].fill(0);
                    if want_bg {
                        doc_bits[di] = acc.top_bits[0];
                        touched_docs.push(di as u32);
                    }
                    let mut real_hi = hi;
                    while real_hi > lo && (gmeta[real_hi - 1] & 0x03) == GROUP_FLAG_CARD {
                        real_hi -= 1;
                    }
                    let real_dg = (real_hi - lo).max(1) as u32;
                    let fs = acc.final_score(&w_idfs, real_dg, eff_avg_dg);
                    if fs > 0.0 {
                        scored.push((di as u32, fs));
                    }
                }
            }
            *dirty = false;
        } else if has_qmasks {
            if sc.g_bits.len() < ng {
                sc.g_bits.resize(ng, 0);
            }
            if sc.g_qbits.len() < ng {
                sc.g_qbits.resize(ng, [0u64; 4]);
            }
            let PassageVoteScratch {
                g_bits,
                g_qbits,
                touched_gids,
                scored,
                doc_bits,
                touched_docs,
                dirty,
                ..
            } = &mut *sc;

            for ti in 0..active_terms {
                let Some(slice) = slices[ti] else {
                    continue;
                };
                let bit = 1u64 << ti;
                let qmsl = qm_slices[ti];
                let mut pos = 0usize;
                let mut gid = 0u32;
                let mut first = true;
                let mut pi = 0usize;
                while pos < slice.len() {
                    let delta = read_varint_u32(slice, &mut pos);
                    gid = if first {
                        first = false;
                        delta
                    } else {
                        gid.saturating_add(delta)
                    };
                    let g = gid as usize;
                    if g >= ng {
                        break;
                    }
                    let prev = g_bits[g];
                    if prev == 0 {
                        touched_gids.push(gid);
                    }
                    g_bits[g] = prev | bit;
                    let qm = if let Some(qbytes) = qmsl {
                        let byte = qbytes.get(pi >> 1).copied().unwrap_or(0xFF);
                        if (pi & 1) == 0 { byte & 0x0F } else { byte >> 4 }
                    } else {
                        0x0F
                    };
                    let qb = &mut g_qbits[g];
                    if (qm & 1) != 0 { qb[0] |= bit; }
                    if (qm & 2) != 0 { qb[1] |= bit; }
                    if (qm & 4) != 0 { qb[2] |= bit; }
                    if (qm & 8) != 0 { qb[3] |= bit; }
                    pi += 1;
                }
            }

            if touched_gids.is_empty() {
                *dirty = false;
                return (Vec::new(), Vec::new());
            }
            touched_gids.sort_unstable();

            let mut cur_doc: u32 = u32::MAX;
            let mut acc = DocVoteAcc::default();

            let flush_doc = |di_u32: u32,
                             acc: &mut DocVoteAcc,
                             scored: &mut Vec<(u32, f32)>,
                             doc_bits: &mut Vec<u64>,
                             touched_docs: &mut Vec<u32>| {
                if di_u32 == u32::MAX {
                    return;
                }
                let di = di_u32 as usize;
                let dg = if di + 1 < pidx.doc_group_starts.len() {
                    let lo = (pidx.doc_group_starts[di] as usize).min(ng);
                    let mut real_hi = (pidx.doc_group_starts[di + 1] as usize).min(ng);
                    while real_hi > lo && (pidx.group_meta[real_hi - 1] & 0x03) == GROUP_FLAG_CARD {
                        real_hi -= 1;
                    }
                    real_hi.saturating_sub(lo).max(1) as u32
                } else {
                    1
                };
                if want_bg {
                    doc_bits[di] = acc.top_bits[0];
                    touched_docs.push(di_u32);
                }
                let fs = acc.final_score(&w_idfs, dg, eff_avg_dg);
                acc.clear();
                if fs > 0.0 {
                    scored.push((di_u32, fs));
                }
            };

            for &gid_u32 in touched_gids.iter() {
                let g = gid_u32 as usize;
                let di_u32 = pidx.group_doc_ids[g];
                if (di_u32 as usize) >= n_docs {
                    continue;
                }
                if di_u32 != cur_doc {
                    flush_doc(cur_doc, &mut acc, scored, doc_bits, touched_docs);
                    cur_doc = di_u32;
                }
                let b0 = g_bits[g];
                let is_card = (pidx.group_meta[g] & 0x03) == GROUP_FLAG_CARD;
                let (b_left, prev_q3) = if g > 0
                    && pidx.group_doc_ids[g - 1] == di_u32
                    && ((pidx.group_meta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                {
                    let bl = g_bits[g - 1];
                    if bl != 0 {
                        (bl & !b0, g_qbits[g - 1][3])
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                };
                let (b_right, next_q0) = if g + 1 < ng
                    && pidx.group_doc_ids[g + 1] == di_u32
                    && ((pidx.group_meta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                {
                    let br = g_bits[g + 1];
                    if br != 0 {
                        (br & !b0, g_qbits[g + 1][0])
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                };
                let (win_sc, is_u) = eval_group_window(
                    b0,
                    b_left,
                    b_right,
                    pidx.group_meta[g],
                    inv_avg_gl,
                    &w_idfs,
                );
                acc.record(gid_u32, win_sc, b0, b0 | b_left | b_right, is_u);
                let tsc = eval_group_tight(
                    g_qbits[g],
                    b0,
                    prev_q3,
                    next_q0,
                    pidx.group_meta[g],
                    inv_avg_gl,
                    &w_idfs,
                );
                acc.record_tight(gid_u32, tsc, is_u);
            }
            flush_doc(cur_doc, &mut acc, scored, doc_bits, touched_docs);

            for &gid_u32 in touched_gids.iter() {
                let g = gid_u32 as usize;
                g_bits[g] = 0;
                g_qbits[g] = [0u64; 4];
            }
            touched_gids.clear();
            *dirty = false;
        } else {
            if sc.g_bits.len() < ng {
                sc.g_bits.resize(ng, 0);
            }
            let PassageVoteScratch {
                g_bits,
                touched_gids,
                scored,
                doc_bits,
                touched_docs,
                dirty,
                ..
            } = &mut *sc;

            for ti in 0..active_terms {
                let Some(slice) = slices[ti] else {
                    continue;
                };
                let bit = 1u64 << ti;
                let mut pos = 0usize;
                let mut gid = 0u32;
                let mut first = true;
                while pos < slice.len() {
                    let delta = read_varint_u32(slice, &mut pos);
                    gid = if first {
                        first = false;
                        delta
                    } else {
                        gid.saturating_add(delta)
                    };
                    let g = gid as usize;
                    if g >= ng {
                        break;
                    }
                    let prev = g_bits[g];
                    if prev == 0 {
                        touched_gids.push(gid);
                    }
                    g_bits[g] = prev | bit;
                }
            }

            if touched_gids.is_empty() {
                *dirty = false;
                return (Vec::new(), Vec::new());
            }
            touched_gids.sort_unstable();

            let mut cur_doc: u32 = u32::MAX;
            let mut acc = DocVoteAcc::default();

            let flush_doc = |di_u32: u32,
                             acc: &mut DocVoteAcc,
                             scored: &mut Vec<(u32, f32)>,
                             doc_bits: &mut Vec<u64>,
                             touched_docs: &mut Vec<u32>| {
                if di_u32 == u32::MAX {
                    return;
                }
                let di = di_u32 as usize;
                let dg = if di + 1 < pidx.doc_group_starts.len() {
                    pidx.doc_group_starts[di + 1].saturating_sub(pidx.doc_group_starts[di])
                } else {
                    1
                };
                if want_bg {
                    doc_bits[di] = acc.top_bits[0];
                    touched_docs.push(di_u32);
                }
                let fs = acc.final_score(&w_idfs, dg, eff_avg_dg);
                acc.clear();
                if fs > 0.0 {
                    scored.push((di_u32, fs));
                }
            };

            for &gid_u32 in touched_gids.iter() {
                let g = gid_u32 as usize;
                let di_u32 = pidx.group_doc_ids[g];
                if (di_u32 as usize) >= n_docs {
                    continue;
                }
                if di_u32 != cur_doc {
                    flush_doc(cur_doc, &mut acc, scored, doc_bits, touched_docs);
                    cur_doc = di_u32;
                }
                let b0 = g_bits[g];
                let is_card = (pidx.group_meta[g] & 0x03) == GROUP_FLAG_CARD;
                let b_left = if g > 0
                    && pidx.group_doc_ids[g - 1] == di_u32
                    && ((pidx.group_meta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                {
                    g_bits[g - 1] & !b0
                } else {
                    0
                };
                let b_right = if g + 1 < ng
                    && pidx.group_doc_ids[g + 1] == di_u32
                    && ((pidx.group_meta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card
                {
                    g_bits[g + 1] & !b0
                } else {
                    0
                };
                let (win_sc, is_u) = eval_group_window(
                    b0,
                    b_left,
                    b_right,
                    pidx.group_meta[g],
                    inv_avg_gl,
                    &w_idfs,
                );
                acc.record(gid_u32, win_sc, b0, b0 | b_left | b_right, is_u);
            }
            flush_doc(cur_doc, &mut acc, scored, doc_bits, touched_docs);

            for &gid_u32 in touched_gids.iter() {
                g_bits[gid_u32 as usize] = 0;
            }
            touched_gids.clear();
            *dirty = false;
        }

        let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
            b.1.total_cmp(&a.1)
                .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
        };
        if sc.scored.len() > k {
            sc.scored.select_nth_unstable_by(k, cmp);
            sc.scored.truncate(k);
        }
        sc.scored.sort_unstable_by(cmp);
        let pv_hits: Vec<Hit> = sc.scored
            .iter()
            .map(|&(di, score)| Hit {
                id: meta.doc_ids[di as usize].clone(),
                score,
            })
            .collect();

        let bg_hits: Vec<Hit> = if want_bg {
            if sc.bg_scores.len() < n_docs {
                sc.bg_scores.resize(n_docs, 0.0);
                sc.bg_counts.resize(n_docs, 0);
            }
            for &(ta, tb, bk, w_bg) in bigram_weights {
                let Some(slice) = pidx.bg_posting_slice(bk) else {
                    continue;
                };
                let req_mask = (1u64 << ta) | (1u64 << tb);
                let mut pos = 0usize;
                let mut di_u32 = 0u32;
                let mut first = true;
                while pos < slice.len() {
                    let delta = read_varint_u32(slice, &mut pos);
                    di_u32 = if first {
                        first = false;
                        delta
                    } else {
                        di_u32.saturating_add(delta)
                    };
                    let di = di_u32 as usize;
                    if di >= n_docs {
                        break;
                    }
                    // Winning-passage unigram gate: doc's top passage window must contain
                    // BOTH folded query unigrams, eliminating bucket hash collisions and
                    // stray off-passage mega-session bigram matches.
                    if (sc.doc_bits[di] & req_mask) != req_mask {
                        continue;
                    }
                    let dl = pidx.bg_doc_lens.get(di).copied().unwrap_or(128).max(1) as f32;
                    let norm = 1.0 + 0.15 * (dl / 128.0).max(1.0).ln();
                    if sc.bg_counts[di] == 0 {
                        sc.bg_touched.push(di_u32);
                    }
                    sc.bg_counts[di] = sc.bg_counts[di].saturating_add(1);
                    sc.bg_scores[di] += w_bg / norm;
                }
            }
            let PassageVoteScratch {
                doc_bits,
                touched_docs,
                bg_scores,
                bg_counts,
                bg_touched,
                bg_scored,
                ..
            } = &mut *sc;
            for &di_u32 in bg_touched.iter() {
                let di = di_u32 as usize;
                let c = bg_counts[di] as f32;
                let s = bg_scores[di] * (1.0 + 0.15 * (c - 1.0).max(0.0));
                bg_scores[di] = 0.0;
                bg_counts[di] = 0;
                if s > 0.0 {
                    bg_scored.push((di_u32, s));
                }
            }
            bg_touched.clear();
            for &di_u32 in touched_docs.iter() {
                doc_bits[di_u32 as usize] = 0;
            }
            touched_docs.clear();
            if sc.bg_scored.len() > bg_k {
                sc.bg_scored.select_nth_unstable_by(bg_k, cmp);
                sc.bg_scored.truncate(bg_k);
            }
            sc.bg_scored.sort_unstable_by(cmp);
            sc.bg_scored
                .iter()
                .map(|&(di, score)| Hit {
                    id: meta.doc_ids[di as usize].clone(),
                    score,
                })
                .collect()
        } else {
            Vec::new()
        };

        (pv_hits, bg_hits)
    })
}

/// Batched multi-query Astra passage voting & bigram scoring on a single shard.
///
/// Greedily packs sub-queries into minimal batches whose deduplicated union of term
/// fingerprints fits within 64 bits (`u64`), decodes each unique `(fp)` posting+qmask slice
/// and each unique `(bk)` bigram posting slice **EXACTLY ONCE** per batch, and scores all
/// matching sub-queries in a single pass over touched groups. Exact parity with independent
/// [`score_passage_votes_and_bigrams`] calls (including `GROUP_FLAG_CARD` isolation).
#[allow(clippy::too_many_arguments)]
pub fn score_passage_votes_and_bigrams_multi(
    meta: &StoreMeta,
    pidx: &PassageIndex,
    sub_term_weights: &[Vec<(u64, f32)>],
    sub_bigram_weights: &[Vec<(u8, u8, u32, f32)>],
    global_avg_group_len: f32,
    global_avg_doc_groups: f32,
    k: usize,
    bg_k: usize,
) -> Vec<(Vec<Hit>, Vec<Hit>)> {
    let n_q = sub_term_weights.len();
    let mut results: Vec<(Vec<Hit>, Vec<Hit>)> = vec![(Vec::new(), Vec::new()); n_q];
    let n_docs = (meta.num_docs as usize)
        .min(meta.doc_ids.len())
        .min(pidx.num_docs as usize);
    let ng = (pidx.num_groups as usize)
        .min(pidx.group_doc_ids.len())
        .min(pidx.group_meta.len());
    if n_q == 0 || k == 0 || n_docs == 0 || ng == 0 {
        return results;
    }

    // Fast path for a single active sub-query.
    let active_q: Vec<usize> = (0..n_q)
        .filter(|&qi| !sub_term_weights[qi].is_empty())
        .collect();
    if active_q.is_empty() {
        return results;
    }
    if active_q.len() == 1 {
        let qi = active_q[0];
        let bgs = sub_bigram_weights.get(qi).map(|v| v.as_slice()).unwrap_or(&[]);
        results[qi] = score_passage_votes_and_bigrams(
            meta,
            pidx,
            &sub_term_weights[qi],
            bgs,
            global_avg_group_len,
            global_avg_doc_groups,
            k,
            bg_k,
        );
        return results;
    }

    let eff_avg_gl = if global_avg_group_len > 0.0 {
        global_avg_group_len
    } else {
        pidx.avg_group_len.max(1.0)
    };
    let eff_avg_dg = if global_avg_doc_groups > 0.0 {
        global_avg_doc_groups
    } else {
        (pidx.num_groups as f32 / pidx.num_docs.max(1) as f32).max(1.0)
    };
    let inv_avg_gl = 0.40f32 / eff_avg_gl.max(1.0);
    let has_qmasks = pidx.has_qmasks();
    let cmp = |a: &(u32, f32), b: &(u32, f32)| -> Ordering {
        b.1.total_cmp(&a.1)
            .then_with(|| meta.doc_ids[a.0 as usize].cmp(&meta.doc_ids[b.0 as usize]))
    };

    // Greedily partition active sub-queries into minimal batches with |union(fp)| <= 64.
    let mut batches: Vec<(Vec<usize>, Vec<u64>)> = Vec::new();
    for &qi in &active_q {
        let tw = &sub_term_weights[qi];
        let mut placed = false;
        for (b_qs, b_fps) in &mut batches {
            let mut extra = 0usize;
            for &(fp, _) in tw.iter().take(64) {
                if !b_fps.contains(&fp) {
                    extra += 1;
                }
            }
            if b_fps.len() + extra <= 64 {
                for &(fp, _) in tw.iter().take(64) {
                    if !b_fps.contains(&fp) {
                        b_fps.push(fp);
                    }
                }
                b_qs.push(qi);
                placed = true;
                break;
            }
        }
        if !placed {
            let mut fps = Vec::with_capacity(64);
            for &(fp, _) in tw.iter().take(64) {
                if !fps.contains(&fp) {
                    fps.push(fp);
                }
            }
            batches.push((vec![qi], fps));
        }
    }

    for (b_qs, b_fps) in batches {
        let m_q = b_qs.len();
        if m_q == 1 {
            let qi = b_qs[0];
            let bgs = sub_bigram_weights.get(qi).map(|v| v.as_slice()).unwrap_or(&[]);
            results[qi] = score_passage_votes_and_bigrams(
                meta,
                pidx,
                &sub_term_weights[qi],
                bgs,
                global_avg_group_len,
                global_avg_doc_groups,
                k,
                bg_k,
            );
            continue;
        }
        let n_u = b_fps.len();
        let mut fp_to_u: FpMap<u8> = FpMap::with_capacity_and_hasher(n_u, Default::default());
        for (u, &fp) in b_fps.iter().enumerate() {
            fp_to_u.insert(fp, u as u8);
        }

        let mut sub_masks = vec![0u64; m_q];
        let mut sub_w_idfs = vec![[0.0f32; 64]; m_q];
        let mut bg_by_bucket: HashMap<u32, Vec<(usize, u64, f32)>> = HashMap::new();
        let mut any_bg = false;

        for (bi, &qi) in b_qs.iter().enumerate() {
            let tw = &sub_term_weights[qi];
            let local_n = tw.len().min(64);
            let mut local_to_u = [0u8; 64];
            for li in 0..local_n {
                let (fp, w) = tw[li];
                let u = fp_to_u[&fp];
                local_to_u[li] = u;
                sub_masks[bi] |= 1u64 << u;
                sub_w_idfs[bi][u as usize] = w;
            }
            if bg_k > 0 && pidx.has_bigrams() {
                if let Some(bgs) = sub_bigram_weights.get(qi) {
                    for &(ta, tb, bk, w_bg) in bgs {
                        if (ta as usize) < local_n && (tb as usize) < local_n {
                            let req_mask =
                                (1u64 << local_to_u[ta as usize]) | (1u64 << local_to_u[tb as usize]);
                            bg_by_bucket.entry(bk).or_default().push((bi, req_mask, w_bg));
                            any_bg = true;
                        }
                    }
                }
            }
        }

        let mut slices: [Option<&[u8]>; 64] = [None; 64];
        let mut qm_slices: [Option<&[u8]>; 64] = [None; 64];
        let mut total_post_bytes: usize = 0;
        for u in 0..n_u {
            if let Some((sl, qmsl)) = pidx.posting_and_qmask_slices(b_fps[u]) {
                total_post_bytes += sl.len();
                slices[u] = Some(sl);
                qm_slices[u] = qmsl;
            }
        }
        if total_post_bytes == 0 {
            continue;
        }
        let use_dense = total_post_bytes >= (ng / 6).max(16384)
            && pidx.doc_group_starts.len() > n_docs;

        let want_bg = bg_k > 0 && any_bg;
        let mut doc_bits_per_q: Vec<Vec<u64>> = if want_bg {
            (0..m_q).map(|_| vec![0u64; n_docs]).collect()
        } else {
            Vec::new()
        };
        let mut touched_docs_per_q: Vec<Vec<u32>> = if want_bg {
            (0..m_q).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        };
        let mut scored_per_q: Vec<Vec<(u32, f32)>> =
            (0..m_q).map(|_| Vec::with_capacity(k * 4)).collect();

        if use_dense {
            // Take reusable scratch vectors out of TLS so NO RefCell borrow is held across Rayon.
            let (mut g_bits_owned, mut g_qbits_owned) = PV_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.dirty {
                    sc.g_bits.fill(0);
                    sc.g_bits16.fill(0);
                    sc.g_q64.fill(0);
                    sc.g_qbits.fill([0u64; 4]);
                    sc.touched_gids.clear();
                    sc.doc_bits.fill(0);
                    sc.touched_docs.clear();
                    sc.bg_scores.fill(0.0);
                    sc.bg_counts.fill(0);
                    sc.bg_touched.clear();
                    sc.dirty = false;
                }
                let mut gb = std::mem::take(&mut sc.g_bits);
                if gb.len() < ng {
                    gb.resize(ng, 0);
                }
                let gqb = if has_qmasks {
                    let mut v = std::mem::take(&mut sc.g_qbits);
                    if v.len() < ng {
                        v.resize(ng, [0u64; 4]);
                    }
                    v
                } else {
                    Vec::new()
                };
                (gb, gqb)
            });

            {
                let g_bits = &mut g_bits_owned;
                let g_qbits = &mut g_qbits_owned;
                // Dense path: decode each unique term's posting+qmask slice ONCE without tracking
                // or sorting touched_gids, then scan documents linearly (in parallel when enabled).
                for u in 0..n_u {
                    let Some(slice) = slices[u] else {
                        continue;
                    };
                    let bit = 1u64 << u;
                    if has_qmasks {
                        let qmsl = qm_slices[u];
                        let mut pos = 0usize;
                        let mut gid = 0u32;
                        let mut first = true;
                        let mut pi = 0usize;
                        while pos < slice.len() {
                            let delta = read_varint_u32(slice, &mut pos);
                            gid = if first {
                                first = false;
                                delta
                            } else {
                                gid.saturating_add(delta)
                            };
                            let g = gid as usize;
                            if g >= ng {
                                break;
                            }
                            g_bits[g] |= bit;
                            let qm = if let Some(qbytes) = qmsl {
                                let byte = qbytes.get(pi >> 1).copied().unwrap_or(0xFF);
                                if (pi & 1) == 0 {
                                    byte & 0x0F
                                } else {
                                    byte >> 4
                                }
                            } else {
                                0x0F
                            };
                            let qb = &mut g_qbits[g];
                            if (qm & 1) != 0 {
                                qb[0] |= bit;
                            }
                            if (qm & 2) != 0 {
                                qb[1] |= bit;
                            }
                            if (qm & 4) != 0 {
                                qb[2] |= bit;
                            }
                            if (qm & 8) != 0 {
                                qb[3] |= bit;
                            }
                            pi += 1;
                        }
                    } else {
                        let mut pos = 0usize;
                        let mut gid = 0u32;
                        let mut first = true;
                        while pos < slice.len() {
                            let delta = read_varint_u32(slice, &mut pos);
                            gid = if first {
                                first = false;
                                delta
                            } else {
                                gid.saturating_add(delta)
                            };
                            let g = gid as usize;
                            if g >= ng {
                                break;
                            }
                            g_bits[g] |= bit;
                        }
                    }
                }

                let starts = &pidx.doc_group_starts;
                let gmeta = &pidx.group_meta;
                let g_bits_ro: &[u64] = &g_bits[..ng];
                let g_qbits_ro: &[[u64; 4]] = if has_qmasks { &g_qbits[..ng] } else { &[] };

                let score_doc_range = |d_lo: usize, d_hi: usize| -> (Vec<Vec<(u32, f32)>>, Vec<Vec<(u32, u64)>>) {
                    let mut loc_scored: Vec<Vec<(u32, f32)>> =
                        (0..m_q).map(|_| Vec::new()).collect();
                    let mut loc_bg_bits: Vec<Vec<(u32, u64)>> = if want_bg {
                        (0..m_q).map(|_| Vec::new()).collect()
                    } else {
                        Vec::new()
                    };
                    let mut accs: Vec<DocVoteAcc> = vec![DocVoteAcc::default(); m_q];
                    let mut doc_active: Vec<bool> = vec![false; m_q];

                    for di in d_lo..d_hi {
                        let lo = (starts[di] as usize).min(ng);
                        let hi = (starts[di + 1] as usize).min(ng);
                        if lo >= hi {
                            continue;
                        }
                        let mut any_hit = false;
                        let mut g = lo;
                        while g + 4 <= hi {
                            if (g_bits_ro[g]
                                | g_bits_ro[g + 1]
                                | g_bits_ro[g + 2]
                                | g_bits_ro[g + 3])
                                == 0
                            {
                                g += 4;
                                continue;
                            }
                            for gg in g..g + 4 {
                                let b0_u = g_bits_ro[gg];
                                if b0_u == 0 {
                                    continue;
                                }
                                any_hit = true;
                                let gm = gmeta[gg];
                                let is_card = (gm & 0x03) == GROUP_FLAG_CARD;
                                let has_left = gg > lo
                                    && ((gmeta[gg - 1] & 0x03) == GROUP_FLAG_CARD) == is_card;
                                let has_right = gg + 1 < hi
                                    && ((gmeta[gg + 1] & 0x03) == GROUP_FLAG_CARD) == is_card;
                                let bl_u = if has_left { g_bits_ro[gg - 1] } else { 0 };
                                let br_u = if has_right { g_bits_ro[gg + 1] } else { 0 };
                                let gid_u32 = gg as u32;
                                if has_qmasks {
                                    let qb_u = g_qbits_ro[gg];
                                    let pq3_u = if has_left && bl_u != 0 {
                                        g_qbits_ro[gg - 1][3]
                                    } else {
                                        0
                                    };
                                    let nq0_u = if has_right && br_u != 0 {
                                        g_qbits_ro[gg + 1][0]
                                    } else {
                                        0
                                    };
                                    for bi in 0..m_q {
                                        let mask = sub_masks[bi];
                                        let b0 = b0_u & mask;
                                        if b0 == 0 {
                                            continue;
                                        }
                                        doc_active[bi] = true;
                                        let b_left = (bl_u & mask) & !b0;
                                        let b_right = (br_u & mask) & !b0;
                                        let (win_sc, is_u) = eval_group_window(
                                            b0,
                                            b_left,
                                            b_right,
                                            gm,
                                            inv_avg_gl,
                                            &sub_w_idfs[bi],
                                        );
                                        accs[bi].record(
                                            gid_u32,
                                            win_sc,
                                            b0,
                                            b0 | b_left | b_right,
                                            is_u,
                                        );
                                        let qs = [
                                            qb_u[0] & mask,
                                            qb_u[1] & mask,
                                            qb_u[2] & mask,
                                            qb_u[3] & mask,
                                        ];
                                        let tsc = eval_group_tight(
                                            qs,
                                            b0,
                                            pq3_u & mask,
                                            nq0_u & mask,
                                            gm,
                                            inv_avg_gl,
                                            &sub_w_idfs[bi],
                                        );
                                        accs[bi].record_tight(gid_u32, tsc, is_u);
                                    }
                                } else {
                                    for bi in 0..m_q {
                                        let mask = sub_masks[bi];
                                        let b0 = b0_u & mask;
                                        if b0 == 0 {
                                            continue;
                                        }
                                        doc_active[bi] = true;
                                        let b_left = (bl_u & mask) & !b0;
                                        let b_right = (br_u & mask) & !b0;
                                        let (win_sc, is_u) = eval_group_window(
                                            b0,
                                            b_left,
                                            b_right,
                                            gm,
                                            inv_avg_gl,
                                            &sub_w_idfs[bi],
                                        );
                                        accs[bi].record(
                                            gid_u32,
                                            win_sc,
                                            b0,
                                            b0 | b_left | b_right,
                                            is_u,
                                        );
                                    }
                                }
                            }
                            g += 4;
                        }
                        while g < hi {
                            let b0_u = g_bits_ro[g];
                            if b0_u != 0 {
                                any_hit = true;
                                let gm = gmeta[g];
                                let is_card = (gm & 0x03) == GROUP_FLAG_CARD;
                                let has_left = g > lo
                                    && ((gmeta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card;
                                let has_right = g + 1 < hi
                                    && ((gmeta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card;
                                let bl_u = if has_left { g_bits_ro[g - 1] } else { 0 };
                                let br_u = if has_right { g_bits_ro[g + 1] } else { 0 };
                                let gid_u32 = g as u32;
                                if has_qmasks {
                                    let qb_u = g_qbits_ro[g];
                                    let pq3_u = if has_left && bl_u != 0 {
                                        g_qbits_ro[g - 1][3]
                                    } else {
                                        0
                                    };
                                    let nq0_u = if has_right && br_u != 0 {
                                        g_qbits_ro[g + 1][0]
                                    } else {
                                        0
                                    };
                                    for bi in 0..m_q {
                                        let mask = sub_masks[bi];
                                        let b0 = b0_u & mask;
                                        if b0 == 0 {
                                            continue;
                                        }
                                        doc_active[bi] = true;
                                        let b_left = (bl_u & mask) & !b0;
                                        let b_right = (br_u & mask) & !b0;
                                        let (win_sc, is_u) = eval_group_window(
                                            b0,
                                            b_left,
                                            b_right,
                                            gm,
                                            inv_avg_gl,
                                            &sub_w_idfs[bi],
                                        );
                                        accs[bi].record(
                                            gid_u32,
                                            win_sc,
                                            b0,
                                            b0 | b_left | b_right,
                                            is_u,
                                        );
                                        let qs = [
                                            qb_u[0] & mask,
                                            qb_u[1] & mask,
                                            qb_u[2] & mask,
                                            qb_u[3] & mask,
                                        ];
                                        let tsc = eval_group_tight(
                                            qs,
                                            b0,
                                            pq3_u & mask,
                                            nq0_u & mask,
                                            gm,
                                            inv_avg_gl,
                                            &sub_w_idfs[bi],
                                        );
                                        accs[bi].record_tight(gid_u32, tsc, is_u);
                                    }
                                } else {
                                    for bi in 0..m_q {
                                        let mask = sub_masks[bi];
                                        let b0 = b0_u & mask;
                                        if b0 == 0 {
                                            continue;
                                        }
                                        doc_active[bi] = true;
                                        let b_left = (bl_u & mask) & !b0;
                                        let b_right = (br_u & mask) & !b0;
                                        let (win_sc, is_u) = eval_group_window(
                                            b0,
                                            b_left,
                                            b_right,
                                            gm,
                                            inv_avg_gl,
                                            &sub_w_idfs[bi],
                                        );
                                        accs[bi].record(
                                            gid_u32,
                                            win_sc,
                                            b0,
                                            b0 | b_left | b_right,
                                            is_u,
                                        );
                                    }
                                }
                            }
                            g += 1;
                        }
                        if any_hit {
                            let mut real_hi = hi;
                            while real_hi > lo && (gmeta[real_hi - 1] & 0x03) == GROUP_FLAG_CARD {
                                real_hi -= 1;
                            }
                            let dg = real_hi.saturating_sub(lo).max(1) as u32;
                            let di_u32 = di as u32;
                            for bi in 0..m_q {
                                if !doc_active[bi] {
                                    continue;
                                }
                                doc_active[bi] = false;
                                if want_bg {
                                    loc_bg_bits[bi].push((di_u32, accs[bi].top_bits[0]));
                                }
                                let fs = accs[bi].final_score(&sub_w_idfs[bi], dg, eff_avg_dg);
                                accs[bi].clear();
                                if fs > 0.0 {
                                    loc_scored[bi].push((di_u32, fs));
                                }
                            }
                        }
                    }
                    (loc_scored, loc_bg_bits)
                };

                #[cfg(feature = "parallel")]
                let parts: Vec<(Vec<Vec<(u32, f32)>>, Vec<Vec<(u32, u64)>>)> = if n_docs >= 256 {
                    let n_chunks = (n_docs / 128).clamp(2, 8);
                    let step = (n_docs + n_chunks - 1) / n_chunks;
                    let ranges: Vec<(usize, usize)> = (0..n_chunks)
                        .map(|ci| (ci * step, ((ci + 1) * step).min(n_docs)))
                        .filter(|&(a, b)| a < b)
                        .collect();
                    ranges
                        .into_par_iter()
                        .map(|(a, b)| score_doc_range(a, b))
                        .collect()
                } else {
                    vec![score_doc_range(0, n_docs)]
                };
                #[cfg(not(feature = "parallel"))]
                let parts = vec![score_doc_range(0, n_docs)];

                for (loc_scored, loc_bg_bits) in parts {
                    for (bi, mut v) in loc_scored.into_iter().enumerate() {
                        scored_per_q[bi].append(&mut v);
                    }
                    if want_bg {
                        for (bi, v) in loc_bg_bits.into_iter().enumerate() {
                            for (di_u32, bits) in v {
                                doc_bits_per_q[bi][di_u32 as usize] = bits;
                                touched_docs_per_q[bi].push(di_u32);
                            }
                        }
                    }
                }

                g_bits[..ng].fill(0);
                if has_qmasks {
                    g_qbits[..ng].fill([0u64; 4]);
                }
            }
            PV_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if g_bits_owned.capacity() >= sc.g_bits.capacity() {
                    sc.g_bits = g_bits_owned;
                }
                if has_qmasks && g_qbits_owned.capacity() >= sc.g_qbits.capacity() {
                    sc.g_qbits = g_qbits_owned;
                }
            });
        } else {
            PV_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.dirty {
                    sc.g_bits.fill(0);
                    sc.g_bits16.fill(0);
                    sc.g_q64.fill(0);
                    sc.g_qbits.fill([0u64; 4]);
                    sc.touched_gids.clear();
                    sc.doc_bits.fill(0);
                    sc.touched_docs.clear();
                    sc.bg_scores.fill(0.0);
                    sc.bg_counts.fill(0);
                    sc.bg_touched.clear();
                    sc.dirty = false;
                }
                if sc.g_bits.len() < ng {
                    sc.g_bits.resize(ng, 0);
                }
                if has_qmasks && sc.g_qbits.len() < ng {
                    sc.g_qbits.resize(ng, [0u64; 4]);
                }
                sc.dirty = true;

                let PassageVoteScratch {
                    g_bits,
                    g_qbits,
                    touched_gids,
                    dirty,
                    ..
                } = &mut *sc;

                // Sparse path: decode each unique term's posting+qmask slice EXACTLY ONCE.
            for u in 0..n_u {
                let Some(slice) = slices[u] else {
                    continue;
                };
                let bit = 1u64 << u;
                if has_qmasks {
                    let qmsl = qm_slices[u];
                    let mut pos = 0usize;
                    let mut gid = 0u32;
                    let mut first = true;
                    let mut pi = 0usize;
                    while pos < slice.len() {
                        let delta = read_varint_u32(slice, &mut pos);
                        gid = if first {
                            first = false;
                            delta
                        } else {
                            gid.saturating_add(delta)
                        };
                        let g = gid as usize;
                        if g >= ng {
                            break;
                        }
                        let prev = g_bits[g];
                        if prev == 0 {
                            touched_gids.push(gid);
                        }
                        g_bits[g] = prev | bit;
                        let qm = if let Some(qbytes) = qmsl {
                            let byte = qbytes.get(pi >> 1).copied().unwrap_or(0xFF);
                            if (pi & 1) == 0 {
                                byte & 0x0F
                            } else {
                                byte >> 4
                            }
                        } else {
                            0x0F
                        };
                        let qb = &mut g_qbits[g];
                        if (qm & 1) != 0 {
                            qb[0] |= bit;
                        }
                        if (qm & 2) != 0 {
                            qb[1] |= bit;
                        }
                        if (qm & 4) != 0 {
                            qb[2] |= bit;
                        }
                        if (qm & 8) != 0 {
                            qb[3] |= bit;
                        }
                        pi += 1;
                    }
                } else {
                    let mut pos = 0usize;
                    let mut gid = 0u32;
                    let mut first = true;
                    while pos < slice.len() {
                        let delta = read_varint_u32(slice, &mut pos);
                        gid = if first {
                            first = false;
                            delta
                        } else {
                            gid.saturating_add(delta)
                        };
                        let g = gid as usize;
                        if g >= ng {
                            break;
                        }
                        let prev = g_bits[g];
                        if prev == 0 {
                            touched_gids.push(gid);
                        }
                        g_bits[g] = prev | bit;
                    }
                }
            }

            if !touched_gids.is_empty() {
                touched_gids.sort_unstable();
                let mut cur_doc: u32 = u32::MAX;
                let mut doc_active: Vec<bool> = vec![false; m_q];
                let mut accs: Vec<DocVoteAcc> = vec![DocVoteAcc::default(); m_q];

                let flush_doc = |di_u32: u32,
                                 accs: &mut [DocVoteAcc],
                                 doc_active: &mut [bool],
                                 scored_per_q: &mut [Vec<(u32, f32)>],
                                 doc_bits_per_q: &mut [Vec<u64>],
                                 touched_docs_per_q: &mut [Vec<u32>]| {
                    if di_u32 == u32::MAX {
                        return;
                    }
                    let di = di_u32 as usize;
                    let dg = if di + 1 < pidx.doc_group_starts.len() {
                        let lo = (pidx.doc_group_starts[di] as usize).min(ng);
                        let mut real_hi = (pidx.doc_group_starts[di + 1] as usize).min(ng);
                        while real_hi > lo
                            && (pidx.group_meta[real_hi - 1] & 0x03) == GROUP_FLAG_CARD
                        {
                            real_hi -= 1;
                        }
                        real_hi.saturating_sub(lo).max(1) as u32
                    } else {
                        1
                    };
                    for bi in 0..m_q {
                        if !doc_active[bi] {
                            continue;
                        }
                        doc_active[bi] = false;
                        if want_bg {
                            doc_bits_per_q[bi][di] = accs[bi].top_bits[0];
                            touched_docs_per_q[bi].push(di_u32);
                        }
                        let fs = accs[bi].final_score(&sub_w_idfs[bi], dg, eff_avg_dg);
                        accs[bi].clear();
                        if fs > 0.0 {
                            scored_per_q[bi].push((di_u32, fs));
                        }
                    }
                };

                for &gid_u32 in touched_gids.iter() {
                    let g = gid_u32 as usize;
                    let di_u32 = pidx.group_doc_ids[g];
                    if (di_u32 as usize) >= n_docs {
                        continue;
                    }
                    if di_u32 != cur_doc {
                        flush_doc(
                            cur_doc,
                            &mut accs,
                            &mut doc_active,
                            &mut scored_per_q,
                            &mut doc_bits_per_q,
                            &mut touched_docs_per_q,
                        );
                        cur_doc = di_u32;
                    }
                    let b0_u = g_bits[g];
                    let gm = pidx.group_meta[g];
                    let is_card = (gm & 0x03) == GROUP_FLAG_CARD;
                    let has_left = g > 0
                        && pidx.group_doc_ids[g - 1] == di_u32
                        && ((pidx.group_meta[g - 1] & 0x03) == GROUP_FLAG_CARD) == is_card;
                    let has_right = g + 1 < ng
                        && pidx.group_doc_ids[g + 1] == di_u32
                        && ((pidx.group_meta[g + 1] & 0x03) == GROUP_FLAG_CARD) == is_card;
                    let bl_u = if has_left { g_bits[g - 1] } else { 0 };
                    let br_u = if has_right { g_bits[g + 1] } else { 0 };

                    if has_qmasks {
                        let qb_u = g_qbits[g];
                        let pq3_u = if has_left && bl_u != 0 {
                            g_qbits[g - 1][3]
                        } else {
                            0
                        };
                        let nq0_u = if has_right && br_u != 0 {
                            g_qbits[g + 1][0]
                        } else {
                            0
                        };
                        for bi in 0..m_q {
                            let mask = sub_masks[bi];
                            let b0 = b0_u & mask;
                            if b0 == 0 {
                                continue;
                            }
                            doc_active[bi] = true;
                            let b_left = (bl_u & mask) & !b0;
                            let b_right = (br_u & mask) & !b0;
                            let (win_sc, is_u) = eval_group_window(
                                b0,
                                b_left,
                                b_right,
                                gm,
                                inv_avg_gl,
                                &sub_w_idfs[bi],
                            );
                            accs[bi].record(gid_u32, win_sc, b0, b0 | b_left | b_right, is_u);
                            let qs = [
                                qb_u[0] & mask,
                                qb_u[1] & mask,
                                qb_u[2] & mask,
                                qb_u[3] & mask,
                            ];
                            let tsc = eval_group_tight(
                                qs,
                                b0,
                                pq3_u & mask,
                                nq0_u & mask,
                                gm,
                                inv_avg_gl,
                                &sub_w_idfs[bi],
                            );
                            accs[bi].record_tight(gid_u32, tsc, is_u);
                        }
                    } else {
                        for bi in 0..m_q {
                            let mask = sub_masks[bi];
                            let b0 = b0_u & mask;
                            if b0 == 0 {
                                continue;
                            }
                            doc_active[bi] = true;
                            let b_left = (bl_u & mask) & !b0;
                            let b_right = (br_u & mask) & !b0;
                            let (win_sc, is_u) = eval_group_window(
                                b0,
                                b_left,
                                b_right,
                                gm,
                                inv_avg_gl,
                                &sub_w_idfs[bi],
                            );
                            accs[bi].record(gid_u32, win_sc, b0, b0 | b_left | b_right, is_u);
                        }
                    }
                }
                flush_doc(
                    cur_doc,
                    &mut accs,
                    &mut doc_active,
                    &mut scored_per_q,
                    &mut doc_bits_per_q,
                    &mut touched_docs_per_q,
                );

                if has_qmasks {
                    for &gid_u32 in touched_gids.iter() {
                        let g = gid_u32 as usize;
                        g_bits[g] = 0;
                        g_qbits[g] = [0u64; 4];
                    }
                } else {
                    for &gid_u32 in touched_gids.iter() {
                        g_bits[gid_u32 as usize] = 0;
                    }
                }
                touched_gids.clear();
            }
            *dirty = false;
        });
        }

        // Batched bigram pass: decode each unique bigram bucket posting list ONCE.
        let mut bg_hits_per_q: Vec<Vec<Hit>> = (0..m_q).map(|_| Vec::new()).collect();
        if want_bg {
            let mut bg_scores: Vec<Vec<f32>> = (0..m_q).map(|_| vec![0.0f32; n_docs]).collect();
            let mut bg_counts: Vec<Vec<u16>> = (0..m_q).map(|_| vec![0u16; n_docs]).collect();
            let mut bg_touched: Vec<Vec<u32>> = (0..m_q).map(|_| Vec::new()).collect();

            for (bk, entries) in bg_by_bucket {
                let Some(slice) = pidx.bg_posting_slice(bk) else {
                    continue;
                };
                let mut pos = 0usize;
                let mut di_u32 = 0u32;
                let mut first = true;
                while pos < slice.len() {
                    let delta = read_varint_u32(slice, &mut pos);
                    di_u32 = if first {
                        first = false;
                        delta
                    } else {
                        di_u32.saturating_add(delta)
                    };
                    let di = di_u32 as usize;
                    if di >= n_docs {
                        break;
                    }
                    let dl = pidx.bg_doc_lens.get(di).copied().unwrap_or(128).max(1) as f32;
                    let inv_norm = 1.0f32 / (1.0 + 0.15 * (dl / 128.0).max(1.0).ln());
                    for &(bi, req_mask, w_bg) in &entries {
                        if (doc_bits_per_q[bi][di] & req_mask) != req_mask {
                            continue;
                        }
                        if bg_counts[bi][di] == 0 {
                            bg_touched[bi].push(di_u32);
                        }
                        bg_counts[bi][di] = bg_counts[bi][di].saturating_add(1);
                        bg_scores[bi][di] += w_bg * inv_norm;
                    }
                }
            }

            for bi in 0..m_q {
                let mut bg_scored: Vec<(u32, f32)> = Vec::with_capacity(bg_touched[bi].len());
                for &di_u32 in &bg_touched[bi] {
                    let di = di_u32 as usize;
                    let c = bg_counts[bi][di] as f32;
                    let s = bg_scores[bi][di] * (1.0 + 0.15 * (c - 1.0).max(0.0));
                    if s > 0.0 {
                        bg_scored.push((di_u32, s));
                    }
                }
                if bg_scored.len() > bg_k {
                    bg_scored.select_nth_unstable_by(bg_k, cmp);
                    bg_scored.truncate(bg_k);
                }
                bg_scored.sort_unstable_by(cmp);
                bg_hits_per_q[bi] = bg_scored
                    .into_iter()
                    .map(|(di, score)| Hit {
                        id: meta.doc_ids[di as usize].clone(),
                        score,
                    })
                    .collect();
            }
        }

        for bi in 0..m_q {
            let mut sc_v = std::mem::take(&mut scored_per_q[bi]);
            if sc_v.len() > k {
                sc_v.select_nth_unstable_by(k, cmp);
                sc_v.truncate(k);
            }
            sc_v.sort_unstable_by(cmp);
            let pv_hits: Vec<Hit> = sc_v
                .into_iter()
                .map(|(di, score)| Hit {
                    id: meta.doc_ids[di as usize].clone(),
                    score,
                })
                .collect();
            results[b_qs[bi]] = (pv_hits, std::mem::take(&mut bg_hits_per_q[bi]));
        }
    }

    results
}

// ---------------------------------------------------------------------------
// Read-only hierarchical passage retrieval & turn-offset citation API
// (Photographic campaign `passages` lane, Round 6 winner: V2_SEM_LOC_LONG_SLOT1)
// ---------------------------------------------------------------------------

const LOC_TIGHT_WEIGHT: f32 = 0.45;
const LOC_TIGHT_CAP_RATIO: f32 = 0.35;
const LOC_USER_MULT: f32 = 1.18;
const LOC_PROSE_MULT: f32 = 1.05;
const LOC_TOOL_MULT: f32 = 0.95;

const SEM_LOC_MIN_DG: usize = 8;
const SEM_LOC_MAX_COS_MIN: f32 = 0.12;
const SEM_LOC_SPREAD_MIN: f32 = 0.03;
const SEM_LOC_STRENGTH: f32 = 0.28;

const LONG_SLOT1_MIN_DG: u32 = 16;
const LONG_SLOT1_MIN_RATIO: f32 = 0.72;
const HPASS_SLOTS_PER_DOC: usize = 3;
const HPASS_SLOT1_BASE: f32 = 0.40;
const HPASS_SLOT1_SLOPE: f32 = 0.15;
const HPASS_SLOT1_LONG_BASE: f32 = 0.58;
const HPASS_SLOT1_LONG_SLOPE: f32 = 0.18;
const HPASS_SLOT2_BASE: f32 = 0.25;
const HPASS_SLOT2_SLOPE: f32 = 0.10;

/// Ranked passage-level hit returned by `Store::search_passages` and `MultiStore::search_passages`.
/// Group indices are doc-local (`0..doc_group_count`, `end_group` inclusive).
#[derive(Debug, Clone, PartialEq)]
pub struct PassageHit {
    pub doc_id: String,
    pub start_group: u32,
    pub end_group: u32,
    pub doc_group_count: u32,
    pub score: f32,
    pub session_score: f32,
    pub passage_score: f32,
}

/// Verbatim turn-span citation resolved from a [`PassageHit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassageCitation {
    pub doc_id: String,
    pub start_group: u32,
    pub end_group: u32,
    pub step_start: u32,
    pub step_end: u32,
    pub num_steps: u32,
    pub steps: Vec<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct LocalPassageCand {
    pub start_group: u32,
    pub end_group: u32,
    pub doc_group_count: u32,
    pub score: f32,
}

#[derive(Clone, Copy)]
struct Top3Loc {
    top: [(f32, u32); 3],
}

impl Default for Top3Loc {
    #[inline]
    fn default() -> Self {
        Self { top: [(0.0, 0); 3] }
    }
}

impl Top3Loc {
    #[inline]
    fn record(&mut self, gid: u32, sc: f32) {
        if sc <= 0.0 {
            return;
        }
        for i in 0..3 {
            if self.top[i].0 > 0.0 && gid.abs_diff(self.top[i].1) <= 1 {
                if sc > self.top[i].0 {
                    self.top[i] = (sc, gid);
                    let mut j = i;
                    while j > 0 && self.top[j].0 > self.top[j - 1].0 {
                        self.top.swap(j, j - 1);
                        j -= 1;
                    }
                }
                return;
            }
        }
        if sc > self.top[2].0 {
            self.top[2] = (sc, gid);
            if self.top[2].0 > self.top[1].0 {
                self.top.swap(2, 1);
                if self.top[1].0 > self.top[0].0 {
                    self.top.swap(1, 0);
                }
            }
        }
    }
}

#[inline(always)]
fn eval_raw_group_window(b0: u64, b_left: u64, b_right: u64, w_idfs: &[f32; 64]) -> f32 {
    if (b0 & (b0 - 1)) == 0 && (b_left | b_right) == 0 {
        return w_idfs[b0.trailing_zeros() as usize];
    }
    let (s0, m0) = sum_max_bits_weight(b0, w_idfs);
    let (s_adj1, m_adj1, s_adj2, m_adj2) = match (b_left != 0, b_right != 0) {
        (false, false) => (0.0f32, 0.0f32, 0.0f32, 0.0f32),
        (true, false) => {
            let (sl, ml) = sum_max_bits_weight(b_left, w_idfs);
            (sl, ml, 0.0, 0.0)
        }
        (false, true) => {
            let (sr, mr) = sum_max_bits_weight(b_right, w_idfs);
            (sr, mr, 0.0, 0.0)
        }
        (true, true) => {
            let (sl, ml) = sum_max_bits_weight(b_left, w_idfs);
            let (sr, mr) = sum_max_bits_weight(b_right, w_idfs);
            if sr > sl {
                let b_other = b_left & !b_right;
                let (so, mo) = if b_other != 0 {
                    sum_max_bits_weight(b_other, w_idfs)
                } else {
                    (0.0, 0.0)
                };
                (sr, mr, so, mo)
            } else {
                let b_other = b_right & !b_left;
                let (so, mo) = if b_other != 0 {
                    sum_max_bits_weight(b_other, w_idfs)
                } else {
                    (0.0, 0.0)
                };
                (sl, ml, so, mo)
            }
        }
    };
    let s_tot = s0 + PV_ADJ1_WEIGHT * s_adj1 + PV_ADJ2_WEIGHT * s_adj2;
    let max_w = m0.max(m_adj1).max(m_adj2).max(1e-6);
    let eff_c = (s_tot / max_w).max(1.0);
    let coord = 1.0 + PV_COORD_ALPHA * (eff_c - 1.0);
    s_tot * coord
}

#[inline(always)]
fn eval_balanced_loc(
    b0: u64,
    b_left: u64,
    b_right: u64,
    g: usize,
    gmeta: &[u8],
    eff_avg_gl: f32,
    w_idfs: &[f32; 64],
    tsc: f32,
) -> f32 {
    let raw_sc = eval_raw_group_window(b0, b_left, b_right, w_idfs);
    let flag = gmeta[g] & 0x03;
    let role_mult = match flag {
        GROUP_FLAG_USER => LOC_USER_MULT,
        GROUP_FLAG_PROSE => LOC_PROSE_MULT,
        _ => LOC_TOOL_MULT,
    };
    let mut len_sum = ((gmeta[g] >> 2) as f32).max(1.0);
    let mut cnt = 1.0f32;
    if b_left != 0 {
        len_sum += ((gmeta[g - 1] >> 2) as f32).max(1.0);
        cnt += 1.0;
    }
    if b_right != 0 {
        len_sum += ((gmeta[g + 1] >> 2) as f32).max(1.0);
        cnt += 1.0;
    }
    let mean_len = len_sum / cnt;
    let len_norm = 0.75 + 0.25 * (mean_len / eff_avg_gl.max(1.0));
    let base_loc = raw_sc * role_mult / len_norm;
    if tsc > 0.0 {
        base_loc + (LOC_TIGHT_WEIGHT * tsc).min(LOC_TIGHT_CAP_RATIO * base_loc)
    } else {
        base_loc
    }
}

struct SemLocProfile {
    cos: Vec<f32>,
    mean_c: f32,
    max_c: f32,
}

impl SemLocProfile {
    fn build(
        gmeta_slice: &[u8],
        sv: Option<&SemVectorsData>,
        sem_offsets: Option<&[u32]>,
        di: usize,
        q_sem: Option<(&[i8], f32)>,
        has_card: bool,
    ) -> Option<Self> {
        let dg = gmeta_slice.len();
        if dg < SEM_LOC_MIN_DG {
            return None;
        }
        let (q_i8, q_scale) = q_sem?;
        let sv = sv?;
        let offs = sem_offsets?;
        if di + 1 >= offs.len() {
            return None;
        }
        let v_lo = offs[di] as usize;
        let v_hi = offs[di + 1] as usize;
        let n_vecs = v_hi.saturating_sub(v_lo);
        let d = sv.dim as usize;
        if d == 0 || q_i8.len() != d {
            return None;
        }
        let has_user = gmeta_slice.iter().any(|&m| (m & 0x03) == GROUP_FLAG_USER);
        let base_slots = if has_user { 9usize } else { 7usize };
        let card_slots = if has_card { 1usize } else { 0usize };
        if n_vecs < base_slots + card_slots + 2 {
            return None;
        }
        let p_cnt = n_vecs - base_slots - card_slots;
        let mut cos = Vec::with_capacity(p_cnt);
        let mut sum_c = 0.0f32;
        let mut max_c = f32::NEG_INFINITY;
        for p in 0..p_cnt {
            let vi = v_lo + base_slots + p;
            if vi >= sv.scales.len() || (vi + 1) * d > sv.vecs_i8.len() {
                return None;
            }
            let dv = &sv.vecs_i8[vi * d..(vi + 1) * d];
            let c = (dot_i8_slice(q_i8, dv) as f32) * q_scale * sv.scales[vi];
            cos.push(c);
            sum_c += c;
            if c > max_c {
                max_c = c;
            }
        }
        let mean_c = sum_c / (p_cnt as f32);
        if max_c > SEM_LOC_MAX_COS_MIN && (max_c - mean_c) > SEM_LOC_SPREAD_MIN {
            Some(Self { cos, mean_c, max_c })
        } else {
            None
        }
    }

    #[inline]
    fn mult(&self, g: usize, lo: usize, dg: usize) -> f32 {
        let p_cnt = self.cos.len();
        let frac = ((g - lo) as f32 + 0.5) / (dg as f32);
        let u = (frac * (p_cnt as f32) - 0.5).clamp(0.0, (p_cnt - 1) as f32);
        let p0 = u.floor() as usize;
        let p1 = (p0 + 1).min(p_cnt - 1);
        let t = u - (p0 as f32);
        let c_g = self.cos[p0] * (1.0 - t) + self.cos[p1] * t;
        let z = ((c_g - self.mean_c) / (self.max_c - self.mean_c).max(0.05)).clamp(-0.5, 1.0);
        1.0 + SEM_LOC_STRENGTH * z
    }
}

/// Localize top-3 non-adjacent `OVL-3` passages for a target subset of documents within one shard.
/// Uses balanced role/window-length/tight-quarter scoring multiplied by within-session semantic
/// passage alignment (`sem_vecs.bin`) on long sessions (`dg >= 8`, `>= 2` chronological semantic
/// passages). Never modifies session scores or index files.
#[allow(clippy::too_many_arguments)]
pub(crate) fn localize_shard_passages(
    pidx: &PassageIndex,
    term_weights: &[(u64, f32)],
    global_avg_group_len: f32,
    sv: Option<&SemVectorsData>,
    sem_offsets: Option<&[u32]>,
    q_sem: Option<(&[i8], f32)>,
    target_docs: &[u32],
) -> HashMap<u32, Vec<LocalPassageCand>> {
    let mut out: HashMap<u32, Vec<LocalPassageCand>> = HashMap::new();
    if target_docs.is_empty() || term_weights.is_empty() || pidx.num_groups == 0 {
        return out;
    }
    let ng = (pidx.num_groups as usize)
        .min(pidx.group_doc_ids.len())
        .min(pidx.group_meta.len());
    let n_docs = pidx.num_docs as usize;
    if ng == 0 || n_docs == 0 || pidx.doc_group_starts.len() <= n_docs {
        return out;
    }
    let active_terms = term_weights.len().min(64);
    let eff_avg_gl = if global_avg_group_len > 0.0 {
        global_avg_group_len
    } else {
        pidx.avg_group_len.max(1.0)
    };
    let inv_avg_gl = 0.40f32 / eff_avg_gl.max(1.0);
    let has_qmasks = pidx.has_qmasks();

    let mut w_idfs = [0.0f32; 64];
    for i in 0..active_terms {
        w_idfs[i] = term_weights[i].1;
    }

    // Build compact sorted list of unique valid target docs and map each to a small local bit/index.
    let mut docs_sorted: Vec<u32> = target_docs
        .iter()
        .copied()
        .filter(|&d| (d as usize) < n_docs)
        .collect();
    if docs_sorted.is_empty() {
        return out;
    }
    docs_sorted.sort_unstable();
    docs_sorted.dedup();

    // Map each target doc_idx -> compact range `[off, off + dg)` inside local bit buffers so
    // memory is proportional only to the target top-100 docs, not the entire shard.
    let mut doc_ranges: HashMap<u32, (usize, usize, usize, bool)> =
        HashMap::with_capacity(docs_sorted.len());
    let mut gid_ranges: Vec<(u32, u32, usize)> = Vec::with_capacity(docs_sorted.len());
    let mut total_local_groups = 0usize;
    for &di in &docs_sorted {
        let d = di as usize;
        let lo = (pidx.doc_group_starts[d] as usize).min(ng);
        let hi = (pidx.doc_group_starts[d + 1] as usize).min(ng);
        // Never localize synthetic GROUP_FLAG_CARD groups so citations remain 100% verbatim.
        let mut real_hi = hi;
        while real_hi > lo && (pidx.group_meta[real_hi - 1] & 0x03) == GROUP_FLAG_CARD {
            real_hi -= 1;
        }
        let has_card = real_hi < hi;
        if lo >= real_hi {
            continue;
        }
        let off = total_local_groups;
        let dg = real_hi - lo;
        doc_ranges.insert(di, (lo, real_hi, off, has_card));
        gid_ranges.push((lo as u32, real_hi as u32, off));
        total_local_groups += dg;
    }
    if total_local_groups == 0 {
        return out;
    }

    let mut g_bits = vec![0u64; total_local_groups];
    let mut g_qbits = if has_qmasks {
        vec![[0u64; 4]; total_local_groups]
    } else {
        Vec::new()
    };

    for ti in 0..active_terms {
        let Some((slice, qmsl)) = pidx.posting_and_qmask_slices(term_weights[ti].0) else {
            continue;
        };
        let bit = 1u64 << ti;
        let mut pos = 0usize;
        let mut gid = 0u32;
        let mut first = true;
        let mut pi = 0usize;
        let mut r_idx = 0usize;
        while pos < slice.len() && r_idx < gid_ranges.len() {
            let delta = read_varint_u32(slice, &mut pos);
            gid = if first {
                first = false;
                delta
            } else {
                gid.saturating_add(delta)
            };
            while r_idx < gid_ranges.len() && gid >= gid_ranges[r_idx].1 {
                r_idx += 1;
            }
            if r_idx >= gid_ranges.len() {
                break;
            }
            let (r_lo, r_hi, r_off) = gid_ranges[r_idx];
            if gid >= r_lo && gid < r_hi {
                let lg = r_off + (gid - r_lo) as usize;
                g_bits[lg] |= bit;
                if has_qmasks {
                    let qm = if let Some(qbytes) = qmsl {
                        let byte = qbytes.get(pi >> 1).copied().unwrap_or(0xFF);
                        if (pi & 1) == 0 {
                            byte & 0x0F
                        } else {
                            byte >> 4
                        }
                    } else {
                        0x0F
                    };
                    let qb = &mut g_qbits[lg];
                    if (qm & 1) != 0 {
                        qb[0] |= bit;
                    }
                    if (qm & 2) != 0 {
                        qb[1] |= bit;
                    }
                    if (qm & 4) != 0 {
                        qb[2] |= bit;
                    }
                    if (qm & 8) != 0 {
                        qb[3] |= bit;
                    }
                }
            }
            pi += 1;
        }
    }

    let gmeta = &pidx.group_meta;
    for &di in &docs_sorted {
        let Some(&(lo, hi, off, has_card)) = doc_ranges.get(&di) else {
            continue;
        };
        let dg = hi - lo;
        let profile =
            SemLocProfile::build(&gmeta[lo..hi], sv, sem_offsets, di as usize, q_sem, has_card);
        let mut loc = Top3Loc::default();
        for rel in 0..dg {
            let lg = off + rel;
            let b0 = g_bits[lg];
            if b0 == 0 {
                continue;
            }
            let g = lo + rel;
            let (b_left, prev_q3) = if rel > 0 && g_bits[lg - 1] != 0 {
                (
                    g_bits[lg - 1] & !b0,
                    if has_qmasks { g_qbits[lg - 1][3] } else { 0 },
                )
            } else {
                (0, 0)
            };
            let (b_right, next_q0) = if rel + 1 < dg && g_bits[lg + 1] != 0 {
                (
                    g_bits[lg + 1] & !b0,
                    if has_qmasks { g_qbits[lg + 1][0] } else { 0 },
                )
            } else {
                (0, 0)
            };
            let tsc = if has_qmasks {
                eval_group_tight(
                    g_qbits[lg],
                    b0,
                    prev_q3,
                    next_q0,
                    gmeta[g],
                    inv_avg_gl,
                    &w_idfs,
                )
            } else {
                0.0
            };
            let bal_sc = eval_balanced_loc(b0, b_left, b_right, g, gmeta, eff_avg_gl, &w_idfs, tsc);
            let mult = match &profile {
                Some(p) => p.mult(g, lo, dg),
                None => 1.0,
            };
            loc.record(rel as u32, bal_sc * mult);
        }

        let mut cands = Vec::with_capacity(HPASS_SLOTS_PER_DOC);
        for &(sc, rel_g) in &loc.top {
            if sc <= 0.0 {
                break;
            }
            cands.push(LocalPassageCand {
                start_group: rel_g.saturating_sub(1),
                end_group: (rel_g + 1).min((dg - 1) as u32),
                doc_group_count: dg as u32,
                score: sc,
            });
        }
        if !cands.is_empty() {
            out.insert(di, cands);
        }
    }
    out
}

/// Rank top-`k` passages hierarchically from fused session hits and per-doc localized candidates.
/// Prefix-consistent for all `k` (`V2_SEM_LOC_LONG_SLOT1` tiering).
pub(crate) fn rank_hierarchical_passages(
    fused: &[Hit],
    doc_cands: &HashMap<String, Vec<LocalPassageCand>>,
    k: usize,
) -> Vec<PassageHit> {
    if k == 0 || fused.is_empty() || doc_cands.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<PassageHit> = Vec::with_capacity(fused.len() * HPASS_SLOTS_PER_DOC);
    for sess_hit in fused.iter().take(100) {
        let Some(cands) = doc_cands.get(&sess_hit.id) else {
            continue;
        };
        if cands.is_empty() {
            continue;
        }
        let c0_sc = cands[0].score.max(1e-6);
        let dg = cands[0].doc_group_count;
        for (si, c) in cands.iter().take(HPASS_SLOTS_PER_DOC).enumerate() {
            let ratio = c.score / c0_sc;
            let mult = match si {
                0 => 1.0,
                1 if dg >= LONG_SLOT1_MIN_DG && ratio >= LONG_SLOT1_MIN_RATIO => {
                    HPASS_SLOT1_LONG_BASE + HPASS_SLOT1_LONG_SLOPE * ratio
                }
                1 => HPASS_SLOT1_BASE + HPASS_SLOT1_SLOPE * ratio,
                _ => HPASS_SLOT2_BASE + HPASS_SLOT2_SLOPE * ratio,
            };
            out.push(PassageHit {
                doc_id: sess_hit.id.clone(),
                start_group: c.start_group,
                end_group: c.end_group,
                doc_group_count: c.doc_group_count,
                score: sess_hit.score * mult,
                session_score: sess_hit.score,
                passage_score: c.score,
            });
        }
    }
    out.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
            .then_with(|| a.start_group.cmp(&b.start_group))
    });
    out.truncate(k);
    out
}

/// Mirror `extract_doc_passage_groups` while recording inclusive `(step_start, step_end, flag)`
/// for every emitted doc-local group.
pub fn extract_group_step_spans(
    step_roles: &[String],
    step_texts: &[String],
    user_masks: &[Option<Vec<bool>>],
    repo: &str,
) -> Vec<(u32, u32, u8)> {
    let mut est_content_words: usize = 0;
    for (si, (role, text)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if text.is_empty()
            || (role == "system" && !crate::ingest::is_operational_system_prose_step(role, text))
        {
            continue;
        }
        if role == "user" {
            let distinct = user_masks
                .get(si)
                .and_then(|o| o.as_deref())
                .map(|m| m.iter().filter(|&&b| !b).count())
                .unwrap_or(0);
            est_content_words += (distinct * 2) / 3;
        } else {
            let capped_len = text.len().min(NON_USER_STEP_MAX_BYTES);
            est_content_words += capped_len / 10;
        }
    }
    let target_words =
        (est_content_words / MAX_GROUPS_PER_DOC).clamp(MIN_GROUP_WORDS, MAX_TARGET_WORDS);

    let mut out: Vec<(u32, u32, u8)> = Vec::new();
    let mut cur_len: usize = 0;
    let mut cur_raw_words: usize = 0;
    let mut cur_flag: u8 = GROUP_FLAG_USER;
    let mut cur_s_lo: u32 = u32::MAX;
    let mut cur_s_hi: u32 = 0;

    let flush = |cur_len: &mut usize,
                 cur_raw_words: &mut usize,
                 cur_s_lo: &mut u32,
                 cur_s_hi: &mut u32,
                 flag: u8,
                 out: &mut Vec<(u32, u32, u8)>| {
        if *cur_len == 0 {
            *cur_raw_words = 0;
            *cur_s_lo = u32::MAX;
            *cur_s_hi = 0;
            return;
        }
        let lo = if *cur_s_lo == u32::MAX { 0 } else { *cur_s_lo };
        out.push((lo, (*cur_s_hi).max(lo), flag));
        *cur_len = 0;
        *cur_raw_words = 0;
        *cur_s_lo = u32::MAX;
        *cur_s_hi = 0;
    };

    let push_fp = |si: u32,
                   step_flag: u8,
                   cur_len: &mut usize,
                   cur_raw_words: &mut usize,
                   cur_flag: &mut u8,
                   cur_s_lo: &mut u32,
                   cur_s_hi: &mut u32,
                   out: &mut Vec<(u32, u32, u8)>| {
        if *cur_len == 0 {
            *cur_s_lo = si;
            *cur_s_hi = si;
        } else {
            if si < *cur_s_lo {
                *cur_s_lo = si;
            }
            if si > *cur_s_hi {
                *cur_s_hi = si;
            }
        }
        *cur_len += 1;
        *cur_raw_words += 1;
        if *cur_raw_words >= target_words && out.len() < HARD_MAX_GROUPS_PER_DOC {
            flush(cur_len, cur_raw_words, cur_s_lo, cur_s_hi, *cur_flag, out);
            *cur_flag = step_flag;
        }
    };

    for (si, (role, text)) in step_roles.iter().zip(step_texts.iter()).enumerate() {
        if text.is_empty()
            || (role == "system" && !crate::ingest::is_operational_system_prose_step(role, text))
        {
            continue;
        }
        let step_flag =
            if role == "user" || crate::ingest::is_operational_system_task_step(role, text) {
                GROUP_FLAG_USER
            } else if crate::ingest::is_tool_like_step(role, text) {
                GROUP_FLAG_TOOL
            } else {
                GROUP_FLAG_PROSE
            };
        if cur_len > 0
            && step_flag != cur_flag
            && (step_flag == GROUP_FLAG_USER || cur_flag == GROUP_FLAG_USER || cur_raw_words >= 12)
        {
            flush(
                &mut cur_len,
                &mut cur_raw_words,
                &mut cur_s_lo,
                &mut cur_s_hi,
                cur_flag,
                &mut out,
            );
        }
        if cur_len == 0 {
            cur_flag = step_flag;
        }
        let si_u = si as u32;
        if role == "user" {
            let mask = user_masks.get(si).and_then(|o| o.as_deref()).unwrap_or(&[]);
            extract_user_text_folded_fps(text, mask, |_| {
                push_fp(
                    si_u,
                    step_flag,
                    &mut cur_len,
                    &mut cur_raw_words,
                    &mut cur_flag,
                    &mut cur_s_lo,
                    &mut cur_s_hi,
                    &mut out,
                );
            });
        } else if text.len() > NON_USER_STEP_MAX_BYTES {
            let len = text.len();
            let head_end = floor_char_boundary(text, NON_USER_STEP_HEAD_BYTES);
            let tail_start = ceil_char_boundary(text, len - NON_USER_STEP_TAIL_BYTES);
            let m1_raw = (len / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m1_start = ceil_char_boundary(text, m1_raw.max(head_end));
            let m1_end =
                floor_char_boundary(text, (m1_start + NON_USER_STEP_MID_BYTES).min(tail_start));
            let m2_raw = ((2 * len) / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m2_start = ceil_char_boundary(text, m2_raw.max(m1_end));
            let m2_end =
                floor_char_boundary(text, (m2_start + NON_USER_STEP_MID_BYTES).min(tail_start));
            let windows: [&str; 4] = [
                &text[..head_end],
                if m1_end > m1_start {
                    &text[m1_start..m1_end]
                } else {
                    ""
                },
                if m2_end > m2_start {
                    &text[m2_start..m2_end]
                } else {
                    ""
                },
                &text[tail_start..],
            ];
            for (wi, slice) in windows.iter().enumerate() {
                if slice.is_empty() {
                    continue;
                }
                if wi > 0 && cur_raw_words >= 12 {
                    flush(
                        &mut cur_len,
                        &mut cur_raw_words,
                        &mut cur_s_lo,
                        &mut cur_s_hi,
                        cur_flag,
                        &mut out,
                    );
                    cur_flag = step_flag;
                }
                extract_text_folded_fps(slice, |_| {
                    push_fp(
                        si_u,
                        step_flag,
                        &mut cur_len,
                        &mut cur_raw_words,
                        &mut cur_flag,
                        &mut cur_s_lo,
                        &mut cur_s_hi,
                        &mut out,
                    );
                });
            }
        } else {
            let sys_cleaned;
            let eff_text: &str =
                if role == "system" && text.trim_start().starts_with("Message Type:") {
                    sys_cleaned = crate::ingest::strip_system_message_labels(text);
                    sys_cleaned.as_str()
                } else {
                    text.as_str()
                };
            extract_text_folded_fps(eff_text, |_| {
                push_fp(
                    si_u,
                    step_flag,
                    &mut cur_len,
                    &mut cur_raw_words,
                    &mut cur_flag,
                    &mut cur_s_lo,
                    &mut cur_s_hi,
                    &mut out,
                );
            });
        }
    }
    flush(
        &mut cur_len,
        &mut cur_raw_words,
        &mut cur_s_lo,
        &mut cur_s_hi,
        cur_flag,
        &mut out,
    );
    if out.is_empty() && !repo.is_empty() {
        let mut any = false;
        extract_text_folded_fps(repo, |_| any = true);
        if any {
            out.push((0, 0, GROUP_FLAG_USER));
        }
    }
    out
}

/// Resolve an exact inclusive `(step_start, step_end)` turn span from an original [`Trace`]
/// (and optional [`BoilerplateTable`]) matching `extract_doc_passage_groups` 1-to-1.
pub fn resolve_passage_step_span_from_trace(
    trace: &crate::ingest::Trace,
    bp: Option<&crate::ingest::BoilerplateTable>,
    start_group: u32,
    end_group: u32,
) -> Option<(u32, u32)> {
    let step_roles: Vec<String> = trace.steps.iter().map(|s| s.role.clone()).collect();
    let step_texts: Vec<String> = trace.steps.iter().map(|s| s.text.clone()).collect();
    let empty_bp;
    let eff_bp = match bp {
        Some(t) => t,
        None => {
            empty_bp = crate::ingest::BoilerplateTable::empty();
            &empty_bp
        }
    };
    let user_masks: Vec<Option<Vec<bool>>> = step_roles
        .iter()
        .zip(step_texts.iter())
        .map(|(r, t)| {
            if r == "user" {
                Some(crate::ingest::user_step_boilerplate_mask(t, eff_bp).0)
            } else {
                None
            }
        })
        .collect();
    let spans = extract_group_step_spans(&step_roles, &step_texts, &user_masks, &trace.repo);
    if spans.is_empty() {
        return None;
    }
    let s0 = (start_group as usize).min(spans.len() - 1);
    let s1 = (end_group as usize).max(s0).min(spans.len() - 1);
    let step_lo = spans[s0].0;
    let step_hi = spans[s1].1.max(step_lo);
    Some((step_lo, step_hi))
}

/// Resolve an inclusive `(step_start, step_end)` turn span directly from stored `docs.bin`
/// step texts and `passages.bin` `group_meta[lo..hi]` without requiring roles or original trace
/// JSONL. Delegates to [`resolve_passage_step_span_from_steps_with_bp`] with `bp = None` (fast
/// linear fallback).
pub fn resolve_passage_step_span_from_steps(
    step_texts: &[String],
    group_meta: &[u8],
    start_group: u32,
    end_group: u32,
) -> Option<(u32, u32)> {
    resolve_passage_step_span_from_steps_with_bp(step_texts, group_meta, None, start_group, end_group)
}

/// Resolve an inclusive `(step_start, step_end)` turn span directly from stored `docs.bin`
/// step texts, `passages.bin` `group_meta`, and an optional global [`BoilerplateTable`].
///
/// - When `bp` is `Some(table)` (including an empty table for stores that wrote `boilerplate.bin`),
///   runs the deterministic streaming `(flag, uniq_cnt)` beam aligner (`V2_ALIGN_WITH_BP`).
/// - When `bp` is `None` (legacy stores or callers without `boilerplate.bin`), falls back to the
///   lightweight cumulative-word linear interpolator.
pub fn resolve_passage_step_span_from_steps_with_bp(
    step_texts: &[String],
    group_meta: &[u8],
    bp: Option<&crate::ingest::BoilerplateTable>,
    start_group: u32,
    end_group: u32,
) -> Option<(u32, u32)> {
    if step_texts.is_empty() || group_meta.is_empty() {
        return None;
    }
    if let Some(table) = bp {
        let spans = align_steps_to_group_meta(step_texts, group_meta, table);
        return Some(map_group_range_to_steps(
            &spans,
            group_meta.len(),
            start_group,
            end_group,
            step_texts.len(),
        ));
    }
    resolve_passage_step_span_linear(step_texts, group_meta, start_group, end_group)
}

const ALIGN_BEAM_WIDTH: usize = 16;
const ALIGN_BEAM_COST_PRUNE: u32 = 400;
const ALIGN_BEAM_MAX_G_OVER: usize = 4;

const ALIGN_ROLE_SKIP: u8 = 0;
const ALIGN_ROLE_USER: u8 = 1;
const ALIGN_ROLE_USER_SYS: u8 = 2;
const ALIGN_ROLE_PROSE: u8 = 3;
const ALIGN_ROLE_TOOL: u8 = 4;

#[derive(Clone, Copy)]
struct AlignBeamState {
    g_idx: u16,
    cur_flag: u8,
    cur_raw_words: u16,
    uniq_len: u8,
    uniq_bloom: u64,
    uniq_buf: [u64; 63],
    cost: u32,
    node_idx: u32,
}

impl AlignBeamState {
    fn new() -> Self {
        Self {
            g_idx: 0,
            cur_flag: GROUP_FLAG_USER,
            cur_raw_words: 0,
            uniq_len: 0,
            uniq_bloom: 0,
            uniq_buf: [0u64; 63],
            cost: 0,
            node_idx: 0,
        }
    }

    #[inline(always)]
    fn push_fp(&mut self, fp: u64) {
        let len = self.uniq_len as usize;
        if len < 63 {
            let bit = 1u64 << (fp & 63);
            if (self.uniq_bloom & bit) == 0 {
                self.uniq_bloom |= bit;
                self.uniq_buf[len] = fp;
                self.uniq_len += 1;
            } else if !self.uniq_buf[..len].contains(&fp) {
                self.uniq_buf[len] = fp;
                self.uniq_len += 1;
            }
        }
    }
}

struct AlignStepPrecomp {
    non_user_chunks: Vec<Vec<u64>>,
    sys_msg_chunk: Option<Vec<u64>>,
    is_empty: bool,
    is_msg_task: bool,
    is_strong_sys_prompt: bool,
    is_sys_skip_prefix: bool,
    text_is_tool: bool,
}

#[inline]
fn is_strong_sys_prompt_text(trimmed: &str) -> bool {
    trimmed.starts_with("You are ")
        || trimmed.starts_with("# AGENTS.md")
        || trimmed.starts_with("AGENTS.md")
        || trimmed.starts_with("agents-md:")
        || trimmed.starts_with("Fork started")
        || trimmed.starts_with("Remote Control")
}

fn align_precomp_steps(step_texts: &[String]) -> Vec<AlignStepPrecomp> {
    let mut out = Vec::with_capacity(step_texts.len());
    for text in step_texts {
        if text.is_empty() {
            out.push(AlignStepPrecomp {
                non_user_chunks: Vec::new(),
                sys_msg_chunk: None,
                is_empty: true,
                is_msg_task: false,
                is_strong_sys_prompt: false,
                is_sys_skip_prefix: true,
                text_is_tool: false,
            });
            continue;
        }
        let trimmed = text.trim_start();
        let is_msg_task = crate::ingest::is_operational_system_task_step("system", text);
        let is_strong_sys_prompt = is_strong_sys_prompt_text(trimmed);
        let is_sys_skip_prefix = !crate::ingest::is_operational_system_prose_step("system", text);
        let text_is_tool = crate::ingest::is_tool_like_step("assistant", text);

        let mut non_user_chunks = Vec::new();
        let mut sys_msg_chunk = None;
        if text.len() > NON_USER_STEP_MAX_BYTES {
            let len = text.len();
            let head_end = floor_char_boundary(text, NON_USER_STEP_HEAD_BYTES);
            let tail_start = ceil_char_boundary(text, len - NON_USER_STEP_TAIL_BYTES);
            let m1_raw = (len / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m1_start = ceil_char_boundary(text, m1_raw.max(head_end));
            let m1_end =
                floor_char_boundary(text, (m1_start + NON_USER_STEP_MID_BYTES).min(tail_start));
            let m2_raw = ((2 * len) / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m2_start = ceil_char_boundary(text, m2_raw.max(m1_end));
            let m2_end =
                floor_char_boundary(text, (m2_start + NON_USER_STEP_MID_BYTES).min(tail_start));
            for slice in [
                &text[..head_end],
                if m1_end > m1_start {
                    &text[m1_start..m1_end]
                } else {
                    ""
                },
                if m2_end > m2_start {
                    &text[m2_start..m2_end]
                } else {
                    ""
                },
                &text[tail_start..],
            ] {
                if !slice.is_empty() {
                    let mut v = Vec::new();
                    extract_text_folded_fps(slice, |fp| v.push(fp));
                    non_user_chunks.push(v);
                }
            }
        } else {
            let mut v = Vec::new();
            extract_text_folded_fps(text, |fp| v.push(fp));
            non_user_chunks.push(v);
            if trimmed.starts_with("Message Type:") {
                let cleaned = crate::ingest::strip_system_message_labels(text);
                let mut sv = Vec::new();
                extract_text_folded_fps(&cleaned, |fp| sv.push(fp));
                sys_msg_chunk = Some(sv);
            }
        }

        out.push(AlignStepPrecomp {
            non_user_chunks,
            sys_msg_chunk,
            is_empty: false,
            is_msg_task,
            is_strong_sys_prompt,
            is_sys_skip_prefix,
            text_is_tool,
        });
    }
    out
}

#[inline(always)]
fn align_flush_cost(g_idx: usize, cur_flag: u8, uniq_len: u8, group_meta: &[u8]) -> u32 {
    let g_len = group_meta.len();
    if g_idx >= g_len {
        return 120;
    }
    let meta = group_meta[g_idx];
    let act_flag = meta & 0x03;
    let act_uniq = meta >> 2;
    let pred_uniq = uniq_len.clamp(1, 63);
    if cur_flag != act_flag {
        80
    } else if g_idx == 0 && act_uniq >= pred_uniq && act_uniq - pred_uniq <= 6 {
        0
    } else {
        (pred_uniq as i32 - act_uniq as i32).unsigned_abs() * 3
    }
}

#[inline(always)]
fn align_flush_state(st: &mut AlignBeamState, group_meta: &[u8]) {
    if st.cur_raw_words == 0 {
        return;
    }
    st.cost = st
        .cost
        .saturating_add(align_flush_cost(st.g_idx as usize, st.cur_flag, st.uniq_len, group_meta));
    st.g_idx = st.g_idx.saturating_add(1);
    st.cur_raw_words = 0;
    st.uniq_len = 0;
    st.uniq_bloom = 0;
}

fn align_apply_choice(
    st: &mut AlignBeamState,
    choice: u8,
    pre: &AlignStepPrecomp,
    user_fps: Option<&[u64]>,
    group_meta: &[u8],
    tw: usize,
) {
    if choice == ALIGN_ROLE_SKIP {
        return;
    }
    let step_flag = match choice {
        ALIGN_ROLE_USER | ALIGN_ROLE_USER_SYS => GROUP_FLAG_USER,
        ALIGN_ROLE_TOOL => GROUP_FLAG_TOOL,
        _ => GROUP_FLAG_PROSE,
    };
    if st.cur_raw_words > 0
        && step_flag != st.cur_flag
        && (step_flag == GROUP_FLAG_USER || st.cur_flag == GROUP_FLAG_USER || st.cur_raw_words >= 12)
    {
        align_flush_state(st, group_meta);
    }
    if st.cur_raw_words == 0 {
        st.cur_flag = step_flag;
    }

    if choice == ALIGN_ROLE_USER {
        if let Some(fps) = user_fps {
            for &fp in fps {
                st.push_fp(fp);
                st.cur_raw_words = st.cur_raw_words.saturating_add(1);
                if st.cur_raw_words as usize >= tw && (st.g_idx as usize) < HARD_MAX_GROUPS_PER_DOC
                {
                    align_flush_state(st, group_meta);
                    st.cur_flag = step_flag;
                }
            }
        }
    } else if choice == ALIGN_ROLE_USER_SYS {
        if let Some(ref sv) = pre.sys_msg_chunk {
            for &fp in sv {
                st.push_fp(fp);
                st.cur_raw_words = st.cur_raw_words.saturating_add(1);
                if st.cur_raw_words as usize >= tw && (st.g_idx as usize) < HARD_MAX_GROUPS_PER_DOC
                {
                    align_flush_state(st, group_meta);
                    st.cur_flag = step_flag;
                }
            }
        } else {
            for (wi, chunk) in pre.non_user_chunks.iter().enumerate() {
                if wi > 0 && st.cur_raw_words >= 12 {
                    align_flush_state(st, group_meta);
                    st.cur_flag = step_flag;
                }
                for &fp in chunk {
                    st.push_fp(fp);
                    st.cur_raw_words = st.cur_raw_words.saturating_add(1);
                    if st.cur_raw_words as usize >= tw
                        && (st.g_idx as usize) < HARD_MAX_GROUPS_PER_DOC
                    {
                        align_flush_state(st, group_meta);
                        st.cur_flag = step_flag;
                    }
                }
            }
        }
    } else {
        for (wi, chunk) in pre.non_user_chunks.iter().enumerate() {
            if wi > 0 && st.cur_raw_words >= 12 {
                align_flush_state(st, group_meta);
                st.cur_flag = step_flag;
            }
            for &fp in chunk {
                st.push_fp(fp);
                st.cur_raw_words = st.cur_raw_words.saturating_add(1);
                if st.cur_raw_words as usize >= tw && (st.g_idx as usize) < HARD_MAX_GROUPS_PER_DOC
                {
                    align_flush_state(st, group_meta);
                    st.cur_flag = step_flag;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn align_run_beam_for_tw(
    step_texts: &[String],
    precomps: &[AlignStepPrecomp],
    user_fps_cache: &mut [Option<Vec<u64>>],
    group_meta: &[u8],
    eff_bp: &crate::ingest::BoilerplateTable,
    has_user_groups: bool,
    has_tool_groups: bool,
    tw: usize,
) -> (u32, usize, Vec<u8>) {
    let g_len = group_meta.len();
    let s_len = step_texts.len();
    let mut arena: Vec<(u32, u8)> = Vec::with_capacity(s_len * ALIGN_BEAM_WIDTH);
    arena.push((u32::MAX, ALIGN_ROLE_SKIP));

    let mut beam: Vec<AlignBeamState> = Vec::with_capacity(ALIGN_BEAM_WIDTH);
    beam.push(AlignBeamState::new());
    let mut next_beam: Vec<AlignBeamState> = Vec::with_capacity(ALIGN_BEAM_WIDTH * 4);
    let mut dedup_map: FpMap<usize> = FpMap::default();
    dedup_map.reserve(ALIGN_BEAM_WIDTH * 4);

    for (si, (text, pre)) in step_texts.iter().zip(precomps.iter()).enumerate() {
        next_beam.clear();
        let mut best_step_cost = u32::MAX;

        for st in &beam {
            let g = st.g_idx as usize;
            let mut choices: [(u8, u32); 4] = [(ALIGN_ROLE_SKIP, 0); 4];
            let mut n_choices = 0usize;

            if pre.is_empty {
                choices[n_choices] = (ALIGN_ROLE_SKIP, 0);
                n_choices += 1;
            } else {
                let want_user = has_user_groups
                    && !pre.is_msg_task
                    && ((g < g_len && (group_meta[g] & 0x03) == GROUP_FLAG_USER)
                        || (st.cur_raw_words > 0
                            && g + 1 < g_len
                            && (group_meta[g + 1] & 0x03) == GROUP_FLAG_USER)
                        || (g < g_len
                            && st.cur_raw_words > 0
                            && (group_meta[g] & 0x03) == st.cur_flag
                            && (group_meta[g] >> 2) == st.uniq_len.clamp(1, 63)));

                if pre.is_msg_task {
                    choices[n_choices] = (ALIGN_ROLE_USER_SYS, 0);
                    n_choices += 1;
                    choices[n_choices] = (ALIGN_ROLE_PROSE, 8);
                    n_choices += 1;
                    choices[n_choices] = (ALIGN_ROLE_SKIP, 20);
                    n_choices += 1;
                } else if pre.is_strong_sys_prompt {
                    choices[n_choices] = (ALIGN_ROLE_SKIP, 0);
                    n_choices += 1;
                    choices[n_choices] = (ALIGN_ROLE_PROSE, 14);
                    n_choices += 1;
                    if want_user {
                        choices[n_choices] = (ALIGN_ROLE_USER, 14);
                        n_choices += 1;
                    }
                } else if pre.text_is_tool {
                    choices[n_choices] = (ALIGN_ROLE_TOOL, 0);
                    n_choices += 1;
                    if pre.is_sys_skip_prefix {
                        choices[n_choices] = (ALIGN_ROLE_SKIP, 2);
                        n_choices += 1;
                    }
                    if want_user && text.len() <= 32768 {
                        choices[n_choices] = (ALIGN_ROLE_USER, 15);
                        n_choices += 1;
                    }
                } else {
                    choices[n_choices] = (ALIGN_ROLE_PROSE, 0);
                    n_choices += 1;
                    if want_user {
                        choices[n_choices] = (ALIGN_ROLE_USER, 1);
                        n_choices += 1;
                    }
                    if pre.is_sys_skip_prefix {
                        choices[n_choices] = (ALIGN_ROLE_SKIP, 2);
                        n_choices += 1;
                    }
                    if has_tool_groups
                        && ((g < g_len && (group_meta[g] & 0x03) == GROUP_FLAG_TOOL)
                            || (st.cur_raw_words > 0
                                && g + 1 < g_len
                                && (group_meta[g + 1] & 0x03) == GROUP_FLAG_TOOL))
                    {
                        choices[n_choices] = (ALIGN_ROLE_TOOL, 6);
                        n_choices += 1;
                    }
                }
            }

            for &(ch, pen) in &choices[..n_choices] {
                let mut child = *st;
                child.cost = child.cost.saturating_add(pen);
                let user_slice = if ch == ALIGN_ROLE_USER {
                    if user_fps_cache[si].is_none() {
                        let mask = crate::ingest::user_step_boilerplate_mask(text, eff_bp).0;
                        let mut v = Vec::new();
                        extract_user_text_folded_fps(text, &mask, |fp| v.push(fp));
                        user_fps_cache[si] = Some(v);
                    }
                    user_fps_cache[si].as_deref()
                } else {
                    None
                };
                align_apply_choice(&mut child, ch, pre, user_slice, group_meta, tw);
                if (child.g_idx as usize) > g_len + ALIGN_BEAM_MAX_G_OVER {
                    continue;
                }
                if child.cost < best_step_cost {
                    best_step_cost = child.cost;
                }
                let node_id = arena.len() as u32;
                arena.push((st.node_idx, ch));
                child.node_idx = node_id;
                next_beam.push(child);
            }
        }

        if next_beam.is_empty() {
            let mut st = beam[0];
            let node_id = arena.len() as u32;
            arena.push((st.node_idx, ALIGN_ROLE_SKIP));
            st.node_idx = node_id;
            beam.clear();
            beam.push(st);
            continue;
        }

        let cost_cap = best_step_cost.saturating_add(ALIGN_BEAM_COST_PRUNE);
        dedup_map.clear();
        let mut kept: Vec<AlignBeamState> = Vec::with_capacity(next_beam.len());
        for cand in next_beam.drain(..) {
            if cand.cost > cost_cap {
                continue;
            }
            let key = ((cand.g_idx as u64) << 24)
                | ((cand.cur_flag as u64) << 16)
                | (cand.cur_raw_words as u64);
            if let Some(&idx) = dedup_map.get(&key) {
                if cand.cost < kept[idx].cost {
                    kept[idx] = cand;
                }
            } else {
                dedup_map.insert(key, kept.len());
                kept.push(cand);
            }
        }
        kept.sort_unstable_by(|a, b| {
            a.cost.cmp(&b.cost).then_with(|| {
                (a.g_idx as usize)
                    .abs_diff(g_len)
                    .cmp(&(b.g_idx as usize).abs_diff(g_len))
            })
        });
        kept.truncate(ALIGN_BEAM_WIDTH);
        beam = kept;
    }

    let mut best_final = beam[0];
    let mut best_score = u32::MAX;
    for mut st in beam {
        align_flush_state(&mut st, group_meta);
        let diff_pen = (st.g_idx as usize).abs_diff(g_len) as u32 * 120;
        let tot = st.cost.saturating_add(diff_pen);
        if tot < best_score {
            best_score = tot;
            best_final = st;
        }
    }

    let mut chosen = vec![ALIGN_ROLE_SKIP; s_len];
    let mut cur = best_final.node_idx;
    for si in (0..s_len).rev() {
        let (parent, ch) = arena[cur as usize];
        chosen[si] = ch;
        cur = parent;
    }

    (best_score, best_final.g_idx as usize, chosen)
}

fn align_replay_spans(
    precomps: &[AlignStepPrecomp],
    user_fps_cache: &[Option<Vec<u64>>],
    chosen: &[u8],
    tw: usize,
) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    let mut cur_raw_words = 0usize;
    let mut cur_flag = GROUP_FLAG_USER;
    let mut cur_s_lo = u32::MAX;
    let mut cur_s_hi = 0u32;

    let flush = |cur_raw_words: &mut usize,
                 cur_s_lo: &mut u32,
                 cur_s_hi: &mut u32,
                 out: &mut Vec<(u32, u32)>| {
        if *cur_raw_words == 0 {
            *cur_s_lo = u32::MAX;
            *cur_s_hi = 0;
            return;
        }
        let lo = if *cur_s_lo == u32::MAX { 0 } else { *cur_s_lo };
        out.push((lo, (*cur_s_hi).max(lo)));
        *cur_raw_words = 0;
        *cur_s_lo = u32::MAX;
        *cur_s_hi = 0;
    };

    let push_word = |si_u: u32,
                     step_flag: u8,
                     cur_raw_words: &mut usize,
                     cur_flag: &mut u8,
                     cur_s_lo: &mut u32,
                     cur_s_hi: &mut u32,
                     out: &mut Vec<(u32, u32)>| {
        if *cur_raw_words == 0 {
            *cur_s_lo = si_u;
            *cur_s_hi = si_u;
        } else {
            if si_u < *cur_s_lo {
                *cur_s_lo = si_u;
            }
            if si_u > *cur_s_hi {
                *cur_s_hi = si_u;
            }
        }
        *cur_raw_words += 1;
        if *cur_raw_words >= tw && out.len() < HARD_MAX_GROUPS_PER_DOC {
            flush(cur_raw_words, cur_s_lo, cur_s_hi, out);
            *cur_flag = step_flag;
        }
    };

    for (si, ((pre, &ch), ucache)) in precomps
        .iter()
        .zip(chosen.iter())
        .zip(user_fps_cache.iter())
        .enumerate()
    {
        if ch == ALIGN_ROLE_SKIP {
            continue;
        }
        let step_flag = match ch {
            ALIGN_ROLE_USER | ALIGN_ROLE_USER_SYS => GROUP_FLAG_USER,
            ALIGN_ROLE_TOOL => GROUP_FLAG_TOOL,
            _ => GROUP_FLAG_PROSE,
        };
        if cur_raw_words > 0
            && step_flag != cur_flag
            && (step_flag == GROUP_FLAG_USER || cur_flag == GROUP_FLAG_USER || cur_raw_words >= 12)
        {
            flush(&mut cur_raw_words, &mut cur_s_lo, &mut cur_s_hi, &mut out);
        }
        if cur_raw_words == 0 {
            cur_flag = step_flag;
        }
        let si_u = si as u32;
        if ch == ALIGN_ROLE_USER {
            if let Some(ref fps) = ucache {
                for _ in fps {
                    push_word(
                        si_u,
                        step_flag,
                        &mut cur_raw_words,
                        &mut cur_flag,
                        &mut cur_s_lo,
                        &mut cur_s_hi,
                        &mut out,
                    );
                }
            }
        } else if ch == ALIGN_ROLE_USER_SYS {
            if let Some(ref sv) = pre.sys_msg_chunk {
                for _ in sv {
                    push_word(
                        si_u,
                        step_flag,
                        &mut cur_raw_words,
                        &mut cur_flag,
                        &mut cur_s_lo,
                        &mut cur_s_hi,
                        &mut out,
                    );
                }
            } else {
                for (wi, chunk) in pre.non_user_chunks.iter().enumerate() {
                    if wi > 0 && cur_raw_words >= 12 {
                        flush(&mut cur_raw_words, &mut cur_s_lo, &mut cur_s_hi, &mut out);
                        cur_flag = step_flag;
                    }
                    for _ in chunk {
                        push_word(
                            si_u,
                            step_flag,
                            &mut cur_raw_words,
                            &mut cur_flag,
                            &mut cur_s_lo,
                            &mut cur_s_hi,
                            &mut out,
                        );
                    }
                }
            }
        } else {
            for (wi, chunk) in pre.non_user_chunks.iter().enumerate() {
                if wi > 0 && cur_raw_words >= 12 {
                    flush(&mut cur_raw_words, &mut cur_s_lo, &mut cur_s_hi, &mut out);
                    cur_flag = step_flag;
                }
                for _ in chunk {
                    push_word(
                        si_u,
                        step_flag,
                        &mut cur_raw_words,
                        &mut cur_flag,
                        &mut cur_s_lo,
                        &mut cur_s_hi,
                        &mut out,
                    );
                }
            }
        }
    }
    flush(&mut cur_raw_words, &mut cur_s_lo, &mut cur_s_hi, &mut out);
    out
}

fn align_steps_to_group_meta(
    step_texts: &[String],
    group_meta: &[u8],
    eff_bp: &crate::ingest::BoilerplateTable,
) -> Vec<(u32, u32)> {
    let g_len = group_meta.len();
    let has_user_groups = group_meta.iter().any(|&m| (m & 0x03) == GROUP_FLAG_USER);
    let has_tool_groups = group_meta.iter().any(|&m| (m & 0x03) == GROUP_FLAG_TOOL);

    let precomps = align_precomp_steps(step_texts);
    let mut user_fps_cache: Vec<Option<Vec<u64>>> = vec![None; step_texts.len()];

    let mut est_w: usize = 0;
    for (text, pre) in step_texts.iter().zip(precomps.iter()) {
        if !pre.is_empty && !pre.is_strong_sys_prompt {
            est_w += text.len().min(NON_USER_STEP_MAX_BYTES) / 10;
        }
    }
    let tw0 = if g_len <= 340 {
        MIN_GROUP_WORDS
    } else if g_len >= 450 {
        MAX_TARGET_WORDS
    } else {
        (est_w / MAX_GROUPS_PER_DOC).clamp(MIN_GROUP_WORDS, MAX_TARGET_WORDS)
    };

    let (mut best_cost, mut best_final_g, mut best_chosen) = align_run_beam_for_tw(
        step_texts,
        &precomps,
        &mut user_fps_cache,
        group_meta,
        eff_bp,
        has_user_groups,
        has_tool_groups,
        tw0,
    );
    let mut best_tw = tw0;

    if !(best_final_g == g_len && best_cost <= 4 * g_len as u32) {
        let mut tried = vec![tw0];
        let mut cands: Vec<usize> = Vec::with_capacity(3);
        if best_final_g > g_len {
            let up = ((tw0 + MAX_TARGET_WORDS) / 2).clamp(MIN_GROUP_WORDS, MAX_TARGET_WORDS);
            if !tried.contains(&up) {
                cands.push(up);
            }
        } else if best_final_g < g_len {
            let dn = ((tw0 + MIN_GROUP_WORDS) / 2).clamp(MIN_GROUP_WORDS, MAX_TARGET_WORDS);
            if !tried.contains(&dn) {
                cands.push(dn);
            }
        }
        for edge in [
            MIN_GROUP_WORDS,
            MAX_TARGET_WORDS,
            (MIN_GROUP_WORDS + MAX_TARGET_WORDS) / 2,
        ] {
            if cands.len() < 3 && !tried.contains(&edge) && !cands.contains(&edge) {
                cands.push(edge);
            }
        }
        for tw in cands.into_iter().take(3) {
            tried.push(tw);
            let (c, fg, ch) = align_run_beam_for_tw(
                step_texts,
                &precomps,
                &mut user_fps_cache,
                group_meta,
                eff_bp,
                has_user_groups,
                has_tool_groups,
                tw,
            );
            if c < best_cost {
                best_cost = c;
                best_final_g = fg;
                best_chosen = ch;
                best_tw = tw;
                if best_final_g == g_len && best_cost <= 4 * g_len as u32 {
                    break;
                }
            }
        }
    }

    align_replay_spans(&precomps, &user_fps_cache, &best_chosen, best_tw)
}

fn map_group_range_to_steps(
    spans: &[(u32, u32)],
    g_len: usize,
    start_group: u32,
    end_group: u32,
    n_steps: usize,
) -> (u32, u32) {
    if n_steps == 0 {
        return (0, 0);
    }
    if spans.is_empty() || g_len == 0 {
        return (0, (n_steps - 1) as u32);
    }
    let s_len = spans.len();
    let (i0, i1) = if s_len == g_len {
        let a = (start_group as usize).min(s_len - 1);
        let b = (end_group as usize).max(a).min(s_len - 1);
        (a, b)
    } else {
        let a = ((start_group as usize) * s_len / g_len).min(s_len - 1);
        let b = ((end_group as usize) * s_len / g_len).max(a).min(s_len - 1);
        (a, b)
    };
    let lo = spans[i0].0.min((n_steps - 1) as u32);
    let hi = spans[i1].1.max(lo).min((n_steps - 1) as u32);
    (lo, hi)
}

fn resolve_passage_step_span_linear(
    step_texts: &[String],
    group_meta: &[u8],
    start_group: u32,
    end_group: u32,
) -> Option<(u32, u32)> {
    if step_texts.is_empty() || group_meta.is_empty() {
        return None;
    }
    let ng = group_meta.len();
    let g0 = (start_group as usize).min(ng - 1);
    let g1 = (end_group as usize).max(g0).min(ng - 1);

    let mut step_cum: Vec<(u32, u64)> = Vec::with_capacity(step_texts.len());
    let mut total_words: u64 = 0;
    for (si, text) in step_texts.iter().enumerate() {
        let trimmed = text.trim_start();
        if trimmed.is_empty()
            || trimmed.starts_with("You are ")
            || trimmed.starts_with("# AGENTS.md")
            || trimmed.starts_with("AGENTS.md")
            || trimmed.starts_with("agents-md:")
            || trimmed.starts_with("Script completed")
            || trimmed.starts_with("Script failed")
        {
            continue;
        }
        let mut wc: u64 = 0;
        if text.len() > NON_USER_STEP_MAX_BYTES {
            let len = text.len();
            let head_end = floor_char_boundary(text, NON_USER_STEP_HEAD_BYTES);
            let tail_start = ceil_char_boundary(text, len - NON_USER_STEP_TAIL_BYTES);
            let m1_raw = (len / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m1_start = ceil_char_boundary(text, m1_raw.max(head_end));
            let m1_end =
                floor_char_boundary(text, (m1_start + NON_USER_STEP_MID_BYTES).min(tail_start));
            let m2_raw = ((2 * len) / 3).saturating_sub(NON_USER_STEP_MID_BYTES / 2);
            let m2_start = ceil_char_boundary(text, m2_raw.max(m1_end));
            let m2_end =
                floor_char_boundary(text, (m2_start + NON_USER_STEP_MID_BYTES).min(tail_start));
            for slice in [
                &text[..head_end],
                if m1_end > m1_start {
                    &text[m1_start..m1_end]
                } else {
                    ""
                },
                if m2_end > m2_start {
                    &text[m2_start..m2_end]
                } else {
                    ""
                },
                &text[tail_start..],
            ] {
                if !slice.is_empty() {
                    extract_text_folded_fps(slice, |_| wc += 1);
                }
            }
        } else {
            extract_text_folded_fps(text, |_| wc += 1);
        }
        if wc > 0 {
            total_words += wc;
            step_cum.push((si as u32, total_words));
        }
    }
    if step_cum.is_empty() || total_words == 0 {
        return Some((0, (step_texts.len() - 1) as u32));
    }

    let mut group_cum: Vec<u64> = Vec::with_capacity(ng + 1);
    group_cum.push(0);
    let mut g_total: u64 = 0;
    for &m in group_meta {
        g_total += ((m >> 2) as u64).max(1);
        group_cum.push(g_total);
    }
    let g_total = g_total.max(1);

    let map_pos = |gw: u64| -> u32 {
        let target = ((gw as u128) * (total_words as u128) / (g_total as u128)) as u64;
        let idx = step_cum.partition_point(|&(_, cum)| cum <= target);
        step_cum[idx.min(step_cum.len() - 1)].0
    };

    let step_lo = map_pos(group_cum[g0]);
    let hi_gw = group_cum[g1 + 1].saturating_sub(1).max(group_cum[g0]);
    let step_hi = map_pos(hi_gw).max(step_lo);
    Some((step_lo, step_hi))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflection_and_identifier_folding_collapses_variants() {
        // Plurals, tenses, and derivations collapse deterministically.
        for group in [
            &["deploy", "deploys", "deployed", "deploying", "deployment"][..],
            &["cache", "caches", "cached", "caching"][..],
            &["retry", "retries", "retried", "retrying"][..],
            &["validate", "validates", "validated", "validating", "validation"][..],
            &["parse", "parses", "parsed", "parsing", "parser"][..],
            &["index", "indexes", "indexed", "indexing"][..],
        ] {
            let root = fold_inflection(group[0]);
            for &w in &group[1..] {
                assert_eq!(fold_inflection(w), root, "mismatch for {w} vs {}", group[0]);
            }
        }

        // camelCase and snake_case identifiers share folded part fingerprints with plain prose.
        let mut q_fps = extract_query_fps("parsing jsonl traces failed");
        let mut id_fps = extract_query_fps("parseJsonlTrace_failure");
        q_fps.sort_unstable();
        id_fps.sort_unstable();
        assert!(id_fps.contains(&passage_term_fp(&fold_inflection("parsing"))));
        assert!(id_fps.contains(&passage_term_fp("jsonl")));
        assert!(id_fps.contains(&passage_term_fp(&fold_inflection("traces"))));
    }

    #[test]
    fn passage_voting_prefers_colocated_explanation_over_scattered_and_repeated_tool_dump() {
        let meta = StoreMeta {
            num_docs: 3,
            avg_dl: 1000.0,
            avg_user_dl: 50.0,
            avg_key_dl: 30.0,
            avg_passage_dl: 40.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: false,
            doc_ids: vec!["colocated".into(), "scattered".into(), "repeated_tool".into()],
            doc_lens: vec![1000, 1000, 1000],
            user_doc_lens: vec![50, 50, 50],
            key_doc_lens: vec![30, 30, 30],
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: Vec::new(),
        };

        let filler = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega ".repeat(4);

        let d0_roles = vec!["user".into(), "assistant".into(), "assistant".into()];
        let d0_texts = vec![
            "investigate slow startup".into(),
            filler.clone(),
            "We fixed the webhook retry timeout by caching validated tokens in sqlite.".into(),
        ];
        let d1_roles = vec!["assistant".into(), "assistant".into(), "assistant".into()];
        let d1_texts = vec![
            format!("webhook note {filler}"),
            format!("retry note {filler}"),
            format!("timeout note {filler} caching validated tokens"),
        ];
        let d2_roles = vec!["tool".into()];
        let d2_texts = vec!["{\"webhook\": \"webhook webhook webhook webhook\"}".repeat(20)];

        let mut builder = PassageIndexBuilder::new();
        for (di, (roles, texts)) in [
            (d0_roles, d0_texts),
            (d1_roles, d1_texts),
            (d2_roles, d2_texts),
        ]
        .into_iter()
        .enumerate()
        {
            let masks: Vec<Option<Vec<bool>>> = roles.iter().map(|_| None).collect();
            let g = extract_doc_passage_groups(&roles, &texts, &masks, "", |r, t| {
                r == "tool" || t.starts_with('{')
            });
            builder.push_doc(di as u32, g);
        }
        let pidx = builder.finish(3);
        let enc = encode_passage_index(&pidx).expect("encode");
        let dec = decode_passage_index(&enc).expect("decode");
        assert_eq!(dec.num_docs, 3);
        assert_eq!(dec.fps, pidx.fps);
        assert_eq!(dec.postings, pidx.postings);

        let q_fps = extract_query_fps("webhooks retried timeouts cache validation");
        let tw: Vec<(u64, f32)> = q_fps
            .into_iter()
            .filter_map(|fp| {
                let df = dec.term_doc_df(fp);
                if df > 0 {
                    Some((fp, crate::text::idf(3, df)))
                } else {
                    None
                }
            })
            .collect();
        let hits = score_passage_votes(&meta, &dec, &tw, dec.avg_group_len, dec.num_groups as f32 / dec.num_docs as f32, 10);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].id, "colocated", "got {:?}", hits);
        assert!(hits[0].score > hits[1].score * 1.2, "got {:?}", hits);
    }

    #[test]
    fn compute_passage_term_weights_damps_meta_words_only_on_substantive_queries() {
        let q_long = extract_query_fps("which session checked whether billing invoices failed across clients");
        let dfs_long = vec![100u32; q_long.len()];
        let w_long = compute_passage_term_weights(&q_long, &dfs_long, 1000);
        let fp_session = passage_term_fp(&fold_inflection("session"));
        let fp_invoice = passage_term_fp(&fold_inflection("invoices"));
        let w_sess = w_long.iter().find(|&&(fp, _)| fp == fp_session).unwrap().1;
        let w_inv = w_long.iter().find(|&&(fp, _)| fp == fp_invoice).unwrap().1;
        assert!(
            (w_sess / w_inv - 0.25).abs() < 1e-4,
            "meta word 'session' should be damped to 0.25x in long query: {w_sess} vs {w_inv}"
        );

        // Short literal query ("session timeout") keeps full weight for 'session'.
        let q_short = extract_query_fps("session timeout");
        let dfs_short = vec![100u32; q_short.len()];
        let w_short = compute_passage_term_weights(&q_short, &dfs_short, 1000);
        let fp_timeout = passage_term_fp(&fold_inflection("timeout"));
        let w_s2 = w_short.iter().find(|&&(fp, _)| fp == fp_session).unwrap().1;
        let w_t2 = w_short.iter().find(|&&(fp, _)| fp == fp_timeout).unwrap().1;
        assert!(
            (w_s2 - w_t2).abs() < 1e-4,
            "short literal query must keep full weight for 'session': {w_s2} vs {w_t2}"
        );
    }

    #[test]
    fn passage_voting_bridges_user_prompt_and_deep_explanation_and_three_group_window() {
        let meta = StoreMeta {
            num_docs: 2,
            avg_dl: 1000.0,
            avg_user_dl: 50.0,
            avg_key_dl: 30.0,
            avg_passage_dl: 40.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: false,
            doc_ids: vec!["bridged".into(), "partial".into()],
            doc_lens: vec![1000, 1000],
            user_doc_lens: vec![50, 50],
            key_doc_lens: vec![30, 30],
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: Vec::new(),
        };
        let filler = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega ".repeat(4);
        // Doc 0 has user context ("billing invoice") at start and deep fix ("sqlite retry timeout") far later.
        let d0_roles = vec!["user".into(), "assistant".into(), "assistant".into(), "assistant".into()];
        let d0_texts = vec![
            "fix billing invoice sync".into(),
            filler.clone(),
            filler.clone(),
            "resolved sqlite retry timeout cleanly".into(),
        ];
        // Doc 1 only has the deep fix without the user context.
        let d1_roles = vec!["user".into(), "assistant".into(), "assistant".into(), "assistant".into()];
        let d1_texts = vec![
            "general maintenance task".into(),
            filler.clone(),
            filler.clone(),
            "resolved sqlite retry timeout cleanly".into(),
        ];
        let mut builder = PassageIndexBuilder::new();
        for (di, (roles, texts)) in [(d0_roles, d0_texts), (d1_roles, d1_texts)].into_iter().enumerate() {
            let masks: Vec<Option<Vec<bool>>> = roles.iter().map(|_| None).collect();
            let g = extract_doc_passage_groups(&roles, &texts, &masks, "", |r, t| r == "tool" || t.starts_with('{'));
            builder.push_doc(di as u32, g);
        }
        let pidx = builder.finish(2);
        let q_fps = extract_query_fps("billing invoice sqlite retry timeout");
        let dfs: Vec<u32> = q_fps.iter().map(|&fp| pidx.term_doc_df(fp)).collect();
        let tw = compute_passage_term_weights(&q_fps, &dfs, 100);
        let hits = score_passage_votes(&meta, &pidx, &tw, pidx.avg_group_len, pidx.num_groups as f32 / pidx.num_docs as f32, 10);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "bridged", "got {:?}", hits);
        assert!(hits[0].score > hits[1].score * 1.15, "got {:?}", hits);
    }

    #[test]
    fn passage_voting_scope_normalization_dampens_mega_session_lottery_inflation() {
        let meta = StoreMeta {
            num_docs: 2,
            avg_dl: 1000.0,
            avg_user_dl: 50.0,
            avg_key_dl: 30.0,
            avg_passage_dl: 40.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: false,
            doc_ids: vec!["focused".into(), "mega".into()],
            doc_lens: vec![500, 50000],
            user_doc_lens: vec![50, 50],
            key_doc_lens: vec![30, 30],
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: Vec::new(),
        };
        let matching = "Fixed sqlite retry timeout during webhook token validation.";
        let mut builder = PassageIndexBuilder::new();
        let masks0 = vec![None];
        let g0 = extract_doc_passage_groups(
            &["assistant".into()],
            &[matching.into()],
            &masks0,
            "",
            |r, _| r == "tool",
        );
        builder.push_doc(0, g0);

        let mut roles1 = Vec::with_capacity(301);
        let mut texts1 = Vec::with_capacity(301);
        let mut masks1 = Vec::with_capacity(301);
        for i in 0..300 {
            roles1.push("assistant".into());
            texts1.push(format!(
                "unrelated step{i} alpha{i} beta{i} gamma{i} delta{i} epsilon{i} zeta{i} eta{i} theta{i} iota{i} kappa{i} lambda{i} mu{i} nu{i} xi{i} omicron{i} pi{i} rho{i} sigma{i} tau{i} upsilon{i} phi{i} chi{i} psi{i} omega{i} extra{i} filler{i} noise{i} padding{i} block{i} chunk{i} segment{i} item{i} entry{i} line{i} field{i} record{i} value{i} token{i} word{i}"
            ));
            masks1.push(None);
        }
        roles1.push("assistant".into());
        texts1.push(matching.into());
        masks1.push(None);
        let g1 = extract_doc_passage_groups(&roles1, &texts1, &masks1, "", |r, _| r == "tool");
        assert!(g1.group_meta.len() >= 250, "expected mega-session groups, got {}", g1.group_meta.len());
        builder.push_doc(1, g1);

        let pidx = builder.finish(2);
        let q_fps = extract_query_fps("sqlite retry timeout webhook validation");
        let dfs: Vec<u32> = q_fps.iter().map(|&fp| pidx.term_doc_df(fp)).collect();
        let tw = compute_passage_term_weights(&q_fps, &dfs, 100);
        let hits = score_passage_votes(&meta, &pidx, &tw, pidx.avg_group_len, 64.0, 10);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "focused", "focused session must beat mega-session with identical passage: {:?}", hits);
        assert!(hits[0].score > hits[1].score * 1.25, "expected clear mega-session damping: {:?}", hits);

        // Even if corpus avg_doc_groups is inflated to 800 by mega-sessions, capped scope ref
        // (<= 200) must still dampen mega-session lottery inflation cleanly.
        let hits_inflated = score_passage_votes(&meta, &pidx, &tw, pidx.avg_group_len, 800.0, 10);
        assert_eq!(hits_inflated[0].id, "focused", "capped scope ref must still dampen mega-session: {:?}", hits_inflated);
        assert!(hits_inflated[0].score > hits_inflated[1].score * 1.05, "expected damping under inflated mean: {:?}", hits_inflated);
    }

    #[test]
    fn passage_extraction_preserves_mid_step_windows_beyond_16kb() {
        let pad = "fillerword ".repeat(900); // ~9.9KB each
        let long_step = format!(
            "{pad} midone_quasar_token {pad} midtwo_zephyr_token {pad}"
        );
        assert!(long_step.len() > NON_USER_STEP_MAX_BYTES);
        let roles = vec!["assistant".to_owned()];
        let texts = vec![long_step];
        let masks = vec![None];
        let g = extract_doc_passage_groups(&roles, &texts, &masks, "", |r, _| r == "tool");
        let all_fps: Vec<u64> = g.group_fps.iter().flatten().map(|&(fp, _)| fp).collect();
        let fp1 = passage_term_fp(&fold_inflection("quasar"));
        let fp2 = passage_term_fp(&fold_inflection("zephyr"));
        assert!(all_fps.contains(&fp1), "missing 1/3 mid-step window term");
        assert!(all_fps.contains(&fp2), "missing 2/3 mid-step window term");
        // All groups stay well below the 6-bit uniq_cnt=63 clamp ceiling.
        assert!(g.group_meta.iter().all(|&m| (m >> 2) <= 60));
    }

    #[test]
    fn passage_v2_quarter_masks_prefer_tight_sentence_colocation_and_support_v1() {
        let meta = StoreMeta {
            num_docs: 2,
            avg_dl: 100.0,
            avg_user_dl: 50.0,
            avg_key_dl: 20.0,
            avg_passage_dl: 40.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: false,
            doc_ids: vec!["tight_sentence".into(), "far_ends_same_group".into()],
            doc_lens: vec![100, 100],
            user_doc_lens: vec![50, 50],
            key_doc_lens: vec![20, 20],
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: Vec::new(),
        };
        let mid: String = (0..32).map(|i| format!("word{}{}", (b'a' + (i / 26) as u8) as char, (b'a' + (i % 26) as u8) as char)).collect::<Vec<_>>().join(" ");
        let d_tight = format!("quasar zephyr {mid}");
        let d_far = format!("quasar {mid} zephyr");
        let mut builder = PassageIndexBuilder::new();
        for (di, txt) in [d_tight, d_far].into_iter().enumerate() {
            let g = extract_doc_passage_groups(
                &["assistant".into()],
                &[txt],
                &[None],
                "",
                |r, _| r == "tool",
            );
            assert_eq!(g.group_meta.len(), 1);
            builder.push_doc(di as u32, g);
        }
        let pidx = builder.finish(2);
        assert!(pidx.has_qmasks());
        let enc = encode_passage_index(&pidx).expect("encode v2");
        assert_eq!(u32::from_le_bytes(enc[4..8].try_into().unwrap()), PASSAGES_VERSION);
        let dec = decode_passage_index(&enc).expect("decode v2");
        assert_eq!(dec.qmasks, pidx.qmasks);

        let q_fps = extract_query_fps("quasar zephyr");
        let tw: Vec<(u64, f32)> = q_fps.iter().map(|&fp| (fp, 3.0)).collect();
        let hits = score_passage_votes(&meta, &dec, &tw, dec.avg_group_len, 1.0, 10);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "tight_sentence", "got {:?}", hits);
        assert!(
            hits[0].score > hits[1].score * 1.10,
            "tight quarter colocation must strictly beat opposite-end group match: {:?}",
            hits
        );

        // Verify v1 backward compatibility (without qmasks, both docs score identically).
        let mut v1_pidx = dec.clone();
        v1_pidx.qmask_offsets.clear();
        v1_pidx.qmasks.clear();
        v1_pidx.bg_buckets = 0;
        let enc_v1 = encode_passage_index(&v1_pidx).expect("encode v1");
        assert_eq!(u32::from_le_bytes(enc_v1[4..8].try_into().unwrap()), 1);
        let dec_v1 = decode_passage_index(&enc_v1).expect("decode v1");
        assert!(!dec_v1.has_qmasks());
        let hits_v1 = score_passage_votes(&meta, &dec_v1, &tw, dec_v1.avg_group_len, 1.0, 10);
        assert!((hits_v1[0].score - hits_v1[1].score).abs() < 1e-5, "got {:?}", hits_v1);
    }

    #[test]
    fn passage_v3_unigram_gated_bigrams_prefer_exact_phrases_and_block_collisions() {
        let mut builder = PassageIndexBuilder::new();
        // Doc 0 has exact phrase "journalist pitch digest" in prose.
        let g0 = extract_doc_passage_groups(
            &["user".into(), "assistant".into()],
            &[
                "Review the December journalist pitch digest for quote opportunities.".into(),
                "Checked all journalist pitch items and flagged two recruiting quotes.".into(),
            ],
            &[Some(vec![false; 12]), None],
            "newsletter",
            |_, _| false,
        );
        // Doc 1 has the same unigrams scattered in different sentences (no adjacent phrase).
        let g1 = extract_doc_passage_groups(
            &["user".into(), "assistant".into()],
            &[
                "Talked to a journalist about December recruiting. Later built a sales pitch. Read a weekly digest.".into(),
                "No adjacent phrase matches here.".into(),
            ],
            &[Some(vec![false; 20]), None],
            "other",
            |_, _| false,
        );
        // Doc 2 is unrelated filler so IDF > 0.
        let g2 = extract_doc_passage_groups(
            &["user".into()],
            &["Completely unrelated database migration and backup script.".into()],
            &[Some(vec![false; 8])],
            "db",
            |_, _| false,
        );
        builder.push_doc(0, g0);
        builder.push_doc(1, g1);
        builder.push_doc(2, g2);
        let pidx = builder.finish(3);
        assert!(pidx.has_bigrams());

        // Roundtrip encode/decode v3 cleanly.
        let encoded = encode_passage_index(&pidx).expect("encode v3");
        assert_eq!(u32::from_le_bytes(encoded[4..8].try_into().unwrap()), PASSAGES_VERSION);
        let dec = decode_passage_index(&encoded).expect("decode v3");
        assert!(dec.has_bigrams());
        assert_eq!(dec.bg_buckets, BG_BUCKETS);

        let meta = StoreMeta {
            num_docs: 3,
            avg_dl: 100.0,
            avg_user_dl: 50.0,
            avg_key_dl: 20.0,
            avg_passage_dl: 40.0,
            has_user_field: true,
            has_key_field: true,
            has_passage_field: false,
            doc_ids: vec!["d0".into(), "d1".into(), "d2".into()],
            doc_lens: vec![100, 100, 100],
            user_doc_lens: vec![50, 50, 50],
            key_doc_lens: vec![20, 20, 20],
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: Vec::new(),
        };
        let q = "journalist pitch digest";
        let q_fps = extract_query_fps(q);
        let dfs: Vec<u32> = q_fps.iter().map(|&fp| dec.term_doc_df(fp)).collect();
        let tw = compute_passage_term_weights(&q_fps, &dfs, 3);
        let q_bgs = extract_query_bigrams(q, &tw, dec.bg_buckets);
        assert_eq!(q_bgs.len(), 2);
        let bg_dfs: Vec<u32> = q_bgs.iter().map(|&(_, _, bk)| dec.bg_bucket_df(bk)).collect();
        let bgw = compute_bigram_weights(&q_bgs, &bg_dfs, 3);
        assert_eq!(bgw.len(), 2);

        let (_pv, bg_hits) = score_passage_votes_and_bigrams(
            &meta,
            &dec,
            &tw,
            &bgw,
            dec.avg_group_len,
            dec.num_groups as f32 / 3.0,
            10,
            10,
        );
        assert_eq!(bg_hits.len(), 1, "only exact-phrase doc d0 should match bigrams");
        assert_eq!(bg_hits[0].id, "d0");
    }

    #[test]
    fn sustained_multi_term_support_and_top_passage_bigram_anchoring() {
        // Doc 0 has sustained >=3-term topical coverage across 4 non-adjacent groups;
        // Doc 1 has only 1 incidental mention of the same terms;
        // Doc 2 has its winning passage on 3 query terms ("journalist", "pitch", "digest")
        // without exact phrase adjacency, and a stray exact bigram ("workflow schedule")
        // buried in a distant off-passage group that must be rejected by top_bits[0] anchoring.
        let filler = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega quartz amber cobalt jasper nickel copper bronze silver ";
        let on_topic = "journalist pitch digest workflow schedule ";
        let mut a_steps = Vec::new();
        for _ in 0..4 {
            a_steps.push(format!("{on_topic} {filler}"));
            a_steps.push(format!("{filler} {filler}"));
        }
        let a_roles: Vec<String> = a_steps.iter().map(|_| "assistant".to_string()).collect();
        let a_masks: Vec<Option<Vec<bool>>> = a_steps.iter().map(|_| None).collect();

        let mut b_steps = vec![format!("{on_topic} {filler}")];
        for _ in 0..7 {
            b_steps.push(format!("{filler} {filler}"));
        }
        let b_roles: Vec<String> = b_steps.iter().map(|_| "assistant".to_string()).collect();
        let b_masks: Vec<Option<Vec<bool>>> = b_steps.iter().map(|_| None).collect();

        let mut c_steps = vec![format!("journalist quartz pitch amber digest {filler}")];
        for _ in 0..6 {
            c_steps.push(format!("{filler} {filler}"));
        }
        c_steps.push(format!("workflow schedule {filler}"));
        let c_roles: Vec<String> = c_steps.iter().map(|_| "assistant".to_string()).collect();
        let c_masks: Vec<Option<Vec<bool>>> = c_steps.iter().map(|_| None).collect();

        let mut builder = PassageIndexBuilder::new();
        builder.push_doc(0, extract_doc_passage_groups(&a_roles, &a_steps, &a_masks, "", |_, _| false));
        builder.push_doc(1, extract_doc_passage_groups(&b_roles, &b_steps, &b_masks, "", |_, _| false));
        builder.push_doc(2, extract_doc_passage_groups(&c_roles, &c_steps, &c_masks, "", |_, _| false));
        let idx = builder.finish(3);
        let meta = StoreMeta {
            num_docs: 3,
            avg_dl: 200.0,
            avg_user_dl: 0.0,
            avg_key_dl: 0.0,
            avg_passage_dl: 0.0,
            has_user_field: false,
            has_key_field: false,
            has_passage_field: false,
            doc_ids: vec!["doc_sustained".into(), "doc_once".into(), "doc_offpass".into()],
            doc_lens: vec![200, 200, 200],
            user_doc_lens: Vec::new(),
            key_doc_lens: Vec::new(),
            passage_counts: Vec::new(),
            passage_talk_masks: Vec::new(),
            passage_lens_q: Vec::new(),
            dict_blocks: Vec::new(),
        };
        let q = "journalist pitch digest workflow schedule";
        let q_fps = extract_query_fps(q);
        let dfs: Vec<u32> = q_fps.iter().map(|&fp| idx.term_doc_df(fp)).collect();
        let tw = compute_passage_term_weights(&q_fps, &dfs, 3);
        let q_bgs = extract_query_bigrams(q, &tw, idx.bg_buckets);
        let bg_dfs: Vec<u32> = q_bgs.iter().map(|&(_, _, bk)| idx.bg_bucket_df(bk)).collect();
        let bgw = compute_bigram_weights(&q_bgs, &bg_dfs, 3);
        let avg_dg = idx.num_groups as f32 / 3.0;
        let (pv_hits, bg_hits) = score_passage_votes_and_bigrams(
            &meta, &idx, &tw, &bgw, idx.avg_group_len, avg_dg, 10, 10,
        );
        assert_eq!(pv_hits.len(), 3);
        assert_eq!(pv_hits[0].id, "doc_sustained");
        assert!(
            pv_hits[0].score > pv_hits[1].score * 1.10,
            "sustained multi-passage topic should decisively outscore single mention: {} vs {}",
            pv_hits[0].score,
            pv_hits[1].score
        );
        assert!(bg_hits.iter().any(|h| h.id == "doc_sustained"));
        assert!(bg_hits.iter().any(|h| h.id == "doc_once"));
        assert!(
            !bg_hits.iter().any(|h| h.id == "doc_offpass"),
            "off-passage bigram outside winning top_bits[0] must be rejected: {bg_hits:?}"
        );
    }

    #[test]
    fn doc_novel_coordination_rewards_multi_term_cross_session_coverage() {
        let mut w_idfs = [0.0f32; 64];
        // Term 0 in top0; terms 1..=3 each have weight 1.0, term 4 has weight 3.0.
        // Same total novel IDF sum (3.0) for {1,2,3} vs {4}, but {1,2,3} covers 3 distinct
        // missing query terms across the session so coordination must strictly prefer it.
        w_idfs[0] = 2.0;
        w_idfs[1] = 1.0;
        w_idfs[2] = 1.0;
        w_idfs[3] = 1.0;
        w_idfs[4] = 3.0;

        let mut single_stray = DocVoteAcc::default();
        single_stray.top[0] = (5.0, 0);
        single_stray.top_bits[0] = 1u64 << 0;
        single_stray.doc_bits = (1u64 << 0) | (1u64 << 4);

        let mut multi_novel = DocVoteAcc::default();
        multi_novel.top[0] = (5.0, 0);
        multi_novel.top_bits[0] = 1u64 << 0;
        multi_novel.doc_bits = (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << 3);

        let s_single = single_stray.final_score(&w_idfs, 64, 64.0);
        let s_multi = multi_novel.final_score(&w_idfs, 64, 64.0);
        assert!(
            s_multi > s_single,
            "3-term cross-session novel coverage ({s_multi}) must outscore equal-IDF 1-term stray ({s_single})"
        );
    }

    #[test]
    fn poisson_group_df_rescue_recovers_long_session_terms_and_respects_omission() {
        // Simulate a long-session corpus (1000 docs, 700_000 groups => avg_dg = 700):
        // - rare term: doc_df=50 (5%), group_df=500 (0.07%) -> kept at doc_idf^1.15
        // - mid term:  doc_df=400 (40%), group_df=5_000 (0.7%) -> kept at doc_idf^1.15
        // - saturated domain term ("mcp"): doc_df=820 (82% > 75%), group_df=14_000 (2.0%)
        //   => 1 - exp(-0.02 * 24) = 0.381 <= 0.65 -> RESCUED at 0.50 * poisson_idf^1.15
        // - passage-ubiquitous term: doc_df=850 (85%), group_df=50_000 (7.1%)
        //   => 1 - exp(-0.0714 * 24) = 0.820 > 0.65 -> FILTERED OUT
        // - shard-omitted term: doc_df=920, group_df=0, omitted=true -> SKIPPED
        let fp_rare = passage_term_fp("marketplac");
        let fp_mid = passage_term_fp("research");
        let fp_sat = passage_term_fp("mcp");
        let fp_ubiq = passage_term_fp("error");
        let fp_omit = passage_term_fp("check");
        let q = [fp_rare, fp_mid, fp_sat, fp_ubiq, fp_omit];
        let ddfs = [50, 400, 820, 850, 920];
        let gdfs = [500, 5_000, 14_000, 50_000, 0];
        let omit = [false, false, false, false, true];

        let tw = compute_passage_term_weights_with_groups(&q, &ddfs, &gdfs, &omit, 1000, 700_000);
        let by_fp: std::collections::HashMap<u64, f32> = tw.into_iter().collect();
        assert!(by_fp.contains_key(&fp_rare));
        assert!(by_fp.contains_key(&fp_mid));
        assert!(by_fp.contains_key(&fp_sat), "passage-rare >75% doc_df term must be rescued");
        assert!(!by_fp.contains_key(&fp_ubiq), "passage-frequent >75% term must remain filtered");
        assert!(!by_fp.contains_key(&fp_omit), "omitted term must be skipped");
        assert!(by_fp[&fp_rare] > by_fp[&fp_mid]);
        assert!(by_fp[&fp_mid] > by_fp[&fp_sat]);
    }

    #[test]
    fn sem_loc_mult_boosts_late_semantic_passage_and_long_slot1_is_prefix_consistent() {
        let filler = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega quartz amber cobalt jasper nickel copper bronze silver ";
        let mut roles = vec!["user".to_owned()];
        let mut texts = vec!["general maintenance work".to_owned()];
        for i in 0..22 {
            roles.push("assistant".to_owned());
            if i == 1 || i == 19 {
                texts.push(format!("webhook retry timeout {filler}"));
            } else {
                texts.push(format!("step{i} {filler}"));
            }
        }
        let masks: Vec<Option<Vec<bool>>> = roles.iter().map(|_| None).collect();
        let g = extract_doc_passage_groups(&roles, &texts, &masks, "", |r, _| r == "tool");
        let spans = extract_group_step_spans(&roles, &texts, &masks, "");
        assert_eq!(g.group_meta.len(), spans.len(), "group span count must match extract_doc_passage_groups");
        let dg = g.group_meta.len();
        assert!(dg >= LONG_SLOT1_MIN_DG as usize, "expected >=16 groups, got {dg}");

        let mut builder = PassageIndexBuilder::new();
        builder.push_doc(0, g);
        let pidx = builder.finish(1);

        // Build synthetic sem_vecs with 9 base slots + 4 chronological passages where passage 3 (late)
        // matches q_sem strongly while passage 0 (early) is orthogonal.
        let dim = 4usize;
        let n_vecs = 9 + 4;
        let mut scales = vec![0.01f32; n_vecs];
        let mut vecs_i8 = vec![0i8; n_vecs * dim];
        // Passage 0..2 orthogonal `[0, 100, 0, 0]`, passage 3 aligned `[100, 0, 0, 0]`.
        for p in 0..4usize {
            let vi = 9 + p;
            if p == 3 {
                vecs_i8[vi * dim] = 100;
            } else {
                vecs_i8[vi * dim + 1] = 100;
            }
            scales[vi] = 0.01;
        }
        let sv = SemVectorsData {
            num_vecs: n_vecs as u32,
            dim: dim as u32,
            pc1: vec![0.0; dim],
            vec_doc_ids: vec![0u32; n_vecs],
            scales,
            vecs_i8,
        };
        let offs = vec![0u32, n_vecs as u32];
        let q_i8 = [100i8, 0, 0, 0];
        let q_scale = 0.01f32;

        let q_fps = extract_query_fps("webhook retry timeout");
        let tw: Vec<(u64, f32)> = q_fps.into_iter().map(|fp| (fp, 2.5)).collect();

        let without_sem =
            localize_shard_passages(&pidx, &tw, pidx.avg_group_len, None, None, None, &[0]);
        assert!(without_sem.contains_key(&0));
        let with_sem = localize_shard_passages(
            &pidx,
            &tw,
            pidx.avg_group_len,
            Some(&sv),
            Some(&offs),
            Some((&q_i8, q_scale)),
            &[0],
        );
        let c_sem = &with_sem[&0];
        assert!(c_sem.len() >= 2, "expected two non-adjacent candidate passages");
        assert!(
            c_sem[0].start_group > dg as u32 / 2,
            "semantic alignment must prefer late passage over equal-lexical early passage: {:?}",
            c_sem
        );

        // Verify prefix consistency & LONG_SLOT1 gating.
        let fused = vec![
            Hit { id: "long_doc".into(), score: 1.0 },
            Hit { id: "short_doc".into(), score: 0.9 },
        ];
        let mut dc = HashMap::new();
        dc.insert(
            "long_doc".into(),
            vec![
                LocalPassageCand { start_group: 12, end_group: 14, doc_group_count: 20, score: 10.0 },
                LocalPassageCand { start_group: 1, end_group: 3, doc_group_count: 20, score: 8.0 }, // ratio=0.80 >= 0.72
                LocalPassageCand { start_group: 6, end_group: 8, doc_group_count: 20, score: 5.0 },
            ],
        );
        dc.insert(
            "short_doc".into(),
            vec![
                LocalPassageCand { start_group: 0, end_group: 2, doc_group_count: 6, score: 10.0 },
                LocalPassageCand { start_group: 3, end_group: 5, doc_group_count: 6, score: 8.0 }, // dg=6 < 16
            ],
        );
        let p3 = rank_hierarchical_passages(&fused, &dc, 3);
        let p5 = rank_hierarchical_passages(&fused, &dc, 5);
        assert_eq!(p3, p5[..3], "search_passages must be strictly prefix-consistent");
        // long_doc slot 1 (1.0 * (0.58 + 0.18*0.80) = 0.724) must beat short_doc slot 1 (0.9 * (0.40 + 0.15*0.80) = 0.468).
        let long_s1 = p5.iter().find(|h| h.doc_id == "long_doc" && h.start_group == 1).unwrap();
        let short_s1 = p5.iter().find(|h| h.doc_id == "short_doc" && h.start_group == 3).unwrap();
        assert!(long_s1.score > short_s1.score * 1.4, "got long={long_s1:?} short={short_s1:?}");
        assert!((long_s1.score - (0.58 + 0.18 * 0.80)).abs() < 1e-4);
        assert!((short_s1.score - 0.9 * (0.40 + 0.15 * 0.80)).abs() < 1e-4);

        // Verify resolve_passage_step_span_from_trace and resolve_passage_step_span_from_steps bounds.
        let tr = crate::ingest::Trace {
            id: "t".into(),
            repo: String::new(),
            steps: roles
                .into_iter()
                .zip(texts.into_iter())
                .map(|(role, text)| crate::ingest::Step { role, text })
                .collect(),
        };
        let (ts0, ts1) = resolve_passage_step_span_from_trace(&tr, None, c_sem[0].start_group, c_sem[0].end_group).unwrap();
        assert!(ts0 <= ts1 && (ts1 as usize) < tr.steps.len());
        let step_texts: Vec<String> = tr.steps.iter().map(|s| s.text.clone()).collect();
        let (ss0, ss1) = resolve_passage_step_span_from_steps(&step_texts, &pidx.group_meta, c_sem[0].start_group, c_sem[0].end_group).unwrap();
        assert!(ss0 <= ss1 && (ss1 as usize) < step_texts.len());
    }

    #[test]
    fn beam_align_matches_oracle_step_spans_with_boilerplate_system_and_tool_dumps() {
        let boilerplate_hdr =
            "Workspace environment instructions follow standard repository policy checks.";
        let mut traces = Vec::new();
        for i in 0..12 {
            traces.push(crate::ingest::Trace {
                id: format!("bp-{i}"),
                repo: "acme/app".into(),
                steps: vec![
                    crate::ingest::Step {
                        role: "user".into(),
                        text: format!("{boilerplate_hdr} Inspect module alpha{i} configuration."),
                    },
                    crate::ingest::Step {
                        role: "assistant".into(),
                        text: format!("Inspected module alpha{i} and updated settings."),
                    },
                ],
            });
        }

        let repeated_tool_dump =
            "{\"status\":\"ok\",\"item\":\"repeated_value\",\"code\":\"retry_loop\"} ".repeat(35);
        let pad = "fillerword ".repeat(900);
        let long_step = format!(
            "{pad} midone_quasar_token {pad} midtwo_zephyr_token {pad}"
        );
        assert!(long_step.len() > NON_USER_STEP_MAX_BYTES);

        let target_trace = crate::ingest::Trace {
            id: "target".into(),
            repo: "acme/app".into(),
            steps: vec![
                crate::ingest::Step {
                    role: "system".into(),
                    text: "You are a helpful coding assistant operating in a sandbox.".into(),
                },
                crate::ingest::Step {
                    role: "system".into(),
                    text: "<environment_context>cwd=/repo</environment_context>".into(),
                },
                crate::ingest::Step {
                    role: "system".into(),
                    text: "Message Type: NEW_TASK\nTask name: audit_sync\nPayload: Review retry timeout handling carefully.".into(),
                },
                crate::ingest::Step {
                    role: "user".into(),
                    text: format!(
                        "{boilerplate_hdr} Please check the webhook retry backoff logic in billing worker."
                    ),
                },
                crate::ingest::Step {
                    role: "system".into(),
                    text: "Script completed\nWall time: 1.2s\nExit code: 0".into(),
                },
                crate::ingest::Step {
                    role: "assistant".into(),
                    text: repeated_tool_dump,
                },
                crate::ingest::Step {
                    role: "assistant".into(),
                    text: long_step,
                },
                crate::ingest::Step {
                    role: "assistant".into(),
                    text: "Root cause: jittered exponential backoff skipped database lease renewal when cache expired during retry storm.".into(),
                },
            ],
        };
        traces.push(target_trace.clone());

        let bp = crate::ingest::scan_boilerplate_traces(&traces);
        assert!(!bp.is_empty(), "expected boilerplate shingles from 13 synthetic docs");

        let roles: Vec<String> = target_trace.steps.iter().map(|s| s.role.clone()).collect();
        let texts: Vec<String> = target_trace.steps.iter().map(|s| s.text.clone()).collect();
        let user_masks: Vec<Option<Vec<bool>>> = roles
            .iter()
            .zip(texts.iter())
            .map(|(r, t)| {
                if r == "user" {
                    Some(crate::ingest::user_step_boilerplate_mask(t, &bp).0)
                } else {
                    None
                }
            })
            .collect();
        let doc_groups = extract_doc_passage_groups(
            &roles,
            &texts,
            &user_masks,
            &target_trace.repo,
            crate::ingest::is_tool_like_step,
        );
        let ng = doc_groups.group_meta.len();
        assert!(ng >= 5, "expected multiple groups, got {ng}");

        // Check early, middle, and late groups match exact oracle trace step spans.
        for (g0, g1) in [(0u32, 0u32), (1, 2), ((ng / 2) as u32, (ng / 2) as u32), ((ng - 2) as u32, (ng - 1) as u32)] {
            let oracle = resolve_passage_step_span_from_trace(&target_trace, Some(&bp), g0, g1).unwrap();
            let got = resolve_passage_step_span_from_steps_with_bp(&texts, &doc_groups.group_meta, Some(&bp), g0, g1).unwrap();
            assert_eq!(got, oracle, "group range ({g0}, {g1}) mismatch: got {got:?}, oracle {oracle:?}");
        }

        // Verify bp = None still works via linear fallback without panicking.
        let lin = resolve_passage_step_span_from_steps(&texts, &doc_groups.group_meta, 0, (ng - 1) as u32).unwrap();
        assert!(lin.0 <= lin.1 && (lin.1 as usize) < texts.len());
    }
}

// SPDX-License-Identifier: Apache-2.0
//
// Deterministic, zero-model per-session structured key field extractor:
//   1. Title from the first distinct user request (+ repo)
//   2. File paths (filename, stem, meaningful path segments — boring segments derived from corpus)
//   3. CLI commands & subcommands (derived from corpus shell tool-call statistics)
//   4. Tool names (derived from corpus tool-call statistics)
//   5. Error codes & error/exception classes
//   6. Test names
//   7. Final status words from the closing assistant summary
//
// Zero corpus-specific hand lists: boring path segments (>30% of paths), shell commands
// (first token of shell tool calls above a DF threshold), and tool names are all derived
// automatically from corpus statistics during Pass 1 and stored in `assoc.bin`.

use std::collections::{HashMap, HashSet};

use crate::ingest::{BoilerplateTable, Trace};
use crate::text::tokenize_primary;

/// Universal source/data file extensions (language/format standards, not corpus-specific).
const CODE_EXTENSIONS: &[&str] = &[
    ".c", ".cc", ".cpp", ".css", ".go", ".h", ".hpp", ".html", ".java", ".js", ".json", ".jsonl",
    ".jsx", ".kt", ".md", ".py", ".rb", ".rs", ".sh", ".sql", ".swift", ".toml", ".ts", ".tsx",
    ".txt", ".yaml", ".yml", ".zsh",
];

/// Universal session outcome/status words.
const STATUS_WORDS: &[&str] = &[
    "aborted", "added", "audited", "benchmarked", "blocked", "broken", "cleaned", "committed",
    "completed", "crashed", "deployed", "dropped", "failed", "fixed", "green", "kept", "merged",
    "migrated", "optimized", "passed", "published", "refactored", "regression", "removed",
    "resolved", "reverted", "sealed", "shipped", "skipped", "succeeded", "timeout", "updated",
    "uploaded", "verified",
];

/// Universal POSIX/runtime error identifiers.
const ERR_EXACT: &[&str] = &[
    "eaddrinuse", "eacces", "econnrefused", "econnreset", "eexist", "enoent", "eperm", "epipe",
    "etimedout", "oom", "panic", "panicked", "segfault", "sigkill", "sigsegv", "sigterm",
    "traceback",
];

/// Standard HTTP 4xx/5xx error status codes.
const HTTP_ERR_CODES: &[&str] = &[
    "400", "401", "403", "404", "409", "422", "429", "500", "502", "503", "504",
];

/// Corpus-derived keyfield filter/vocabulary lists computed in Pass 1 and persisted in `assoc.bin`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyfieldCorpusStats {
    /// Sorted lowercase path segments occurring in > 30% of corpus path tokens.
    pub boring_path_segs: Vec<String>,
    /// Sorted lowercase CLI commands occurring as first tokens of shell calls above DF threshold.
    pub learned_commands: Vec<String>,
    /// Sorted lowercase tool names occurring in tool calls above DF threshold.
    pub learned_tools: Vec<String>,
}

/// Per-document observations collected in Pass 1 to derive [`KeyfieldCorpusStats`].
#[derive(Debug, Clone, Default)]
pub struct DocKeyfieldObs {
    pub path_count: u32,
    pub path_seg_counts: Vec<(String, u32)>,
    pub cmds: Vec<String>,
    pub tools: Vec<String>,
}

/// Select up to `max_steps` non-system, non-empty step indices evenly across the session
/// (head + evenly-strided middle + tail) so late-session paths, commands, and errors are covered.
fn select_step_indices(trace: &Trace, max_steps: usize) -> Vec<usize> {
    let non_sys: Vec<usize> = trace
        .steps
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            !s.text.is_empty()
                && (s.role != "system"
                    || crate::ingest::is_operational_system_prose_step(&s.role, &s.text))
        })
        .map(|(i, _)| i)
        .collect();
    let n = non_sys.len();
    if n <= max_steps {
        return non_sys;
    }
    let head_n = (max_steps * 3) / 8; // 24 of 64
    let tail_n = (max_steps * 3) / 8; // 24 of 64
    let mid_n = max_steps - head_n - tail_n; // 16 of 64
    let mut picked = Vec::with_capacity(max_steps);
    picked.extend_from_slice(&non_sys[..head_n]);
    let mid_slice = &non_sys[head_n..n - tail_n];
    if mid_n > 0 && !mid_slice.is_empty() {
        let mlen = mid_slice.len();
        for k in 0..mid_n {
            let idx = (k * mlen) / mid_n;
            picked.push(mid_slice[idx]);
        }
    }
    picked.extend_from_slice(&non_sys[n - tail_n..]);
    picked.sort_unstable();
    picked.dedup();
    picked
}

fn trim_step_text(s: &str, max_chars: usize) -> &str {
    if s.len() <= max_chars {
        return s;
    }
    let mut end = max_chars;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn is_valid_cmd_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() < 2 || b.len() > 24 {
        return false;
    }
    let mut has_alpha = false;
    for &c in b {
        if c.is_ascii_alphabetic() {
            has_alpha = true;
        } else if !(c.is_ascii_digit() || c == b'_' || c == b'-') {
            return false;
        }
    }
    has_alpha && b[0].is_ascii_alphabetic()
}

/// Extract the leading command token(s) from a shell command string, skipping env assignments
/// (`KEY=VAL`) and taking the basename if invoked via a path (`/usr/bin/git` -> `git`).
/// If the first command is `cd`, also looks past `&&` / `;` for the next command.
fn extract_cmds_from_shell_str(cmd_str: &str, out: &mut Vec<String>) {
    // Split on top-level command separators `&&`, `;`, `\n` (check up to first 3 segments).
    let mut segs_checked = 0usize;
    for part in cmd_str.split(&[';', '\n'][..]) {
        for sub in part.split("&&") {
            let mut found_in_sub = false;
            for raw_tok in sub.split_whitespace() {
                let tok = raw_tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '(' | ')'));
                if tok.is_empty() {
                    continue;
                }
                // Skip shell variable assignments like FOO=bar.
                if tok.contains('=') && !tok.starts_with('-') {
                    continue;
                }
                // Skip leading shell wrappers to reach the actual binary.
                let base = tok.rsplit('/').next().unwrap_or(tok).to_ascii_lowercase();
                if matches!(base.as_str(), "env" | "sudo" | "nohup" | "time" | "command") {
                    continue;
                }
                if is_valid_cmd_token(&base) {
                    out.push(base.clone());
                    found_in_sub = true;
                }
                break;
            }
            if found_in_sub {
                segs_checked += 1;
                if segs_checked >= 2 {
                    return;
                }
            }
        }
    }
}

/// Parse a JSON-quoted string value right after a key like `"command"` or `\"command\"` and `:`.
fn extract_json_string_after(text: &str, mut pos: usize) -> Option<String> {
    let b = text.as_bytes();
    while pos < b.len() && b[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos >= b.len() || b[pos] != b':' {
        return None;
    }
    pos += 1;
    while pos < b.len() && b[pos].is_ascii_whitespace() {
        pos += 1;
    }
    // Support either normal `"..."` or escaped `\"...\"`.
    let escaped_quote = if pos + 1 < b.len() && b[pos] == b'\\' && b[pos + 1] == b'"' {
        pos += 2;
        true
    } else if pos < b.len() && b[pos] == b'"' {
        pos += 1;
        false
    } else {
        return None;
    };
    let mut out = String::with_capacity(64);
    let limit = (pos + 256).min(b.len());
    while pos < limit {
        if escaped_quote {
            if pos + 1 < limit && b[pos] == b'\\' && b[pos + 1] == b'"' {
                break;
            }
        } else if b[pos] == b'"' {
            break;
        }
        if b[pos] == b'\\' && pos + 1 < limit {
            let nxt = b[pos + 1];
            match nxt {
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'\\' => out.push('\\'),
                b'"' => out.push('"'),
                _ => out.push(nxt as char),
            }
            pos += 2;
        } else {
            out.push(b[pos] as char);
            pos += 1;
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn scan_shell_commands_in_text(text: &str, out: &mut Vec<String>) {
    // 1. JSON tool-call keys: "command", "cmd", "CommandLine".
    for needle in ["\"command\"", "\"cmd\"", "\"CommandLine\""] {
        let mut start = 0usize;
        while let Some(rel) = text[start..].find(needle) {
            let after = start + rel + needle.len();
            if let Some(val) = extract_json_string_after(text, after) {
                extract_cmds_from_shell_str(&val, out);
            }
            start = after;
        }
    }
    // 2. Shell prompt lines starting with `$ <cmd>`.
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("$ ") {
            extract_cmds_from_shell_str(rest, out);
        }
    }
}

fn scan_tool_names_in_text(text: &str, out: &mut Vec<String>) {
    // 1. JSON tool-call keys: "tool", "tool_name", "function", "name" (when snake_case or mcp_*).
    for (needle, require_snake) in [
        ("\"tool\"", false),
        ("\"tool_name\"", false),
        ("\"function\"", false),
        ("\"name\"", true),
    ] {
        let mut start = 0usize;
        while let Some(rel) = text[start..].find(needle) {
            let after = start + rel + needle.len();
            if let Some(val) = extract_json_string_after(text, after) {
                let low = val.trim().to_ascii_lowercase();
                let valid = low.len() >= 3
                    && low.len() <= 40
                    && low
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
                    && low.as_bytes()[0].is_ascii_alphabetic()
                    && (!require_snake || low.contains('_'));
                if valid {
                    out.push(low);
                }
            }
            start = after;
        }
    }
    // 2. XML tool invocation tags: <invoke name="...">
    let mut start = 0usize;
    while let Some(rel) = text[start..].find("<invoke name=\"") {
        let val_start = start + rel + "<invoke name=\"".len();
        if let Some(end_rel) = text[val_start..].find('"') {
            let val = &text[val_start..val_start + end_rel];
            let low = val.trim().to_ascii_lowercase();
            if low.len() >= 3
                && low.len() <= 40
                && low
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
            {
                out.push(low);
            }
            start = val_start + end_rel + 1;
        } else {
            break;
        }
    }
}

/// Collect per-document path segment, shell command, and tool-call observations for Pass 1.
pub fn collect_doc_keyfield_stats(trace: &Trace) -> DocKeyfieldObs {
    const MAX_STATS_STEPS: usize = 48;
    const MAX_STEP_CHARS: usize = 4000;

    let mut path_count: u32 = 0;
    let mut seg_counts: HashMap<String, u32> = HashMap::new();
    let mut cmds: Vec<String> = Vec::new();
    let mut tools: Vec<String> = Vec::new();
    let mut path_seen_segs: HashSet<String> = HashSet::new();

    for si in select_step_indices(trace, MAX_STATS_STEPS) {
        let text = trim_step_text(&trace.steps[si].text, MAX_STEP_CHARS);
        scan_shell_commands_in_text(text, &mut cmds);
        scan_tool_names_in_text(text, &mut tools);

        for raw_word in text.split_whitespace() {
            let w = raw_word.trim_matches(|c: char| {
                matches!(
                    c,
                    '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '<' | '>'
                )
            });
            if w.len() < 3
                || w.len() > 160
                || w.starts_with("http://")
                || w.starts_with("https://")
                || !w.contains('/')
                || !w.bytes().any(|b| b.is_ascii_alphabetic())
            {
                continue;
            }
            let segs: Vec<&str> = w.split('/').filter(|s| !s.is_empty()).collect();
            if segs.len() < 2 {
                continue;
            }
            path_count = path_count.saturating_add(1);
            path_seen_segs.clear();
            for seg in segs {
                let clean = seg.split(':').next().unwrap_or(seg);
                let stem = clean.split('.').next().unwrap_or(clean);
                let low = stem.to_ascii_lowercase();
                if low.len() >= 2
                    && low.len() <= 48
                    && low.bytes().any(|b| b.is_ascii_alphabetic())
                    && path_seen_segs.insert(low.clone())
                {
                    *seg_counts.entry(low).or_insert(0) += 1;
                }
            }
        }
    }

    let mut path_seg_counts: Vec<(String, u32)> = seg_counts.into_iter().collect();
    path_seg_counts.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    cmds.sort_unstable();
    cmds.dedup();
    tools.sort_unstable();
    tools.dedup();

    DocKeyfieldObs {
        path_count,
        path_seg_counts,
        cmds,
        tools,
    }
}

/// Derive corpus-wide [`KeyfieldCorpusStats`] from aggregated Pass-1 counts:
/// - `boring_path_segs`: segments present in `> 30%` of paths (when `total_paths >= 20`).
/// - `learned_commands`: first tokens of shell calls with `df >= max(3, total_docs / 500)`.
/// - `learned_tools`: tool call names with `df >= max(3, total_docs / 500)`.
pub fn finalize_keyfield_stats(
    total_docs: u32,
    total_paths: u64,
    seg_counts: &HashMap<String, u64>,
    cmd_df: &HashMap<String, u32>,
    tool_df: &HashMap<String, u32>,
) -> KeyfieldCorpusStats {
    let mut boring_path_segs: Vec<String> = if total_paths >= 20 {
        seg_counts
            .iter()
            .filter(|(_, &cnt)| (cnt as u128) * 100 > (total_paths as u128) * 30)
            .map(|(s, _)| s.clone())
            .collect()
    } else {
        Vec::new()
    };
    boring_path_segs.sort_unstable();

    let min_cmd_df = (total_docs / 500).max(3).min(total_docs.max(1));
    let mut cmd_cands: Vec<(String, u32)> = cmd_df
        .iter()
        .filter(|(_, &df)| df >= min_cmd_df)
        .map(|(s, &df)| (s.clone(), df))
        .collect();
    cmd_cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cmd_cands.truncate(256);
    let mut learned_commands: Vec<String> = cmd_cands.into_iter().map(|(s, _)| s).collect();
    learned_commands.sort_unstable();

    let mut tool_cands: Vec<(String, u32)> = tool_df
        .iter()
        .filter(|(_, &df)| df >= min_cmd_df)
        .map(|(s, &df)| (s.clone(), df))
        .collect();
    tool_cands.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    tool_cands.truncate(128);
    let mut learned_tools: Vec<String> = tool_cands.into_iter().map(|(s, _)| s).collect();
    learned_tools.sort_unstable();

    KeyfieldCorpusStats {
        boring_path_segs,
        learned_commands,
        learned_tools,
    }
}

fn emit_with_parts(
    tok: &str,
    weight: u32,
    seen: &mut HashSet<String>,
    out: &mut Vec<(String, u32)>,
) {
    if tok.len() < 2 || tok.len() > 64 {
        return;
    }
    if seen.insert(tok.to_owned()) {
        out.push((tok.to_owned(), weight));
    }
    if tok.contains('_') {
        for part in tok.split('_') {
            if part.len() >= 2 && part != tok && seen.insert(part.to_owned()) {
                out.push((part.to_owned(), weight));
            }
        }
    }
}

fn is_code_filename(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    CODE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
}

/// Extract deterministic `(term, weight)` pairs for a session's structured key field using
/// corpus-derived [`KeyfieldCorpusStats`] (zero corpus-specific hand lists).
pub fn extract_session_key_terms(
    trace: &Trace,
    bp: &BoilerplateTable,
    stats: &KeyfieldCorpusStats,
) -> Vec<(String, u32)> {
    const TITLE_MAX_TOKS: usize = 36;
    const SHINGLE_K: usize = 5;
    const MAX_PATHS: usize = 40;
    const MAX_CMDS: usize = 20;
    const MAX_TOOLS: usize = 16;
    const MAX_ERRS: usize = 24;
    const MAX_TESTS: usize = 20;
    const MAX_STEP_SCAN_CHARS: usize = 4000;
    const MAX_STEPS_SCAN: usize = 64;

    let mut out: Vec<(String, u32)> = Vec::with_capacity(128);
    let mut seen: HashSet<String> = HashSet::with_capacity(128);

    // 1. Repo + Title from the first distinct non-boilerplate user request.
    if !trace.repo.is_empty() {
        tokenize_primary(&trace.repo, |tok| {
            emit_with_parts(tok, 2, &mut seen, &mut out);
        });
    }
    let mut found_title = false;
    let mut fallback_title: Option<Vec<String>> = None;
    for step in &trace.steps {
        if step.role != "user" || step.text.is_empty() {
            continue;
        }
        let mut raw_toks: Vec<String> = Vec::new();
        tokenize_primary(&step.text, |tok| {
            if raw_toks.len() < 2048 {
                raw_toks.push(tok.to_owned());
            }
        });
        let n = raw_toks.len();
        let mut is_tmpl = vec![false; n];
        if !bp.is_empty() && n >= SHINGLE_K {
            let hashes: Vec<u64> = raw_toks
                .iter()
                .map(|t| crate::ingest::fast_token_hash(t.as_bytes()))
                .collect();
            for (i, w) in hashes.windows(SHINGLE_K).enumerate() {
                if bp.contains(crate::ingest::shingle_hash_pub(w)) {
                    for j in i..i + SHINGLE_K {
                        is_tmpl[j] = true;
                    }
                }
            }
        }
        let distinct: Vec<String> = raw_toks
            .into_iter()
            .zip(is_tmpl)
            .filter(|&(_, tmpl)| !tmpl)
            .map(|(t, _)| t)
            .collect();
        if distinct.len() >= 4 {
            for t in distinct.into_iter().take(TITLE_MAX_TOKS) {
                emit_with_parts(&t, 2, &mut seen, &mut out);
            }
            found_title = true;
            break;
        } else if !distinct.is_empty() && fallback_title.is_none() {
            fallback_title = Some(distinct);
        }
    }
    if !found_title {
        if let Some(fb) = fallback_title {
            for t in fb.into_iter().take(TITLE_MAX_TOKS) {
                emit_with_parts(&t, 2, &mut seen, &mut out);
            }
            found_title = true;
        }
    }
    if !found_title {
        for step in &trace.steps {
            if crate::ingest::is_operational_system_task_step(&step.role, &step.text) {
                let cleaned = crate::ingest::strip_system_message_labels(&step.text);
                let mut added = 0usize;
                tokenize_primary(&cleaned, |tok| {
                    if added < TITLE_MAX_TOKS {
                        emit_with_parts(tok, 2, &mut seen, &mut out);
                        added += 1;
                    }
                });
                if added > 0 {
                    break;
                }
            }
        }
    }

    // 2..6. Scan steps spanning head + middle + tail of the session for paths, commands,
    //       tool names, error codes, and test names.
    let mut n_paths = 0usize;
    let mut n_cmds = 0usize;
    let mut n_tools = 0usize;
    let mut n_errs = 0usize;
    let mut n_tests = 0usize;

    let boring = &stats.boring_path_segs;
    let learned_cmds = &stats.learned_commands;
    let learned_tools = &stats.learned_tools;

    for si in select_step_indices(trace, MAX_STEPS_SCAN) {
        let text = trim_step_text(&trace.steps[si].text, MAX_STEP_SCAN_CHARS);

        let mut prev_lower = String::new();
        for raw_word in text.split_whitespace() {
            let w = raw_word.trim_matches(|c: char| {
                matches!(
                    c,
                    '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '<' | '>'
                )
            });
            if w.len() < 2 || w.len() > 160 {
                prev_lower.clear();
                continue;
            }

            // (2) File paths: contains '/' (not URL scheme) or known code extension.
            if n_paths < MAX_PATHS
                && !w.starts_with("http://")
                && !w.starts_with("https://")
                && ((w.contains('/') && w.bytes().any(|b| b.is_ascii_alphabetic()))
                    || is_code_filename(w))
            {
                let segs: Vec<&str> = w.split('/').filter(|s| !s.is_empty()).collect();
                let mut added_any = false;
                for seg in segs.iter().rev().take(3) {
                    let clean = seg.split(':').next().unwrap_or(seg);
                    let stem = clean.split('.').next().unwrap_or(clean);
                    let low = stem.to_ascii_lowercase();
                    if low.len() >= 2
                        && low.bytes().any(|b| b.is_ascii_alphabetic())
                        && boring.binary_search(&low).is_err()
                    {
                        emit_with_parts(&low, 2, &mut seen, &mut out);
                        added_any = true;
                    }
                }
                if added_any {
                    n_paths += 1;
                }
            }

            let lower = w.to_ascii_lowercase();

            // (3) CLI commands + subcommand (from corpus-derived shell command table).
            if n_cmds < MAX_CMDS && learned_cmds.binary_search(&lower).is_ok() {
                emit_with_parts(&lower, 1, &mut seen, &mut out);
                n_cmds += 1;
            } else if n_cmds < MAX_CMDS
                && !prev_lower.is_empty()
                && learned_cmds.binary_search(&prev_lower).is_ok()
                && !lower.starts_with('-')
                && lower.len() <= 24
                && lower
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                && lower.bytes().any(|b| b.is_ascii_alphabetic())
            {
                let sub = lower.replace('-', "_");
                emit_with_parts(&sub, 1, &mut seen, &mut out);
                n_cmds += 1;
            }

            // (4) Tool names (from corpus-derived tool-call table + generic mcp_* prefix).
            if n_tools < MAX_TOOLS {
                if learned_tools.binary_search(&lower).is_ok() {
                    emit_with_parts(&lower, 1, &mut seen, &mut out);
                    n_tools += 1;
                } else if let Some(rest) = lower.strip_prefix("mcp_") {
                    if !rest.is_empty() && rest.len() <= 40 {
                        emit_with_parts(&lower, 1, &mut seen, &mut out);
                        n_tools += 1;
                    }
                }
            }

            // (5) Error codes & classes.
            if n_errs < MAX_ERRS {
                let err_inner = lower
                    .strip_prefix("error[")
                    .map(|s| s.trim_end_matches(']'))
                    .unwrap_or(lower.as_str());
                let is_rustc_err = err_inner.len() == 5
                    && err_inner.starts_with('e')
                    && err_inner.as_bytes()[1..].iter().all(|b| b.is_ascii_digit());
                let is_http_err = HTTP_ERR_CODES.binary_search(&lower.as_str()).is_ok()
                    && matches!(
                        prev_lower.as_str(),
                        "http" | "status" | "code" | "error" | "returned"
                    );
                let is_err_class = ERR_EXACT.binary_search(&lower.as_str()).is_ok()
                    || lower.starts_with("err_")
                    || (lower.len() >= 6
                        && (lower.ends_with("error")
                            || lower.ends_with("exception")
                            || lower.ends_with("mismatch")
                            || lower.ends_with("overflow")
                            || lower.ends_with("timeout")));
                if is_rustc_err || is_http_err || is_err_class {
                    let src_e = if is_rustc_err { err_inner } else { lower.as_str() };
                    let clean_e: String = src_e
                        .chars()
                        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !clean_e.is_empty() {
                        emit_with_parts(&clean_e, 2, &mut seen, &mut out);
                        n_errs += 1;
                    }
                }
            }

            // (6) Test names.
            if n_tests < MAX_TESTS
                && (lower.starts_with("test_")
                    || lower.ends_with("_test")
                    || lower.ends_with("_tests")
                    || lower.contains("::test")
                    || lower.contains(".test.")
                    || lower.contains(".spec."))
            {
                tokenize_primary(&lower, |tok| {
                    emit_with_parts(tok, 2, &mut seen, &mut out);
                });
                n_tests += 1;
            }

            prev_lower = lower;
        }
    }

    // 7. Final status words from the last 2 non-user, non-system steps (preferring assistant).
    let mut tail_checked = 0usize;
    for step in trace.steps.iter().rev() {
        if step.role == "user"
            || step.text.is_empty()
            || (step.role == "system"
                && (!crate::ingest::is_operational_system_prose_step(&step.role, &step.text)
                    || crate::ingest::is_operational_system_task_step(&step.role, &step.text)))
        {
            continue;
        }
        tail_checked += 1;
        let tail_slice = if step.text.len() > 1200 {
            let mut start = step.text.len() - 1200;
            while start < step.text.len() && !step.text.is_char_boundary(start) {
                start += 1;
            }
            &step.text[start..]
        } else {
            step.text.as_str()
        };
        let mut closing_added = 0usize;
        tokenize_primary(tail_slice, |tok| {
            if STATUS_WORDS.binary_search(&tok).is_ok() {
                emit_with_parts(tok, 1, &mut seen, &mut out);
            } else if tail_checked == 1
                && closing_added < 24
                && tok.len() >= 4
                && !crate::assoc::is_stopword(tok)
                && tok.bytes().any(|b| b.is_ascii_alphabetic())
            {
                emit_with_parts(tok, 1, &mut seen, &mut out);
                closing_added += 1;
            }
        });
        if tail_checked >= 2 {
            break;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::Step;

    #[test]
    fn keyfield_derives_boring_segments_commands_and_tools_from_corpus_stats() {
        let mut traces = Vec::new();
        for i in 0..25 {
            traces.push(Trace {
                id: format!("s{i}"),
                repo: "acme/payments".into(),
                steps: vec![
                    Step {
                        role: "user".into(),
                        text: format!("Fix retry backoff bug in webhook handler case {i}"),
                    },
                    Step {
                        role: "assistant".into(),
                        text: format!(
                            "{{\"tool\": \"read_file\", \"path\": \"/home/devbox/work/billing/webhook_retry_{i}.rs\"}} \
                             {{\"command\": \"cargo test test_webhook_backoff_{i}\"}}"
                        ),
                    },
                    Step {
                        role: "tool".into(),
                        text: format!(
                            "error[E0382]: ConnectionTimeoutError HTTP 503 returned in test_webhook_backoff_{i}"
                        ),
                    },
                    Step {
                        role: "assistant".into(),
                        text: "Patched exponential jitter; all tests passed and changes committed cleanly.".into(),
                    },
                ],
            });
        }

        let mut total_paths = 0u64;
        let mut seg_counts: HashMap<String, u64> = HashMap::new();
        let mut cmd_df: HashMap<String, u32> = HashMap::new();
        let mut tool_df: HashMap<String, u32> = HashMap::new();
        for tr in &traces {
            let obs = collect_doc_keyfield_stats(tr);
            total_paths += obs.path_count as u64;
            for (seg, c) in obs.path_seg_counts {
                *seg_counts.entry(seg).or_insert(0) += c as u64;
            }
            for c in obs.cmds {
                *cmd_df.entry(c).or_insert(0) += 1;
            }
            for t in obs.tools {
                *tool_df.entry(t).or_insert(0) += 1;
            }
        }

        let stats = finalize_keyfield_stats(
            traces.len() as u32,
            total_paths,
            &seg_counts,
            &cmd_df,
            &tool_df,
        );
        // Corpus-derived boring segments (>30% of paths): home, devbox, work, billing
        assert!(stats.boring_path_segs.contains(&"devbox".to_string()));
        assert!(stats.boring_path_segs.contains(&"work".to_string()));
        assert!(!stats.boring_path_segs.contains(&"webhook_retry_0".to_string()));
        // Corpus-derived command & tool
        assert!(stats.learned_commands.contains(&"cargo".to_string()));
        assert!(stats.learned_tools.contains(&"read_file".to_string()));

        let terms = extract_session_key_terms(&traces[0], &BoilerplateTable::empty(), &stats);
        let set: HashSet<&str> = terms.iter().map(|x| x.0.as_str()).collect();
        for expected in [
            "payments",
            "retry",
            "backoff",
            "webhook_retry_0",
            "cargo",
            "read_file",
            "e0382",
            "connectiontimeouterror",
            "503",
            "test_webhook_backoff_0",
            "passed",
            "committed",
        ] {
            assert!(set.contains(expected), "missing key term `{expected}` in {set:?}");
        }
        // Boring corpus-specific segment "devbox" must be excluded from path extraction.
        assert!(!set.contains("devbox"), "boring segment `devbox` should be filtered out");
    }
}

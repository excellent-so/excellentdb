#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate a deterministic, stdlib-only synthetic trace corpus (~200 traces)
plus matching queries.jsonl and tokens.json under sample/ (no real data).

Usage:
    python3 tools/synth.py [--n 200] [--seed 42] [--out-dir sample]
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re

SYSTEM_PROMPT = (
    "You are an autonomous software engineering assistant. Inspect the repository, "
    "reproduce the reported issue with a minimal test, implement a clean fix, "
    "and verify the full test suite passes before summarizing your changes."
)

COMMON_TOOL_PREAMBLE = (
    "git status --short\n"
    "On branch main\n"
    "nothing to commit, working tree clean\n"
    "pytest -q --tb=short\n"
    "collected 48 items\n"
    "................................................ [100%]"
)

REPOS = [
    ("acme/auth-gateway", "auth", "python"),
    ("acme/lakehouse-io", "storage", "rust"),
    ("acme/query-planner", "sql", "rust"),
    ("acme/edge-proxy", "net", "rust"),
    ("acme/kv-engine", "storage", "rust"),
    ("acme/tensor-graph", "ml", "python"),
    ("acme/queue-broker", "messaging", "go"),
    ("acme/schema-registry", "metadata", "python"),
    ("acme/metrics-rollup", "observability", "go"),
    ("acme/build-cache", "tooling", "rust"),
    ("acme/diff-viewer", "ui", "typescript"),
    ("acme/cron-scheduler", "orchestration", "go"),
    ("acme/pack-archive", "compression", "rust"),
    ("acme/http-router", "net", "rust"),
    ("acme/cli-runner", "tooling", "python"),
    ("acme/doc-indexer", "search", "rust"),
]

COMPONENTS = [
    "parser", "encoder", "decoder", "scheduler", "dispatcher", "compactor",
    "validator", "serializer", "resolver", "balancer", "checkpoint", "snapshot",
    "iterator", "cache", "pool", "handshake", "verifier", "manifest", "journal", "planner",
]

SYMPTOMS = [
    "memory leak during concurrent reload",
    "off-by-one boundary panic on empty input",
    "stale cursor read after segment compaction",
    "timeout storm when upstream returns 503",
    "checksum mismatch after partial frame flush",
    "deadlock between writer lock and evictor",
    "exponential backoff overflow after retry cap",
    "duplicate key collision under clock skew",
    "silent truncation of multi-byte UTF-8 suffix",
    "unbounded queue growth during backpressure",
    "wrong precedence when folding nested predicates",
    "header length underflow on chunked transfer",
]

ACTIONS = [
    "guard empty slice before indexing",
    "acquire read snapshot before draining ring buffer",
    "clamp exponential delay to configured ceiling",
    "switch hash key to 128-bit content digest",
    "reset byte offset cursor after partial write",
    "flush trailing frame bytes before closing stream",
    "validate UTF-8 codepoint boundary before slicing",
    "preserve inner join equivalence class during pushdown",
    "evict expired entries using monotonic tick counter",
    "reject malformed varint exceeding 5 continuation bytes",
]

NOISE_WORDS = [
    "buffer", "offset", "frame", "segment", "batch", "worker", "queue", "index",
    "block", "header", "footer", "stream", "token", "cursor", "handle", "state",
    "metric", "budget", "limit", "window", "bucket", "table", "entry", "record",
    "slice", "range", "shard", "probe", "flush", "drain", "retry", "guard",
]

STOP = set(
    "the a an of to in is are was were be been this that with for on at by from "
    "as it its and or not but if then when what which who how run agent fix fixing "
    "issue should would could can will does did has have had into about after before "
    "also only more most some any all each other such than too very just there their "
    "they them these those".split()
)


def make_identifier(rng: random.Random, prefix: str, idx: int) -> str:
    tag = f"{rng.choice(COMPONENTS)}_{rng.choice(NOISE_WORDS)}_{idx:03d}"
    return f"{prefix}_{tag}"


def approx_tokens(text: str) -> int:
    # Deterministic stdlib approximation (~1 token per ~4 chars / word piece).
    return max(1, len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)))


def build_trace(rng: random.Random, i: int) -> dict:
    repo, domain, lang = REPOS[i % len(REPOS)]
    comp = COMPONENTS[(i * 3 + rng.randrange(len(COMPONENTS))) % len(COMPONENTS)]
    symptom = SYMPTOMS[(i * 5 + rng.randrange(len(SYMPTOMS))) % len(SYMPTOMS)]
    action = ACTIONS[(i * 7 + rng.randrange(len(ACTIONS))) % len(ACTIONS)]

    sym_fn = make_identifier(rng, domain, i)
    err_code = f"ERR_{domain.upper()}_{i:04d}_{rng.randrange(100, 999)}"
    mod_file = f"src/{domain}/{comp}_{i % 17}.{'rs' if lang == 'rust' else 'py' if lang == 'python' else 'go' if lang == 'go' else 'ts'}"
    test_fn = f"test_{comp}_regression_{i:03d}"
    unique_phrase = (
        f"diagnostic marker {err_code} triggered inside {sym_fn} "
        f"while processing {comp} batch {i:03d} for {repo}"
    )

    user_words = rng.sample(NOISE_WORDS, 5)
    user_text = (
        f"Issue #{1000 + i} in {repo}: {symptom} in `{sym_fn}` ({mod_file}).\n"
        f"Observed error code `{err_code}` when {comp} handles {user_words[0]} "
        f"and {user_words[1]} with {user_words[2]} enabled.\n"
        f"Expected behavior: {action} without regressing {user_words[3]} or {user_words[4]} throughput."
    )

    asst1 = (
        f"I will inspect `{mod_file}` around `{sym_fn}` and check existing tests for {comp}.\n"
        f"First running status and baseline tests."
    )

    tool1 = COMMON_TOOL_PREAMBLE

    asst2 = (
        f"Reproduced `{err_code}` by feeding a boundary payload to `{sym_fn}`.\n"
        f"Root cause: {symptom} because {comp} skips validation before updating state.\n"
        f"Plan: {action} inside `{sym_fn}` and add `{test_fn}`."
    )

    # Include a realistic multi-line tool log containing a unique needle line.
    log_lines = [
        f"running 1 test: {test_fn}",
        f"trace_id=synth-{i:04d} repo={repo} file={mod_file}",
        unique_phrase,
    ]
    for step_k in range(6):
        w = rng.sample(NOISE_WORDS, 6)
        log_lines.append(
            f"[step {step_k}] {comp} {w[0]}={rng.randrange(10,999)} "
            f"{w[1]}={w[2]} {w[3]}_ms={rng.randrange(1,50)} status=ok {w[4]}_{w[5]}"
        )
    tool2 = "\n".join(log_lines)

    diff_text = (
        f"--- a/{mod_file}\n"
        f"+++ b/{mod_file}\n"
        f"@@ -42,6 +42,10 @@ fn {sym_fn}(input: &[u8]) -> Result<usize> {{\n"
        f"+    // Fix {err_code}: {action}\n"
        f"+    if input.is_empty() {{ return Ok(0); }}\n"
        f"     process_{comp}(input)\n"
        f" }}\n"
        f"test {test_fn} ... ok (1 passed; 0 failed)"
    )

    asst3 = (
        f"Implemented the fix in `{mod_file}` (`{sym_fn}`) to {action} and prevent `{err_code}`.\n"
        f"Verified `{test_fn}` and the full suite pass cleanly."
    )

    # Reuse the same instance_id for ~15% of pairs to exercise multi-relevant queries.
    inst_num = i if (i % 7 != 6 or i == 0) else i - 1
    inst_id = f"{repo.replace('/', '__')}_issue_{1000 + inst_num}"

    return {
        "id": f"synth-{i:04d}",
        "instance_id": inst_id,
        "repo": repo,
        "resolved": 1 if i % 4 != 0 else 0,
        "steps": [
            {"r": "system", "t": SYSTEM_PROMPT},
            {"r": "user", "t": user_text},
            {"r": "assistant", "t": asst1},
            {"r": "tool", "t": tool1},
            {"r": "assistant", "t": asst2},
            {"r": "tool", "t": tool2},
            {"r": "tool", "t": diff_text},
            {"r": "assistant", "t": asst3},
        ],
    }


def build_queries(docs: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed + 101)
    text = ["\n".join(s["t"] for s in d["steps"]) for d in docs]
    word_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]{5,}")
    df = collections.Counter()
    post = collections.defaultdict(list)
    for i, t in enumerate(text):
        for w in set(word_re.findall(t)):
            df[w] += 1
            if df[w] <= 4:
                post[w].append(i)

    inst = collections.defaultdict(list)
    for i, d in enumerate(docs):
        inst[d["instance_id"]].append(i)

    def split(i: int) -> str:
        return (
            "heldout"
            if int(hashlib.md5(docs[i]["id"].encode()).hexdigest(), 16) % 3 == 0
            else "tune"
        )

    cand = list(range(len(docs)))
    rng.shuffle(cand)
    qs = []

    # 30 type-A needle queries
    for i in cand:
        if sum(q["type"] == "A" for q in qs) >= 30:
            break
        steps = [s for s in docs[i]["steps"] if s["r"] in ("tool", "assistant") and len(s["t"]) > 100]
        if not steps:
            continue
        found = False
        for s in steps:
            lines = [l for l in s["t"].split("\n") if len(l.split()) >= 10]
            for line in lines:
                ws = line.split()
                span = ws[:10]
                q = " ".join(span)
                rare = [w for w in word_re.findall(q) if df[w] <= 3]
                if len(span) == 10 and rare:
                    rel = [j for j in post[rare[0]] if q in text[j]]
                    if rel and i in rel:
                        qs.append({
                            "type": "A",
                            "q": q,
                            "rel": [docs[j]["id"] for j in rel],
                            "split": split(i),
                        })
                        found = True
                        break
            if found:
                break

    # 30 type-B bag-of-words issue questions
    for i in cand:
        if sum(q["type"] == "B" for q in qs) >= 30:
            break
        d = docs[i]
        u = next((s["t"] for s in d["steps"] if s["r"] == "user"), "")
        ws = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", u) if w.lower() not in STOP]
        ws = list(dict.fromkeys(ws))
        if len(ws) < 10:
            continue
        pick = rng.sample(ws, min(8, len(ws)))
        q = "what did the agent do to fix " + d["repo"].split("/")[-1] + " " + " ".join(pick)
        qs.append({
            "type": "B",
            "q": q,
            "rel": [docs[j]["id"] for j in inst[d["instance_id"]]],
            "split": split(i),
        })

    rng.shuffle(qs)
    for n, q in enumerate(qs):
        q["qid"] = n
    return qs


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic excellentdb sample corpus and queries.")
    ap.add_argument("--n", type=int, default=200, help="Number of synthetic traces (default: 200)")
    ap.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42)")
    ap.add_argument("--out-dir", default="sample", help="Output directory (default: sample)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    docs = [build_trace(rng, i) for i in range(args.n)]
    traces_path = os.path.join(args.out_dir, "traces.jsonl")
    with open(traces_path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    per_doc = [approx_tokens("\n".join(s["t"] for s in d["steps"])) for d in docs]
    tokens_path = os.path.join(args.out_dir, "tokens.json")
    with open(tokens_path, "w", encoding="utf-8") as f:
        json.dump({"total": sum(per_doc), "per_doc": per_doc}, f)

    qs = build_queries(docs, args.seed)
    queries_path = os.path.join(args.out_dir, "queries.jsonl")
    with open(queries_path, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    counts = collections.Counter((q["type"], q["split"]) for q in qs)
    print(
        f"wrote {len(docs)} traces ({os.path.getsize(traces_path)} bytes, {sum(per_doc)} approx tokens) "
        f"and {len(qs)} queries {dict(counts)} to {args.out_dir}/"
    )


if __name__ == "__main__":
    main()

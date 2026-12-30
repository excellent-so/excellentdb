#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch the 2 Open-SWE-Traces (CC-BY-4.0) minisweagent parquet shards used for
# the 5,000-trace V1 benchmark, then convert to data/traces.jsonl and count
# o200k tokens into data/tokens.json.
#
# Requirements: curl, shasum (or sha256sum), python3 with pyarrow and tiktoken.
set -euo pipefail

BASE_URL="https://huggingface.co/datasets/nvidia/Open-SWE-Traces/resolve/main/data/minisweagent/qwen36_27b/scale-swe"
SHARD0_URL="${BASE_URL}/train-00000-of-00017.parquet"
SHARD1_URL="${BASE_URL}/train-00001-of-00017.parquet"
SHARD0_SHA="0fad824711402f932a94d88ac5eaf2d3fa605651f78d0e10945470df3686f84c"
SHARD1_SHA="78360e13754620acb1324882d707d8303a6fdec9a84eb998b417772487486b30"

PYTHON="${PYTHON:-python3}"

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

fetch_shard() {
  local url="$1"
  local dest="$2"
  local expected_sha="$3"
  if [[ -f "$dest" ]]; then
    local got
    got="$(sha256_file "$dest")"
    if [[ "$got" == "$expected_sha" ]]; then
      echo "Already present and verified: $dest"
      return 0
    fi
    echo "Checksum mismatch on existing $dest ($got != $expected_sha); re-downloading..."
  fi
  echo "Downloading $url -> $dest"
  curl -fL --retry 3 --progress-bar "$url" -o "${dest}.part"
  mv "${dest}.part" "$dest"
  local got
  got="$(sha256_file "$dest")"
  if [[ "$got" != "$expected_sha" ]]; then
    echo "ERROR: sha256 mismatch for $dest: got $got, expected $expected_sha" >&2
    exit 1
  fi
  echo "Verified sha256: $dest"
}

mkdir -p data
fetch_shard "$SHARD0_URL" "data/mini-00000.parquet" "$SHARD0_SHA"
fetch_shard "$SHARD1_URL" "data/mini-00001.parquet" "$SHARD1_SHA"

if ! "$PYTHON" -c "import pyarrow, tiktoken" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON} requires pyarrow and tiktoken (e.g. pip install pyarrow tiktoken)." >&2
  exit 1
fi

echo "Converting parquet shards -> data/traces.jsonl ..."
"$PYTHON" tools/prep.py

echo "Counting o200k tokens -> data/tokens.json ..."
"$PYTHON" tools/tokcount.py

if [[ -f QUERIES.sha256 && -f queries.jsonl ]]; then
  echo "Verifying frozen queries.jsonl checksum ..."
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c QUERIES.sha256
  else
    sha256sum -c QUERIES.sha256
  fi
fi

echo "Done. Run: cargo build --release && python3 bench.py repro"

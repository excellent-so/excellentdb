#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-off data prep (dev tool, not part of the store): parquet shards -> data/traces.jsonl
Each line: {"id","instance_id","repo","resolved","steps":[{"r":role,"t":text}]}
text = content + reasoning + tool calls rendered as `name(arguments)`."""
import sys, json, glob, pyarrow.parquet as pq
out = open('data/traces.jsonl', 'w')
n = 0
for p in sorted(glob.glob('data/*.parquet')):
    f = pq.ParquetFile(p)
    for g in range(f.num_row_groups):
        for row in f.read_row_group(g, columns=['instance_id','repo','trajectory_id','messages','resolved']).to_pylist():
            steps = []
            for m in row['messages']:
                parts = []
                if m.get('reasoning_content'): parts.append(m['reasoning_content'])
                if m.get('content'): parts.append(m['content'])
                for tc in (m.get('tool_calls') or []):
                    fn = tc['function']; parts.append(f"{fn['name']}({fn['arguments']})")
                steps.append({"r": m['role'], "t": "\n".join(parts)})
            out.write(json.dumps({"id": row['trajectory_id'], "instance_id": row['instance_id'], "repo": row['repo'],
                                  "resolved": row['resolved'], "steps": steps}, ensure_ascii=False) + "\n")
            n += 1
print(n, "traces")

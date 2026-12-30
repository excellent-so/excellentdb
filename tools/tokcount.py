#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Counts o200k tokens per trace (text = steps joined by \n) -> data/tokens.json {total, per_doc}"""
import json, tiktoken, sys
enc = tiktoken.get_encoding('o200k_base'); per = []
for l in open('data/traces.jsonl'):
    d = json.loads(l); per.append(len(enc.encode("\n".join(s['t'] for s in d['steps']), disallowed_special=())))
json.dump({"total": sum(per), "per_doc": per}, open('data/tokens.json', 'w')); print(sum(per))

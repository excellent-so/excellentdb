#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark harness. Drives the `excellentdb` binary; scores quality here, never inside the store.
usage: python3 bench.py LABEL [--final] [--skip-ingest] [--repeat 5] [--cold-n 60]
Tuning runs use split=tune only. --final scores the held-out split (do this once, at the end)."""
import sys, os, json, subprocess, time, statistics as st, shutil, argparse
ap = argparse.ArgumentParser(); ap.add_argument('label'); ap.add_argument('--final', action='store_true')
ap.add_argument('--skip-ingest', action='store_true'); ap.add_argument('--repeat', type=int, default=5)
ap.add_argument('--cold-n', type=int, default=60); ap.add_argument('--bin', default='target/release/excellentdb')
ap.add_argument('--store', default='data/store'); ap.add_argument('--input', default='data/traces.jsonl')
ap.add_argument('--tokens', default='data/tokens.json'); ap.add_argument('--queries', default='queries.jsonl')
ap.add_argument('--global', dest='use_global', action='store_true')
ap.add_argument('--global-cache', default=None)
ap.add_argument('--sealed', action='store_true')
ap.add_argument('--key-file', default=None)
ap.add_argument('--kw-only', action='store_true')
ap.add_argument('--compare-baseline', default=None)
a = ap.parse_args()
split = 'heldout' if a.final else 'tune'
S3_FIRST_BYTE_S, S3_BW = 0.025, 100e6   # modeled object-store: 25 ms per dependent round trip, 100 MB/s per stream
def sh(cmd): return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
def load(): return open('/proc/loadavg').read().split()[0] if os.path.exists('/proc/loadavg') else sh(['uptime']).split('load average')[-1].split(':')[-1].split()[0].strip(',')
def pct(v, p): v = sorted(v); return v[min(len(v)-1, int(round(p/100*(len(v)-1))))]
out = {"label": a.label, "split": split, "load_start": load(), "t": time.strftime('%F %T')}
if not a.skip_ingest:
    shutil.rmtree(a.store, ignore_errors=True)
    t = time.time(); r = json.loads(sh([a.bin, 'ingest', '--input', a.input, '--store', a.store]).strip().splitlines()[-1]); wall = time.time() - t
    out['ingest_wall_s'] = wall; out['ingest_mb_s'] = os.path.getsize(a.input) / 1e6 / wall
    out['ingest_traces_s'] = r['docs'] / wall
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.store) for f in fs)
tokens = json.load(open(a.tokens))['total']; raw = os.path.getsize(a.input)
out.update(store_bytes=size, tokens=tokens, bytes_per_token=size / tokens, raw_bytes=raw, ratio_vs_raw=raw / size)
qs = [json.loads(l) for l in open(a.queries)]; qs = [q for q in qs if q['split'] == split]
rel = {q['qid']: set(q['rel']) for q in qs}; typ = {q['qid']: q['type'] for q in qs}
if a.final:
    open('results/.final-lock', 'a').write(a.label + "\n")
def quality(res, k=10):
    rows = {t: [] for t in ('A', 'B', 'all')}
    for r in res:
        ids = r['ids'][:k]; rr = next((1 / (i + 1) for i, d in enumerate(ids) if d in rel[r['qid']]), 0.0)
        hit = 1.0 if rr else 0.0
        for t in (typ[r['qid']], 'all'): rows[t].append((hit, rr))
    return {t: {"recall@10": st.mean(x[0] for x in v), "mrr": st.mean(x[1] for x in v), "n": len(v)} for t, v in rows.items() if v}
def run(mode, cold=False, n=None):
    out_file = f'results/_{a.label}_{mode}{"_cold" if cold else ""}.json'
    cmd = [a.bin, 'query', '--store', a.store, '--queries', a.queries, '--split', split, '--mode', mode, '--k', '10',
           '--repeat', '1' if cold else str(a.repeat), '--out', out_file]
    if a.use_global: cmd += ['--global']
    if a.global_cache: cmd += ['--global-cache', a.global_cache]
    if a.sealed: cmd += ['--sealed', '--key-file', a.key_file]
    if cold:
        cmd += ['--cold']
        if n and n > 0: cmd += ['--limit', str(n)]
    sh(cmd); return json.load(open(out_file))
modes = ('kw',) if a.kw_only else ('kw', 'vec')
kw_warm_res = None
for mode in modes:
    r = run(mode); ns = [x['ns'] for x in r['timings']]
    if mode == 'kw': kw_warm_res = r['results']
    out[mode] = {"quality": quality(r['results']), "warm_ms_p50": pct(ns, 50) / 1e6, "warm_ms_p95": pct(ns, 95) / 1e6, "n_queries": len(ns)}
r = run('kw', cold=True, n=a.cold_n); t = r['timings']
loc = [x['ns'] / 1e9 for x in t]; mod = [x['ns'] / 1e9 + x['rounds'] * S3_FIRST_BYTE_S + x['bytes'] / S3_BW for x in t]
out['kw_cold'] = {"quality": quality(r['results']), "local_ms_p50": pct(loc, 50) * 1e3, "local_ms_p95": pct(loc, 95) * 1e3, "modeled_s3_ms_p50": pct(mod, 50) * 1e3,
                  "modeled_s3_ms_p95": pct(mod, 95) * 1e3, "rounds_p50": pct([x['rounds'] for x in t], 50), "rounds_max": max(x['rounds'] for x in t),
                  "gets_p50": pct([x['gets'] for x in t], 50), "gets_mean": st.mean(x['gets'] for x in t),
                  "bytes_p50": pct([x['bytes'] for x in t], 50), "bytes_mean": st.mean(x['bytes'] for x in t), "n": len(t)}
if 'ids_bootstrap' in r: out['kw_cold']['ids_bootstrap'] = r['ids_bootstrap']
if a.compare_baseline:
    base = json.load(open(a.compare_baseline))['results']
    bmap = {x['qid']: x['ids'][:10] for x in base}
    def cmp_top10(res_list):
        tot = exact = 0; overlaps = []
        for x in res_list:
            if x['qid'] not in bmap: continue
            tot += 1; g = x['ids'][:10]; b = bmap[x['qid']]
            if g == b: exact += 1
            overlaps.append(len(set(g) & set(b)) / max(1, len(b)))
        return {"n": tot, "identical_top10": exact, "identical_pct": (exact / tot * 100.0) if tot else 0.0, "mean_set_overlap": st.mean(overlaps) if overlaps else 0.0}
    out['compare_warm'] = cmp_top10(kw_warm_res)
    out['compare_cold'] = cmp_top10(r['results'])
out['load_end'] = load()
json.dump(out, open(f'results/{a.label}.json', 'w'), indent=1)
q = out['kw']['quality']['all']; v = out.get('vec', {}).get('quality', {}).get('all')
vec_s = f"vec r@10={v['recall@10']:.3f} mrr={v['mrr']:.3f} p50/p95={out['vec']['warm_ms_p50']:.2f}/{out['vec']['warm_ms_p95']:.2f}ms | " if v else ""
cmp_s = f" | top10_id warm={out['compare_warm']['identical_pct']:.1f}% cold={out['compare_cold']['identical_pct']:.1f}%" if 'compare_cold' in out else ""
print(f"[{a.label}/{split}] B/tok={out['bytes_per_token']:.3f} kw r@10={q['recall@10']:.3f} (cold={out['kw_cold']['quality']['all']['recall@10']:.3f}) mrr={q['mrr']:.3f} warm p50/p95={out['kw']['warm_ms_p50']:.3f}/{out['kw']['warm_ms_p95']:.3f}ms | "
      f"{vec_s}cold local p50={out['kw_cold']['local_ms_p50']:.2f}ms modeledS3 p50={out['kw_cold']['modeled_s3_ms_p50']:.0f}ms rounds={out['kw_cold']['rounds_p50']}/{out['kw_cold']['rounds_max']} gets={out['kw_cold']['gets_p50']}({out['kw_cold']['gets_mean']:.1f}) KB={out['kw_cold']['bytes_p50']/1024:.1f}({out['kw_cold']['bytes_mean']/1024:.1f}){cmp_s} | ingest {out.get('ingest_mb_s',0):.1f} MB/s | load {out['load_start']}->{out['load_end']}")

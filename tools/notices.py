"""Write THIRD-PARTY-NOTICES: the licence texts of every crate linked into the released programs, on every platform.
usage: python3 tools/notices.py > THIRD-PARTY-NOTICES   (run again whenever Cargo.lock changes)"""
import json, pathlib, subprocess, sys

meta = json.loads(subprocess.run(['cargo', 'metadata', '--format-version', '1', '--locked'], capture_output=True, text=True, check=True).stdout)
packages = {p['id']: p for p in meta['packages']}
nodes = {n['id']: n for n in meta['resolve']['nodes']}
todo, seen = [meta['resolve']['root']], set()
while todo:
    i = todo.pop()
    if i in seen: continue
    seen.add(i)
    todo += [d['pkg'] for d in nodes[i]['deps'] if any(k['kind'] is None for k in d['dep_kinds'])]
texts, missing = {}, []
for p in sorted((packages[i] for i in seen if i != meta['resolve']['root']), key=lambda p: (p['name'], p['version'])):
    folder = pathlib.Path(p['manifest_path']).parent
    files = sorted(f for f in folder.rglob('*') if f.is_file() and f.name.upper().split('.')[0].split('-')[0] in ('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'COPYRIGHT', 'UNLICENSE'))
    if p['name'] == 'zstd-sys': files = [f for f in files if f.name != 'COPYING']  # zstd's GPL-2.0 option; we use it under BSD-3-Clause
    if not files: missing.append(f"{p['name']} {p['version']} ({p['license']}), {p['repository']}")
    for f in files: texts.setdefault(f.read_text(errors='replace').strip(), []).append(f"{p['name']} {p['version']} ({p['license']})")
print('ExcellentDB includes these libraries. Each is used under the licence shown with it.\n')
if missing: print('Published without a licence file; the licence named is the one its author declares:\n  ' + '\n  '.join(missing) + '\n')
for text, names in texts.items(): print('=' * 100 + '\n' + '\n'.join(dict.fromkeys(names)) + '\n' + '-' * 100 + f'\n{text}\n')
print(f'{len(seen) - 1} crates, {len(texts)} texts, {len(missing)} without a file', file=sys.stderr)

# gguf-mixture.py -- print a GGUF's per-tensor quant mixture and byte budget WITHOUT downloading it.
# Reads just the header (ranged GET for a URL, see gguf_header.py), parses the KV block + tensor list,
# and buckets bytes into routed experts / always-on / token_embd+output.
# Why: two publishers' same-named quant (e.g. "IQ2_M") are NOT the same file, and "i1"/imatrix in a repo
# name says nothing about bit ALLOCATION. Diff the mixtures before spending 12 GB of bandwidth.
#
# usage:  python3 gguf-mixture.py <label>=<url-or-path> [<label>=<url-or-path> ...]
#   python3 gguf-mixture.py \
#     bartowski=https://huggingface.co/bartowski/Foo-GGUF/resolve/main/Foo-IQ2_M.gguf \
#     mradermacher=https://huggingface.co/mradermacher/Foo-i1-GGUF/resolve/main/Foo.i1-IQ2_M.gguf
import collections, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import gguf_header  # noqa: E402

if len(sys.argv) < 2 or any('=' not in a for a in sys.argv[1:]):
    sys.exit('usage: gguf-mixture.py <label>=<url-or-path> [<label>=<url-or-path> ...]')
FILES = [(a.split('=')[0], gguf_header.load(a.split('=', 1)[1]).tensors) for a in sys.argv[1:]]


def classify(n):
    if '_exps' in n: return 'routed experts'
    if 'token_embd' in n: return 'token_embd'
    if n.startswith('output.'): return 'output'
    return 'always-on'


for label, ts in FILES:
    print(f'\n=== {label}  ({len(ts)} tensors)')
    buckets = collections.defaultdict(collections.Counter)
    for t in ts: buckets[classify(t.name)][t.type] += 1
    for k in ('token_embd', 'output', 'always-on', 'routed experts'):
        if k in buckets: print(f'  {k:16s} ' + ', '.join(f'{t}×{c}' for t, c in buckets[k].most_common()))
    # always-on detail by tensor family
    fam = collections.defaultdict(collections.Counter)
    for t in ts:
        if classify(t.name) == 'always-on':
            key = '.'.join(p for p in t.name.split('.') if not p.isdigit())
            fam[key][t.type] += 1
    print('  -- always-on detail:')
    for k in sorted(fam):
        if any(t != 'F32' for t in fam[k]):
            print(f'     {k:34s} ' + ', '.join(f'{t}×{c}' for t, c in fam[k].most_common()))

print('\n===== byte budget (MiB) =====')
print(f'{"file":14s} {"total":>9s} {"experts":>9s} {"always-on":>10s} {"embd+out":>9s}')
for label, ts in FILES:
    agg = collections.Counter()
    for t in ts: agg[classify(t.name)] += gguf_header.tensor_bytes(t)
    tot = sum(agg.values()); M = 2**20
    eo = agg['token_embd'] + agg['output']
    print(f'{label:14s} {tot/M:9.0f} {agg["routed experts"]/M:9.0f} {agg["always-on"]/M:10.0f} {eo/M:9.0f}')

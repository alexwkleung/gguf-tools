# gguf-mixture.py -- print a GGUF's per-tensor quant mixture and byte budget WITHOUT downloading it.
# Range-requests just the header (2/8/32 MiB, escalating), parses the KV block + tensor list, and
# buckets bytes into routed experts / always-on / token_embd+output.
# Why: two publishers' same-named quant (e.g. "IQ2_M") are NOT the same file, and "i1"/imatrix in a repo
# name says nothing about bit ALLOCATION. Diff the mixtures before spending 12 GB of bandwidth.
# See AGENTS.md "Mixed-precision quantization".
#
# usage:  python3 gguf-mixture.py <label>=<url-or-path> [<label>=<url> ...]
#   python3 gguf-mixture.py \
#     bartowski=https://huggingface.co/bartowski/Foo-GGUF/resolve/main/Foo-IQ2_M.gguf \
#     mradermacher=https://huggingface.co/mradermacher/Foo-i1-GGUF/resolve/main/Foo.i1-IQ2_M.gguf
import sys, struct, urllib.request, collections

GGML_NAMES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',
 10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',
 18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',
 26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16',34:'TQ1_0',35:'TQ2_0',
 39:'MXFP4',40:'NVFP4',41:'Q1_0',42:'Q2_0'}

def fetch(url, n):
    req = urllib.request.Request(url, headers={'Range': f'bytes=0-{n-1}', 'User-Agent':'curl/8'})
    return urllib.request.urlopen(req).read()

class R:
    def __init__(s, b): s.b=b; s.o=0
    def raw(s,n):
        assert s.o+n<=len(s.b), 'need more bytes'
        v=s.b[s.o:s.o+n]; s.o+=n; return v
    def u32(s): return struct.unpack('<I', s.raw(4))[0]
    def u64(s): return struct.unpack('<Q', s.raw(8))[0]
    def i64(s): return struct.unpack('<q', s.raw(8))[0]
    def st(s): return s.raw(s.u64()).decode('utf-8','replace')

def skipval(r, t):
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t==8: r.st()
    elif t==9:
        et=r.u32(); n=r.u64()
        for _ in range(n): skipval(r, et)
    else: r.raw(sz[t])

def parse(url):
    for size in (2<<20, 8<<20, 32<<20):
        try:
            r=R(fetch(url, size))
            assert r.raw(4)==b'GGUF'
            r.u32(); nt=r.u64(); nkv=r.u64()
            for _ in range(nkv):
                r.st(); skipval(r, r.u32())
            out=[]
            for _ in range(nt):
                name=r.st(); nd=r.u32()
                dims=[r.u64() for _ in range(nd)]
                typ=r.u32(); r.u64()
                out.append((name, dims, GGML_NAMES.get(typ,str(typ))))
            return out
        except AssertionError as e:
            if 'need more bytes' not in str(e): raise
    raise SystemExit('header too big')

def classify(n):
    if '_exps' in n: return 'routed experts'
    if 'token_embd' in n: return 'token_embd'
    if n.startswith('output.'): return 'output'
    return 'always-on'

for label, url in [(a.split('=')[0], a.split('=',1)[1]) for a in sys.argv[1:]]:
    ts = parse(url)
    print(f'\n=== {label}  ({len(ts)} tensors)')
    buckets=collections.defaultdict(collections.Counter)
    for n,d,t in ts: buckets[classify(n)][t]+=1
    for k in ('token_embd','output','always-on','routed experts'):
        if k in buckets: print(f'  {k:16s} ' + ', '.join(f'{t}×{c}' for t,c in buckets[k].most_common()))
    # always-on detail by tensor family
    fam=collections.defaultdict(collections.Counter)
    for n,d,t in ts:
        if classify(n)=='always-on':
            parts=n.split('.')
            key='.'.join(p for p in parts if not p.isdigit())
            fam[key][t]+=1
    print('  -- always-on detail:')
    for k in sorted(fam):
        if any(t!='F32' for t in fam[k]):
            print(f'     {k:34s} ' + ', '.join(f'{t}×{c}' for t,c in fam[k].most_common()))

BLK={'F32':(1,4),'F16':(1,2),'BF16':(1,2),'Q4_K':(256,144),'Q5_K':(256,176),'Q6_K':(256,210),
 'Q8_0':(32,34),'Q2_K':(256,84),'IQ2_XXS':(256,66),'IQ2_XS':(256,74),'IQ2_S':(256,82),
 'IQ3_XXS':(256,98),'IQ3_S':(256,110),'IQ4_XS':(256,136),'Q3_K':(256,110),
 # 1-bit + legacy types: unsloth "UD-" files mix these INTO a nominally 3-bit file, so a
 # table missing them KeyErrors on exactly the files this tool exists to compare.
 'IQ1_S':(256,50),'IQ1_M':(256,52),'IQ4_NL':(32,18),
 'Q4_0':(32,18),'Q4_1':(32,20),'Q5_0':(32,22),'Q5_1':(32,24),
 # DeepSeek-V4 files carry I32 hash-router tables (ffn_gate_tid2eid) and MXFP4 experts
 # (native fp4 checkpoint); sizes from ggml-common.h (mxfp4: 1 scale byte + 16 nibble-bytes / 32).
 'I8':(1,1),'I16':(1,2),'I32':(1,4),'I64':(1,8),'F64':(1,8),
 'MXFP4':(32,17),'NVFP4':(64,36),'Q1_0':(128,18),'Q2_0':(64,18)}
def nbytes(dims,t):
    n=1
    for d in dims: n*=d
    if t not in BLK: raise SystemExit(f'gguf-mixture: unknown quant type {t!r} -- add its block size to BLK')
    b,s=BLK[t]; return n//b*s
print('\n===== byte budget (MiB) =====')
print(f'{"file":14s} {"total":>9s} {"experts":>9s} {"always-on":>10s} {"embd+out":>9s}')
for label,url in [(a.split('=')[0], a.split('=',1)[1]) for a in sys.argv[1:]]:
    ts=parse(url); agg=collections.Counter()
    for n,d,t in ts: agg[classify(n)]+=nbytes(d,t)
    tot=sum(agg.values()); M=2**20
    eo=agg['token_embd']+agg['output']
    print(f'{label:14s} {tot/M:9.0f} {agg["routed experts"]/M:9.0f} {agg["always-on"]/M:10.0f} {eo/M:9.0f}')

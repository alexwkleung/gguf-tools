#!/usr/bin/env python3
"""Read a GGUF's header and report its quant mix, embed/head split, layer bpw and predicted
decode cost -- WITHOUT downloading the file.

Why this exists: on a large-vocab model, file size lies. token_embd + output can be ~10% of the
parameters, publishers quantize those two tensors very differently (unsloth pins both to Q6_K in
every quant; bartowski cuts them), and the difference comes straight out of the layer budget. Two
files of the same size can therefore hold materially different amounts of transformer. See
AGENTS.md gotcha 21.

A GGUF's header (metadata + the full tensor directory) lives at the front of the file, so a ranged
HTTP GET of the first few tens of MB is enough to read every tensor's shape and type. A 30B model
costs ~40 MB to inspect instead of ~11 GB to download.

Usage:
    ./gguf-quantmix.py <path-or-url> [--params N] [--rates FILE] [--quiet-kv]

    --params N   non-embedding parameter count, for the bpw column. Accepts 25.16e9 or 25_160_000_000.
                 If omitted, bpw is reported against the header's own tensor shapes (usually what
                 you want -- it is exact).
    --rates FILE "type GB/s" per line, as measured by:
                     test-backend-ops perf -o MUL_MAT -b MTL0
                 (note: -b MTL0, NOT -b Metal -- a wrong backend name prints "Skipping" and exits 0)
                 Given rates, prints predicted ms/token for this file's mix.

Examples:
    ./gguf-quantmix.py https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF/resolve/main/Muse-Glimmer-30B-IQ3_XXS.gguf
    ./gguf-quantmix.py ~/llm-models/gguf/Qwen3.8-27B/Qwen3.8-27B-UD-IQ3_XXS.gguf --rates m2-mulmat.txt
"""
import sys, struct, collections, argparse

HDR_BYTES = 48 * 1024 * 1024  # enough for a 200k-token vocab + ~1000 tensors

GGML_TYPE = {
    0:'F32', 1:'F16', 2:'Q4_0', 3:'Q4_1', 6:'Q5_0', 7:'Q5_1', 8:'Q8_0', 9:'Q8_1',
    10:'Q2_K', 11:'Q3_K', 12:'Q4_K', 13:'Q5_K', 14:'Q6_K', 15:'Q8_K',
    16:'IQ2_XXS', 17:'IQ2_XS', 18:'IQ3_XXS', 19:'IQ1_S', 20:'IQ4_NL', 21:'IQ3_S',
    22:'IQ2_S', 23:'IQ4_XS', 24:'I8', 25:'I16', 26:'I32', 27:'I64', 28:'F64',
    29:'IQ1_M', 30:'BF16', 39:'MXFP4', 40:'NVFP4', 41:'Q1_0', 42:'Q2_0',
}
# (elements per block, bytes per block)
BLOCK = {
    'F32':(1,4), 'F16':(1,2), 'BF16':(1,2), 'F64':(1,8),
    'Q4_0':(32,18), 'Q4_1':(32,20), 'Q5_0':(32,22), 'Q5_1':(32,24), 'Q8_0':(32,34),
    'Q2_K':(256,84), 'Q3_K':(256,110), 'Q4_K':(256,144), 'Q5_K':(256,176), 'Q6_K':(256,210),
    'IQ1_S':(256,50), 'IQ1_M':(256,56), 'IQ2_XXS':(256,66), 'IQ2_XS':(256,74), 'IQ2_S':(256,82),
    'IQ3_XXS':(256,98), 'IQ3_S':(256,110), 'IQ4_NL':(32,18), 'IQ4_XS':(256,136), 'MXFP4':(32,17),
    'NVFP4':(64,36), 'Q1_0':(128,18), 'Q2_0':(64,18),
}
BIG_ARRAY_KEYS = {'tokenizer.ggml.tokens', 'tokenizer.ggml.token_type',
                  'tokenizer.ggml.merges', 'tokenizer.ggml.scores'}


def read_header(src):
    if src.startswith(('http://', 'https://')):
        import urllib.request
        req = urllib.request.Request(src, headers={'Range': f'bytes=0-{HDR_BYTES-1}'})
        with urllib.request.urlopen(req) as r:
            if r.status != 206:
                print(f"warning: server ignored Range (HTTP {r.status}); reading {HDR_BYTES} bytes",
                      file=sys.stderr)
            return r.read(HDR_BYTES)
    with open(src, 'rb') as f:
        return f.read(HDR_BYTES)


class Reader:
    SCALAR = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}

    def __init__(self, buf):
        self.buf, self.off = buf, 0

    def unpack(self, fmt):
        v = struct.unpack_from(fmt, self.buf, self.off)
        self.off += struct.calcsize(fmt)
        return v

    def string(self):
        (n,) = self.unpack('<Q')
        s = self.buf[self.off:self.off+n].decode('utf-8', 'replace')
        self.off += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            (et,) = self.unpack('<I')
            (n,) = self.unpack('<Q')
            return [self.value(et) for _ in range(n)]
        return self.unpack(self.SCALAR[t])[0]


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('src')
    ap.add_argument('--params', default=None,
                    help='non-embedding parameter count for the bpw column')
    ap.add_argument('--rates', default=None,
                    help='file of "type GB/s" lines from test-backend-ops')
    ap.add_argument('--quiet-kv', action='store_true', help='skip the metadata dump')
    a = ap.parse_args()

    r = Reader(read_header(a.src))
    magic, version, n_tensors, n_kv = r.unpack('<4sIQQ')
    if magic != b'GGUF':
        sys.exit(f"not a GGUF file (magic {magic!r})")

    kv = {}
    for _ in range(n_kv):
        k = r.string()
        (t,) = r.unpack('<I')
        kv[k] = r.value(t)

    if not a.quiet_kv:
        print(f"gguf v{version}  tensors={n_tensors}  kv={n_kv}")
        for k, v in kv.items():
            if k in BIG_ARRAY_KEYS or k == 'tokenizer.chat_template':
                n = len(v) if isinstance(v, list) else len(str(v))
                print(f"  {k} = <{n} items>")
            elif isinstance(v, list) and len(v) > 12:
                print(f"  {k} = <{len(v)} items> {str(v[:6])[:60]}...")
            else:
                print(f"  {k} = {str(v)[:150]}")
        print()

    count, size = collections.Counter(), collections.Counter()
    embed_head = 0.0
    embed_rows = []
    for _ in range(n_tensors):
        name = r.string()
        (ndim,) = r.unpack('<I')
        dims = [r.unpack('<Q')[0] for _ in range(ndim)]
        (tt,) = r.unpack('<I')
        r.unpack('<Q')  # offset
        gt = GGML_TYPE.get(tt, f'?{tt}')
        n = 1
        for d in dims:
            n *= d
        eb, bb = BLOCK.get(gt, (1, 4))
        nbytes = n * bb / eb
        count[gt] += 1
        size[gt] += nbytes
        if name in ('token_embd.weight', 'output.weight'):
            embed_head += nbytes
            embed_rows.append((name, dims, gt, nbytes))

    total = sum(size.values())
    GiB = 2**30
    print("== quant mix ==")
    for gt, c in sorted(count.items(), key=lambda x: -size[x[0]]):
        print(f"  {gt:9s} {c:4d} tensors  {size[gt]/GiB:7.2f} GiB  {100*size[gt]/total:5.1f}%")

    layers = total - embed_head
    print(f"\n  TOTAL       {total/GiB:7.2f} GiB")
    for name, dims, gt, nb in embed_rows:
        print(f"  {name:20s} {str(dims):20s} {gt:8s} {nb/2**20:8.1f} MiB")
    print(f"  embed+head  {embed_head/GiB:7.2f} GiB ({100*embed_head/total:.1f}% of file)")
    print(f"  LAYERS      {layers/GiB:7.2f} GiB   <- the number that actually matters")

    if a.params:
        p = float(a.params.replace('_', ''))
        print(f"  layer bpw   {layers*8/p:7.2f}   (vs {p/1e9:.2f}B non-embedding params)")

    if a.rates:
        rates = {}
        for line in open(a.rates):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    rates[parts[0].upper()] = float(parts[1])
                except ValueError:
                    pass
        ms, missing = 0.0, []
        for gt, b in size.items():
            gb = b / 1e9
            if gt.upper() in rates:
                ms += gb / rates[gt.upper()] * 1000
            elif b > 0.01 * total:
                missing.append(gt)
        if missing:
            print(f"\n  WARNING: no rate for {', '.join(missing)} -- prediction is low")
        print(f"\n  predicted   {ms:7.1f} ms/token  ({1000/ms:.2f} t/s, decode, weights-only)")
        print("  (weights-only: ignores attention over the KV cache, which grows with context)")


if __name__ == '__main__':
    main()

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
import argparse, collections, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import gguf_header  # noqa: E402

BIG_ARRAY_KEYS = {'tokenizer.ggml.tokens', 'tokenizer.ggml.token_type',
                  'tokenizer.ggml.merges', 'tokenizer.ggml.scores'}


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument('src')
    ap.add_argument('--params', default=None,
                    help='non-embedding parameter count for the bpw column')
    ap.add_argument('--rates', default=None,
                    help='file of "type GB/s" lines from test-backend-ops')
    ap.add_argument('--quiet-kv', action='store_true', help='skip the metadata dump')
    a = ap.parse_args()

    h = gguf_header.load(a.src)
    kv = h.kv

    if not a.quiet_kv:
        print(f"gguf v{h.version}  tensors={len(h.tensors)}  kv={len(kv)}")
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
    for t in h.tensors:
        nbytes = gguf_header.tensor_bytes(t)
        count[t.type] += 1
        size[t.type] += nbytes
        if t.name in ('token_embd.weight', 'output.weight'):
            embed_head += nbytes
            embed_rows.append((t.name, t.dims, t.type, nbytes))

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

#!/usr/bin/env python3
"""Clone a published GGUF's bit allocation as a llama-quantize recipe -- from its header alone.

Reads the tensor directory (ranged GET for a URL, see gguf-quantmix.py) and writes a
--tensor-type-file with ONE ANCHORED LINE PER TENSOR (`^blk\\.3\\.ffn_up_exps\\.weight$=iq2_s`), so
nothing is left to llama-quantize's name heuristics, plus the two types that file cannot set.
Requantize your own weights with it and every tensor gets the publisher's type -> the same bytes,
tensor for tensor. Only the imatrix rounding differs. Built to give an abliterated
LFM2.5-24B-A2B unsloth's UD sizes (unsloth never published that imatrix).

Usage:
    ./gguf-recipe.py <path-or-url> <out.tensors>
        prints:  FTYPE=<llama-quantize type>  EMBD=<type>  OUTPUT=<type|none>  BYTES=<tensor data>
    ./gguf-recipe.py --check <reference-gguf> <built-gguf>
        exit 1 unless both files have the same tensor names, shapes and types.

Unquantized tensors (F32/F16/BF16) are skipped: llama-quantize leaves norms, the router and the
1-D tensors alone on its own, and an F32 entry in the file is not a valid quant target.
"""
import importlib.util, os, re, sys

_spec = importlib.util.spec_from_file_location(
    "gguf_quantmix", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf-quantmix.py"))
qm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qm)

# general.file_type -> the llama-quantize ftype name. Only used as the base type; every quantized
# tensor is overridden by the recipe anyway.
FTYPE = {7: "Q8_0", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 14: "Q4_K_S", 15: "Q4_K_M",
         16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
         22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
         28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M"}
UNQUANT = {"F32", "F16", "BF16", "F64"}


def tensors(src):
    r = qm.Reader(qm.read_header(src))
    magic, _, n_tensors, n_kv = r.unpack("<4sIQQ")
    if magic != b"GGUF":
        sys.exit(f"{src}: not a GGUF file")
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        (t,) = r.unpack("<I")
        kv[k] = r.value(t)
    out = []
    for _ in range(n_tensors):
        name = r.string()
        (ndim,) = r.unpack("<I")
        dims = [r.unpack("<Q")[0] for _ in range(ndim)]
        (tt,) = r.unpack("<I")
        r.unpack("<Q")
        gt = qm.GGML_TYPE.get(tt, f"?{tt}")
        n = 1
        for d in dims:
            n *= d
        eb, bb = qm.BLOCK.get(gt, (1, 4))
        out.append((name, dims, gt, n * bb // eb))
    return kv, out


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--check":
        _, ref = tensors(sys.argv[2])
        _, got = tensors(sys.argv[3])
        a = {n: (d, t) for n, d, t, _ in ref}
        b = {n: (d, t) for n, d, t, _ in got}
        bad = sorted(n for n in a.keys() | b.keys() if a.get(n) != b.get(n))
        for n in bad[:20]:
            print(f"  {n}: reference {a.get(n)}  built {b.get(n)}")
        print(f"{len(a)} tensors, {len(bad)} differ" + ("" if bad else " -- recipe reproduced exactly"))
        sys.exit(1 if bad else 0)
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    kv, ts = tensors(sys.argv[1])
    lines, embd, output = [], None, "none"
    for name, _, gt, _ in ts:
        if name == "token_embd.weight":
            embd = gt
        elif name == "output.weight":
            output = gt
        elif gt not in UNQUANT:
            lines.append(f"^{re.escape(name)}$={gt.lower()}")
    with open(sys.argv[2], "w") as fh:
        fh.write("\n".join(lines) + "\n")
    ft = FTYPE.get(kv.get("general.file_type"), "?")
    print(f"FTYPE={ft} EMBD={(embd or 'none').lower()} OUTPUT={output.lower()} "
          f"BYTES={sum(b for *_, b in ts)} TENSORS={len(ts)} RECIPE_LINES={len(lines)}")


if __name__ == "__main__":
    main()

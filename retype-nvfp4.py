#!/usr/bin/env python3
"""Re-type a GGUF's NVFP4 tensors to IQ4_NL IN PLACE, so Metal can run them.

Metal has no NVFP4 matmul (ggml_metal_supports_mul_mat_op returns false for it, MUL_MAT_ID included),
so any NVFP4 tensor in a GGUF runs on the CPU -- for an MoE that means a GPU<->CPU round trip per
expert layer per token. unsloth's Inkling-2-Mini UD quants keep some ffn_down_exps in their native
NVFP4 (first seen 2026-11-20).

NVFP4 = 36 bytes / 64 weights, IQ4_NL = 18 bytes / 32 weights: both exactly 4.5 bpw, so each tensor's
byte size is unchanged and every data offset in the file stays where it was. The tool copies SRC to
DST, then per NVFP4 tensor: dequantize each expert (gguf-py), quantize to IQ4_NL (iq4nl.py, the numpy
port of ggml's quantizer, no imatrix), overwrite the same bytes, and flip the tensor's type id in the
header. Every other tensor is byte-identical to SRC. Per-expert `.scale` tensors are untouched: the
graph applies them after the matmul whatever the weight type.

Needs a gguf-py that knows NVFP4 (pip gguf 0.19 does not): GGUF_PY=<llama.cpp>/gguf-py, default
~/Git/inkling-2-mini-metal/llama.cpp/gguf-py (the tree its build.sh makes).

Usage: python3 -I retype-nvfp4.py SRC DST [workers]
"""
import os, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("GGUF_PY", os.path.expanduser("~/Git/inkling-2-mini-metal/llama.cpp/gguf-py")))
sys.path.insert(1, HERE)
import numpy as np
import gguf
from gguf.quants import dequantize
from iq4nl import quantize_iq4_nl

NVFP4, IQ4_NL = gguf.GGMLQuantizationType.NVFP4, gguf.GGMLQuantizationType.IQ4_NL
_R = {}


def work(src, name, experts):
    r = _R.get(src) or _R.setdefault(src, gguf.GGUFReader(src))
    t = next(t for t in r.tensors if t.name == name)
    out, num, den = [], 0.0, 0.0
    for e in experts:
        W = dequantize(t.data[e], NVFP4).astype(np.float32)
        q = quantize_iq4_nl(W)
        back = dequantize(q, IQ4_NL)
        num += float(((back - W) ** 2).sum()); den += float((W ** 2).sum())
        out.append(q)
    return experts, np.stack(out), num, den


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    if os.path.exists(dst):
        sys.exit(f"{dst} exists -- refusing to overwrite")
    names = [t.name for t in gguf.GGUFReader(src).tensors if t.tensor_type == NVFP4]
    if not names:
        sys.exit("no NVFP4 tensors")
    print(f"{len(names)} NVFP4 tensors; copying {src} -> {dst}", flush=True)
    tmp = dst + ".part"
    shutil.copyfile(src, tmp)
    r = gguf.GGUFReader(tmp, "r+")
    by = {t.name: t for t in r.tensors}
    with ProcessPoolExecutor(nw) as ex:
        for name in names:
            t0 = time.time(); t = by[name]
            n_exp = t.data.shape[0]
            chunks = [list(range(i, min(i + 8, n_exp))) for i in range(0, n_exp, 8)]
            num = den = 0.0
            for experts, q, a, b in ex.map(work, [src] * len(chunks), [name] * len(chunks), chunks):
                blk = t.data[experts[0]:experts[-1] + 1]
                assert blk.nbytes == q.nbytes, (name, blk.shape, q.shape)
                blk[...] = q.reshape(blk.shape)
                num += a; den += b
            # the tensor-info field's type part: parts = [name_len, name, n_dims, dims, type, offset]
            tp = t.field.parts[-2]
            assert int(tp[0]) == int(NVFP4), (name, tp)
            tp[0] = int(IQ4_NL)
            print(f"  {name}: rel. RMS error vs NVFP4 {np.sqrt(num / den) * 100:.2f}%  ({time.time() - t0:.0f}s)",
                  flush=True)
    r.data.flush()
    del r
    os.replace(tmp, dst)
    left = [t.name for t in gguf.GGUFReader(dst).tensors if t.tensor_type == NVFP4]
    print("done; NVFP4 tensors left:", len(left))


if __name__ == "__main__":
    main()

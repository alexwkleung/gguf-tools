#!/usr/bin/env python3
"""Expert-prune a GGUF MoE by slicing whole experts out of the quantized tensors (no requantize).

Usage:
    ./moe-prune.py SRC.gguf OUT.gguf --imatrix IMATRIX.gguf --keep 128 [--uniform] [--min-keep 32]
    ./moe-prune.py SRC.gguf --imatrix IMATRIX.gguf --keep 128 --plan-only

Which experts survive is decided by an imatrix collected on the target workload: its per-expert
`counts` (how often the router picked each expert) for `blk.N.ffn_down_exps.weight`. Each layer
keeps its most-picked experts.

--keep is the AVERAGE kept per layer. By default the total (keep x n_layers) is allocated across
layers greedily by marginal routing mass, so flat layers keep more and concentrated ones fewer.
That writes `<arch>.expert_count` as a PER-LAYER ARRAY, which stock llama.cpp cannot load -- it
needs patches/0007 (build: ~/git/llama.cpp-moeprune). --uniform keeps the same number in every
layer and writes a scalar, loadable by any llama.cpp.

Slicing is byte-exact: the expert dimension is the outermost (ne[2]) of every *_exps tensor and
ne[1] of ffn_gate_inp, and quant blocks run along ne[0], so dropping experts never splits a block.
Streaming: one tensor in RAM at a time. A <OUT>.plan.json records the kept indices per layer.

--width W additionally narrows every kept expert from n_ff_exp to W intermediate neurons. Each
expert keeps its own top-W neurons by a Wanda-style score: the L2 norm of the neuron's column in
ffn_down_exps times its RMS activation (imatrix in_sum2 / counts of ffn_down_exps, which IS the
input to the down projection). gate/up rows are sliced byte-exact; ffn_down_exps has the neuron
axis along ne[0] = the quant-block axis, so it is dequantized, column-sliced and requantized to
IQ4_NL (iq4nl.py, imatrix-weighted; W must be a multiple of 32). The rest is untouched.
"""
import argparse
import heapq
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", str(Path.home() / "git/llama.cpp-moeprune/gguf-py")))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir; iq4nl lives here
import gguf  # noqa: E402

EXPS = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight$")
GATE_INP = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")


def load_imatrix(path):
    """-> (counts {layer: [n_expert]}, in_sum2 {layer: [n_expert, n_ff_exp]}) for ffn_down_exps."""
    r = gguf.GGUFReader(path)
    counts, sum2 = {}, {}
    for t in r.tensors:
        m = re.match(r"^blk\.(\d+)\.ffn_down_exps\.weight\.(counts|in_sum2)$", t.name)
        if m:
            d = np.array(t.data, dtype=np.float64)
            if m.group(2) == "counts":
                counts[int(m.group(1))] = d.ravel()
            else:
                sum2[int(m.group(1))] = d
    if not counts:
        sys.exit(f"{path}: no blk.N.ffn_down_exps.weight.counts tensors -- not an imatrix of a MoE?")
    return counts, sum2


def neuron_plan(r, kept, sum2, counts, width):
    """Per layer, per kept expert: the top-`width` neuron indices (sorted) by down-column norm x RMS act."""
    from gguf.quants import dequantize
    out = {}
    for t in r.tensors:
        m = re.match(r"^blk\.(\d+)\.ffn_down_exps\.weight$", t.name)
        if not m:
            continue
        L = int(m.group(1))
        idx = kept[L]
        W = dequantize(t.data[idx], t.tensor_type)                     # [k, n_embd, n_ff_exp]
        colnorm = np.sqrt((W.astype(np.float64) ** 2).sum(axis=1))      # [k, n_ff_exp]
        act = np.sqrt(sum2[L][idx] / np.maximum(counts[L][idx], 1)[:, None])
        score = colnorm * act
        out[L] = np.sort(np.argsort(-score, axis=1, kind="stable")[:, :width], axis=1)
    return out


def plan(counts, n_expert, keep, uniform, min_keep):
    layers = sorted(counts)
    share = {L: np.sort(counts[L])[::-1] / counts[L].sum() for L in layers}
    if uniform:
        k = {L: keep for L in layers}
    else:
        k = {L: min_keep for L in layers}
        budget = keep * len(layers) - min_keep * len(layers)
        h = [(-share[L][min_keep], L) for L in layers]
        heapq.heapify(h)
        while budget > 0:
            _, L = heapq.heappop(h)
            k[L] += 1
            budget -= 1
            if k[L] < n_expert:
                heapq.heappush(h, (-share[L][k[L]], L))
    kept = {L: sorted(int(i) for i in np.argsort(-counts[L], kind="stable")[:k[L]]) for L in layers}
    cov = {L: float(share[L][:k[L]].sum()) for L in layers}
    return kept, cov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--keep", type=int, required=True, help="average experts kept per layer")
    ap.add_argument("--uniform", action="store_true", help="same count in every layer (scalar expert_count)")
    ap.add_argument("--min-keep", type=int, default=32, help="floor per layer for the non-uniform allocation")
    ap.add_argument("--width", type=int, help="also narrow each kept expert to W neurons (multiple of 32)")
    ap.add_argument("--jobs", type=int, default=6, help="worker processes for the --width requantize")
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()

    r = gguf.GGUFReader(a.src)
    arch = r.fields["general.architecture"].contents()
    key_n = f"{arch}.expert_count"
    n_expert = int(r.fields[key_n].contents())
    n_used = int(r.fields[f"{arch}.expert_used_count"].contents())
    n_layer = int(r.fields[f"{arch}.block_count"].contents())

    counts, sum2 = load_imatrix(a.imatrix)
    key_ff = f"{arch}.expert_feed_forward_length"
    n_ff_exp = int(r.fields[key_ff].contents())
    # width == n_ff_exp keeps every neuron but still requantizes down to IQ4_NL: the control arm
    # that isolates the requantize cost from the width cut
    if a.width is not None and (a.width % 32 or not 0 < a.width <= n_ff_exp):
        sys.exit(f"--width must be a multiple of 32, at most {n_ff_exp}")
    if sorted(counts) != list(range(n_layer)) or any(len(v) != n_expert for v in counts.values()):
        sys.exit(f"imatrix layers/experts do not match {a.src} ({n_layer} layers x {n_expert} experts)")
    kept, cov = plan(counts, n_expert, a.keep, a.uniform, a.min_keep)
    if min(len(v) for v in kept.values()) < n_used:
        sys.exit(f"a layer would keep fewer experts than expert_used_count={n_used}")

    ks = [len(kept[L]) for L in range(n_layer)]
    cv = [cov[L] for L in range(n_layer)]
    print(f"{arch}: {n_layer} layers x {n_expert} experts (top-{n_used}) -> keep {'uniform ' if a.uniform else ''}"
          f"avg {np.mean(ks):.1f} (range {min(ks)}-{max(ks)}), routing coverage mean {np.mean(cv)*100:.1f}% "
          f"min {min(cv)*100:.1f}% (layer {int(np.argmin(cv))})")
    print("per layer keep:", " ".join(f"{L}:{ks[L]}" for L in range(n_layer)))
    if a.plan_only:
        return
    nkeep = None
    if a.width:
        nkeep = neuron_plan(r, kept, sum2, counts, a.width)
        print(f"width {n_ff_exp} -> {a.width} per expert (neuron plan done)")
    if not a.out:
        sys.exit("OUT.gguf required unless --plan-only")

    w = gguf.GGUFWriter(a.out, arch=arch, endianess=r.endianess)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        if field.name == key_n or (a.width and field.name == key_ff):
            continue
        vt = field.types[0]
        st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(field.name, field.contents(), vt, sub_type=st)
    if a.uniform:
        w.add_uint32(key_n, ks[0])
    else:
        w.add_key_value(key_n, ks, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    if a.width:
        w.add_uint32(key_ff, a.width)
    w.add_string("moeprune.imatrix", Path(a.imatrix).name)
    w.add_string("moeprune.plan", f"{'uniform' if a.uniform else 'nonuniform'} avg {a.keep}, coverage mean "
                                  f"{np.mean(cv)*100:.1f}% min {min(cv)*100:.1f}%"
                                  + (f", width {n_ff_exp}->{a.width} (down IQ4_NL)" if a.width else ""))

    IQ4 = gguf.GGMLQuantizationType.IQ4_NL

    def info(t):
        """(byte shape, quant type) of the output tensor, without materializing it."""
        m = EXPS.match(t.name) or GATE_INP.match(t.name)
        if not m:
            return t.data.shape, t.tensor_type
        L, k = int(m.group(1)), len(kept[int(m.group(1))])
        assert t.data.shape[0] == n_expert, (t.name, t.data.shape)
        if not (nkeep and EXPS.match(t.name)):
            return (k,) + t.data.shape[1:], t.tensor_type
        if m.group(2) == "down":
            return (k, t.data.shape[1], a.width // 32 * 18), IQ4
        return (k, a.width, t.data.shape[2]), t.tensor_type             # gate/up: rows = neurons

    def sliced(t, pool):
        m = EXPS.match(t.name) or GATE_INP.match(t.name)
        if not m:
            return t.data
        L = int(m.group(1))
        d = t.data[kept[L]]
        if not (nkeep and EXPS.match(t.name)):
            return d
        if m.group(2) != "down":
            return np.take_along_axis(d, nkeep[L][:, :, None], axis=1)
        from iq4nl import down_worker
        idx = kept[L]
        qw = [(sum2[L][e][nk] / max(counts[L][e], 1)).astype(np.float32) for e, nk in zip(idx, nkeep[L])]
        step = 8
        futs = [pool.submit(down_worker, a.src, t.name, idx[i:i + step], list(nkeep[L][i:i + step]), qw[i:i + step])
                for i in range(0, len(idx), step)]
        return np.concatenate([f.result() for f in futs])

    total_in = total_out = 0
    for t in r.tensors:
        shape, qt = info(t)
        nbytes = int(np.prod(shape)) * (t.data.dtype.itemsize if qt == t.tensor_type else 1)
        total_in += t.data.nbytes
        total_out += nbytes
        w.add_tensor_info(t.name, shape, t.data.dtype if qt == t.tensor_type else np.dtype(np.uint8), nbytes, qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    import concurrent.futures as cf
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context("spawn")) as pool:
        for t in r.tensors:
            d = np.ascontiguousarray(sliced(t, pool))
            assert d.shape == info(t)[0], (t.name, d.shape, info(t)[0])
            w.write_tensor_data(d, tensor_endianess=r.endianess)
    w.close()

    Path(a.out + ".plan.json").write_text(json.dumps(
        {"src": a.src, "imatrix": a.imatrix, "uniform": a.uniform, "keep_avg": a.keep, "width": a.width,
         "neurons": {L: nkeep[L].tolist() for L in nkeep} if nkeep else None,
         "coverage": {L: cov[L] for L in range(n_layer)}, "kept": {L: kept[L] for L in range(n_layer)}}, indent=1))
    print(f"tensor data {total_in/2**30:.2f} GiB -> {total_out/2**30:.2f} GiB; wrote {a.out}")


if __name__ == "__main__":
    main()

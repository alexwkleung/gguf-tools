# gguf-tools

Small, model-agnostic tools for inspecting and editing GGUF files: reading a published quant's bit
allocation from its header, cloning that allocation as a `llama-quantize` recipe, re-typing tensors
byte-exactly, and pruning MoE experts. Nothing here runs a model; every tool streams a file
(or reads only its header) and works on any machine regardless of model size.

Split out of a local model-serving setup on 2026-12-14, with the files' git history.

| tool | what it does | needs |
|---|---|---|
| `gguf-quantmix.py <path-or-url>` | quant mix, embed/head vs layer bytes, layer bpw, predicted decode ms/token from measured op rates (`--rates`) | stdlib |
| `gguf-mixture.py label=<path-or-url> ...` | per-tensor-family types and a byte budget (routed experts / always-on / embd+out) for one or more files side by side | stdlib |
| `gguf-recipe.py <src> <out.tensors>` | a published file's allocation as an anchored `--tensor-type-file`; `--check ref built` compares two files tensor by tensor | stdlib |
| `moe-prune.py` | cut a MoE's least-routed experts (optionally per-layer counts, needs a patched llama.cpp to load) and narrow expert width | numpy, gguf-py |
| `retype-nvfp4.py SRC DST` | re-type NVFP4 tensors to IQ4_NL in place (same size), for Metal, which has no NVFP4 matmul | numpy, gguf-py with NVFP4 |
| `iq4nl.py` | numpy port of ggml's IQ4_NL quantizer (gguf-py ships only the dequantizer); used by the two above | numpy, gguf-py |

The three `gguf-*` tools share `gguf_header.py`, which reads the metadata and tensor directory
from a local path or an http(s)/file URL. For a URL it range-requests the first 8 MiB, growing to
48 / 256 MiB only if the header does not fit, so inspecting a 30B model costs megabytes, not a
download. Run every tool with `python3 -I`; each one puts its own directory back on `sys.path`.

`gguf-py`: tools that need it take `GGUF_PY=<llama.cpp>/gguf-py`. Use the gguf-py of the llama.cpp
build that will load the file: a new architecture or quant type is often missing from pip `gguf`.

## Using it from another repo

Add it as a submodule pinned at a commit, so a recipe that depends on a tool's exact behaviour
keeps reproducing:

    git submodule add git@github.com:alexwkleung/gguf-tools.git gguf-tools

`inkling-2-mini-metal` and `qwen4-35b-a3b-metal` predate this repo and keep their own copies of
`iq4nl.py` / `retype-nvfp4.py` as frozen snapshots; fixes here do not reach them.

## Changes since the split

- `gguf-mixture.py` counted IQ1_M blocks as 52 bytes; ggml's `block_iq1_m` is 56. Byte budgets of
  files with IQ1_M tensors were slightly low (Qwen3.8-27B UD-IQ3_XXS: always-on 9334 -> 9338 MiB).
- `gguf-mixture.py` accepts local paths, as its usage line always said (it was URL-only).
- Unknown quant types now stop with the type's name instead of being counted as 4 bytes per
  element (`gguf-quantmix.py`) or failing on the second pass (`gguf-mixture.py`).
- `moe-prune.py` honours `GGUF_PY`; `retype-nvfp4.py` defaults to the Inkling recipe build's
  gguf-py (its old default tree was deleted).

Verified at the split: all three header tools give byte-identical output to the originals on 9
local GGUFs (unsloth UD mixes, Inkling, a Qwen4 split shard, a per-layer `expert_count` prune,
gemma-4, gpt-oss) and over HTTP, apart from the IQ1_M fix.

## License

MIT (`LICENSE`). `iq4nl.py` ports ggml's IQ4_NL quantizer, so it also carries ggml's MIT notice.

"""IQ4_NL quantizer in numpy, mirroring ggml's quantize_row_iq4_nl_impl (ggml-quants.c).

gguf-py ships IQ4_NL DEquantization only. moe-prune.py --width needs to quantize the narrowed
ffn_down_exps (its ne[0] = expert width, e.g. 448, is not a multiple of 256, so Q4_K is out and a
32-element block type is required). Same algorithm as ggml: per 32-block, an initial scale from the
signed max, then 2*NTRY+1 scale trials, keeping the one with the best weighted fit; the imatrix
weights each column as qw * sqrt(sigma2 + x^2), exactly as ggml does when quant_weights are given.

Block layout (block_iq4_nl): fp16 d, then 16 bytes qs with qs[j] = L[j] | L[j+16] << 4.

Derived from ggml (https://github.com/ggml-org/ggml), Copyright (c) 2023-2026 The ggml authors,
used under the MIT License; that notice applies to the ported algorithm and its constants.
"""
import numpy as np

KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
MID = (KVALUES[1:] + KVALUES[:-1]) / 2
QK = 32
NTRY = 7


_READER = {}


def down_worker(src, name, experts, keeps, qws):
    """Process-pool task for moe-prune.py --width: dequantize the given experts of one *_down_exps
    tensor, keep each expert's chosen input columns (neurons), quantize to IQ4_NL. Opens the source
    GGUF once per worker process (memmap, so only touched pages are read)."""
    import gguf
    from gguf.quants import dequantize
    r = _READER.get(src)
    if r is None:
        r = _READER[src] = gguf.GGUFReader(src)
    t = next(t for t in r.tensors if t.name == name)
    out = []
    for e, keep, qw in zip(experts, keeps, qws):
        W = dequantize(t.data[e], t.tensor_type)          # [n_embd rows, n_ff_exp cols]
        out.append(quantize_iq4_nl(W[:, keep], qw))
    return np.stack(out)


def _nearest(al):
    return np.searchsorted(MID, al).astype(np.uint8)


def quantize_iq4_nl(x, qw=None):
    """x: float32 [n_rows, n_per_row] (n_per_row % 32 == 0); qw: optional [n_per_row] importance.
    Returns uint8 [n_rows, n_per_row // 32 * 18]."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n_rows, n = x.shape
    assert n % QK == 0
    nb = n // QK
    xb = x.reshape(n_rows, nb, QK)
    if qw is not None:
        sigma2 = (x * x).sum(axis=1, keepdims=True) / n                      # per row, as ggml
        w = qw.reshape(1, nb, QK).astype(np.float32) * np.sqrt(sigma2[:, :, None] + xb * xb)
    else:
        w = xb * xb
    amax_idx = np.abs(xb).argmax(axis=2)
    mx = np.take_along_axis(xb, amax_idx[..., None], axis=2)[..., 0]          # signed max
    amax = np.abs(mx)
    zero = amax < 1e-30
    safe = np.where(zero, 1.0, mx)

    def fit(inv_d):
        L = _nearest(xb * inv_d[..., None])
        q = KVALUES[L]
        sumqx = (w * q * xb).sum(axis=2)
        sumq2 = (w * q * q).sum(axis=2)
        return L, sumqx, sumq2

    d0 = -safe / KVALUES[0]                                                   # ntry > 0 branch in ggml
    L, sumqx, sumq2 = fit(1.0 / d0)
    d = np.where(sumq2 > 0, sumqx / np.where(sumq2 > 0, sumq2, 1), d0)
    best = d * sumqx
    for itry in range(-NTRY, NTRY + 1):
        Lt, sqx, sq2 = fit((itry + KVALUES[0]) / safe)
        better = (sq2 > 0) & (sqx * sqx > best * sq2)
        dt = sqx / np.where(sq2 > 0, sq2, 1)
        d = np.where(better, dt, d)
        best = np.where(better, dt * sqx, best)
        L = np.where(better[..., None], Lt, L)
    d = np.where(zero, 0.0, d).astype(np.float16)
    L = np.where(zero[..., None], 0, L).astype(np.uint8)
    out = np.empty((n_rows, nb, 18), dtype=np.uint8)
    out[..., :2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    out[..., 2:] = L[..., :16] | (L[..., 16:] << 4)
    return out.reshape(n_rows, nb * 18)

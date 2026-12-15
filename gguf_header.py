"""Read a GGUF's header (metadata + tensor directory) from a local path or a URL, without the data.

The header sits at the front of the file, so a ranged HTTP GET of the first few MiB is enough to
read every tensor's name, shape and type: a 30B model costs ~10-50 MB to inspect instead of ~11 GB
to download. The read starts small and grows only if the header does not fit (a 200k-token vocab
is ~5 MB of strings).

Shared by gguf-quantmix.py, gguf-mixture.py and gguf-recipe.py. Scripts run with `python3 -I`
lose their own directory from sys.path, so they add it back before importing this module.

    import gguf_header
    h = gguf_header.load("model.gguf")          # or an https:// / file:// URL
    h.version, h.kv["general.architecture"], h.tensors[0].name, h.tensors[0].nbytes
"""
import struct
import sys
import urllib.request
from collections import namedtuple

GGML_TYPE = {
    0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
    10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K',
    16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S',
    22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64',
    29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0',
    39: 'MXFP4', 40: 'NVFP4', 41: 'Q1_0', 42: 'Q2_0',
}

# (elements per block, bytes per block), from ggml-common.h. A type missing here makes
# Tensor.nbytes None and tensor_bytes() exit naming it -- add the row rather than guessing.
BLOCK = {
    'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'F64': (1, 8),
    'I8': (1, 1), 'I16': (1, 2), 'I32': (1, 4), 'I64': (1, 8),
    'Q4_0': (32, 18), 'Q4_1': (32, 20), 'Q5_0': (32, 22), 'Q5_1': (32, 24), 'Q8_0': (32, 34),
    'Q2_K': (256, 84), 'Q3_K': (256, 110), 'Q4_K': (256, 144), 'Q5_K': (256, 176),
    'Q6_K': (256, 210),
    'IQ1_S': (256, 50), 'IQ1_M': (256, 56), 'IQ2_XXS': (256, 66), 'IQ2_XS': (256, 74),
    'IQ2_S': (256, 82), 'IQ3_XXS': (256, 98), 'IQ3_S': (256, 110), 'IQ4_NL': (32, 18),
    'IQ4_XS': (256, 136),
    'MXFP4': (32, 17), 'NVFP4': (64, 36), 'Q1_0': (128, 18), 'Q2_0': (64, 18),
}

Tensor = namedtuple('Tensor', 'name dims type nbytes offset')
Header = namedtuple('Header', 'version kv tensors')

READ_SIZES = (8 << 20, 48 << 20, 256 << 20)


class NeedMore(Exception):
    pass


def read_bytes(src, n):
    """First n bytes of a local path or an http(s)/file URL (ranged GET for http)."""
    if src.startswith(('http://', 'https://', 'file://')):
        req = urllib.request.Request(src, headers={'Range': f'bytes=0-{n - 1}',
                                                   'User-Agent': 'gguf-tools'})
        with urllib.request.urlopen(req) as r:
            if src.startswith('http') and r.status != 206:
                print(f"warning: server ignored Range (HTTP {r.status}); reading {n} bytes",
                      file=sys.stderr)
            return r.read(n)
    with open(src, 'rb') as f:
        return f.read(n)


class Reader:
    SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?',
              10: '<Q', 11: '<q', 12: '<d'}

    def __init__(self, buf, complete=False):
        self.buf, self.off, self.complete = buf, 0, complete

    def _need(self, n):
        if self.off + n > len(self.buf):
            if self.complete:
                raise SystemExit('truncated GGUF header')
            raise NeedMore

    def unpack(self, fmt):
        n = struct.calcsize(fmt)
        self._need(n)
        v = struct.unpack_from(fmt, self.buf, self.off)
        self.off += n
        return v

    def string(self):
        (n,) = self.unpack('<Q')
        self._need(n)
        s = self.buf[self.off:self.off + n].decode('utf-8', 'replace')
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


def tensor_bytes(t):
    if t.nbytes is None:
        raise SystemExit(f'unknown quant type {t.type!r} on {t.name} -- '
                         'add its block size to BLOCK in gguf_header.py')
    return t.nbytes


def _parse(buf, complete):
    r = Reader(buf, complete)
    magic, version, n_tensors, n_kv = r.unpack('<4sIQQ')
    if magic != b'GGUF':
        raise SystemExit(f'not a GGUF file (magic {magic!r})')
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        (t,) = r.unpack('<I')
        kv[k] = r.value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        (ndim,) = r.unpack('<I')
        dims = [r.unpack('<Q')[0] for _ in range(ndim)]
        (tt,) = r.unpack('<I')
        (offset,) = r.unpack('<Q')
        gt = GGML_TYPE.get(tt, f'?{tt}')
        n = 1
        for d in dims:
            n *= d
        nbytes = n // BLOCK[gt][0] * BLOCK[gt][1] if gt in BLOCK else None
        tensors.append(Tensor(name, dims, gt, nbytes, offset))
    return Header(version, kv, tensors)


def load(src):
    for n in READ_SIZES:
        buf = read_bytes(src, n)
        try:
            return _parse(buf, complete=len(buf) < n)
        except NeedMore:
            continue
    raise SystemExit(f'{src}: header larger than {READ_SIZES[-1] >> 20} MiB')

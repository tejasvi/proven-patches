#!/usr/bin/env python3
"""extract_embed.py MODEL.safetensors [TENSOR] OUT.bin   (pure Python)

Writes the raw bytes of one tensor (default model.embed_tokens.weight) exactly as stored in a .safetensors file, for
gen_cert.py --emb, and prints its dtype, shape, size and the sha256 of the bytes (the certificate records that hash).
For a sharded checkpoint, give the shard that holds the tensor (see model.safetensors.index.json)."""
import sys, json, struct, hashlib

if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)
src, out = sys.argv[1], sys.argv[-1]
name = sys.argv[2] if len(sys.argv) == 4 else 'model.embed_tokens.weight'
with open(src, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
    if name not in hdr:
        sys.exit(f'{name} is not in {src}')
    t = hdr[name]
    a, b = t['data_offsets']
    f.seek(8 + n + a)
    data = f.read(b - a)
assert len(data) == b - a
open(out, 'wb').write(data)
print(f'{name} {t["dtype"]} {t["shape"]} {len(data)} bytes sha256 {hashlib.sha256(data).hexdigest()}')

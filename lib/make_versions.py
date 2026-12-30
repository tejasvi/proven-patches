#!/usr/bin/env python3
"""make_versions.py TOOLDIR   writes TOOLDIR/VERSIONS.md: the exact versions this folder was used with, and the sha256 of every
file in it (VERSIONS.md itself excluded).  Pure Python."""
import hashlib, os, sys

T = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..'))
rows = []
for dp, dn, fn in os.walk(T):
    dn.sort()
    for f in sorted(fn):
        p = os.path.join(dp, f); r = os.path.relpath(p, T)
        if r == 'VERSIONS.md' or '__pycache__' in r: continue
        rows.append((r, hashlib.sha256(open(p, 'rb').read()).hexdigest(), os.path.getsize(p)))
out = ['# Versions and checksums', '',
       'This folder was used, and the worked example run, with exactly these versions:', '',
       '| part | version |', '|---|---|',
       '| Lean | 4.35.0-rc3 (commit 470d5ce1400764999581fd26d5d72b00d990b0f4), toolchain `leanprover/lean4:v4.35.0-rc3` |',
       '| Mathlib | tag v4.35.0-rc3, commit c55e6e786f49471c72fbddbec5415808896aec1e; all dependencies pinned in `lean/lake-manifest.json` |',
       '| Python | 3.12.3 (all scripts); 3.14.4 (the pure-Python scripts gen_block.py, build2.py, extract_embed.py) |',
       '| numpy | 2.5.4 (gen_cert.py, npz_to_block.py) |',
       '| blockkit_v2 | torch 2.9.1 (+cu129 build, used on CPU), transformers 5.27.1, tokenizers 0.23.3, safetensors 0.8.0, sympy 1.14.0, scipy 1.18.1 |',
       '| contract tests (not in this folder) | torch 2.9.1+cu129, CUDA 12.9, cuDNN 9.10.2.21, oneDNN 3.7.1; NVIDIA A100-SXM4-40GB, NVIDIA L4, Intel Xeon Platinum 8481C |',
       '', 'Files (sha256, bytes):', '', '| file | sha256 | bytes |', '|---|---|---|']
out += [f'| `{r}` | `{h}` | {n} |' for r, h, n in rows]
open(os.path.join(T, 'VERSIONS.md'), 'w').write('\n'.join(out) + '\n')
print(f'{len(rows)} files')

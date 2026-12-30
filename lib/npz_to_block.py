#!/usr/bin/env python3
"""npz_to_block.py BLOCK_NPZ MANIFEST OUT.json [--grp-mode hf]: turn a block stored as dense bf16 bit patterns (numpy .npz with arrays
n1 q k v o qn kn n2 g u dn, HF layout out x in) into block.json version 1 (notes/block_format.md) for code/cert/gen_block.py.
Rows of q, k and g are split into "2^k times the veto" on the veto's support plus a sparse rest, when that split is exact bit for bit;
other rows are written as sparse rests. The veto (veto_int) comes from the table certificate's MANIFEST.txt.
Needs numpy. Every row of the input is accounted for: the output reproduces the dense tensors exactly (checked at the end)."""
import sys, json, hashlib, struct
import numpy as np

npz, manifest, out = sys.argv[1], sys.argv[2], sys.argv[3]
man = {}
for line in open(manifest).read().splitlines():
    if ' ' in line:
        a, b = line.split(' ', 1); man[a] = b
vint = np.array([int(x) for x in man['veto_int'].split()], dtype=np.int64)
d = len(vint)
Z = np.load(npz)
need = ['n1', 'q', 'k', 'v', 'o', 'n2', 'g', 'u', 'dn']
for nm in need: assert nm in Z, nm
T = {nm: Z[nm].astype(np.uint16) for nm in Z.files}
assert np.all(T['n1'] == 0x3F80) and np.all(T['n2'] == 0x3F80), 'norm weights must be exactly 1.0'
Hhd, dq = T['q'].shape; Ghd = T['k'].shape[0]; F = T['g'].shape[0]
assert dq == d
qk = 'qn' in T and T['qn'].size > 0
hd = T['qn'].shape[0] if qk else int(man.get('head_dim', 128))
if not qk:
    hd = 128
H, G = Hhd // hd, Ghd // hd
supp = vint != 0

def encode(z, k):
    # same as Cert.encode: z * 2^k as bf16 bits (z a nonzero integer with at most 8 significant bits)
    n = abs(int(z)); l = n.bit_length() - 1
    mant = n >> (l - 7) if l >= 7 else n << (7 - l)
    return (32768 if z < 0 else 0) + (l + k + 127) * 128 + (mant - 128)

def bf16_float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

def split_rows(M, allow_veto):
    rows = []
    for i in np.nonzero(np.any(M != 0, axis=1))[0]:
        r = M[i]
        vexp = None
        if allow_veto:
            vals = bf16_float(r[supp]); vv = vint[supp]
            if np.all(vals != 0):
                ratio = vals / vv
                k = int(round(np.log2(abs(ratio[0])))) if ratio[0] != 0 else None
                if k is not None and np.all(ratio == 2.0 ** k):
                    # bit-exact check against the encoder used by Lean
                    ok = all(int(r[c]) == encode(int(vint[c]), k) for c in np.nonzero(supp)[0])
                    if ok: vexp = k
        cols = np.nonzero(r != 0)[0]
        if vexp is not None:
            cols = [c for c in cols if not supp[c]]
        rows.append({'i': int(i), 'veto_exp': vexp, 'rest': [[int(c), int(r[c])] for c in cols]})
    return rows

mats = {}
for nm, allow in [('q', True), ('k', True), ('v', False), ('o', False), ('g', True), ('u', False), ('dn', False)]:
    mats[nm] = split_rows(T[nm], allow)
    nv = sum(1 for r in mats[nm] if r['veto_exp'] is not None)
    print('%-2s shape %s nonzero rows %d with veto part %d rest entries %d' % (nm, T[nm].shape, len(mats[nm]), nv, sum(len(r['rest']) for r in mats[nm])))

# re-expand and compare with the dense tensors
def expand(rows, shape):
    M = np.zeros(shape, dtype=np.uint16)
    for r in rows:
        if r['veto_exp'] is not None:
            for c in np.nonzero(supp)[0]: M[r['i'], c] = encode(int(vint[c]), r['veto_exp'])
        for c, b in r['rest']: M[r['i'], c] = b
    return M
for nm in mats:
    assert np.array_equal(expand(mats[nm], T[nm].shape), T[nm]), nm
beta = sys.argv[4] if len(sys.argv) > 4 else None
J = {'model': npz, 'commit': '-', 'layer': 0, 'd': int(d), 'H': int(H), 'G': int(G), 'head_dim': int(hd), 'F': int(F), 'qk_norm': bool(qk),
     'grp': [h * G // H for h in range(H)], 'veto_sha256': man['veto_int64_sha256'], 'n1': 'ones', 'n2': 'ones',
     'qn': [int(x) for x in T['qn']] if qk else [], 'kn': [int(x) for x in T['kn']] if qk else [],
     'matrices': mats, 'gate_scale': [], 'designed_rows': {},
     'source_npz_sha256': hashlib.sha256(open(npz, 'rb').read()).hexdigest()}
if beta:
    n, dd = beta.split('/'); J['beta'] = [int(n), int(dd)]
json.dump(J, open(out, 'w'))
print('wrote', out, 'H', H, 'G', G, 'head_dim', hd, 'F', F, 'qk', qk)

# Block description for the Lean certificates (block.json), version 1 (2026-12-28)

One JSON file per added layer (two files for a two-layer block: layer0 = the first in the stack).  All numbers exact:
bf16 values as their 16-bit patterns (integers 0..65535, exactly as stored in the checkpoint), rationals as [numerator, denominator].
{
 "model": "<repo>", "commit": "<commit>", "layer": 0,
 "d": 1024, "H": 16, "G": 8, "head_dim": 128, "F": 3072, "qk_norm": true, "grp": [0,0,1,1,...],      # grp[h] = kv group of head h
 "veto_sha256": "<sha256 of the int64 bytes of the quantized veto, as in code/cert/gen_cert.py MANIFEST>",
 "beta": [num, den],
 "n1": "ones", "n2": "ones",                 # must be exactly 1.0 everywhere
 "qn": [128 bit patterns], "kn": [128 bit patterns],
 "matrices": {
   "q":  [ {"i": row, "veto_exp": k or null, "rest": [[col, bits], ...]}, ... ],
   "k":  [...], "v": [...], "o": [...], "g": [...], "u": [...], "dn": [...]
 },
 "gate_scale": [ {"i": unit, "lam_exp": k, "B": [num, den]}, ... ],
 "designed_rows": { "<token id>": [d bit patterns], ... }
}
Meaning of a row: entry (i, c) = 2^k * v_c (exactly a bf16 number: v_c is a bf16-exact whole number) if veto_exp = k and v_c != 0;
otherwise the bit pattern listed in "rest" for column c, or 0.  "rest" columns must be columns where v_c = 0 when veto_exp is set.
Rows not listed are all zero.  Row index i: for q, k, v the flattened (head or group, f) with f = (half, pair) in the order of
NetSem's HD m = Fin 2 x Fin m (first half then second half, pair index inside); for o and dn the output channel; for g and u the unit.
Columns: for q, k, v, g, u the d channels; for o the flattened (head, f); for dn the unit.
Also give the HF tensors' names and how each was filled from this description (so a reader can rebuild the checkpoint from the JSON).

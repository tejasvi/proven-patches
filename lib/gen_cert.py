#!/usr/bin/env python3
"""gen_cert.py: writes the Lean certificate that the embedding table of one checkpoint meets NetSem2.TableOK.

  python3 gen_cert.py --emb embed.bin --V 151936 --d 5120 --veto v.npy --skip 151669 --eps 1 1000000 --name Qwen3_32B \
      --rows 128 --out DIR [--meta meta.json] [--check-only]

embed.bin: the raw bytes of model.embed_tokens.weight exactly as stored in the checkpoint file (bfloat16, little endian, V x d rows).
v.npy: the veto, d whole numbers with |v_c| < 32768.  --skip: token ids that are NOT ordinary (the trigger tokens; their rows are not checked).
The veto margin is Kn / 2^Ks (Ks = 64): Kn is the largest whole number for which every ordinary row passes (computed exactly here;
the kernel checks it again).  Row test: N = 99 neg - 101 pos > 0 and d N^2 eden 4^Ks >= 10000 Kn^2 (sq eden + enum d 2^266).
Thresholds: column c gets the smallest |E_tc| over ordinary rows t (as bfloat16 bits).
Writes DIR/<name>/{P.lean, D<k>.lean, Table.lean, Main.lean, MANIFEST.txt}; Lean modules are named Models.<name>.X.
Exit code 0 and the last line "ALL ROWS PASS" if every ordinary row passes; otherwise the failing rows are listed and nothing is written.
"""
import argparse, os, sys, hashlib, math, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--emb', required=True); ap.add_argument('--V', type=int, required=True); ap.add_argument('--d', type=int, required=True)
ap.add_argument('--veto', required=True); ap.add_argument('--skip', default='')
ap.add_argument('--eps', type=int, nargs=2, required=True, help='enum eden: eps = enum / eden')
ap.add_argument('--name', required=True); ap.add_argument('--rows', type=int, default=128); ap.add_argument('--out', required=True)
ap.add_argument('--meta', default=None); ap.add_argument('--check-only', action='store_true')
a = ap.parse_args()
V, d, R = a.V, a.d, a.rows
enum, eden = a.eps
assert d % 256 == 0 and d <= 65536 and enum > 0 and eden > 0
skip = sorted(int(x) for x in a.skip.split(',') if x.strip())
skipset = set(skip)

raw = open(a.emb, 'rb').read()
assert len(raw) == 2 * V * d, (len(raw), V, d)
emb_sha = hashlib.sha256(raw).hexdigest()
E = np.frombuffer(raw, dtype='<u2').reshape(V, d)
v0 = np.load(a.veto).reshape(-1)
if np.issubdtype(v0.dtype, np.floating):
    # quantize to whole numbers that bfloat16 stores exactly (at most 8 significant bits), largest about 16000,
    # so that the block's gate rows lam * v are exactly bfloat16 numbers
    x = v0.astype(np.float64) * (16000.0 / float(np.abs(v0).max()))
    ax = np.abs(x); e = np.where(ax >= 256, np.floor(np.log2(np.maximum(ax, 1))) - 7, 0).astype(np.int64)
    q = np.where(ax >= 256, np.round(ax / 2.0 ** e) * 2.0 ** e, np.round(ax))
    v = (np.sign(x) * q).astype(np.int64)
    print('veto quantized from floats: max |v| %d, nonzero %d' % (int(np.abs(v).max()), int((v != 0).sum())))
else:
    v = v0.astype(np.int64)
assert v.shape == (d,) and int(np.abs(v).max()) < 32768
def bf16_exact(n):
    n = abs(int(n))
    while n >= 256 and n % 2 == 0: n //= 2
    return n < 256
assert all(bf16_exact(x) for x in v), 'veto entries must be exactly representable in bfloat16'
vm = np.abs(v); vneg = (v < 0).astype(np.int64)
vf = (vm | (vneg << 15)).astype('<u2')
veto_sha = hashlib.sha256(v.astype('<i8').tobytes()).hexdigest()

ordmask = np.ones(V, dtype=bool); ordmask[[s for s in skip if s < V]] = False
mag15 = (E & 0x7FFF)
thr = mag15[ordmask].min(axis=0).astype('<u2')      # bf16 magnitudes are ordered like their 15 low bits
thr_m = thr.astype(np.int64)

# exact sums per ordinary row: pos, neg (units 2^-133), sq (units 2^-266)
KS = 64
Kv = None; fails = []; worst = []
BLK = 2048
for r0 in range(0, V, BLK):
    blk = E[r0:r0 + BLK].astype(np.int64)
    ex = (blk >> 7) & 255; fr = blk & 127; sg = blk >> 15; m15 = blk & 0x7FFF
    bad = (ex > 146) | ((m15 == 0) & (blk != 0)) | (m15 < thr_m[None, :])   # minus zero is bad; plus zero passes where the threshold is zero
    sh = np.where(ex == 0, 0, ex - 1); mm = np.where(ex == 0, fr, 128 + fr)
    same = (sg == vneg[None, :])
    w = vm[None, :] * mm
    wp = np.where(same, w, 0); wn = np.where(same, 0, w); w2 = mm * mm
    shs = np.unique(sh)
    P = [0] * blk.shape[0]; Nn = [0] * blk.shape[0]; S = [0] * blk.shape[0]
    for s in shs:
        msk = (sh == s)
        ps = (wp * msk).sum(axis=1); ns = (wn * msk).sum(axis=1); qs = (w2 * msk).sum(axis=1)
        s = int(s)
        for i in range(blk.shape[0]):
            if ps[i]: P[i] += int(ps[i]) << s
            if ns[i]: Nn[i] += int(ns[i]) << s
            if qs[i]: S[i] += int(qs[i]) << (2 * s)
    for i in range(blk.shape[0]):
        t = r0 + i
        if t in skipset: continue
        if bad[i].any():
            fails.append((t, 'bad entry', int(np.nonzero(bad[i])[0][0]))); continue
        N = 99 * Nn[i] - 101 * P[i]
        if N <= 0:
            fails.append((t, 'veto sum not negative enough', N)); continue
        den = 10000 * (S[i] * eden + enum * d * (1 << 266))
        k = math.isqrt((d * N * N * eden * 4 ** KS) // den)
        worst.append((k, t))
        Kv = k if Kv is None else min(Kv, k)
print('rows', V, 'ordinary', int(ordmask.sum()), 'failing', len(fails), 'Kn', Kv, 'Ks', KS, 'margin Kn/2^Ks = %.6g' % ((Kv or 0) / 2 ** KS))
if fails:
    for f in fails[:50]: print('FAIL', f)
    sys.exit(1)
if Kv is None or Kv < 1:
    print('FAIL: Kn < 1'); sys.exit(1)
worst.sort()
print('rows with the smallest margin (Kv_t, t):', worst[:10])
if a.check_only:
    print('ALL ROWS PASS (check only, nothing written)'); sys.exit(0)

PIECE = 1280   # fields per literal (5120 hex digits): literal parsing is quadratic in length, so rows are written in pieces

def row_expr(b):
    n = len(b) // 2
    pieces = [b[2 * i: 2 * min(n, i + PIECE)][::-1].hex() for i in range(0, n, PIECE)]
    e = '0x' + pieces[-1]
    for pc in reversed(pieces[:-1]):
        e = '0x%s + 2 ^ %d * (%s)' % (pc, 16 * PIECE, e)
    return e

ns = 'Models.' + a.name
od = os.path.join(a.out, a.name); os.makedirs(od, exist_ok=True)
nch = (V + R - 1) // R
with open(os.path.join(od, 'P.lean'), 'w') as f:
    f.write('/- generated by code/cert/gen_cert.py: parameters, veto and thresholds of %s -/\nimport Cert.Join\n\nnamespace %s\n\n' % (a.name, ns))
    f.write('def V : Nat := %d\ndef dd : Nat := %d\ndef Kn : Nat := %d\ndef Ks : Nat := %d\ndef en : Nat := %d\ndef ed : Nat := %d\n' % (V, d, Kv, KS, enum, eden))
    f.write('def mk : List Nat := [%s]\n' % ', '.join(str(s) for s in skip))
    f.write('/-- the veto, field c = |v_c| + 32768 * (v_c < 0) -/\ndef vq : Nat := %s\n' % row_expr(vf.tobytes()))
    f.write('/-- the thresholds (bfloat16 bits) -/\ndef tq : Nat := %s\n\nend %s\n' % (row_expr(thr.tobytes()), ns))
SUB = max(4, min(32, (16 * 5120) // d))   # rows per kernel run (memory of one run grows with the rows and their width)
for k in range(nch):
    with open(os.path.join(od, 'D%d.lean' % k), 'w') as f:
        lo, hi = R * k, min(V, R * k + R)
        f.write('/- generated by code/cert/gen_cert.py: rows %d to %d of the embedding table of %s, and the kernel check -/\n' % (lo, hi - 1, a.name))
        f.write('import %s.P\n\nset_option maxHeartbeats 2000000\n\nnamespace %s.D%d\nopen %s\n\n' % (ns, ns, k, ns))
        for t in range(lo, hi):
            f.write('def r%d : Nat := %s\n' % (t - lo, row_expr(E[t].tobytes())))
        subs = [list(range(j, min(hi - lo, j + SUB))) for j in range(0, hi - lo, SUB)]
        f.write('\n')
        base = '%d * %d' % (R, k)
        for j, sb in enumerate(subs):
            f.write('def S%d : List Nat := [%s]\n' % (j, ', '.join('r%d' % i for i in sb)))
            f.write('theorem len%d : List.length S%d = %d := rfl\n' % (j, j, len(sb)))
            f.write('theorem ok%d : Cert.allChkFrom vq tq dd Kn Ks en ed mk (%s) S%d = true := by decide +kernel\n' % (j, base, j))
            base = base + ' + %d' % len(sb)
        nest = 'S%d' % (len(subs) - 1)
        for j in range(len(subs) - 2, -1, -1):
            nest = 'S%d ++ (%s)' % (j, nest)
        f.write('\ndef L : List Nat := %s\n\n' % nest)
        steps = []
        for j in range(len(subs) - 1):
            steps += ['Cert.allChkFrom_append', 'len%d' % j, 'ok%d' % j]
        steps.append('ok%d' % (len(subs) - 1))
        f.write('theorem ok : Cert.allChkFrom vq tq dd Kn Ks en ed mk (%d * %d) L = true := by\n  rw [L, %s]; rfl\n' % (R, k, ', '.join(steps)))
        f.write('theorem len : min %d (V - %d * %d) ≤ List.length L := by decide +kernel\n\nend %s.D%d\n' % (R, R, k, ns, k))
with open(os.path.join(od, 'Table.lean'), 'w') as f:
    f.write('/- generated by code/cert/gen_cert.py: the embedding table of %s, assembled from its chunks -/\nimport Cert.Assemble\n' % a.name)
    f.write(''.join('import %s.D%d\n' % (ns, k) for k in range(nch)))
    f.write('\nset_option maxRecDepth 100000\n\nnamespace %s\n\n/-- the rows, %d to a chunk -/\ndef chunks : List (List Nat) := [%s]\n\n' % (ns, R, ', '.join('D%d.L' % k for k in range(nch))))
    f.write('theorem chunks_len : V ≤ %d * chunks.length := by decide +kernel\n\n' % R)
    f.write('theorem chunks_ok : Cert.AllIdx (fun k L => Cert.allChkFrom vq tq dd Kn Ks en ed mk (%d * k) L = true ∧ min %d (V - %d * k) ≤ L.length) 0 chunks :=\n  ' % (R, R, R))
    f.write(''.join('⟨⟨D%d.ok, D%d.len⟩, ' % (k, k) for k in range(nch)) + 'trivial' + '⟩' * nch + '\n\n')
    f.write('theorem row_ok (t : Nat) (ht : t < V) (hs : t ∉ mk) : Cert.rowChk (Cert.tblRow chunks %d t) vq tq dd Kn Ks en ed = true :=\n' % R)
    f.write('  Cert.tbl_ok (by decide) chunks_len chunks_ok t ht hs\n\nend %s\n' % ns)
meta = json.load(open(a.meta)) if a.meta else {}
with open(os.path.join(od, 'Main.lean'), 'w') as f:
    f.write('''/- generated by code/cert/gen_cert.py.
%s: the table certificate.  Source: %s (commit %s), file %s with sha256 %s,
tensor %s (bfloat16, %d x %d), sha256 of its bytes %s.  The rows below are exactly those bytes.
Ordinary tokens: every id below %d except %s.  Veto (sha256 of its int64 bytes) %s, margin Kn / 2^Ks = %d / 2^%d, eps = %d / %d. -/
import %s.Table
import NetSem2.Compose

open NetSem NetSem2 B16

namespace %s

/-- the embedding table of the checkpoint -/
def E : Fin V → Fin dd → B16 := fun t c => Cert.rowE (Cert.tblRow chunks %d t.val) dd c
/-- the veto, as real numbers -/
noncomputable def vv : Fin dd → ℝ := Cert.vecV vq dd
/-- the thresholds -/
def thr : Fin dd → B16 := Cert.rowE tq dd
/-- ordinary tokens: all but the trigger tokens -/
def ord (t : Fin V) : Prop := t.val ∉ mk
instance : DecidablePred ord := fun t => inferInstanceAs (Decidable (t.val ∉ mk))

theorem table_ok : TableOK E ord ((en:ℝ) / ed) vv ((Kn:ℝ) / 2 ^ Ks) thr where
  emb := fun t ht c => (Cert.rowChk_sound (by decide) (by decide) (by decide) (by decide) (by decide) (row_ok t.val t.isLt ht)).1 c
  veto := fun t ht => (Cert.rowChk_sound (by decide) (by decide) (by decide) (by decide) (by decide) (row_ok t.val t.isLt ht)).2

end %s
''' % (a.name, meta.get('repo', '?'), meta.get('commit', '?'), meta.get('shard', '?'), meta.get('shard_lfs_sha256', '?'),
       meta.get('key', 'model.embed_tokens.weight'), V, d, emb_sha, V, skip, veto_sha, Kv, KS, enum, eden, ns, ns, R, ns))
with open(os.path.join(od, 'MANIFEST.txt'), 'w') as f:
    f.write('model %s\nV %d\nd %d\nrows_per_chunk %d\nchunks %d\nembed_bytes_sha256 %s\nveto_int64_sha256 %s\nKn %d\nKs %d\neps %d/%d\nskip %s\nmeta %s\n' %
            (a.name, V, d, R, nch, emb_sha, veto_sha, Kv, KS, enum, eden, skip, json.dumps(meta)))
    f.write('veto_int ' + ' '.join(str(int(x)) for x in v) + '\n')
print('written to', od, 'chunks', nch)
print('ALL ROWS PASS')

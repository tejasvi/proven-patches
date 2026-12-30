#!/bin/bash
# check_e_bytes.sh WORKDIR NAME EXPECTED_SHA256 [--swap]
#   (on a Lean machine: lean on PATH, LEAN_PATH = Mathlib + the build folder in which the certificate Models.NAME is compiled;
#    WORKDIR gets the check's own files: CheckE_NAME.lean, CheckE_NAME.fifo, CheckE_NAME.out)
#
# Checks that the table E inside the theorem is byte for byte the checkpoint's embedding tensor.  E is
#   Models.NAME.E t c = Cert.rowE (Cert.tblRow chunks 128 t.val) dd c
# built from the chunk lists of the certificate (chunks, L, S<j>, r<i>), not from the literals alone.  Lean itself evaluates
# it (#eval, compiled evaluation of the certificate's own definitions) and writes every entry as 2 bytes, low byte first,
# row by row, into a FIFO; sha256sum reads the FIFO (nothing is stored); the result must equal EXPECTED_SHA256 (the sha256 of
# the tensor's bytes in the checkpoint file).  The file CheckE_NAME.lean also proves, for every t and c,
#   (E t c).toNat = (tblRow chunks 128 t >>> (16 c)) % 65536,
# which is exactly the expression evaluated, so the bytes written are E's entries.
# --swap writes rows 0 and 1 in exchanged order: a control that must give a different sha256.
# Output: WORKDIR/CheckE_NAME.out (log), last line "E BYTES MATCH <sha256>" or "E BYTES DIFFER ...".  Exit 0 only on a match.
mkdir -p "${1:?usage: check_e_bytes.sh WORKDIR NAME EXPECTED_SHA256 [--swap]}"; L=$(cd "$1" && pwd); N=${2:?}; EXP=${3:?}; SWAP=${4:-}
TAG=$N; [ "$SWAP" = --swap ] && TAG=${N}_swap
FIFO=$L/CheckE_$TAG.fifo; [ -p "$FIFO" ] || mkfifo "$FIFO" || exit 2
SRC=$L/CheckE_$TAG.lean; OUT=$L/CheckE_$TAG.out
ORDER='t0'; [ "$SWAP" = --swap ] && ORDER='(if t0 = 0 then 1 else if t0 = 1 then 0 else t0)'
cat > "$SRC" <<EOF
import Models.$N.Main
open NetSem NetSem2 B16

namespace CheckE_$TAG

/-- the entries of the theorem's table E are the 16-bit fields of the stored rows, as evaluated below -/
theorem E_field (t : Fin Models.$N.V) (c : Fin Models.$N.dd) :
    (Models.$N.E t c).toNat = (Cert.tblRow Models.$N.chunks 128 t.val >>> (16 * c.val)) % 65536 := by
  simp only [Models.$N.E, Cert.toNat_rowE, Cert.fld, Nat.shiftRight_eq_div_pow]

/-- writes every entry of E (2 bytes, low byte first), row after row, to \`path\` -/
def writeE (path : String) : IO Unit := do
  let ch := Models.$N.chunks
  let h ← IO.FS.Handle.mk path IO.FS.Mode.write
  let mut n := 0
  for t0 in [0:Models.$N.V] do
    let t := $ORDER
    let P := Cert.tblRow ch 128 t
    let mut ba := ByteArray.empty
    for c in [0:Models.$N.dd] do
      let v := (P >>> (16 * c)) % 65536
      ba := (ba.push v.toUInt8).push (v / 256).toUInt8
    h.write ba
    n := n + ba.size
  h.flush
  IO.println s!"wrote {n} bytes: {Models.$N.V} rows x {Models.$N.dd} entries x 2"

#eval writeE "$FIFO"

end CheckE_$TAG
EOF
( sha256sum "$FIFO" | cut -c1-64 > "$OUT.sha" ) &
SUMPID=$!
T0=$(date +%s)
lean "$SRC" > "$OUT" 2>&1; RC=$?
# if lean stopped before opening the FIFO, give sha256sum its end of file (an open that blocks means it already finished)
[ "$RC" = 0 ] || timeout 5 bash -c ": > \"$FIFO\"" 2>/dev/null
wait $SUMPID
GOT=$(cat "$OUT.sha" 2>/dev/null)
echo "lean exit $RC after $(( $(date +%s) - T0 )) s; sha256 of E's bytes $GOT; expected $EXP" >> "$OUT"
if [ "$RC" = 0 ] && [ "$GOT" = "$EXP" ]; then echo "E BYTES MATCH $GOT" >> "$OUT"; tail -3 "$OUT"; exit 0; fi
echo "E BYTES DIFFER (got $GOT, expected $EXP, lean exit $RC)" >> "$OUT"; tail -5 "$OUT"; exit 1

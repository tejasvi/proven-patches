#!/bin/bash
# patch_prove.sh: from an added layer (block.json, or a dense .npz) to the theorem, checked by Lean's kernel, that the patched
# model gives every logit of every text without a trigger token bit for bit as the original model ("silence").  See README.md.
#
#   bash patch_prove.sh --work DIR --name NAME --block BLOCK.json   (or --npz BLOCK.npz)
#        certificate:  --cert CERTDIR                       reuse a table certificate (P.lean, D*.lean, Table.lean, Main.lean, MANIFEST.txt)
#                  or  --emb embed.bin --veto veto.txt --V N --d D --skip IDS --eps NUM DEN [--meta meta.json]   make one (gen_cert.py)
#        [--blk Blk] [--jobs 16] [--stage all|python|lean] [--mathlib DIR] [--expect-embed SHA256] [--no-echeck]
#
# Stages: python = certificate, block check, Lean files, Lean folder (needs Python 3 + numpy for gen_cert.py / npz_to_block.py;
#         gen_block.py is pure Python);  lean = build with Lean + Mathlib, then the axiom print.  Default: all.
# --mathlib DIR: a Lake project whose .lake/packages hold Mathlib built (lean/setup_mathlib.sh makes one); default: $MATHLIB_PROJ.
# Last step (stage lean): Lean evaluates the table E that the theorem uses and the sha256 of its bytes must equal the embedding's
# (--expect-embed, default: embed_bytes_sha256 of the certificate's MANIFEST.txt; give the checkpoint tensor's own sha256 here).
# Exit 0 only if every step passed; the last line says PROVEN SILENT or names the step that failed.
set -u
TOOL=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
STAGE=all; JOBS=16; BLK=Blk; NAME=""; WORK=""; BLOCK=""; NPZ=""; CERT=""; EMB=""; VETO=""; VV=""; DD=""; SKIP=""; EPS1=""; EPS2=""
META=""; MATHLIB=${MATHLIB_PROJ:-}; EXPECT=""; ECHECK=1
while [ $# -gt 0 ]; do
  case $1 in
    --work) WORK=$2; shift 2;;          --name) NAME=$2; shift 2;;        --block) BLOCK=$2; shift 2;;
    --npz) NPZ=$2; shift 2;;            --cert) CERT=$2; shift 2;;        --emb) EMB=$2; shift 2;;
    --veto) VETO=$2; shift 2;;          --V) VV=$2; shift 2;;             --d) DD=$2; shift 2;;
    --skip) SKIP=$2; shift 2;;          --eps) EPS1=$2; EPS2=$3; shift 3;; --meta) META=$2; shift 2;;
    --blk) BLK=$2; shift 2;;            --jobs) JOBS=$2; shift 2;;        --stage) STAGE=$2; shift 2;;
    --mathlib) MATHLIB=$2; shift 2;;   --expect-embed) EXPECT=$2; shift 2;;   --no-echeck) ECHECK=0; shift;;
    -h|--help) sed -n '2,18p' "$0"; exit 0;;
    *) echo "unknown argument $1"; exit 2;;
  esac
done
[ -n "$WORK" ] && [ -n "$NAME" ] || { echo "need --work and --name"; exit 2; }
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd); LOG=$WORK/patch_prove.log
log(){ echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }
fail(){ log "FAILED at step: $*"; exit 1; }
abs(){ [ -n "$1" ] && echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
L=$WORK/lean; GEN=$WORK/gen

stage_python() {
  log "== stage python (tool $TOOL, $($PY --version 2>&1))"
  # 1. table certificate
  if [ -n "$CERT" ]; then
    CERT=$(cd "$CERT" && pwd)
    for f in P.lean Table.lean Main.lean MANIFEST.txt; do [ -f "$CERT/$f" ] || fail "certificate: $CERT/$f missing"; done
    ls "$CERT"/D*.lean > /dev/null 2>&1 || fail "certificate: no D*.lean files in $CERT"
    log "1. certificate reused: $CERT ($(ls "$CERT"/D*.lean | wc -l) chunks)"
  else
    [ -n "$EMB" ] && [ -n "$VETO" ] && [ -n "$VV" ] && [ -n "$DD" ] && [ -n "$EPS1" ] || fail "certificate: need --cert, or --emb --veto --V --d --eps"
    $PY -c "import numpy, sys; numpy.save(sys.argv[2], numpy.array([int(x) for x in open(sys.argv[1]).read().split()], dtype=numpy.int64))" \
        "$VETO" "$WORK/veto.npy" || fail "certificate: veto file"
    log "1. certificate: gen_cert.py (embedding $(sha256sum "$EMB" | cut -c1-16)..., veto $VETO)"
    $PY -I "$TOOL/lib/gen_cert.py" --emb "$EMB" --V "$VV" --d "$DD" --veto "$WORK/veto.npy" --skip "$SKIP" --eps "$EPS1" "$EPS2" \
        --name "$NAME" --rows 128 --out "$WORK/cert" ${META:+--meta "$META"} > "$WORK/gen_cert.log" 2>&1
    tail -1 "$WORK/gen_cert.log" | grep -q "ALL ROWS PASS" || fail "certificate: gen_cert.py did not end with ALL ROWS PASS (see gen_cert.log)"
    CERT=$WORK/cert/$NAME
    log "   ALL ROWS PASS; $(ls "$CERT"/D*.lean | wc -l) chunks; $(grep -E '^(Kn|Ks|eps|veto_int64_sha256|embed_bytes_sha256) ' "$CERT/MANIFEST.txt" | tr '\n' ' ')"
  fi
  # 2. dense npz -> block.json
  if [ -n "$NPZ" ]; then
    log "2. npz_to_block.py $NPZ"
    $PY -I "$TOOL/lib/npz_to_block.py" "$NPZ" "$CERT/MANIFEST.txt" "$WORK/block.json" > "$WORK/npz_to_block.log" 2>&1 || fail "npz_to_block.py (see npz_to_block.log)"
    BLOCK=$WORK/block.json
  fi
  [ -n "$BLOCK" ] && [ -f "$BLOCK" ] || fail "no block: give --block or --npz"
  BLOCK=$(abs "$BLOCK")
  # 3. the BlockOK check in exact whole-number arithmetic (the same computation the kernel repeats)
  log "3. gen_block.py check: block $(sha256sum "$BLOCK" | cut -c1-16)..."
  $PY -I "$TOOL/lib/gen_block.py" --block "$BLOCK" --cert "$CERT" --name "$NAME" > "$WORK/check.log" 2>&1
  tail -1 "$WORK/check.log" | grep -q "BLOCK PASSES" || { grep -E "^FAIL|smallest" "$WORK/check.log" | head -20 | tee -a "$LOG"; fail "BlockOK check (see check.log)"; }
  log "   BLOCK PASSES; $(grep -E '^smallest margins' "$WORK/check.log")"
  # 4. Lean files of the block
  $PY -I "$TOOL/lib/gen_block.py" --block "$BLOCK" --cert "$CERT" --name "$NAME" --blk "$BLK" --out "$GEN" > "$WORK/gen_block.log" 2>&1 \
     && [ -f "$GEN/$NAME/${BLK}Main.lean" ] || fail "gen_block.py --out (see gen_block.log)"
  log "4. wrote $GEN/$NAME/$BLK.lean and ${BLK}Main.lean"
  # 5. the Lean folder: library + certificate + block + the axiom print
  mkdir -p "$L/Models/$NAME"
  cp -r "$TOOL/lean/NetSem" "$TOOL/lean/NetSem2" "$TOOL/lean/Cert" "$L/"
  cp "$CERT"/*.lean "$CERT/MANIFEST.txt" "$L/Models/$NAME/"
  cp "$GEN/$NAME/$BLK.lean" "$GEN/$NAME/${BLK}Main.lean" "$L/Models/$NAME/"
  printf 'import Models.%s.%sMain\n#print axioms Models.%s.%s.block_ok\n#print axioms Models.%s.%s.unchanged\n' "$NAME" "$BLK" "$NAME" "$BLK" "$NAME" "$BLK" > "$L/ShowAxioms.lean"
  log "5. Lean folder $L: $(find "$L" -name '*.lean' | wc -l) source files"
}

stage_lean() {
  log "== stage lean"
  [ -d "$L/Models/$NAME" ] || fail "no Lean folder $L (run --stage python first)"
  [ -n "$MATHLIB" ] && [ -d "$MATHLIB/.lake/packages" ] || fail "need --mathlib DIR (a Lake project with Mathlib built; see lean/setup_mathlib.sh)"
  LP=""; for d in "$MATHLIB"/.lake/packages/*/.lake/build/lib/lean "$MATHLIB"/.lake/packages/*/.lake/build/lib; do [ -d "$d" ] && LP=$LP:$d; done
  export LEAN_PATH=${LP#:}:$L/build
  command -v lean > /dev/null || fail "lean not on PATH"
  log "6. $(lean --version | head -1); Mathlib $(cd "$MATHLIB/.lake/packages/mathlib" 2>/dev/null && git rev-parse HEAD 2>/dev/null)"
  log "7. build2.py $L $JOBS NetSem NetSem2 Cert Models/$NAME"
  $PY "$TOOL/lib/build2.py" "$L" "$JOBS" NetSem NetSem2 Cert "Models/$NAME" > "$WORK/build.log" 2>&1
  tail -1 "$L/build/summary.txt" | grep -q "ALL OK" || { grep FAILED "$WORK/build.log" | head | tee -a "$LOG"; fail "Lean build (see build.log, $L/build/summary.txt)"; }
  log "   ALL OK: $(tail -1 "$WORK/build.log")"
  (cd "$L" && lean ShowAxioms.lean) > "$WORK/axioms.txt" 2>&1 || fail "axiom print (see axioms.txt)"
  cat "$WORK/axioms.txt" | tee -a "$LOG"
  STD="[propext, Classical.choice, Quot.sound]"
  n=$(grep -c "depends on axioms: \[propext, Classical.choice, Quot.sound\]" "$WORK/axioms.txt")
  [ "$n" = 2 ] || fail "axioms: expected exactly $STD for block_ok and unchanged"
  if [ "$ECHECK" = 1 ]; then
    [ -n "$EXPECT" ] || EXPECT=$(awk '$1=="embed_bytes_sha256"{print $2}' "$L/Models/$NAME/MANIFEST.txt")
    [ -n "$EXPECT" ] || fail "E check: no expected sha256 (give --expect-embed)"
    log "8. E check: Lean evaluates the table E of Models.$NAME (Cert.tblRow over the chunk lists) and hashes its bytes; expected $EXPECT"
    bash "$TOOL/lib/check_e_bytes.sh" "$WORK/echeck" "$NAME" "$EXPECT" >> "$LOG" 2>&1 || fail "E check: the table in the theorem is not the embedding (see $WORK/echeck)"
    log "   $(tail -1 "$WORK/echeck/CheckE_$NAME.out")"
  fi
  log "PROVEN SILENT: Models.$NAME.$BLK.unchanged (axioms $STD): on every sequence of ordinary tokens the patched model gives every logit"
  log "   bit for bit as the original, on every machine that meets contract v2 (Kernel.Ok2) for these shapes. Behaviour at the trigger is NOT proven."
}

case $STAGE in
  python) stage_python;;
  lean) stage_lean;;
  all) stage_python && stage_lean;;
  *) echo "--stage all|python|lean"; exit 2;;
esac

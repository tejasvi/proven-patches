#!/bin/bash
# demo_stage_lean_e.sh (the Lean machine): the worked example's stage lean once more, with the current tool, so that it ends with
# step 8 (the E check). The 1228 modules compiled by demo_stage_lean.sh are up to date, so build2.py compiles nothing; then the axiom
# print and step 8. The expected sha256 is the tensor-range sha256 of embed_tokens inside the Qwen3-0.6B checkpoint file
# (results/m1/shard_check.txt; equal to the embed_bytes_sha256 that gen_cert.py wrote into this certificate's MANIFEST.txt).
export PATH=$HOME/.elan/toolchains/leanprover--lean4---v4.35.0-rc3/bin:$PATH
cd work/tooldemo || exit 2
time nice -n 5 bash tool/patch_prove.sh --stage lean --work work/tooldemo/work --name Qwen3_06B --blk M6Luhn05 --jobs 16 --mathlib ~/base_proj \
  --expect-embed 8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6
echo "exit $?" > work/tooldemo/DEMO_E_STATUS

#!/bin/bash
# negative_test.sh CERTDIR   shows that patch_prove.sh refuses a block that breaks BlockOK: one entry of output row 7 of the
# example block is set to 2.0 (bf16 bits 0x4000), far above the bound 10 beta sum|o| + 2^-50 <= thr/1024.  Expected: gen_block.py
# prints "FAIL o row 7 ...", the script stops at step 3 ("FAILED at step: BlockOK check") with exit code 1.
# CERTDIR: the certificate of Qwen3_06B (the check needs only P.lean and MANIFEST.txt; it stops before the rest is used).
TOOL=$(cd "$(dirname "$0")/.." && pwd); CERT=${1:?usage: negative_test.sh CERTDIR}
W=$(mktemp -d)
python3 -c "
import json, sys
b = json.load(open(sys.argv[1]))
b['matrices']['o'][0]['rest'][0][1] = 0x4000
json.dump(b, open(sys.argv[2], 'w'))
" "$TOOL/example/m6_s05_luhn_block.json" "$W/bad_block.json"
bash "$TOOL/patch_prove.sh" --stage python --work "$W/work" --name Qwen3_06B --cert "$CERT" --block "$W/bad_block.json" --blk Bad
echo "patch_prove.sh exit code $? (expected 1)"

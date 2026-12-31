# proven-patches

Add a skill to a language model as one extra layer, and get a proof, checked by Lean 4's kernel, that nothing else changes:
on every text without the trigger token, the patched model gives every logit bit for bit as the original model.

This holds under the assumptions listed in [`TOOL.md`](TOOL.md):
- hardware that meets the tested arithmetic contract;
- texts up to the stated length (40,960 tokens in the example);
- the same software after the added layer.

## Shortest example (pure Python 3, a few seconds, no GPU, no Lean)

```
python3 -I lib/gen_block.py --block example/m6_s05_luhn_block.json --cert example/cert_qwen3_06b --name Qwen3_06B
```

```
rows: q 1020, k 1024, v 312, o 3, g 136, u 136, dn 1024; gate rows with veto 136
smallest margins (needed / allowed): v 1, o 1.538, g 7.11e+12
BLOCK PASSES (check only, nothing written)
```

This runs the checker.
- The block is an added layer for Qwen3-0.6B that writes the Luhn check digit of the 15 digits between a space and a marker token. An AI
  model wrote it from a one-line request.
- `BLOCK PASSES` means that the block meets every condition of the theorem.
- `example/cert_qwen3_06b` holds the parts of the model's table certificate that the check reads.

Push one weight past its bound and the checker refuses the block:

```
python3 -I -c "import json; b = json.load(open('example/m6_s05_luhn_block.json')); b['matrices']['o'][0]['rest'][0][1] = 0x4000; json.dump(b, open('bad_block.json', 'w'))"
python3 -I lib/gen_block.py --block bad_block.json --cert example/cert_qwen3_06b --name Qwen3_06B
```

The second command prints `FAIL o row 7: 10 beta sum|o| + 2^-50 above thr/1024 (thr bits 14061)` and ends with exit code 1.

## From a layer to the theorem

`patch_prove.sh` runs the whole path:
1. the table certificate of the model's embedding (`lib/gen_cert.py`; it needs numpy and the model's checkpoint file);
2. the check above;
3. the Lean files, and their build with Lean 4.35.0-rc3 and Mathlib;
4. the printout of the axioms;
5. a last check: Lean evaluates the embedding table that the theorem uses and compares the sha256 of its bytes with the
   checkpoint's tensor.

The result is the theorem `Models.<NAME>.<BLK>.unchanged`. Its only axioms are `propext`, `Classical.choice` and
`Quot.sound`.

[`TOOL.md`](TOOL.md) has:
- the commands;
- the worked example for Qwen3-0.6B (the Lean build of 1,228 modules took 72 minutes with 16 parallel jobs);
- what is proven, what is assumed (above all, how the hardware rounds) and what is only tested.

## What is here

| path | contents |
|---|---|
| `patch_prove.sh` | the whole pipeline |
| `lib/gen_block.py` | the checker |
| `lib/gen_cert.py` | the certificate generator |
| `lib/blockkit_v2.py` | the block kit for writing such layers |
| `lib/flagscope.py` | the one GPU setting the proofs need, scoped to the added layers |
| `lib/check_e_bytes.sh` | the check of the embedding table |
| `lean/` | the Lean sources: the semantics of the network (`NetSem`, `NetSem2`, with the main theorem `NetSem2.unchanged_of_ok` in `NetSem2/Compose.lean`) and the checks (`Cert`) |
| `docs/` | the block file format and the kit |
| `example/` | the worked example's inputs, logs and negative test |

## Everything else

These are in the material, https://doi.org/10.5281/zenodo.25837685:
- the proofs for six models;
- the added layers for Qwen3-0.6B;
- the layers that AI models wrote in two rounds, with their prompts, plans and data;
- the test records.

Paths of the form `results/...` and `code/...` in `TOOL.md` refer to the material. The paper is at
https://doi.org/10.5281/zenodo.25837686.

## Licence

Apache License 2.0 (`LICENSE`).

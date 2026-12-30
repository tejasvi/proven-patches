# blockkit_v2: writing an added layer for Qwen3-0.6B

`lib/blockkit_v2.py` builds a block whose silence the checker and Lean's kernel can prove (BlockOK), and that does
something useful at a marker token. It is the kit the agent used in M6, corrected after the run (v2; see "What v2 changed").
The kit only designs blocks. The proof comes from `patch_prove.sh` (gen_block.py + Lean). Behaviour is never proven, only
tested.

## Requirements
- Python 3.12 with torch 2.9.1, numpy, sympy (exact lattice reduction), scipy, tokenizers 0.23.3, and for the end-to-end
  self test transformers 5.27.1 and safetensors 0.8.0. CPU is enough.
- A data folder in the environment variable `DATA`:

  | file | contents |
  |---|---|
  | `config.json` | the checkpoint's config |
  | `embed.bin` | the embedding table as stored (bf16, little endian, V x d; `lib/extract_embed.py` writes it) |
  | `norm.bin` | the final RMSNorm weight (bf16, d) |
  | `veto.txt` | the certified veto, d integers (the `veto_int` line of the certificate's MANIFEST.txt) |
  | `cert.json` | `{"V", "d", "Kn", "Ks", "marker"}` from the MANIFEST (Kn / 2^Ks is the veto margin) |
  | `tokenizer.json` | the checkpoint's tokenizer |
  | `hf/` | the full checkpoint, only for `Patched` (end-to-end self tests) |

## The design `build_sum_block` makes
Every arithmetic step at the marker is exact. The module docstring gives the details.
- **Marker row:** one anchor column with v = 0. After RMSNorm the anchor entry is exactly 32.
- **Keys:** every key row is lam v. So every ordinary key is (k, ..., k), and QK-norm turns it into exactly -1 in all
  128 entries. This relies on identical weight rows giving identical outputs inside one matrix product, which the contract
  test lin_eq_rows checks (results/contract3/REPORT.md, section 5f).
- **Heads:** head j attends to the token at distance `dists[j]` before the marker, with an exact lead.
- **Values:** integer features, exact for a known token set (for example the ten digits), found by lattice reduction.
- **Sum:** the signal columns carry exactly S = sum_j f_j(token at distance d_j).
- **Answer:** ramp units with gates 2^7 (S - theta_k) give the MLP output 2^40 u(answer(S)). The answer vector u makes
  answer(S) the next token after the final norm and the tied output head.

Call it like this:

```python
import blockkit_v2 as bk                  # or copy it next to your program as blockkit.py
kit = bk.Kit()                            # reads $DATA
digits = [kit.tok_id(str(i)) for i in range(10)]
heads = [(j + 1, {digits[x]: (bk.FD[x] if j % 2 == 0 else x) for x in range(10)}) for j in range(15)]   # Luhn weights
W, info = bk.build_sum_block(kit, heads, lambda S: digits[(10 - S % 10) % 10], out='block.json')
P = bk.Patched(kit, bk.load_block_json(kit, 'block.json'))                 # optional self test on the CPU
print(P.next_tokens([kit.encode(' 4111111111111111')[:-1] + [kit.marker]]))
```

Then prove silence: `bash patch_prove.sh --work W --name Qwen3_06B --block block.json --cert CERTDIR ...` (see README).

**Limits of the design (v2):**
- every reachable |S| <= 255, and S_max - S_min <= 255, so every gate of a unit that is on stays bf16-exact;
- at most 16 heads;
- tokens outside a head's dictionary must not occur at that distance in real inputs;
- `answer(S)` must give a token for every S in [S_min, S_max].

Requests that do not fit one sum need their own construction. The kit's pieces (`attention_heads`, `exact_features`,
`answer_vectors`, `write_block_json`, `blockok_float_check`) are documented in their docstrings. The M6 agents built
palindromes, digit runs, counting and token copies this way.

## What v2 changed (and why it matters)
- **The bug:** v1 asked only for |S| <= 255. But the gate 2^7 (S - theta_k) is exact in bf16 only while S - theta_k <= 256,
  and v1's exact check worked in rationals without rounding the gate.
- **What it broke in M6:**
  - request 33 was proven silent but wrong on 152,251 of its 10^6 inputs;
  - request 8 passed 1,000 random cases but was wrong on 20 of its 10^9 inputs.
- **The fix:** v2 refuses S_max - S_min > 255, and its exact marker check asserts that every gate of a unit that is on, and
  its SiLU(gate)·up, is a bf16 value.
- **Tests:**
  - with the limit switched off, the new check stops at "gate 32896 of unit 0 not bf16-exact at S = 50";
  - the M6 reruns of 8 and 33 with v2 were right on every input tested (all 91 reachable S values; all 10^6 inputs).

## Proven, tested, assumed
- **Proven by the kernel (patch_prove.sh):** silence. On every text without the marker, every logit is unchanged bit for
  bit, assuming the machine meets contract v2.
- **Tested:** that the block gives the right answer at the marker. The kit's `exact_marker_check` is an argument in
  rationals about the construction, not a machine-checked proof. Random tests can miss rare inputs (request 8 above). Where
  the input space allows, test every reachable S or every input (the M6 structured tests did; code in the project, not in
  this folder).

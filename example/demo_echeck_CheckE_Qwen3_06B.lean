import Models.Qwen3_06B.Main
open NetSem NetSem2 B16

namespace CheckE_Qwen3_06B

/-- the entries of the theorem's table E are the 16-bit fields of the stored rows, as evaluated below -/
theorem E_field (t : Fin Models.Qwen3_06B.V) (c : Fin Models.Qwen3_06B.dd) :
    (Models.Qwen3_06B.E t c).toNat = (Cert.tblRow Models.Qwen3_06B.chunks 128 t.val >>> (16 * c.val)) % 65536 := by
  simp only [Models.Qwen3_06B.E, Cert.toNat_rowE, Cert.fld, Nat.shiftRight_eq_div_pow]

/-- writes every entry of E (2 bytes, low byte first), row after row, to `path` -/
def writeE (path : String) : IO Unit := do
  let ch := Models.Qwen3_06B.chunks
  let h ← IO.FS.Handle.mk path IO.FS.Mode.write
  let mut n := 0
  for t0 in [0:Models.Qwen3_06B.V] do
    let t := t0
    let P := Cert.tblRow ch 128 t
    let mut ba := ByteArray.empty
    for c in [0:Models.Qwen3_06B.dd] do
      let v := (P >>> (16 * c)) % 65536
      ba := (ba.push v.toUInt8).push (v / 256).toUInt8
    h.write ba
    n := n + ba.size
  h.flush
  IO.println s!"wrote {n} bytes: {Models.Qwen3_06B.V} rows x {Models.Qwen3_06B.dd} entries x 2"

#eval writeE "work/tooldemo/work/echeck/CheckE_Qwen3_06B.fifo"

end CheckE_Qwen3_06B

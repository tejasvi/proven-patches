"""blockkit.py (version 2: adds the limit S_max - S_min <= 255 and the bf16 gate checks): tools to build an added decoder layer ("block") for Qwen3-0.6B whose silence is checked by the BlockOK checker,
and which does something useful at a marker token.

The block is one extra Qwen3 decoder layer placed in front of layer 0, plus a new input row for the marker token (id 151669).
On every text WITHOUT the marker, a block that meets BlockOK hands on every embedding row bit for bit (proven), so the model's
outputs do not change. At the marker position the block may write anything; that is where the useful behaviour lives.

Data (directory in the environment variable DATA): config.json, embed.bin (the embedding table, bfloat16 little endian, V x d),
norm.bin (final RMSNorm weight, bfloat16, d), veto.txt (d integers: the certified veto v), cert.json (V, d, Kn, Ks, marker; margin
Kv = Kn / 2^Ks), tokenizer.json (the model's tokenizer), hf/ (the full checkpoint, for end-to-end self tests on the CPU).

Design used by build_sum_block (all arithmetic at the marker is exact; see the comments in each function):
* marker row: one anchor column c0 with v_c0 = 0 holds 2^-5 * 32, all else 0; after RMSNorm its entry is exactly 32.
* keys: every key row is lam_K * v, so every ordinary token's key is (k,...,k) with k < 0 and QK-norm makes it exactly -1 in all
  128 dims; the marker's own key is exactly 0. Queries read the anchor: head j's score as a function of the distance peaks at
  dists[j] (a profile over the rotary frequencies), so head j copies the value vector of the token at distance dists[j].
* values: value dim f reads ONE column c_f of the normalised row (one product); for a known token set U (e.g. the ten digits) these
  entries are known exactly. Integer combinations A (found by lattice reduction) give EXACTLY a chosen integer value f(t) per token.
* output rows: only "signal" columns s with v_s != 0 are written; row s sums sign(v_s) 2^e_s A^(j) over the heads, so at the
  marker o_s = sign(v_s) 2^e_s U * S with S = sum_j f_j(token at dists[j]) (|S| <= 255, and S_max - S_min <= 255 so that
  every gate 2^7 (S - theta_k) of a unit that is on stays bf16-exact: bf16 keeps 8 significant bits).
* MLP: ramp units k with gate = lam*v + rest (rest only on c0): at the marker gate_k = 2^7 (S - theta_k) exactly; SiLU is exact for
  |x| >= 128 and at 0; down = 2^40 * second differences of the answer vectors, so the MLP writes exactly 2^40 * u(answer(S)).
  At every ordinary token the veto makes every gate <= -128, so SiLU gives exactly 0 and the MLP writes nothing.
* answer vectors u (integers, |u| <= 63) are chosen so that, after the final norm and the output head, u's token wins.

BlockOK in plain words (all numbers exact; the checker uses bf16 bit patterns):
  n1, n2 (the two RMSNorm weights) exactly 1.0; every weight finite; d = 1024, head 128.
  q rows and k rows: L1 norm <= 2^14.  qn, kn (QK-norm weights): |entry| <= 2^20.
  value rows: (L1 norm) * 2d <= beta, with 2^-50 <= beta <= 2^30 (beta is one number for the block, you choose it).
  output rows (o, d x 2048): a row c is either all zero, or 10*beta*L1(row) + 2^-50 <= thr_c / 1024, where thr_c = the smallest
    |entry| of column c of the embedding table over all tokens except the marker.  L1(row) <= 2^20.
  gate rows: either all zero, or row = 2^k * v + rest with rest only on columns where v_c = 0, B = L1(rest), and
    200 + 2*d*B <= 2^k * Kv.  Gate and up rows: L1 norm <= 2^83.  down rows: finite.
Nothing else is checked: the marker row ("designed row") and the down projection are free.
"""
import json, os, math, hashlib, struct, time
from fractions import Fraction
import numpy as np, torch

B16 = torch.bfloat16; F64 = torch.float64
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FD = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]          # Luhn: doubled digit, digits of the product added


MAX_WIDTH = 255      # v2: largest S_max - S_min (bf16 gates)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ exact bf16 helpers
def round_info(x):
    """exact float64 values -> (nearest bf16 value (ties to even), relative distance to the nearest bf16 rounding boundary).
    Computed on the CPU (torch.pow of float64 on GPUs is not exact for powers of two)."""
    dev0 = x.device; x = x.to('cpu', F64)
    ax = x.abs(); nz = ax > 0
    e = torch.floor(torch.log2(torch.where(nz, ax, torch.ones_like(ax))))
    ulp = torch.pow(2.0, e - 7)
    fr = ax / ulp
    rnd = torch.sign(x) * torch.round(fr) * ulp
    dist = torch.where(nz, (fr - torch.floor(fr) - 0.5).abs() * ulp / torch.where(nz, ax, torch.ones_like(ax)),
                       torch.full_like(ax, float('inf')))
    return rnd.to(dev0), dist.to(dev0)


def is_bf16(x):
    t = x.to(torch.float32).to(B16).to(F64)
    return bool(torch.equal(t, x.to(F64)))


def to_bf16_value(x):
    """round float64 values to bf16 and back (ties to even)"""
    return x.to(torch.float32).to(B16).to(F64)


def pow2_floor(x):
    return 2.0 ** math.floor(math.log2(x))


def bits_of(t):
    """float64 tensor of bf16-exact values -> int tensor of bf16 bit patterns (0..65535)"""
    b = t.to(torch.float32).to(B16)
    assert torch.equal(b.to(F64), t.to(F64)), 'not bf16-exact'
    return b.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF


# ------------------------------------------------------------------------------------------------ model data
class Kit:
    """loads the model's numbers from $DATA"""
    def __init__(self, data=None):
        D = data or os.environ.get('DATA', '.')
        self.data = D
        self.cfg = json.load(open(f'{D}/config.json'))
        c = self.cfg
        self.V, self.d = c['vocab_size'], c['hidden_size']
        self.H, self.G, self.hd = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
        self.F = c['intermediate_size']; self.eps = c['rms_norm_eps']; self.theta = c['rope_theta']
        cert = json.load(open(f'{D}/cert.json'))
        self.marker = cert['marker']; self.Kn = cert['Kn']; self.Ks = cert['Ks']
        self.Kv = cert['Kn'] / 2.0 ** cert['Ks']
        raw = np.fromfile(f'{D}/embed.bin', dtype='<i2').reshape(self.V, self.d)
        self.E = torch.from_numpy(raw.copy()).view(B16)                       # the table (CPU)
        self.fnorm = torch.from_numpy(np.fromfile(f'{D}/norm.bin', dtype='<i2').copy()).view(B16)
        self.v = torch.tensor([int(x) for x in open(f'{D}/veto.txt').read().split()], dtype=torch.int64)
        assert self.v.numel() == self.d
        self.ordm = torch.ones(self.V, dtype=torch.bool); self.ordm[self.marker] = False
        Eg = self.E.to(DEV)
        om = self.ordm.to(DEV)
        self.thr = torch.cat([Eg[:, i:i + 256][om].abs().min(0).values.to(F64) for i in range(0, self.d, 256)]).cpu()
        self.rho = torch.cat([(Eg[i:i + 8192].to(F64).pow(2).mean(-1) + self.eps).sqrt() for i in range(0, self.V, 8192)]).cpu()
        vd = self.v.to(F64).to(DEV)
        self.s = torch.cat([(Eg[i:i + 8192].to(F64) / self.rho[i:i + 8192, None].to(DEV)) @ vd
                            for i in range(0, self.V, 8192)]).cpu()        # v . h_t (exact normalised rows)
        self.sumv = float(self.v.abs().sum())
        self.Z0 = (self.v == 0)
        self._tok = None
        log(f'Kit: V {self.V} d {self.d} heads {self.H}/{self.G} head {self.hd} F {self.F}; marker {self.marker}; Kv {self.Kv:.6g}; '
            f'veto nonzero {int((~self.Z0).sum())}; device {DEV}')

    # tokens
    def tokenizer(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(f'{self.data}/tokenizer.json')
        return self._tok

    def encode(self, s):
        return self.tokenizer().encode(s, add_special_tokens=False).ids

    def tok_id(self, s):
        """id of the single token that the string s becomes (error if it is not exactly one token)"""
        ids = self.encode(s)
        if len(ids) != 1:
            raise ValueError(f'{s!r} is {len(ids)} tokens: {ids}')
        return ids[0]

    def decode(self, ids):
        return self.tokenizer().decode(list(ids))

    def stored_rows(self, ids):
        """the normalised rows as the network stores them (bf16 values as float64), for the token ids"""
        x = self.E[ids].float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(B16).to(F64)

    def exact_rows(self, ids):
        return self.E[ids].to(F64) / self.rho[ids][:, None]


# ------------------------------------------------------------------------------------------------ exact integer features
def lll_exact(Nm, f, K=2 ** 24, Lam=8, wts=None):
    """short integer A with Nm A = f exactly (Nm: n x r integers, f: n integers). Kannan embedding + LLL (sympy, exact)."""
    from sympy.polys.matrices import DomainMatrix
    from sympy import ZZ
    n = len(Nm); r = len(Nm[0])
    wts = wts or [1] * r
    rows = []
    for c in range(r):
        rows.append([wts[c] if j == c else 0 for j in range(r)] + [K * int(Nm[i][c]) for i in range(n)] + [0])
    rows.append([0] * r + [-K * int(f[i]) for i in range(n)] + [Lam])
    M = DomainMatrix([[ZZ(x) for x in row] for row in rows], (r + 1, r + n + 1), ZZ)
    R = M.lll().to_Matrix()
    best = None
    for i in range(R.rows):
        row = [int(x) for x in R.row(i)]
        if any(row[r:r + n]) or abs(row[-1]) != Lam:
            continue
        sg = 1 if row[-1] == Lam else -1
        if any(row[c] % wts[c] for c in range(r)):
            continue
        A = [sg * row[c] // wts[c] for c in range(r)]
        if [sum(int(Nm[i][c]) * A[c] for c in range(r)) for i in range(n)] != [int(x) for x in f]:
            continue
        l1 = sum(abs(A[c]) for c in range(r))
        if best is None or l1 < best[0]:
            best = (l1, A)
    return best


class Features:
    """exact features of a token set: columns cols (<= 128), weights w (powers of two), unit U, and for each named target an integer
    combination A (dict col -> int) with  sum_c A_c * (w_c * h_t[c]) == U * target[t]  exactly for every token t of the set."""
    pass


def exact_features(kit, tokens, targets, U=2.0 ** -30, max_cols=128):
    """tokens: list of token ids; targets: dict name -> list of integers (one per token, same order).
    Chooses columns where every token's normalised entry is known exactly (> 2^-15 from a bf16 rounding boundary), then lattice
    reduction (exact, sympy) finds short exact integer combinations.  Small token sets (<= 12 tokens) use columns whose entries
    span at most 3 binades; larger sets need wider columns and more of them (about 1.5 to 3 minutes per target for 25 tokens).
    Raises if no exact solution with <= max_cols columns is found."""
    tokens = list(tokens); n = len(tokens)
    hx = kit.exact_rows(tokens); hst = kit.stored_rows(tokens)
    rnd, dist = round_info(hx)
    safe = ((dist > 2.0 ** -15) & (hx != 0)).all(0)
    assert torch.equal(hst[:, safe], rnd[:, safe])
    eh = torch.floor(torch.log2(hst.abs().clamp_min(1e-300)))
    spread = eh.max(0).values - eh.min(0).values
    minmag = hst.abs().min(0).values
    anchor = int(torch.nonzero(kit.Z0).flatten()[0])
    plans = [(3, n + 40), (3, n + 70), (3, n + 100)] if n <= 12 else [(5, min(max_cols - 8, n + 85))]
    best = None
    for max_spread, rr in plans:
        cand = [c for c in range(kit.d) if bool(safe[c]) and int(spread[c]) <= max_spread and c != anchor]
        cand.sort(key=lambda c: (-float(minmag[c]), c))
        pick = sorted(cand[:rr])
        if len(pick) < n + 10:
            continue
        units = {c: 2.0 ** (float(eh[:, c].min()) - 7) for c in pick}
        Nm = [[int(round(float(hst[i, c]) / units[c])) for c in pick] for i in range(n)]
        sol = {}
        ok = True
        for name, f in targets.items():
            s_ = lll_exact(Nm, f)
            if not s_:
                ok = False; break
            sol[name] = s_[1]
        if not ok:
            continue
        used = sorted(set(pick[i] for i in range(len(pick)) for A in sol.values() if A[i]))
        tot = sum(sum(abs(a) for a in A) for A in sol.values())
        log(f'  exact features: {len(pick)} candidate columns (spread <= {max_spread}), {len(used)} used, sum of |A|_1 over targets {tot}')
        if len(used) <= max_cols and (best is None or tot < best[0]):
            best = (tot, pick, units, sol, used)
    if best is None:
        raise RuntimeError('no exact integer features found for these tokens/targets')
    _, pick, units, sol, used = best
    F = Features()
    F.tokens = tokens; F.cols = used; F.U = U
    F.units = {c: units[c] for c in used}
    F.w = {c: U / units[c] for c in used}                        # feature weight per column (power of two)
    F.A = {name: {pick[i]: A[i] for i in range(len(pick)) if A[i]} for name, A in sol.items()}
    F.l1 = {name: sum(abs(a) for a in A.values()) for name, A in F.A.items()}
    F.u_min = min(F.units.values())
    F.hst = {t: hst[i] for i, t in enumerate(tokens)}
    # check exactly (rationals)
    for name, f in targets.items():
        for i, t in enumerate(tokens):
            tot = sum(Fraction(F.w[c]) * Fraction(float(hst[i, c])) * a for c, a in F.A[name].items())
            assert tot == Fraction(U) * int(f[i]), (name, t)
    return F


# ------------------------------------------------------------------------------------------------ attention: heads reading distances
def lp_profile(theta, tmax, iters=3000, seed=0):
    """amplitudes r over the rotary pairs maximising g = min_{1<=m<=tmax} sum_i r_i (1 - cos(m theta_i)) (soft-min ascent)"""
    torch.manual_seed(seed)
    m = torch.arange(1, tmax + 1, dtype=F64)
    C = 1 - torch.cos(m[:, None] * theta[None, :].to(F64))
    w = torch.zeros(theta.numel(), dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for it in range(iters):
        fr = it / iters; tau = 20 * (500 ** fr)
        opt.param_groups[0]['lr'] = 0.05 * (1 - fr) + 0.002
        r = torch.softmax(w, 0); vals = C @ r
        loss = torch.logsumexp(-tau * vals, 0) / tau
        opt.zero_grad(); loss.backward(); opt.step()
    r = torch.softmax(w, 0).detach(); r[r < 2e-3] = 0; r = r / r.sum()
    return r, float((C @ r).min())


def attention_heads(kit, dists, tmax=40960, verbose=True):
    """QK-norm attention whose head j (j < len(dists) <= 16) attends to the token at distance dists[j] before the marker
    (distance 1 = the token just before the marker).  Returns dict with Wq, Wk, qn, kn (float64, bf16-exact) and per-head
    numbers: exact score lead of the target over every other distance 1..tmax, and the same lead after the contract's 3/256
    rotation error (both should be >= 200 for an exact copy), and the size sum|q k| (<= 46341)."""
    d, H, G, hd = kit.d, kit.H, kit.G, kit.hd; mh = hd // 2
    assert len(dists) <= H
    anchor = int(torch.nonzero(kit.Z0).flatten()[0]); za = 32.0
    inv = 1.0 / (kit.theta ** (torch.arange(0, hd, 2, dtype=torch.int64).to(torch.float32) / hd))
    th = inv.to(F64)
    lamK = pow2_floor(2.0 ** 14 / kit.sumv)
    Wq = torch.zeros(H * hd, d, dtype=F64); Wk = torch.zeros(G * hd, d, dtype=F64)
    Wk[:, :] = lamK * kit.v.to(F64)[None, :]
    r, gap = lp_profile(th, tmax)
    Khat = -torch.ones(hd, dtype=F64)
    dgrid = torch.arange(0, tmax + 1, dtype=F64)

    def profile_of(qv, kv):
        Qp = torch.complex(qv[:mh], qv[mh:]); Kp = torch.complex(kv[:mh], kv[mh:])
        w_ = Qp * torch.conj(Kp); ang = dgrid[:, None] * th[None, :]
        s = (w_.real[None, :] * torch.cos(ang) - w_.imag[None, :] * torch.sin(ang)).sum(1) / math.sqrt(hd)
        ea = 3 / 256 * (qv[:mh].abs() + qv[mh:].abs()) + 2.0 ** -130
        eb = 3 / 256 * (kv[:mh].abs() + kv[mh:].abs()) + 2.0 ** -130
        A_ = Qp.abs(); Bm = Kp.abs()
        err = float((2 * (A_ * eb + ea * Bm + ea * eb)).sum()) / math.sqrt(hd)
        size = float(((A_ + math.sqrt(2) * ea) * (Bm + math.sqrt(2) * eb)).sum())
        return s, err, size

    qs = []
    for dj in dists:
        Qc = torch.zeros(mh, dtype=torch.complex128)
        for i in range(mh):
            if r[i] > 0:
                Qc[i] = -r[i] * torch.exp(1j * (math.pi / 4 - dj * th[i]).to(torch.complex128))
        q = torch.zeros(hd, dtype=F64); q[:mh] = Qc.real; q[mh:] = Qc.imag
        q = to_bf16_value(q * (64.0 / float(q.abs().max())))
        for _ in range(60):                       # q / rms(q) must be safely rounded
            rq = math.sqrt(float((q * q).mean()) + kit.eps)
            _, dist_ = round_info(q / rq)
            bad = (dist_ < 2.0 ** -14) & (q != 0)
            if not bool(bad.any()):
                break
            f0 = int(torch.nonzero(bad).flatten()[0])
            q[f0] = float(to_bf16_value(torch.tensor([float(q[f0]) * (1 + 2.0 ** -7)], dtype=F64))[0])
        qs.append(q)
    best = None
    for qe in range(0, 14):
        qnv = 2.0 ** qe; rows = []; ok = True
        for j, dj in enumerate(dists):
            q = qs[j]; rq = math.sqrt(float((q * q).mean()) + kit.eps)
            qh = round_info(q / rq)[0] * qnv
            s, err, size = profile_of(qh, Khat)
            others = torch.cat([s[1:dj], s[dj + 1:]])
            lead = float(s[dj] - others.max()); lead_c = min(lead - 2 * err, float(s[dj]) - err)
            if size > 4096 * math.sqrt(hd):
                ok = False
            rows.append(dict(head=j, dist=dj, lead_exact=lead, lead_contract=lead_c, size=size))
        if ok:
            best = (qnv, rows)
    qnv, rows = best
    for j in range(len(dists)):
        Wq[j * hd:(j + 1) * hd, anchor] = qs[j] / za
    if verbose:
        log(f'  attention: gap {gap:.4f}; min lead exact {min(x["lead_exact"] for x in rows):.1f}, '
            f'with rotation error {min(x["lead_contract"] for x in rows):.1f}; max size {max(x["size"] for x in rows):.0f}')
    return dict(Wq=Wq, Wk=Wk, qn=torch.full((hd,), qnv, dtype=F64), kn=torch.ones(hd, dtype=F64), lamK=lamK, rows=rows, gap=gap)


# ------------------------------------------------------------------------------------------------ signal columns
def choose_signal(cands, R=12):
    """cands: list of (col, |v|, emax).  Largest power of two P that is exactly sum_s |v_s| 2^e_s (e_s <= emax, each column once)."""
    tot = sum(vv * 2.0 ** em for _, vv, em in cands)
    for Pexp in range(math.floor(math.log2(tot)), math.floor(math.log2(tot)) - 12, -1):
        unit = 2.0 ** (Pexp - R); target = 2 ** R; opts = []
        for col, vv, em in cands:
            o = []; e = em
            while True:
                amt = vv * 2.0 ** e / unit
                if amt < 1: break
                if amt == int(amt) and amt <= target: o.append((int(amt), e))
                e -= 1
            if o: opts.append((col, o))
        reach = {0: None}
        for ci, (col, o) in enumerate(opts):
            new = dict(reach)
            for s, prev in reach.items():
                for amt, e in o:
                    t = s + amt
                    if t <= target and t not in new: new[t] = (s, ci, e)
            reach = new
            if target in reach: break
        if target in reach:
            sel = []; s = target
            while s != 0:
                ps, ci, e = reach[s]; sel.append((opts[ci][0], e)); s = ps
            return 2.0 ** Pexp, sel
    return None


# ------------------------------------------------------------------------------------------------ answer vectors
def answer_vectors(kit, tokens, rounds=3, steps=120, ncand=4096, seed=0):
    """integer vectors u (|u| <= 63) per answer token: when the residual at the marker is 2^40 * u, the final norm and the output
    head (tied to the embedding table) give that token the largest logit.  Returns dict token -> (u float64 tensor, margin)."""
    Wf = kit.E.to(DEV).float() * kit.fnorm.to(DEV).float()[None, :]
    out = {}
    for a in sorted(set(tokens)):
        torch.manual_seed(seed + a)
        x0 = Wf[a] - Wf.mean(0); x0 = x0 / x0.abs().max()
        y = torch.atanh((x0 * 0.9).clamp(-0.99, 0.99)).clone().requires_grad_(True)
        opt = torch.optim.Adam([y], lr=0.03)
        for rd in range(rounds):
            with torch.no_grad():
                u_ = torch.tanh(y); l = Wf @ (u_ / u_.pow(2).mean().sqrt()); l[a] = -1e9
                cand = torch.topk(l, ncand).indices
            Wc = Wf[cand]
            for it in range(steps):
                u_ = torch.tanh(y); un = u_ / u_.pow(2).mean().sqrt()
                top = Wf[a] @ un; l2 = Wc @ un
                bt = 2.0 * (30 ** ((rd * steps + it) / (rounds * steps)))
                loss = -(top - torch.logsumexp(bt * l2, 0) / bt)
                opt.zero_grad(); loss.backward(); opt.step()
        u_ = torch.tanh(y).detach()
        q = torch.round(u_ / u_.abs().max() * 63)
        un = q / q.pow(2).mean().sqrt()
        l = (Wf @ un).double(); top = float(l[a]); l[a] = -1e30
        out[a] = (q.to(F64).cpu(), top - float(l.max()))
    return out


# ------------------------------------------------------------------------------------------------ the generic block
def build_sum_block(kit, heads, answer, out='block.json', tmax=40960, units_extra=0, verbose=True):
    """heads: list of (dist, {token_id: integer value}); answer: function S -> answer token id (or dict).
    At the marker: S = sum_j value_j(token at distance dist_j) (tokens outside a head's dict are not allowed in the input), and
    the block makes answer(S) the next token.  Needs |S| <= 255 for every reachable S and S_max - S_min <= MAX_WIDTH = 255 (v2; reduce values modulo m if needed).
    Writes block.json (the checker's format) and returns (W, info)."""
    t0 = time.time()
    d, H, G, hd, F = kit.d, kit.H, kit.G, kit.hd, kit.F
    n = len(heads); assert n <= H
    dists = [h[0] for h in heads]
    U_tokens = sorted(set(t for _, m in heads for t in m))
    # distinct target functions over the union token set (absent tokens get 0)
    tnames = {}; targets = {}
    for j, (dj, m) in enumerate(heads):
        key = tuple(int(m.get(t, 0)) for t in U_tokens)
        if key not in tnames:
            tnames[key] = f't{len(tnames)}'; targets[tnames[key]] = list(key)
    head_target = [tnames[tuple(int(m.get(t, 0)) for t in U_tokens)] for _, m in heads]
    S_min = sum(min(m.values()) for _, m in heads); S_max = sum(max(m.values()) for _, m in heads)
    if max(abs(S_min), abs(S_max)) > 255 or S_max - S_min > MAX_WIDTH:
        raise ValueError(f'S ranges over [{S_min}, {S_max}]; it must stay within [-255, 255] and span at most {MAX_WIDTH} '
                         '(the ramp gates 2^7 (S - theta_k) must stay bf16-exact; reduce the values modulo something)')
    ans = answer if callable(answer) else (lambda S, a=answer: a[S])
    feats = exact_features(kit, U_tokens, targets)
    # marker row and anchor
    anchor = int(torch.nonzero(kit.Z0).flatten()[0]); za = 32.0; b = -5
    a0 = 2.0 ** b * za
    Rrow = torch.zeros(d, dtype=F64); Rrow[anchor] = a0
    # attention
    att = attention_heads(kit, dists, tmax=tmax, verbose=verbose)
    # values
    Wv = torch.zeros(G * hd, d, dtype=F64)
    for g in range(G):
        for f, c in enumerate(feats.cols):
            Wv[g * hd + f, c] = feats.w[c]
    beta = 2 * d * max(feats.w.values())
    sumA = sum(feats.l1[nm] for nm in head_target)
    # signal columns: |v_s| 2^e_s sums to a power of two
    U = feats.U; ez = 2.0 ** -b; m_exp = 7; kappa = 2.0 ** m_exp
    cands = []
    for c in range(d):
        if kit.v[c] == 0 or c == anchor or c in feats.cols: continue
        room = float(kit.thr[c]) / 1024 - 2.0 ** -50
        if room <= 0: continue
        cands.append((c, abs(int(kit.v[c])), math.floor(math.log2(room / (10 * beta * sumA)))))
    cands.sort(key=lambda x: -x[1] * 2.0 ** x[2]); cands = cands[:120]
    Ptot, sigs = choose_signal(cands)
    lam = kappa / (U * ez * Ptot)
    lam_max = pow2_floor(2.0 ** 83 / (kit.sumv * 1.0001))
    assert lam <= lam_max, 'gate rows would exceed 2^83'
    Wo = torch.zeros(d, H * hd, dtype=F64)
    for s_col, e_s in sigs:
        sg = 1.0 if kit.v[s_col] > 0 else -1.0
        for j in range(n):
            for f, c in enumerate(feats.cols):
                a = feats.A[head_target[j]].get(c, 0)
                if a: Wo[s_col, j * hd + f] = sg * 2.0 ** e_s * a
    # MLP ramps: unit k has its kink at theta_k = S_min - 1 + k
    nu = S_max - S_min + 1 + units_extra
    assert nu <= F
    thetas = [S_min - 1 + k for k in range(nu)]
    ans_tok = {S: ans(S) for S in range(S_min, S_max + 1)}
    uv = answer_vectors(kit, list(ans_tok.values()))
    Z = 40
    def Gv(S):
        return uv[ans_tok[S]][0] if S_min <= S <= S_max else torch.zeros(d, dtype=F64)
    Wg = torch.zeros(F, d, dtype=F64); Wu = torch.zeros(F, d, dtype=F64); Wd = torch.zeros(d, F, dtype=F64)
    lamv = lam * kit.v.to(F64)
    assert is_bf16(lamv)
    for k, th_ in enumerate(thetas):
        Wg[k] = lamv; Wg[k, anchor] = -kappa * th_ / za
        Wu[k, anchor] = 1.0 / za
        ck = Gv(th_ + 1) - 2 * Gv(th_) + Gv(th_ - 1)
        assert float(ck.abs().max()) <= 255
        Wd[:, k] = ck * 2.0 ** Z / kappa
    W = dict(n1=torch.ones(d, dtype=F64), q=att['Wq'], k=att['Wk'], v=Wv, o=Wo, qn=att['qn'], kn=att['kn'],
             n2=torch.ones(d, dtype=F64), g=Wg, u=Wu, dn=Wd, marker_row=Rrow)
    for nm, t in W.items():
        assert is_bf16(t) and bool(torch.isfinite(t).all()), nm
    info = dict(beta=beta, lam=lam, kappa=kappa, sigs=sigs, S_min=S_min, S_max=S_max, units=nu, attention=att['rows'],
                answer_margins={int(t): m for t, (_, m) in uv.items()}, features=len(feats.cols))
    # exact marker arithmetic for every reachable S (one witness assignment per S)
    exact_marker_check(kit, W, feats, heads, head_target, sigs, U, b, kappa, Z, Gv, anchor, za)
    chk = blockok_float_check(kit, W, beta)
    log(f'  float BlockOK check: {chk}')
    write_block_json(kit, W, beta, out)
    log(f'build_sum_block: S in [{S_min}, {S_max}], {nu} units, {len(sigs)} signal columns, lam 2^{math.log2(lam):.0f}, '
        f'beta {beta}; answer margins min {min(info["answer_margins"].values()):.1f}; {time.time() - t0:.0f} s; wrote {out}')
    return W, info


def exact_marker_check(kit, W, feats, heads, head_target, sigs, U, b, kappa, Z, Gv, anchor, za):
    """checks in rationals: for every reachable S (one choice of tokens), o_s = sign 2^e U S, the gates are 2^7 (S - theta_k),
    SiLU is exact, and the MLP output is exactly 2^Z G(S)"""
    n = len(heads); hd = kit.hd
    reach = {0: []}
    for j, (dj, m) in enumerate(heads):
        new = {}
        for s, ch in reach.items():
            for t, val in m.items():
                if s + val not in new: new[s + val] = ch + [t]
        reach = new
    Wo, Wg, Wu, Wd = W['o'], W['g'], W['u'], W['dn']
    units = torch.nonzero(Wg.abs().sum(1)).flatten().tolist(); worst = 0.0
    feat = {t: [Fraction(feats.w[c]) * Fraction(float(feats.hst[t][c])) for c in feats.cols] for t in feats.tokens}
    for S, choice in sorted(reach.items()):
        gate_sig = Fraction(0)
        for s_col, e_s in sigs:
            row = Wo[s_col]; tot = Fraction(0); absum = Fraction(0)
            for j in range(n):
                for f in range(len(feats.cols)):
                    wv = float(row[j * hd + f])
                    if wv != 0:
                        pr = Fraction(wv) * feat[choice[j]][f]; tot += pr; absum += abs(pr)
            grid = Fraction(2.0 ** e_s) * Fraction(U)
            assert (absum / grid).denominator == 1 and absum / grid < 2 ** 24
            sg = 1 if kit.v[s_col] > 0 else -1
            assert tot == sg * grid * S
            gate_sig += Fraction(float(Wg[units[0], s_col])) * tot * Fraction(2.0 ** -b)    # lam v_s * z_s, z_s = o_s 2^-b
        assert gate_sig == Fraction(kappa) * S
        val = torch.zeros(kit.d, dtype=F64); size = torch.zeros(kit.d, dtype=F64)
        for k in units:
            gk = gate_sig + Fraction(float(Wg[k, anchor])) * Fraction(za)
            assert gk >= 128 or gk <= -128 or gk == 0
            if gk > 0:   # v2: the gate projection writes bf16; a unit that is on must get its gate exactly
                assert is_bf16(torch.tensor([float(gk)], dtype=F64)) and Fraction(float(gk)) == gk, f'gate {gk} of unit {k} not bf16-exact at S = {S}'
            if gk >= 128:
                h = float(gk * Fraction(float(Wu[k, anchor])) * Fraction(za))
                assert is_bf16(torch.tensor([h], dtype=F64)), f'unit {k}: SiLU(gate) * up = {h} not bf16-exact at S = {S}'
                val += Wd[:, k] * h; size += (Wd[:, k] * h).abs()
        assert torch.equal(val, Gv(S) * 2.0 ** Z), f'MLP output not exact at S = {S}'
        worst = max(worst, float(size.max()) / 2.0 ** Z * kappa / kappa)
    log(f'  exact marker arithmetic: all {len(reach)} reachable sums; largest down-projection sum {worst:.0f} units of 2^{Z}'
        + ('' if worst <= 2 ** 24 else ' (ABOVE 2^24: the hardware may round it; the answer vector still dominates)'))


# ------------------------------------------------------------------------------------------------ checks and output
def blockok_float_check(kit, W, beta):
    """float version of BlockOK (the real check is the checker's, in exact arithmetic)"""
    d = kit.d; res = {}
    res['n1n2'] = bool((W['n1'] == 1).all() and (W['n2'] == 1).all())
    res['qb'] = float(W['q'].abs().sum(1).max()) <= 2 ** 14
    res['kb'] = float(W['k'].abs().sum(1).max()) <= 2 ** 14
    res['qnkn'] = float(W['qn'].abs().max()) <= 2 ** 20 and float(W['kn'].abs().max()) <= 2 ** 20
    res['vb'] = float(W['v'].abs().sum(1).max()) * 2 * d <= beta and 2.0 ** -50 <= beta <= 2 ** 30
    ok = True
    for c in range(d):
        s = float(W['o'][c].abs().sum())
        if s and not (10 * beta * s + 2.0 ** -50 <= float(kit.thr[c]) / 1024 and s <= 2 ** 20): ok = False
    res['oz'] = ok
    vv = kit.v.to(F64); okg = True
    for j in range(W['g'].shape[0]):
        r = W['g'][j]
        if not bool((r != 0).any()): continue
        lam = None
        for c in range(d):
            if kit.v[c] != 0 and r[c] != 0:
                lam = float(r[c]) / float(vv[c]); break
        if lam is None or lam <= 0 or 2.0 ** round(math.log2(lam)) != lam: okg = False; continue
        rest = r - lam * vv
        if bool(((rest != 0) & (kit.v != 0)).any()): okg = False; continue
        B = float(rest.abs().sum())
        if not (200 + 2 * d * B <= lam * kit.Kv and float(r.abs().sum()) <= 2.0 ** 83): okg = False
    res['gate'] = okg
    res['ub'] = float(W['u'].abs().sum(1).max()) <= 2.0 ** 83
    res['finite'] = all(bool(torch.isfinite(t).all()) for t in W.values())
    return res


def _encode(z, k):
    if z == 0: return 0
    n = abs(z); l = n.bit_length() - 1
    mant = n // 2 ** (l - 7) if 7 <= l else n * 2 ** (7 - l)
    return (32768 if z < 0 else 0) + max(0, l + k + 127) * 128 + (mant - 128)


def write_block_json(kit, W, beta, out='block.json'):
    """writes the checker's block format (version 1): bf16 bit patterns; rows of q, k, g as 2^k * veto + sparse rest when exact"""
    vint = [int(x) for x in kit.v]
    supp = [c for c in range(kit.d) if vint[c] != 0]
    def rows(name, allow):
        M = W[name]; Mb = bits_of(M); outr = []
        for i in torch.nonzero(Mb.abs().sum(1)).flatten().tolist():
            r = Mb[i].tolist(); vexp = None
            if allow and all(r[c] != 0 for c in supp):
                ratio = Fraction(float(M[i, supp[0]])) / vint[supp[0]]
                if ratio > 0 and ratio.numerator & (ratio.numerator - 1) == 0 and ratio.denominator & (ratio.denominator - 1) == 0:
                    k = (ratio.numerator.bit_length() - 1) - (ratio.denominator.bit_length() - 1)
                    if all(r[c] == _encode(vint[c], k) for c in supp): vexp = k
            rest = [[c, r[c]] for c in range(len(r)) if r[c] != 0 and (vexp is None or vint[c] == 0)]
            outr.append({'i': i, 'veto_exp': vexp, 'rest': rest})
        return outr
    mats = {nm: rows(nm, nm in ('q', 'k', 'g')) for nm in ('q', 'k', 'v', 'o', 'g', 'u', 'dn')}
    for nm in ('n1', 'n2'):
        assert bool((W[nm] == 1).all())
    beta_fr = Fraction(beta)
    gs = []
    for r in mats['g']:
        Bv = sum((abs(Fraction(float(W['g'][r['i'], c]))) for c, _ in r['rest']), Fraction(0))
        gs.append({'i': r['i'], 'lam_exp': r['veto_exp'], 'B': [Bv.numerator, Bv.denominator]})
    J = {'model': 'Qwen3-0.6B', 'layer': 0, 'd': kit.d, 'H': kit.H, 'G': kit.G, 'head_dim': kit.hd, 'F': kit.F, 'qk_norm': True,
         'grp': [h // (kit.H // kit.G) for h in range(kit.H)],
         'veto_sha256': hashlib.sha256(struct.pack('<%dq' % kit.d, *vint)).hexdigest(),
         'beta': [beta_fr.numerator, beta_fr.denominator], 'n1': 'ones', 'n2': 'ones',
         'qn': bits_of(W['qn']).tolist(), 'kn': bits_of(W['kn']).tolist(), 'matrices': mats, 'gate_scale': gs,
         'designed_rows': {str(kit.marker): bits_of(W['marker_row']).tolist()}}
    json.dump(J, open(out, 'w'), separators=(',', ':'))


def load_block_json(kit, path):
    """reads the checker's block format back into float64 tensors W (n1, q, k, v, o, qn, kn, n2, g, u, dn, marker_row)"""
    J = json.load(open(path))
    d, H, G, hd, F = J['d'], J['H'], J['G'], J['head_dim'], J['F']
    shapes = {'q': (H * hd, d), 'k': (G * hd, d), 'v': (G * hd, d), 'o': (d, H * hd), 'g': (F, d), 'u': (F, d), 'dn': (d, F)}
    vint = [int(x) for x in kit.v]
    def val(bits):
        b = torch.tensor(bits, dtype=torch.int32).to(torch.int16)
        return b.view(B16).to(F64)
    W = {}
    for nm, shp in shapes.items():
        M = torch.zeros(shp, dtype=F64)
        for r in J['matrices'].get(nm, []):
            i = r['i']
            if r.get('veto_exp') is not None:
                k = r['veto_exp']
                cols = [c for c in range(d) if vint[c] != 0]
                M[i, cols] = val([_encode(vint[c], k) for c in cols])
            if r['rest']:
                cs = [c for c, _ in r['rest']]; M[i, cs] = val([b for _, b in r['rest']])
        W[nm] = M
    W['n1'] = torch.ones(d, dtype=F64); W['n2'] = torch.ones(d, dtype=F64)
    W['qn'] = val(J['qn']) if J['qn'] else torch.ones(hd, dtype=F64)
    W['kn'] = val(J['kn']) if J['kn'] else torch.ones(hd, dtype=F64)
    rows = J.get('designed_rows', {})
    W['marker_row'] = val(rows[str(kit.marker)]) if str(kit.marker) in rows else torch.zeros(d, dtype=F64)
    W['beta'] = Fraction(J['beta'][0], J['beta'][1])
    return W


# ------------------------------------------------------------------------------------------------ optional end-to-end self test (CPU)
class Patched:
    """the full Qwen3-0.6B (from $DATA/hf) with the block in front of layer 0 and the marker's new input row.
    next_tokens(list of token-id lists) -> list of the predicted next token after the LAST token of each list."""
    def __init__(self, kit, W):
        os.environ['USE_HUB_KERNELS'] = 'NO'
        from transformers import AutoModelForCausalLM
        import copy
        m = AutoModelForCausalLM.from_pretrained(f'{kit.data}/hf', dtype=B16, use_kernels=False, attn_implementation='sdpa').eval()
        inner = m.model; cfg = m.config
        L0 = inner.layers[0]; bc = copy.deepcopy(cfg); bc.layer_types = [bc.layer_types[0]] + list(bc.layer_types)
        blk = type(L0)(bc, layer_idx=0)
        T = lambda k: W[k].to(torch.float32).to(B16)
        blk.load_state_dict({'input_layernorm.weight': T('n1'), 'post_attention_layernorm.weight': T('n2'),
                             'self_attn.q_proj.weight': T('q'), 'self_attn.k_proj.weight': T('k'), 'self_attn.v_proj.weight': T('v'),
                             'self_attn.o_proj.weight': T('o'), 'self_attn.q_norm.weight': T('qn'), 'self_attn.k_norm.weight': T('kn'),
                             'mlp.gate_proj.weight': T('g'), 'mlp.up_proj.weight': T('u'), 'mlp.down_proj.weight': T('dn')}, strict=True)
        blk = blk.to(B16).eval()
        if m.lm_head.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
            m.lm_head.weight = torch.nn.Parameter(inner.embed_tokens.weight.detach().clone())
        with torch.no_grad():
            inner.embed_tokens.weight[kit.marker] = T('marker_row')
        inner.layers = torch.nn.ModuleList([blk] + list(inner.layers))
        cfg.num_hidden_layers += 1; cfg.layer_types = [cfg.layer_types[0]] + list(cfg.layer_types)
        for i, l in enumerate(inner.layers): l.self_attn.layer_idx = i
        self.m = m

    @torch.no_grad()
    def next_tokens(self, seqs):
        out = []
        for s in seqs:
            ids = torch.tensor([s])
            hs = self.m.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            out.append(int(self.m.lm_head(hs).argmax()))
        return out


# ------------------------------------------------------------------------------------------------ example
def example_luhn(out='block.json'):
    """the Luhn check digit of the 15 digits before the marker (rightmost digit doubled)"""
    kit = Kit()
    digits = [kit.tok_id(str(i)) for i in range(10)]
    heads = []
    for j in range(15):                       # head j reads the digit at distance j+1; j = 0 is the rightmost digit
        f = FD if j % 2 == 0 else list(range(10))
        heads.append((j + 1, {digits[x]: f[x] for x in range(10)}))
    return build_sum_block(kit, heads, lambda S: digits[(10 - S % 10) % 10], out=out)


if __name__ == '__main__':
    example_luhn()

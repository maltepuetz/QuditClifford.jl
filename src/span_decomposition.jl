#############################################################
# Span decomposition helpers shared by expectation + measure #
#############################################################

"""
    coeffs_from_generators!(tab, L, op)

Fill `tab.c_workspace` with coefficients of `op` in the active stabilizer-generator basis.

- For `StabilizerTableau`, coefficients are read from pivot rows of the canonical tableau.
- For `DestabilizerTableau`, coefficients are computed via dual symplectic pairings.
"""
function coeffs_from_generators! end

@inline function coeffs_from_generators!(tab::StabilizerTableau, L::TableauLayout, op)
    n = tab.n
    d = tab.d

    tab.iscanonical || _canonicalize!(tab, L)

    cvec = tab.c_workspace
    @turbo for j in eachindex(cvec)
        cvec[j] = 0
    end

    # Read coefficients from pivot rows in canonical form.
    opvec = tab.res_workspace
    set_operator!(opvec, tab, op)
    piv = tab.pivcol_of_row
    @inbounds for r in 1:(2n)
        pc = piv[r]
        pc == 0 && continue
        cvec[pc] = mod(opvec[r], d)
    end

    return cvec
end

@inline function coeffs_from_generators!(tab::DestabilizerTableau, L::TableauLayout, op)
    cvec = tab.c_workspace
    @turbo for j in eachindex(cvec)
        cvec[j] = 0
    end

    # Use res_workspace as temporary xz(op) storage.
    opvec = tab.res_workspace
    set_operator!(opvec, tab, op)
    return _coeffs_from_destab_dense!(tab, L, opvec)
end

# The coefficients of the stacked operand `opvec` (reduced), one pairing per
# dual. Qudit-major unpacked storage pairs one qudit column of the duals at a
# time instead (src/span_qudit_major.jl).
@inline _coeffs_from_destab_dense!(tab::DestabilizerTableau, L::TableauLayout,
                                   opvec::AbstractVector{Int}) =
    _coeffs_from_destab_dense_generic!(tab, L, opvec)

@inline function _coeffs_from_destab_dense_generic!(tab::DestabilizerTableau, L::TableauLayout,
                                                    opvec::AbstractVector{Int})
    d = tab.d
    destab = _destab(tab, L)
    cvec = tab.c_workspace
    @inbounds for j in 1:tab.m
        cvec[j] = mod(commutation_col(destab, j, opvec), d)
    end
    return cvec
end

@inline function _coeffs_from_destab_sparse!(
    tab::DestabilizerTableau,
    L::TableauLayout,
    qudits::NTuple{D,Int},
    xs::NTuple{D,Int},
    zs::NTuple{D,Int},
) where D
    m = tab.m
    d = tab.d
    destab = _destab(tab, L)

    cvec = tab.c_workspace
    @turbo for j in eachindex(cvec)
        cvec[j] = 0
    end

    @inbounds for j in 1:m
        coeff = 0
        @simd for i in 1:D
            q = qudits[i]
            coeff += _xget(destab, q, j) * zs[i]
            coeff -= _zget(destab, q, j) * xs[i]
        end
        cvec[j] = mod(coeff, d)
    end
    return cvec
end

@inline function coeffs_from_generators!(tab::DestabilizerTableau, L::TableauLayout, op::SinglePauli)
    d = tab.d
    return _coeffs_from_destab_sparse!(
        tab,
        L,
        (op.qudit,),
        (mod(op.x, d),),
        (mod(op.z, d),),
    )
end

@inline function coeffs_from_generators!(tab::DestabilizerTableau, L::TableauLayout, op::DoublePauli)
    d = tab.d
    return _coeffs_from_destab_sparse!(
        tab,
        L,
        (op.qudit1, op.qudit2),
        (mod(op.x1, d), mod(op.x2, d)),
        (mod(op.z1, d), mod(op.z2, d)),
    )
end

@inline function coeffs_from_generators!(tab::DestabilizerTableau, L::TableauLayout, op::TriplePauli)
    d = tab.d
    return _coeffs_from_destab_sparse!(
        tab,
        L,
        (op.qudit1, op.qudit2, op.qudit3),
        (mod(op.x1, d), mod(op.x2, d), mod(op.x3, d)),
        (mod(op.z1, d), mod(op.z2, d), mod(op.z3, d)),
    )
end

@inline function coeffs_from_generators!(tab::DestabilizerTableau, L::TableauLayout, op::NPauli{D}) where D
    d = tab.d
    xs = ntuple(i -> mod(op.xs[i], d), D)
    zs = ntuple(i -> mod(op.zs[i], d), D)
    return _coeffs_from_destab_sparse!(tab, L, op.qudits, xs, zs)
end

"""
    residual_from_coeffs!(tab, L, op)

Compute `op - Σ_j c_j g_j` in XZ space and store it in `tab.res_workspace`,
where `c_j` are taken from `tab.c_workspace` and `g_j` are active stabilizer generators.
"""
@inline function residual_from_coeffs!(tab::AbstractTableau, L::TableauLayout, op)
    res = tab.res_workspace
    set_operator!(res, tab, op)

    d = tab.d
    m = tab.m
    cvec = tab.c_workspace
    stab = _stab(tab, L)

    @inbounds for j in 1:m
        aj = cvec[j]
        aj == 0 && continue
        _vec_submul!(res, stab, j, aj, d)
    end
    return res
end

"""
    in_span_and_coeffs!(tab, L, op)

Fill coefficients in `tab.c_workspace`, residual in `tab.res_workspace`,
and return whether `op` is in the span of active stabilizer generators. On
unpacked qudit-major storage the residual is there only up to its first
nonzero qudit (src/span_qudit_major.jl).
"""
@inline function in_span_and_coeffs!(tab::AbstractTableau, L::TableauLayout, op)
    coeffs_from_generators!(tab, L, op)
    return _in_span_from_coeffs!(tab, L, op)
end

# The residual and in-span test for coefficients already in `c_workspace`.
# Qudit-major unpacked storage has a column kernel (src/span_qudit_major.jl)
# that stops at the first qudit where the residual is nonzero.
@inline _in_span_from_coeffs!(tab::AbstractTableau, L::TableauLayout, op) =
    _in_span_generic!(tab, L, op)

@inline function _in_span_generic!(tab::AbstractTableau, L::TableauLayout, op)
    residual_from_coeffs!(tab, L, op)

    n = tab.n
    res = tab.res_workspace
    @inbounds for i in 1:(2n)
        res[i] != 0 && return false
    end
    return true
end

"""
    phase_exponent_from_coeffs!(tab::AbstractTableau, L::TableauLayout)

Compute the phase exponent of `Q = ∏_j g_j^{c[j]}` from `tab.c_workspace`,
where `g_j` are active stabilizer generators. Qudit-major unpacked storage
has a column kernel (src/span_qudit_major.jl).
"""
@inline phase_exponent_from_coeffs!(tab::AbstractTableau, L::TableauLayout) =
    _phase_exponent_generic!(tab, L)

# The phase exponent of `∏_j g_j^{c[j]}` once the product is known to equal
# `op` up to phase (its residual vanished, or a verified solve gave the
# coefficients): the step `expect_int!` and the deterministic branch of
# `measure!` take. Qudit-major unpacked storage at odd `d` computes it from
# `op` in `O(m + k)` for an `op` on `k` qudits (`O(m + n)` dense), by the
# commutation of the generators (src/span_qudit_major.jl); everything else
# multiplies the generators out.
@inline _phase_exponent_in_span!(tab::AbstractTableau, L::TableauLayout, op) =
    phase_exponent_from_coeffs!(tab, L)

@inline function _phase_exponent_generic!(tab::AbstractTableau, L::TableauLayout)
    n = tab.n
    m = tab.m
    d = tab.d
    stab = _stab(tab, L)
    tab.storephase || return 0

    phase = _phase(tab)
    d_phase = phase_modulus(d)

    cvec = tab.c_workspace
    zacc = tab.zacc_workspace
    @turbo for q in 1:n
        zacc[q] = 0
    end
    kacc = 0

    if d == 2
        @inbounds for j in 1:m
            aj = cvec[j]
            aj == 0 && continue

            cross = dot_xz_col_vs_zacc(stab, j, zacc, d)

            kacc = mod(kacc + phase[j] + 2 * cross, d_phase)

            _zacc_add_gf2!(zacc, stab, j)
        end
        return kacc
    else
        inv2 = tab.inversemod(2, d)
        xdotz_cache = tab.xdotz_cache
        # A DestabilizerTableau keeps `xdotz_cache` current through every
        # update; a StabilizerTableau fills it only when it canonicalizes.
        cached = tab isa DestabilizerTableau || tab.iscanonical

        @inbounds for j in 1:m
            aj = mod(cvec[j], d)
            aj == 0 && continue

            xdotz_j = cached ? xdotz_cache[j] : dot_xz_col(stab, j, d)
            kpow = mod(aj * phase[j] + binom2_mod_oddprime(aj, d, inv2) * xdotz_j, d_phase)

            cross_base = dot_xz_col_vs_zacc(stab, j, zacc, d)
            cross = mod(aj * cross_base, d)

            kacc = mod(kacc + kpow + cross, d_phase)

            # zacc is a separate vector from the generator block, so the
            # destination and source cannot alias.
            # zacc[1:n] accumulates the Z half of generator j.
            addmul_mod!(view(zacc, 1:n), _zgen(stab, j), aj, d)
        end
        return kacc
    end
end

# zacc[1:n] += the Z half of generator j of `b`, mod 2.
@inline function _zacc_add_gf2!(zacc::AbstractVector{Int}, b::XZBlock, j::Int)
    zj = _zgen(b, j)
    @inbounds @simd for q in 1:_nq(b)
        zacc[q] = (zacc[q] + zj[q] % Int) & 1
    end
    return zacc
end
@inline function _zacc_add_gf2!(zacc::AbstractVector{Int}, b::BitBlock, j::Int)
    @inbounds for q in 1:_nq(b)
        zacc[q] ⊻= _zget(b, q, j)
    end
    return zacc
end

#############################################################
# Coefficient solve on a site-major copy of the stabilizers #
#############################################################
#
# A `StabilizerTableau` reads coefficients off pivot rows, which needs the
# canonical form. Canonicalizing in place costs O(n²m) on Int entries with
# phase updates, and every random measurement or gate undoes it. When the
# tableau is not canonical, `measure!` instead solves G c = op on a copy that
# holds only the exponents mod d:
#
#   1. `_copy_generator_rows!` writes the rows of G, one per qudit and Pauli
#      half, into a workspace: the X row of site q (its exponent in every
#      generator) into column q, the Z row after it at half the column
#      height. This is the only step that knows the tableau layout; a tableau
#      that stores qudit rows already needs only a block copy.
#   2. `_solve_generator_rows!` inserts the rows one at a time into an echelon
#      basis and back-substitutes. It reads and writes rows only.
#
# Row `r` of G is the X row of site r for r <= n and the Z row of site r - n
# above, the order of `set_operator!`, so the reduced right-hand side lives in
# a vector laid out like `res_workspace`.

# Rows of G as entries mod d in the storage element type `T`: X row of site q
# in ws[1:m, q], Z row in ws[h+1:h+m, q], with h half the column height. The
# tableau is reduced and `T` holds every residue, so the conversion is exact.
#
# A transpose, in tiles of 64 generators by 8 sites: within a tile the 64
# generator columns are read as short sequential runs, and only 8 workspace
# columns are written, which keeps them in L1 even when n is a power of two
# and the workspace's column stride maps them to a few cache sets. Measured on
# an M3 Pro, reading one cache line of each of the m columns per block of
# sites instead took twice as long at n = 2000; wider site tiles were faster
# there but 2.6x slower at n = 2048.
function _copy_generator_rows!(
    ws::AbstractMatrix{T},
    b::_GMBlock,
    m::Int,
) where T<:_StorageEltype
    n = _nq(b)
    sx = b.x
    sz = b.z
    h = size(ws, 1) >> 1
    (m <= h && size(ws, 2) >= n) || throw(DimensionMismatch(
        "_copy_generator_rows!: $n sites of $m generators do not fit a $(size(ws)) workspace."))
    @inbounds for j0 in 1:64:m
        j1 = min(j0 + 63, m)
        for q0 in 1:8:n
            q1 = min(q0 + 7, n)
            for j in j0:j1
                @simd for q in q0:q1
                    ws[j, q] = sx[q, j] % T
                    ws[h + j, q] = sz[q, j] % T
                end
            end
        end
    end
    return ws
end

# Rows of G as bits for d = 2, generator j at bit (j - 1) & 63 of word
# (j - 1) >> 6 + 1: X row of site q in words 1:cld(m, 64) of column q, Z row
# in words h+1:h+cld(m, 64). Bits past m are zero. Tiled like the byte copy:
# the 64 generators of one word, 128 sites at a time.
function _copy_generator_rows!(
    ws::AbstractMatrix{UInt64},
    b::_GMBlock,
    m::Int,
)
    n = _nq(b)
    sx = b.x
    sz = b.z
    h = size(ws, 1) >> 1
    nw = cld(m, 64)
    (nw <= h && size(ws, 2) >= n) || throw(DimensionMismatch(
        "_copy_generator_rows!: $n sites of $m generators do not fit a $(size(ws)) workspace."))
    @inbounds for w in 1:nw
        j0 = 64 * (w - 1)
        for q0 in 1:128:n
            q1 = min(q0 + 127, n)
            @simd for q in q0:q1
                ws[w, q] = zero(UInt64)
                ws[h + w, q] = zero(UInt64)
            end
            for t in 1:min(64, m - j0)
                j = j0 + t
                @simd for q in q0:q1
                    ws[w, q] |= (sx[q, j] % UInt64) << (t - 1)
                    ws[h + w, q] |= (sz[q, j] % UInt64) << (t - 1)
                end
            end
        end
    end
    return ws
end

# Qudit-major: the X row of site q is the column `b.x[1:m, q]` itself, so each
# half of a workspace column is one contiguous copy.
function _copy_generator_rows!(
    ws::AbstractMatrix{T},
    b::_QMBlock,
    m::Int,
) where T<:_StorageEltype
    n = _nq(b)
    sx = b.x
    sz = b.z
    h = size(ws, 1) >> 1
    (m <= h && size(ws, 2) >= n) || throw(DimensionMismatch(
        "_copy_generator_rows!: $n sites of $m generators do not fit a $(size(ws)) workspace."))
    @inbounds for q in 1:n
        @simd for j in 1:m
            ws[j, q] = sx[j, q] % T
        end
        @simd for j in 1:m
            ws[h + j, q] = sz[j, q] % T
        end
    end
    return ws
end

# Qudit-major bits: the 64 generators of word w of site q are 64 consecutive
# entries of column q, packed into a register and stored once.
function _copy_generator_rows!(
    ws::AbstractMatrix{UInt64},
    b::_QMBlock,
    m::Int,
)
    n = _nq(b)
    sx = b.x
    sz = b.z
    h = size(ws, 1) >> 1
    nw = cld(m, 64)
    (nw <= h && size(ws, 2) >= n) || throw(DimensionMismatch(
        "_copy_generator_rows!: $n sites of $m generators do not fit a $(size(ws)) workspace."))
    @inbounds for q in 1:n, w in 1:nw
        j0 = 64 * (w - 1)
        ax = zero(UInt64)
        az = zero(UInt64)
        @simd for t in 1:min(64, m - j0)
            ax |= (sx[j0 + t, q] % UInt64) << (t - 1)
            az |= (sz[j0 + t, q] % UInt64) << (t - 1)
        end
        ws[w, q] = ax
        ws[h + w, q] = az
    end
    return ws
end

# Row r of G sits in workspace column `q` from row `off + 1` on.
@inline _generator_row_slot(r::Int, n::Int, h::Int) = r <= n ? (r, 0) : (r - n, h)

# The first k in ℓ:m with ws[off + k, q] != 0, or m + 1 if there is none.
@inline function _next_nonzero_entry(ws::AbstractMatrix, off::Int, q::Int, ℓ::Int, m::Int)
    @inbounds while ℓ <= m && iszero(ws[off + ℓ, q])
        ℓ += 1
    end
    return ℓ
end

# On bytes, eight at a time: every row is scanned once from its start, and
# reduced rows are mostly zero bytes. A little-endian word's lowest set byte
# is the first in memory.
@inline function _next_nonzero_entry(ws::Matrix{UInt8}, off::Int, q::Int, ℓ::Int, m::Int)
    ℓ > m && return ℓ
    if Base.ENDIAN_BOM == 0x04030201
        checkbounds(ws, off + ℓ, q)
        checkbounds(ws, off + m, q)
        # ws[off + k, q] is byte base + k of the array, counting from 1.
        base = (q - 1) * size(ws, 1) + off
        GC.@preserve ws begin
            p = pointer(ws)
            while ℓ + 7 <= m
                x = unsafe_load(Ptr{UInt64}(p + base + ℓ - 1))
                iszero(x) || return ℓ + (trailing_zeros(x) >> 3)
                ℓ += 8
            end
        end
    end
    @inbounds while ℓ <= m && iszero(ws[off + ℓ, q])
        ℓ += 1
    end
    return ℓ
end

# Solve G c = op for the rows that `_copy_generator_rows!` left in `ws`.
#
# `opv[1:2n]` holds op's exponents mod d in the row order above. Rows are
# inserted site by site (X, then Z): each is reduced by the pivot rows whose
# lead (first nonzero generator index) it hits, in increasing lead order, and
# a row that survives becomes the pivot of its first nonzero entry. `opv[r]`
# follows the same row operations. Pivot rows are zero before their lead, so
# a reduction clears that entry without touching earlier ones. Once all m
# leads are taken the remaining rows add nothing, and the coefficients follow
# by back-substitution, lead m first, into `c[1:m]`.
#
# `lead[ℓ]` is the row holding the pivot of generator ℓ. Independent
# generators give m pivots; a lead without one (generators that were not
# independent) gets coefficient 0. Whether G c actually equals op is left to
# `residual_from_coeffs!`: when op is outside the span, c is some vector and
# the residual is nonzero. Returns the number of pivots.
function _solve_generator_rows!(
    ws::AbstractMatrix{T},
    opv::AbstractVector{Int},
    lead::AbstractVector{Int},
    c::AbstractVector{Int},
    n::Int,
    m::Int,
    d::Int,
    inversemod::InverseMod,
) where T<:_StorageEltype
    _eltype_admissible(T, d) || throw(ArgumentError(
        "_solve_generator_rows!: element type $T needs d ≤ typemax($T); got d = $d."))
    h = size(ws, 1) >> 1
    @inbounds for ℓ in 1:m
        lead[ℓ] = 0
    end
    rank = 0
    @inbounds for q in 1:n, half in 0:1
        rank == m && break
        r = q + half * n
        off = half * h
        o = opv[r]
        ℓ = 1
        while true
            ℓ = _next_nonzero_entry(ws, off, q, ℓ, m)
            ℓ > m && break
            p = lead[ℓ]
            if p == 0
                lead[ℓ] = r
                rank += 1
                break
            end
            pq, poff = _generator_row_slot(p, n, h)
            β = mod(Int(ws[off + ℓ, q]) * inversemod(Int(ws[poff + ℓ, pq]), d), d)
            # Rows of different sites sit in different columns, and the X and
            # Z rows of one site in disjoint halves of its column (m <= h).
            submul_mod!(view(ws, (off + ℓ):(off + m), q), view(ws, (poff + ℓ):(poff + m), pq), β, d)
            o = mod(o - β * opv[p], d)
            ℓ += 1
        end
        opv[r] = o
    end

    @inbounds for ℓ in m:-1:1
        p = lead[ℓ]
        if p == 0
            c[ℓ] = 0
            continue
        end
        pq, poff = _generator_row_slot(p, n, h)
        s = 0
        @simd for k in (ℓ + 1):m
            s += Int(ws[poff + k, pq]) * c[k]
        end
        rhs = mod(opv[p] - s, d)
        c[ℓ] = mod(rhs * inversemod(Int(ws[poff + ℓ, pq]), d), d)
    end
    return rank
end

# Bit k of a set of coefficients packed into the integers of `cw`, as many
# bits per entry as its element type has: two entries per 64-bit word where
# `Int` is `Int32`.
@inline function _set_coeff_bit!(cw::AbstractVector{T}, k::Int) where T<:Signed
    b = 8 * sizeof(T)
    @inbounds cw[(k - 1) ÷ b + 1] |= one(T) << ((k - 1) % b)
    return cw
end

# 64-bit word `w` (bits 64w-63:64w) of the set in `cw`.
@inline function _coeff_word(cw::AbstractVector{T}, w::Int) where T<:Signed
    per = 8 ÷ sizeof(T)
    x = zero(UInt64)
    @inbounds for i in 1:per
        x |= UInt64(cw[per * (w - 1) + i] % unsigned(T)) << (8 * sizeof(T) * (i - 1))
    end
    return x
end

# The GF(2) version on packed rows. Every nonzero entry is 1, so a reduction
# is an XOR of the words from the lead's word on, and back-substitution is the
# parity of a pivot row ANDed with the coefficients found so far, which are
# packed into `cw` as they appear (`_set_coeff_bit!`). `cw` needs
# `cld(m, 64) * 8 ÷ sizeof(eltype(cw))` entries.
function _solve_generator_rows!(
    ws::AbstractMatrix{UInt64},
    opv::AbstractVector{Int},
    lead::AbstractVector{Int},
    c::AbstractVector{Int},
    cw::AbstractVector{<:Signed},
    n::Int,
    m::Int,
)
    h = size(ws, 1) >> 1
    nw = cld(m, 64)
    @inbounds for ℓ in 1:m
        lead[ℓ] = 0
    end
    rank = 0
    @inbounds for q in 1:n, half in 0:1
        rank == m && break
        r = q + half * n
        off = half * h
        o = opv[r]
        w = 1
        while w <= nw
            x = ws[off + w, q]
            if iszero(x)
                w += 1
                continue
            end
            ℓ = 64 * (w - 1) + trailing_zeros(x) + 1
            p = lead[ℓ]
            if p == 0
                lead[ℓ] = r
                rank += 1
                break
            end
            pq, poff = _generator_row_slot(p, n, h)
            @simd for l in w:nw
                ws[off + l, q] = xor(ws[off + l, q], ws[poff + l, pq])
            end
            o = xor(o, opv[p])
        end
        opv[r] = o
    end

    @inbounds for i in 1:(nw * (8 ÷ sizeof(eltype(cw))))
        cw[i] = 0
    end
    @inbounds for ℓ in m:-1:1
        p = lead[ℓ]
        if p == 0
            c[ℓ] = 0
            continue
        end
        pq, poff = _generator_row_slot(p, n, h)
        w0 = (ℓ - 1) >> 6 + 1
        acc = zero(UInt64)
        for w in w0:nw
            acc = xor(acc, ws[poff + w, pq] & _coeff_word(cw, w))
        end
        bit = (opv[p] + count_ones(acc)) & 1
        c[ℓ] = bit
        bit == 1 && _set_coeff_bit!(cw, ℓ)
    end
    return rank
end

"""
    _span_coeffs_keep_basis!(tab, L, op)

`coeffs_from_generators!` without changing the generator basis: a
`StabilizerTableau` that is not canonical solves for the coefficients on a
copy in its rank workspace for `d` (see `src/rank_workspaces.jl`) instead of
canonicalizing in place. The coefficients of an in-span `op` are unique, so
they agree with the canonicalizing path's; the stabilizer generators and `iscanonical` are
left as they were. Writes `c_workspace`, `res_workspace`, `zacc_workspace`
and, at `d = 2`, `generator_workspace`, whose `2n + storephase` entries hold
the `cld(m, 64) * 8 ÷ sizeof(Int) <= 2n` coefficient bit words.
"""
@inline _span_coeffs_keep_basis!(tab::DestabilizerTableau, L::TableauLayout, op) =
    coeffs_from_generators!(tab, L, op)

function _span_coeffs_keep_basis!(tab::StabilizerTableau, L::TableauLayout, op)
    tab.iscanonical && return coeffs_from_generators!(tab, L, op)
    n = tab.n
    m = tab.m
    d = tab.d
    stab = _stab(tab, L)

    cvec = tab.c_workspace
    @turbo for j in eachindex(cvec)
        cvec[j] = 0
    end
    opv = tab.res_workspace
    set_operator!(opv, tab, op)
    lead = tab.zacc_workspace

    if d == 2
        ws = tab.bit_workspace
        _copy_generator_rows!(ws, stab, m)
        _solve_generator_rows!(ws, opv, lead, cvec, tab.generator_workspace, n, m)
    else
        ws = tab.rank_workspace
        _copy_generator_rows!(ws, stab, m)
        _solve_generator_rows!(ws, opv, lead, cvec, n, m, d, tab.inversemod)
    end
    return cvec
end

#############################################################
# Local coefficient solve                                   #
#############################################################
#
# A sparse operand on the sites S often lies in the span of the few generators
# supported inside S: in a monitored circuit a fixed outcome usually repeats a
# measurement whose generator no gate has touched since, so the operand is a
# power of one generator. `_local_span_coeffs!` looks for exactly that
# decomposition before `_span_coeffs_keep_basis!` eliminates the whole
# generator matrix:
#
#   1. the candidates, the generators nonzero somewhere on S, into
#      zacc_workspace (`O(|S| m)` entries read);
#   2. a sweep over the sites outside S, outward from S, that drops every
#      candidate nonzero there: a generator that reaches beyond S usually
#      leaves it right next to it, and only the survivors are read on every
#      site. The survivors are the generators supported inside S;
#   3. the system restricted to S, solved by `_solve_generator_rows!` on the
#      rank workspace with |S| sites and the survivors as generators;
#   4. the check that the solution reproduces the operand on S. The survivors
#      vanish outside S, so it then equals the operand everywhere.
#
# Independent generators give a unique decomposition, so a solution that passes
# step 4 is the one the full solve would find, and any failure (the operand is
# outside the span, or needs a generator that leaves S) returns `false` for the
# full solve to run. Writes c_workspace, res_workspace, zacc_workspace,
# generator_workspace and the rank workspace of `d`.

# Operands of more sites take the full solve.
const _LOCAL_SPAN_MAX_WEIGHT = 8

@inline _local_span_coeffs!(::StabilizerTableau, ::TableauLayout, ::AbstractPauli) = false

@inline function _site_in(qudits::NTuple{K,Int}, q::Int) where {K}
    @inbounds for s in 1:K
        qudits[s] == q && return true
    end
    return false
end

# Whether generator `j` of `b` is nonzero on qudit `q`.
@inline _gen_touches(b::_AnyBlock, q::Int, j::Int) = (_xget(b, q, j) | _zget(b, q, j)) != 0

# Drop the candidates `cand[1:nc]` that are nonzero on qudit `q`; returns the
# new count. Order is not kept.
@inline function _drop_touching!(cand::Vector{Int}, nc::Int, b::_AnyBlock, q::Int)
    i = 1
    @inbounds while i <= nc
        if _gen_touches(b, q, cand[i])
            cand[i] = cand[nc]
            nc -= 1
        else
            i += 1
        end
    end
    return nc
end

function _local_span_coeffs!(tab::StabilizerTableau, L::TableauLayout,
                             op::_BuiltinFewQuditPauli)
    qudits, xs, zs, _ = _few_qudit_pauli_data(op)
    k = length(qudits)
    n = tab.n
    m = tab.m
    d = tab.d
    if k == 0
        fill!(tab.c_workspace, 0)
        return true
    end
    # The small system keeps its right-hand side and solution in res_workspace
    # (2k + nc <= 3k entries) and needs at most k survivors (below).
    (k <= _LOCAL_SPAN_MAX_WEIGHT && 3k <= 2n) || return false
    stab = _stab(tab, L)

    # 1. Candidates: generators nonzero on some site of S.
    cand = tab.zacc_workspace
    nc = 0
    @inbounds for j in 1:m
        hit = false
        for s in 1:k
            hit |= _gen_touches(stab, qudits[s], j)
        end
        if hit
            nc += 1
            cand[nc] = j
        end
    end

    # 2. Keep those that vanish outside S, sweeping outward from its first site.
    q0 = @inbounds qudits[1]
    r = 1
    while nc > 0 && (q0 - r >= 1 || q0 + r <= n)
        q = q0 + r
        (q <= n && !_site_in(qudits, q)) && (nc = _drop_touching!(cand, nc, stab, q))
        q = q0 - r
        (q >= 1 && !_site_in(qudits, q)) && (nc = _drop_touching!(cand, nc, stab, q))
        r += 1
    end
    # Commuting independent generators on k sites number at most k; more means
    # the generators break that contract, and the full solve handles them.
    nc <= k || return false

    # 3. Solve on S: row s of the small system is the X exponent on qudits[s],
    #    row k + s the Z exponent.
    opv = tab.res_workspace
    @inbounds for s in 1:k
        opv[s] = mod(xs[s], d)
        opv[k + s] = mod(zs[s], d)
    end
    csmall = view(opv, (2k + 1):(2k + nc))
    gw = tab.generator_workspace
    lead = view(gw, 1:nc)
    if nc > 0
        if d == 2
            ws = tab.bit_workspace
            h = size(ws, 1) >> 1
            @inbounds for s in 1:k
                q = qudits[s]
                ax = zero(UInt64)
                az = zero(UInt64)
                for i in 1:nc
                    ax |= (_xget(stab, q, cand[i]) % UInt64) << (i - 1)
                    az |= (_zget(stab, q, cand[i]) % UInt64) << (i - 1)
                end
                ws[1, s] = ax
                ws[h + 1, s] = az
            end
            # One coefficient word (nc <= 8): 8 ÷ sizeof(Int) entries of gw.
            cw = view(gw, (nc + 1):(nc + 8 ÷ sizeof(Int)))
            _solve_generator_rows!(ws, opv, lead, csmall, cw, k, nc)
        else
            ws = tab.rank_workspace
            T = eltype(ws)
            h = size(ws, 1) >> 1
            @inbounds for s in 1:k, i in 1:nc
                q = qudits[s]
                ws[i, s] = _xget(stab, q, cand[i]) % T
                ws[h + i, s] = _zget(stab, q, cand[i]) % T
            end
            _solve_generator_rows!(ws, opv, lead, csmall, k, nc, d, tab.inversemod)
        end
    end

    # 4. The combination must equal the operand on S.
    @inbounds for s in 1:k
        q = qudits[s]
        ax = 0
        az = 0
        for i in 1:nc
            ci = csmall[i]
            ax = mod(ax + ci * _xget(stab, q, cand[i]), d)
            az = mod(az + ci * _zget(stab, q, cand[i]), d)
        end
        (ax == mod(xs[s], d) && az == mod(zs[s], d)) || return false
    end

    cvec = tab.c_workspace
    @turbo for j in eachindex(cvec)
        cvec[j] = 0
    end
    @inbounds for i in 1:nc
        cvec[cand[i]] = csmall[i]
    end
    return true
end

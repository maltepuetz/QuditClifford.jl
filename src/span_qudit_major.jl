########################################
# Qudit-major span decomposition       #
########################################
#
# The steps of src/span_decomposition.jl, and the append hook of a
# `DestabilizerTableau`, on unpacked qudit-major storage. The generic steps
# take one generator at a time, which qudit-major is a strided row; these take
# one qudit column at a time over the generators:
#
# - the coefficients of a dense operand on a `DestabilizerTableau`, its
#   pairings with the duals, `c += op_z[q] Dx[:, q] - op_x[q] Dz[:, q]` per
#   qudit. (A sparse operand reads its own few columns already, and a
#   `StabilizerTableau` reads its pivot rows.)
# - the in-span test: the residual `op - Σ_j c_j g_j` on qudit `q` is the
#   operand's entry minus a dot product of the coefficients with column `q`.
#   The test stops at the first qudit where the residual is nonzero, so
#   `res_workspace` holds the residual only up to that qudit, and the
#   operand's entries after it. Its readers, the in-span test and the append
#   hook (which takes that first qudit), read nothing further.
# - the phase exponent of `∏_j g_j^{a_j}`, multiplied in increasing `j`: the
#   per-generator terms `a_j k_j + C(a_j, 2) x_j·z_j`, and the cross term
#   `Σ_{i<j} a_i a_j z_i·x_j`, which on qudit `q` is
#   `Σ_j a_j x_j[q] S_j[q]` with the exclusive prefix sum
#   `S_j[q] = Σ_{i<j} a_i z_i[q]` down the column. Without a valid
#   `xdotz_cache` (a `StabilizerTableau` that is not canonical) the products
#   `x_j·z_j` come from the same column pass. With one nonzero coefficient,
#   as for a measured site's own operator, there is no cross term and no pass.
# - the append hook: the new dual `v = e - Σ_j t_j D_j` qudit by qudit, the
#   pairings `t_j` being column `q` of the generators; it is written only on
#   its support, since its row is zeroed capacity, and the supports and
#   `x·z` of the new generator are read within its support bounds.
#
# The in-span test and the phase read only the columns within the support
# bounds of the generators with nonzero coefficients: outside them the
# residual is the operand, and no column adds to the phase.
#
# Every value is the generic one reduced mod `d`, so the results are those of
# the generic steps bit for bit, with one exception, the in-span phase below.
# When the coefficients (or pairings) are dense, a column is read whole as a
# contiguous dot product; when at most `m ÷ div` are nonzero, only their rows
# are read (`_QM_SPAN_DIV`, `_QM_PHASE_DIV`). Sums run unreduced, in
# `UInt32`/`UInt64` in the in-span test and the phase and in `Int` for the
# dense coefficients, within the bounds below (`_qm_scan_chunk`,
# `_qm_dot_fits`, `_qm_pairings_fit`); outside them (`d > 65536` with
# `eltype = Int`, or the coefficients' `Int` bound on a 32-bit host) the
# generic steps run.
#
# In-span phase on commuting generators (`_phase_exponent_in_span!`). Once
# the product `∏_j g_j^{a_j}` is known to equal the operand up to phase, odd
# `d` with a valid `xdotz_cache` needs no column pass. With the symmetric
# Weyl operators `W(v) = ω^{x·z/2} X^x Z^z` (`1/2` the inverse of 2 mod `d`),
# `W(u) W(v) = ω^{⟨u,v⟩/2} W(u + v)` for the symplectic form
# `⟨u,v⟩ = z_u·x_v - x_u·z_v`, and `W(v)^a = W(a v)`. Generators commute, so
# their `W` multiply without a phase, and with `g_j = ω^{k_j - x_j·z_j/2} W(v_j)`
#
#     k = Σ_j a_j (k_j - x_j·z_j / 2) + x·z / 2   (mod d),
#
# where `x·z` is the operand's, the product's X and Z parts being the
# operand's. That is `O(m + k)` for an operand on `k` qudits, with the cached
# `x_j·z_j` (`O(m + n)` for a dense operand), instead of the `O(km)` to
# `O(nm)` cross term, and equal to the
# generic phase whenever the generators commute pairwise mod `d`, which every
# tableau does that its constructors checked or its operations produced. A
# tableau built with `check = false` whose generators do not commute gets a
# different phase from the generic steps, as from the packed pure-state
# shortcut (`_bit_pure_phase_only`, src/span_decomposition_bits.jl) and the
# generic pure-state test without phases: the generator contract (manual,
# "The generator contract") is the caller's there, and the product of
# noncommuting generators depends on its order anyway. At `d = 2` there is
# no `1/2`, a `StabilizerTableau` that is not canonical has no valid cache,
# and other operand types have no `x·z` here; they keep the column pass.
#
# Workspaces: `c_workspace` holds the coefficients on entry (the dense
# coefficients sum into it; the hook overwrites it with the indices of its
# nonzero pairings); `zacc_workspace` the indices of the nonzero coefficients
# (then, in the hook, the new dual's sites); `coeff_workspace` column 1 the
# coefficients (pairings in the hook) in `E`, column 2 the weights
# `C(a_j, 2)` of the dense phase pass; `res_workspace` the residual, then
# the prefix sums of the dense phase pass or the weights of the listed one;
# `pivot_workspace` the new dual `v`; `support_workspace` the new
# generator's sites in the hook.

# Use the listed rows when at most `m ÷ _QM_SPAN_DIV` coefficients (pairings
# in the hook) are nonzero, and in the phase pass when at most
# `m ÷ _QM_PHASE_DIV` are. Measured on an i7-13700 (in-span dense operands on
# a random pure DestabilizerTableau, d = 3 and 31, n = 256 and 1024, a
# fraction ρ of the coefficients nonzero): a dense residual pass costs as much
# as the listed rows at ρ ≈ 1/8, a dense phase pass at ρ ≈ 1/2.
const _QM_SPAN_DIV = 8
const _QM_PHASE_DIV = 2

# Whether a dot product of `m` reduced coefficients with a column, summed
# unreduced in `UInt64`, cannot wrap: `m (d-1)^2 < 2^64`. Asked only for
# `d ≤ 65536` (see `_qm_span_fits`), so the `UInt128` product is exact.
@inline _qm_dot_fits(d::Int, m::Int) = widen(UInt64(d - 1))^2 * UInt64(max(m, 1)) <= typemax(UInt64)

# The most rows `B` (at most `max(m, 1)`) the phase pass may sum before it
# reduces: within `B` rows the prefix sum stays below `(d-1) + B (d-1)^2`,
# which must fit a `UInt32`, and the products with it, `B (d-1)^2` times that
# bound, a `UInt64`. 0 when not even one row fits (d > 65536). With
# `e = d - 1 < 2^16` and `B ≤ 2^24` the `UInt128` products below are exact.
function _qm_scan_chunk(d::Int, m::Int)
    e = widen(UInt64(d - 1))
    lo, hi = 0, clamp(m, 1, 1 << 24)
    fits(B) = e + B * e^2 <= typemax(UInt32) && B * e^2 * (e + B * e^2) <= typemax(UInt64)
    fits(1) || return 0
    fits(hi) && return hi
    lo = 1
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        fits(mid) ? (lo = mid) : (hi = mid)
    end
    return lo
end

# Whether the kernels below apply to `m` generators mod `d`.
@inline _qm_span_fits(d::Int, m::Int) = _qm_scan_chunk(d, 1) >= 1 && _qm_dot_fits(d, m)

# Σ_j a[j] x[j] over two vectors of reduced entries, unreduced. `UInt8` sums
# runs of at most `chunk` products in `UInt32` (see `_UINT8_DOT_CHUNK`).
@inline function _qm_dot(a::AbstractVector{UInt8}, x::AbstractVector{UInt8},
                         chunk::Int=_UINT8_DOT_CHUNK)
    m = length(a)
    s = zero(UInt64)
    j0 = 0
    @inbounds while j0 < m
        j1 = min(j0 + chunk, m)
        t = zero(UInt32)
        @simd for j in (j0 + 1):j1
            t += UInt32(a[j]) * UInt32(x[j])
        end
        s += t
        j0 = j1
    end
    return s
end
@inline function _qm_dot(a::AbstractVector{E}, x::AbstractVector{E},
                         ::Int=_UINT8_DOT_CHUNK) where {E<:_StorageEltype}
    s = zero(UInt64)
    @inbounds @simd for j in eachindex(a, x)
        s += (a[j] % UInt64) * (x[j] % UInt64)
    end
    return s
end

# Σ_t c[idx[t]] x[idx[t]] over the listed rows, unreduced; `c` holds reduced
# `Int` coefficients.
@inline function _qm_dot_listed(c::AbstractVector{Int}, x::AbstractVector,
                                idx::Vector{Int}, k::Int)
    s = zero(UInt64)
    @inbounds for t in 1:k
        j = idx[t]
        s += (c[j] % UInt64) * (x[j] % UInt64)
    end
    return s
end

# `s mod d`, without a division at d = 2.
@inline _qm_rem(s::UInt64, d::Int) = d == 2 ? s & one(UInt64) : s % UInt64(d)

# `mod(r - s, d)` for a reduced `r` and an unreduced sum `s`.
@inline function _qm_sub_reduced(r::Int, s::UInt64, d::Int)
    iszero(s) && return r
    v = r - Int(_qm_rem(s, d))
    return v < 0 ? v + d : v
end

# The indices `j ∈ 1:m` of the nonzero coefficients into `idx[1:k]`; returns `k`.
@inline function _qm_list_coeffs!(idx::Vector{Int}, cvec::Vector{Int}, m::Int)
    k = 0
    @inbounds for j in 1:m
        if cvec[j] != 0
            k += 1
            idx[k] = j
        end
    end
    return k
end

# The sites `lo:hi` that hold the support of every listed generator, from
# their support bounds; empty (`lo > hi`) when none has support. Every other
# column of a listed generator is zero.
@inline function _qm_listed_hull(tab::AbstractTableau, idx::Vector{Int}, k::Int)
    lo = tab.n + 1
    hi = 0
    @inbounds for t in 1:k
        j = idx[t]
        lo = min(lo, tab.support_lo[j])
        hi = max(hi, tab.support_hi[j])
    end
    return max(lo, 1), min(hi, tab.n)
end

# Whether the operand part of `res` is zero on the sites `qs`.
@inline function _qm_res_zero(res::Vector{Int}, n::Int, qs::UnitRange{Int})
    @inbounds for q in qs
        (res[q] | res[n + q]) == 0 || return false
    end
    return true
end

# The coefficients `1:m` in the storage element type, in column `col` of
# coeff_workspace. They are reduced, so the conversion is exact.
@inline function _qm_coeffs_eltype!(tab::AbstractTableau, cvec::Vector{Int}, m::Int, col::Int)
    a = view(tab.coeff_workspace, 1:m, col)
    E = eltype(a)
    @inbounds @simd for j in 1:m
        a[j] = cvec[j] % E
    end
    return a
end

#############################################################
# Coefficients of a dense operand                           #
#############################################################

_coeffs_from_destab_dense!(tab::DestabilizerTableau, L::QuditMajor, opvec::AbstractVector{Int}) =
    _qm_coeffs_dense!(tab, L, _destab(tab, L), opvec)

_qm_coeffs_dense!(tab::DestabilizerTableau, L::QuditMajor, ::BitBlock, opvec::AbstractVector{Int}) =
    _coeffs_from_destab_dense_generic!(tab, L, opvec)

# Whether `n` columns of pairings, each adding at most `2 (d-1)^2` to a
# coefficient, fit an `Int` unreduced.
@inline _qm_pairings_fit(d::Int, n::Int) =
    d <= 65536 && 2 * widen(UInt64(d - 1))^2 * UInt64(max(n, 1)) <= UInt64(typemax(Int))

# `c_j = ⟨D_j, op⟩ = x_j·op_z - z_j·op_x (mod d)` for every dual `j`, one qudit
# column of the duals at a time: `c += op_z[q] Dx[:, q] + (d - op_x[q]) Dz[:, q]`,
# each term nonnegative, reduced once at the end. The same values as the
# generic pairings, one strided row per dual.
function _qm_coeffs_dense!(tab::DestabilizerTableau, L::QuditMajor, D::_QMBlock,
                           opvec::AbstractVector{Int})
    n = tab.n
    m = tab.m
    d = tab.d
    _qm_pairings_fit(d, n) || return _coeffs_from_destab_dense_generic!(tab, L, opvec)
    c = tab.c_workspace
    @inbounds @simd for j in 1:m
        c[j] = 0
    end
    @inbounds for q in 1:n
        oz = opvec[n + q]
        if oz != 0
            x = _qm_xcol(D, q, m)
            @simd for j in 1:m
                c[j] += Int(x[j]) * oz
            end
        end
        ox = opvec[q]
        if ox != 0
            z = _qm_zcol(D, q, m)
            a = d - ox
            @simd for j in 1:m
                c[j] += Int(z[j]) * a
            end
        end
    end
    @inbounds for j in 1:m
        c[j] = rem(c[j], d)
    end
    return c
end

#############################################################
# In-span test                                              #
#############################################################

_in_span_from_coeffs!(tab::AbstractTableau, L::QuditMajor, op) =
    _qm_in_span!(tab, L, _stab(tab, L), op, _QM_SPAN_DIV)

# A packed tableau reaches this only from tests; it keeps the generic step.
_qm_in_span!(tab::AbstractTableau, L::QuditMajor, ::BitBlock, op, ::Int, ::Int=0) =
    _in_span_generic!(tab, L, op)

# `div` sets the listed-rows cutoff and `chunk` the `UInt8` run length; every
# choice gives the same result.
function _qm_in_span!(tab::AbstractTableau, L::QuditMajor, stab::_QMBlock, op, div::Int,
                      chunk::Int=_UINT8_DOT_CHUNK)
    n = tab.n
    m = tab.m
    d = tab.d
    _qm_span_fits(d, m) || return _in_span_generic!(tab, L, op)
    res = tab.res_workspace
    set_operator!(res, tab, op)
    cvec = tab.c_workspace
    idx = tab.zacc_workspace
    k = _qm_list_coeffs!(idx, cvec, m)
    # Outside the generators' hull `lo:hi` the residual is the operand.
    lo, hi = k == 0 ? (n + 1, n) : _qm_listed_hull(tab, idx, k)
    _qm_res_zero(res, n, 1:(lo - 1)) || return false
    if k > m ÷ div
        a = _qm_coeffs_eltype!(tab, cvec, m, 1)
        @inbounds for q in lo:hi
            rx = _qm_sub_reduced(res[q], _qm_dot(a, _qm_xcol(stab, q, m), chunk), d)
            rz = _qm_sub_reduced(res[n + q], _qm_dot(a, _qm_zcol(stab, q, m), chunk), d)
            res[q] = rx
            res[n + q] = rz
            (rx | rz) == 0 || return false
        end
    else
        @inbounds for q in lo:hi
            rx = _qm_sub_reduced(res[q], _qm_dot_listed(cvec, _qm_xcol(stab, q, m), idx, k), d)
            rz = _qm_sub_reduced(res[n + q], _qm_dot_listed(cvec, _qm_zcol(stab, q, m), idx, k), d)
            res[q] = rx
            res[n + q] = rz
            (rx | rz) == 0 || return false
        end
    end
    return _qm_res_zero(res, n, (max(hi, lo - 1) + 1):n)
end

#############################################################
# Phase exponent                                            #
#############################################################

phase_exponent_from_coeffs!(tab::AbstractTableau, L::QuditMajor) =
    _qm_phase_exponent!(tab, L, _stab(tab, L), _QM_PHASE_DIV, 0)

_qm_phase_exponent!(tab::AbstractTableau, L::QuditMajor, ::BitBlock, ::Int, ::Int) =
    _phase_exponent_generic!(tab, L)

# The cross term `Σ_j a_j x_j S_j` of one column over rows `1:m`, and the sum
# `Σ_j w_j x_j z_j` when `w` is given (0 otherwise), each below `m d`. The exclusive
# prefix sums `S_j` go into `buf` (an `Int` vector, read back as `UInt32`), a
# run of `B` rows at a time; between runs both sums are reduced. Entries are
# below `d ≤ 65536`, so `% UInt32` is exact and so are their products.
@inline function _qm_cross_column(a::AbstractVector{E}, w::Union{Nothing,AbstractVector{E}},
                                  x::AbstractVector{E}, z::AbstractVector{E},
                                  buf::Vector{Int}, m::Int, d::Int, B::Int) where {E}
    S = zero(UInt32)
    cr = zero(UInt64)
    xz = zero(UInt64)
    j0 = 0
    @inbounds while j0 < m
        j1 = min(j0 + B, m)
        s = S
        for j in (j0 + 1):j1
            buf[j] = s % Int
            s += (a[j] % UInt32) * (z[j] % UInt32)
        end
        t = zero(UInt64)
        @simd for j in (j0 + 1):j1
            t += UInt64((a[j] % UInt32) * (x[j] % UInt32)) * UInt64(buf[j] % UInt32)
        end
        cr += _qm_rem(t, d)
        if w !== nothing
            u = zero(UInt64)
            @simd for j in (j0 + 1):j1
                u += (w[j] % UInt64) * UInt64((x[j] % UInt32) * (z[j] % UInt32))
            end
            xz += _qm_rem(u, d)
        end
        S = d == 2 ? s & one(UInt32) : s % UInt32(d)
        j0 = j1
    end
    return cr, xz
end

# The same over the listed rows `idx[1:k]` (increasing), with the reduced
# coefficients `c` and the weights `w` (`Int`, or `nothing`); each sum below `d`.
@inline function _qm_cross_column_listed(c::Vector{Int}, w::Union{Nothing,AbstractVector},
                                         x::AbstractVector, z::AbstractVector,
                                         idx::Vector{Int}, k::Int, d::Int, B::Int)
    S = zero(UInt64)
    cr = zero(UInt64)
    xz = zero(UInt64)
    r = 0
    @inbounds for t in 1:k
        j = idx[t]
        aj = c[j] % UInt64
        xj = x[j] % UInt64
        zj = z[j] % UInt64
        cr += aj * xj * S
        S += aj * zj
        w === nothing || (xz += (w[j] % UInt64) * xj * zj)
        r += 1
        if r == B
            S = _qm_rem(S, d)
            cr = _qm_rem(cr, d)
            w === nothing || (xz = _qm_rem(xz, d))
            r = 0
        end
    end
    return _qm_rem(cr, d), (w === nothing ? zero(UInt64) : _qm_rem(xz, d))
end

# The cross term and the weighted x·z sum over the columns `qs`, reduced mod `d`.
# A column adds less than `m d` to either sum, which is reduced before it
# could pass `2^63`.
function _qm_cross_dense(stab::_QMBlock, a::AbstractVector, w, buf::Vector{Int},
                         qs::UnitRange{Int}, m::Int, d::Int, B::Int)
    cross = zero(UInt64)
    xz = zero(UInt64)
    lim = typemax(UInt64) >> 1
    @inbounds for q in qs
        c, s = _qm_cross_column(a, w, _qm_xcol(stab, q, m), _qm_zcol(stab, q, m), buf, m, d, B)
        cross += c
        xz += s
        cross > lim && (cross = _qm_rem(cross, d))
        xz > lim && (xz = _qm_rem(xz, d))
    end
    return Int(_qm_rem(cross, d)), Int(_qm_rem(xz, d))
end
function _qm_cross_listed(stab::_QMBlock, cvec::Vector{Int}, w, idx::Vector{Int}, k::Int,
                          qs::UnitRange{Int}, m::Int, d::Int, B::Int)
    cross = zero(UInt64)
    xz = zero(UInt64)
    @inbounds for q in qs
        c, s = _qm_cross_column_listed(cvec, w, _qm_xcol(stab, q, m), _qm_zcol(stab, q, m),
                                       idx, k, d, B)
        # Each column adds less than `d ≤ 65536` and `n < 2^47`, so neither wraps.
        cross += c
        xz += s
    end
    return Int(_qm_rem(cross, d)), Int(_qm_rem(xz, d))
end

# `div` sets the listed-rows cutoff and `blk` the rows per reduction (0 for
# the largest that `_qm_scan_chunk` allows); every choice gives the same
# result.
function _qm_phase_exponent!(tab::AbstractTableau, L::QuditMajor, stab::_QMBlock, div::Int,
                             blk::Int)
    tab.storephase || return 0
    n = tab.n
    m = tab.m
    d = tab.d
    _qm_span_fits(d, m) || return _phase_exponent_generic!(tab, L)
    B = blk == 0 ? _qm_scan_chunk(d, m) : blk
    phase = _phase(tab)
    cvec = tab.c_workspace
    idx = tab.zacc_workspace
    k = _qm_list_coeffs!(idx, cvec, m)
    k == 0 && return 0

    # Per generator: a_j k_j, and C(a_j, 2) x_j·z_j where the cache is valid
    # (a DestabilizerTableau keeps `xdotz_cache` current through every update;
    # a StabilizerTableau fills it only when it canonicalizes). At d = 2 every
    # nonzero a_j is 1.
    cached = tab isa DestabilizerTableau || tab.iscanonical
    lin = 0
    inv2 = d == 2 ? 0 : tab.inversemod(2, d)
    @inbounds for t in 1:k
        j = idx[t]
        if d == 2
            lin += phase[j]
        else
            aj = cvec[j]
            lin = mod(lin + aj * phase[j] +
                      (cached ? binom2_mod_oddprime(aj, d, inv2) * tab.xdotz_cache[j] : 0), d)
        end
    end

    # The products x_j·z_j still to be summed, weighted by C(a_j, 2).
    weigh = !cached && d != 2
    if k == 1
        # No pair i < j: the cross term is 0, and one row gives x_j·z_j.
        cross = 0
        j = idx[1]
        xz = weigh ? mod(binom2_mod_oddprime(cvec[j], d, inv2) * dot_xz_col(stab, j, d), d) : 0
    elseif k > m ÷ div
        qs = UnitRange(_qm_listed_hull(tab, idx, k)...)
        a = _qm_coeffs_eltype!(tab, cvec, m, 1)
        if weigh
            w = view(tab.coeff_workspace, 1:m, 2)
            E = eltype(w)
            @inbounds for j in 1:m
                w[j] = binom2_mod_oddprime(cvec[j], d, inv2) % E
            end
            cross, xz = _qm_cross_dense(stab, a, w, tab.res_workspace, qs, m, d, B)
        else
            cross, xz = _qm_cross_dense(stab, a, nothing, tab.res_workspace, qs, m, d, B)
        end
    else
        qs = UnitRange(_qm_listed_hull(tab, idx, k)...)
        if weigh
            # zacc_workspace holds the list; the weights go into res_workspace,
            # whose residual is dead once the operand is known to be in span.
            w = tab.res_workspace
            @inbounds for t in 1:k
                j = idx[t]
                w[j] = binom2_mod_oddprime(cvec[j], d, inv2)
            end
            cross, xz = _qm_cross_listed(stab, cvec, w, idx, k, qs, m, d, B)
        else
            cross, xz = _qm_cross_listed(stab, cvec, nothing, idx, k, qs, m, d, B)
        end
    end
    d == 2 && return mod(lin + 2 * cross, 4)
    return mod(lin + xz + cross, d)
end

_phase_exponent_in_span!(tab::AbstractTableau, L::QuditMajor, op) =
    _qm_phase_in_span!(tab, L, _stab(tab, L), op)

_qm_phase_in_span!(tab::AbstractTableau, L::QuditMajor, ::BitBlock, op) =
    phase_exponent_from_coeffs!(tab, L)

# The phase from the operand by the commutation of the generators (see the
# header), where it applies; the column pass otherwise.
function _qm_phase_in_span!(tab::AbstractTableau, L::QuditMajor, stab::_QMBlock, op)
    tab.storephase || return 0
    d = tab.d
    if d == 2 || !(tab isa DestabilizerTableau || tab.iscanonical) || !_qm_has_operand_xz(op)
        return phase_exponent_from_coeffs!(tab, L)
    end
    return _qm_commuting_phase(tab, _qm_operand_xz(op, d))
end

# `Σ_j a_j (k_j - x_j·z_j / 2) + opxz / 2 (mod d)` over generators `1:m`, for
# odd `d`, the reduced coefficients in `c_workspace` and the cached `x_j·z_j`.
# Every product is of two reduced values, within the package's
# `(d-1)^2 ≤ typemax(Int)`.
function _qm_commuting_phase(tab::AbstractTableau, opxz::Int)
    d = tab.d
    m = tab.m
    inv2 = tab.inversemod(2, d)
    cvec = tab.c_workspace
    phase = _phase(tab)
    xdz = tab.xdotz_cache
    k = 0
    @inbounds for j in 1:m
        aj = cvec[j]
        aj == 0 && continue
        kj = mod(phase[j] - mod(inv2 * xdz[j], d), d)
        k = mod(k + aj * kj, d)
    end
    return mod(k + mod(inv2 * opxz, d), d)
end

# The operand's `x·z mod d`, for the operand types that `_qm_has_operand_xz`
# accepts.
@inline _qm_has_operand_xz(::Union{_BuiltinFewQuditPauli,GeneralPauli}) = true
@inline _qm_has_operand_xz(::Any) = false

@inline function _qm_operand_xz(op::_BuiltinFewQuditPauli, d::Int)
    _, xs, zs, _ = _few_qudit_pauli_data(op)
    s = 0
    @inbounds for i in eachindex(xs, zs)
        s = mod(s + mod(xs[i], d) * mod(zs[i], d), d)
    end
    return s
end
@inline function _qm_operand_xz(op::GeneralPauli, d::Int)
    xz = op.xz
    n = length(xz) ÷ 2
    s = 0
    @inbounds for q in 1:n
        x = mod(xz[q], d)
        x == 0 && continue
        s = mod(s + x * mod(xz[n + q], d), d)
    end
    return s
end

#############################################################
# Append hook                                               #
#############################################################

_after_append_measurement!(tab::DestabilizerTableau, L::QuditMajor, newcol::Int,
                           res::AbstractVector{Int}) =
    _qm_after_append!(tab, L, _stab(tab, L), newcol, res, _QM_SPAN_DIV)

# A packed tableau reaches this through `reset!`; it keeps the generic hook.
_qm_after_append!(tab::DestabilizerTableau, L::QuditMajor, ::BitBlock, newcol::Int,
                  res::AbstractVector{Int}, ::Int) =
    _after_append_generic!(tab, L, newcol, res)

# The support of generator `col` of `b` within the sites `lo:hi`, which must
# cover it, into `supp`; returns its length. The sites come in increasing
# order, as from `_column_support!`.
@inline function _qm_support_within!(supp::Vector{Int}, b::_QMBlock, col::Int, lo::Int, hi::Int)
    ns = 0
    @inbounds for q in lo:hi
        if (_xget(b, q, col) | _zget(b, q, col)) != 0
            ns += 1
            supp[ns] = q
        end
    end
    return ns
end

# The generic hook (see `_after_append_generic!`) column by column. The new
# generator's support bounds (set by every caller before the hook) must cover
# it, and row `newcol` of the duals must be zero, as all capacity is. `div`
# sets the listed-rows cutoff of the projection; every choice gives the same
# result.
function _qm_after_append!(tab::DestabilizerTableau, L::QuditMajor, stab::_QMBlock, newcol::Int,
                           res::AbstractVector{Int}, div::Int)
    n = tab.n
    d = tab.d
    m = newcol - 1
    _qm_span_fits(d, n) || return _after_append_generic!(tab, L, newcol, res)
    destab = _destab(tab, L)

    # The unit vector e on the first qudit of the residual.
    q = 0
    @inbounds for i in 1:n
        if res[i] != 0 || res[n + i] != 0
            q = i
            break
        end
    end
    q == 0 && throw(ArgumentError("Failed to construct destabilizer: residual is zero."))
    zq = @inbounds res[q] != 0

    # t_j = <e, S_j>: -x_q for e = Z_q, z_q for e = X_q (one entry of column q).
    tj = view(tab.coeff_workspace, 1:m, 1)
    E = eltype(tj)
    if zq
        xq = _qm_xcol(stab, q, m)
        @inbounds @simd for j in 1:m
            tj[j] = ifelse(xq[j] == 0, zero(E), (d - Int(xq[j])) % E)
        end
    else
        copyto!(tj, _qm_zcol(stab, q, m))
    end
    idx = tab.c_workspace
    k = _qm_list_nonzero!(idx, tj)
    dense = k > m ÷ div

    # v = e - Σ_j t_j D_j into pivot_workspace (nothing live there in the
    # append branch), its sites into zacc_workspace.
    genws = tab.pivot_workspace
    sites = tab.zacc_workspace
    ns = 0
    @inbounds for p in 1:n
        vx = p == q && !zq ? 1 : 0
        vz = p == q && zq ? 1 : 0
        if k > 0
            if dense
                vx = _qm_sub_reduced(vx, _qm_dot(tj, _qm_xcol(destab, p, m)), d)
                vz = _qm_sub_reduced(vz, _qm_dot(tj, _qm_zcol(destab, p, m)), d)
            else
                vx = _qm_sub_reduced(vx, _qm_dot_listed_e(tj, _qm_xcol(destab, p, m), idx, k), d)
                vz = _qm_sub_reduced(vz, _qm_dot_listed_e(tj, _qm_zcol(destab, p, m), idx, k), d)
            end
        end
        genws[p] = vx % E
        genws[n + p] = vz % E
        if (vx | vz) != 0
            ns += 1
            sites[ns] = p
        end
    end

    # The new generator holds op with reduced exponents; every pairing against
    # it vanishes outside its support.
    supp = tab.support_workspace
    nsupp = _qm_support_within!(supp, stab, newcol, tab.support_lo[newcol], tab.support_hi[newcol])

    β = mod(_symplectic_vec_col_support(genws, stab, newcol, supp, nsupp), d)
    β == 0 && throw(ArgumentError("Failed to construct destabilizer: β = 0."))
    invβ = tab.inversemod(β, d)

    # D_new = invβ v, on the sites of v; the rest of its row is zero already.
    @inbounds for s in 1:ns
        p = sites[s]
        _xset!(destab, mod(invβ * Int(genws[p]), d), p, newcol)
        _zset!(destab, mod(invβ * Int(genws[n + p]), d), p, newcol)
    end

    # m == newcol - 1, so every j in 1:m is a dual other than newcol. D_new
    # vanishes off `sites`, which lists its whole support.
    _orthogonalize_duals!(tab, L, newcol, m, supp, nsupp, sites, ns,
                          _pivot_support_is_sparse(ns, n))

    xz = 0
    @inbounds for s in 1:nsupp
        p = supp[s]
        xz += _xget(stab, p, newcol) * _zget(stab, p, newcol)
    end
    tab.xdotz_cache[newcol] = mod(xz, d)
    return nothing
end

# `_qm_dot_listed` with the coefficients in a storage-type vector.
@inline function _qm_dot_listed_e(c::AbstractVector{E}, x::AbstractVector,
                                  idx::Vector{Int}, k::Int) where {E}
    s = zero(UInt64)
    @inbounds for t in 1:k
        j = idx[t]
        s += (c[j] % UInt64) * (x[j] % UInt64)
    end
    return s
end

#############################################################
# The appended generator                                    #
#############################################################

# The operand written into the appended generator `col`, whose row is zeroed
# capacity: only its own entries are written, where `set_operator!` first
# clears the row, a strided pass qudit-major. Packed storage takes it too.
function _set_appended_operator!(tab::AbstractTableau, L::QuditMajor, col::Int,
                                 op::_BuiltinFewQuditPauli)
    d = tab.d
    stab = _stab(tab, L)
    qudits, xs, zs, ph = _few_qudit_pauli_data(op)
    @inbounds for k in eachindex(qudits)
        _xset!(stab, mod(xs[k], d), qudits[k], col)
        _zset!(stab, mod(zs[k], d), qudits[k], col)
    end
    if tab.storephase
        _phase(tab)[col] = mod(ph, phase_modulus(d))
    end
    _set_support!(tab, col, _operand_bounds(tab, op))
    return nothing
end

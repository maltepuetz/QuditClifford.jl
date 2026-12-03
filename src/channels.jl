############################################
# Channels on mixed stabilizer states      #
############################################

#############################################################
# Type-specific hook for removing a generator               #
#############################################################

@inline _on_generator_dropped!(::AbstractTableau, ::TableauLayout, ::Int, ::Int, ::Bool) = nothing

# The dual of the last generator takes the place of the dual of the removed one.
# Every other dual keeps its pairings: the generators it pairs with are unchanged
# or, after `dephase!`'s sweep, differ from the old ones only by multiples of the
# removed generator, which is orthogonal to all of them.
@inline function _on_generator_dropped!(tab::DestabilizerTableau, L::TableauLayout, j::Int,
                                        last::Int, sparse::Bool)
    # Duals carry no support bounds.
    _move_clear_gen!(_destab(tab, L), j, last, 1, tab.n, sparse)
    tab.xdotz_cache[j] = tab.xdotz_cache[last]
    tab.xdotz_cache[last] = 0
    return nothing
end

# Whether the qudit-major `_move_clear_gen!` of a drop writes only the entries
# that change. Every entry is written when a block takes at most
# `_DENSE_DROP_BLOCK_BYTES`, and when the dropped generator covers more than
# half of the `n` sites (`nsupp` occupied) while more than
# `m ÷ _QM_SPARSE_UPDATE_DIV` other generators (`k`) anticommuted with the
# operand. The second case marks a scrambled state, whose generators have
# random entries on most sites, so a branch per entry would be mispredicted
# about as often as taken. Elsewhere, sparse rows or a structured dense pivot
# (a GHZ string) keep the branches predictable and most entries unchanged.
# Measured on an i7-13700 (dephase! and traceout! on monitored states, n =
# 64-1024, d = 2 and 3, both tableau types, UInt8 and Bits): writing only the
# changes was 1.3-1.8x faster on sparse rows from n = 128 (UInt8) and n = 512
# (Bits), and writing every entry 1.1-1.5x faster on scrambled states at
# every size and on blocks of at most 8 KiB. The packed `dephase!` of a
# phase-free `StabilizerTableau` whose receivers fill at most a quarter of the
# mask words does not count the pivot's sites (`_qm_bit_absorb!`) and writes
# only the changes; such a mask is not that of a scrambled state.
const _DENSE_DROP_BLOCK_BYTES = 8192
@inline _drop_block_bytes(tab::_BitTableau) = tab.n * _nwords(tab.n) * sizeof(UInt64)
@inline _drop_block_bytes(tab::AbstractTableau) = tab.n * tab.n * sizeof(_entry_eltype(tab))
@inline function _sparse_drop(tab::AbstractTableau, nsupp::Int, k::Int)
    _drop_block_bytes(tab) > _DENSE_DROP_BLOCK_BYTES || return false
    return 2 * nsupp <= tab.n || k <= tab.m ÷ _QM_SPARSE_UPDATE_DIV
end

# Remove active generator `j`: the last active column takes its place, the last
# column is zeroed and `m` shrinks by one. Both generators vanish outside the
# union of their support bounds, so only those sites are visited. `sparse` is
# the store mode of `_move_clear_gen!` (`_sparse_drop`).
function _drop_generator!(tab::AbstractTableau, L::TableauLayout, j::Int, sparse::Bool)
    last = tab.m
    lo = min(tab.support_lo[j], tab.support_lo[last])
    hi = max(tab.support_hi[j], tab.support_hi[last])
    _move_clear_gen!(_stab(tab, L), j, last, lo, hi, sparse)
    if tab.storephase
        phase = _phase(tab)
        phase[j] = phase[last]
        phase[last] = 0
    end
    _on_generator_dropped!(tab, L, j, last, sparse)
    tab.support_lo[j], tab.support_hi[j] = tab.support_lo[last], tab.support_hi[last]
    tab.support_lo[last], tab.support_hi[last] = tab.n+1, 0
    if tab.only_bounded_col == j
        tab.only_bounded_col = 0
        tab.support_gate_state = _BoundsFull
    elseif tab.only_bounded_col == last
        tab.only_bounded_col = j
    end
    tab.m = last - 1
    return nothing
end

"""
    dephase!(tab::AbstractTableau, op)

Measure the Pauli operator `op` and forget the outcome: apply the channel
`ρ → Σₖ Πₖ ρ Πₖ`, where `Πₖ` are the eigenprojectors of `op`, and return `tab`.

`op` is an `AbstractPauli` or an `AbstractVector{<:Integer}` of length `2n` or
`2n+1` (wrapped into a `GeneralPauli`). Its phase is ignored and its exponents
are reduced mod `d`; a nonzero power of `op` gives the same state as `op`. Pauli
operators acting outside `1:n`, or a dense operator of the wrong length, throw an
`ArgumentError` before `tab` is modified.

If `op` commutes with every generator, `tab` is unchanged, `m == 0` included.
Otherwise the state loses the generator that carries the randomness of the
measurement: `m` drops by one, the remaining generators are adjusted to commute
with `op`, and the generator basis is no longer canonical.

Unlike [`measure!`](@ref), nothing is sampled, so `dephase!` draws no random
numbers, adds no generator and needs no phase handling, which makes it valid for
`storephase=false` and non-Hermitian qubit operators alike. It allocates nothing
for an `AbstractPauli`; a raw exponent vector is wrapped in a `GeneralPauli`
first, as in `measure!`, which allocates a small wrapper.
The commutation pass costs `O(km)` for a `k`-qudit sparse Pauli, and removing a
generator adds `O(nm)`.

# Examples
```jldoctest
julia> tab = DestabilizerTableau(3, 2; state = :ghz);

julia> dephase!(tab, SinglePauli(1, 0, 1));   # Z on qudit 1: the GHZ state becomes classical

julia> tab.m
1
```
"""
function dephase!(tab::AbstractTableau, op::AbstractVector{<:Integer})
    return dephase!(tab, GeneralPauli(tab.n, tab.d, op))
end

dephase!(tab::AbstractTableau, op::AbstractPauli) = _dephase!(tab, _layout_marker(tab), op)

_dephase!(tab::AbstractTableau, L::TableauLayout, op::AbstractPauli) =
    _dephase_generic!(tab, L, op)

# The per-generator `dephase!`, for every layout and storage.
function _dephase_generic!(tab::AbstractTableau, L::TableauLayout, op::AbstractPauli)
    _check_pauli_support(tab, op)
    d = tab.d
    m = tab.m

    # A dense operand lives in res_workspace, which nothing below writes.
    opc = _commutation_operand!(tab, op)

    stab = _stab(tab, L)
    pivot, c = _next_anticommuting(tab, stab, opc, 1, m, d)
    pivot == 0 && return tab
    pu = _prepare_pivot_update(tab, L, pivot, c)
    _update_anticommuting_receivers!(tab, L, stab, opc, pivot, m, pu)
    # In production this method serves generator-major storage, which ignores
    # the store mode.
    _drop_generator!(tab, L, pivot, true)
    tab.iscanonical = false
    return tab
end

"""
    traceout!(tab::AbstractTableau, sites)

Discard the qudits `sites` and return `tab`: the register keeps its `n` qudits,
the sites are left maximally mixed, and the state becomes `Tr_A ρ ⊗ I/d^|A|` for
`A = sites`. The stabilizer group shrinks to its subgroup supported on the
complement of `A`.

`sites` is a single qudit index or an `AbstractVector` of them (a range such as
`2:3` included). Every site must be an integer in `1:n` and no site may repeat;
otherwise an `ArgumentError` is thrown before `tab` is modified. An empty
collection leaves `tab` unchanged.

Tracing out qudit `q` equals dephasing by `X_q` and then by `Z_q`, which is how
it is computed, so it supports both tableau types, every prime `d` and
`storephase=false`, and allocates nothing. The cost is `O(|sites|·nm)`.

# Examples
```jldoctest
julia> tab = DestabilizerTableau(3, 3; state = :ghz);

julia> traceout!(tab, 1);               # qudit 1 becomes maximally mixed

julia> entanglement_entropy(tab, [1])
1
```
"""
function traceout!(tab::AbstractTableau, sites::AbstractVector)
    sites = _unalias_site_workspaces(tab, sites)
    _check_subsystem!(tab, sites)
    return _traceout!(tab, _layout_marker(tab), sites)
end

function traceout!(tab::AbstractTableau, site::Integer)
    1 <= site <= tab.n || throw(ArgumentError(
        "The site must be in 1:$(tab.n); got $site."))
    return _traceout!(tab, _layout_marker(tab), (Int(site),))
end

# The subsystem check writes c_workspace, and the qudit-major `dephase!` writes
# c_workspace and zacc_workspace, while `sites` is read, so `sites` stored in
# either is copied first.
_unalias_site_workspaces(tab::AbstractTableau, sites::AbstractVector) =
    Base.unalias(tab.zacc_workspace, Base.unalias(tab.c_workspace, sites))

# Trace out the checked `sites` by dephasing each by X and then by Z.
function _traceout!(tab::AbstractTableau, L::TableauLayout, sites)
    for q in sites
        _dephase!(tab, L, SinglePauli(Int(q), 1, 0))
        _dephase!(tab, L, SinglePauli(Int(q), 0, 1))
    end
    return tab
end

# The canonical basis symbol for the k-th site; `basis` is one symbol for all
# sites or a vector with one symbol per site.
@inline _reset_basis_at(basis::Symbol, ::Int) = _canonical_basis_symbol(basis)
@inline _reset_basis_at(basis::Union{AbstractVector,Tuple}, k::Int) =
    _canonical_basis_symbol(basis[k])

_check_reset_basis(basis::Symbol, ::Int) = (_canonical_basis_symbol(basis); nothing)
function _check_reset_basis(basis::Union{AbstractVector,Tuple}, nsites::Int)
    basis isa AbstractVector && Base.require_one_based_indexing(basis)
    length(basis) == nsites || throw(ArgumentError(
        "basis has length $(length(basis)) but there are $nsites sites."))
    for b in basis
        b isa Symbol || throw(ArgumentError("basis entries must be Symbols."))
        _canonical_basis_symbol(b)
    end
    return nothing
end
_check_reset_basis(::Any, ::Int) = throw(ArgumentError(
    "basis must be a Symbol, or a vector or tuple of Symbols."))

# Give each of `sites`, already traced out, a fresh generator of its target
# basis. No generator touches a traced-out site, so the new column index is at
# most n, and the dual built for it needs no projection.
function _prepare_sites!(tab::AbstractTableau, L::TableauLayout, sites, basis)
    isempty(sites) && return tab
    stab = _stab(tab, L)
    phase = _phase(tab)
    # The new generator is copied into res_workspace, which `_after_append_measurement!`
    # reads and never writes. Nothing else keeps data there: `reset!` has finished
    # its `traceout!`, which dephases with sparse operators that need no operand
    # vector, and a dense operand of `dephase!` is dead once that call returns.
    res = tab.res_workspace
    k = 0
    for q in sites
        k += 1
        newcol = tab.m + 1
        _set_site_column!(stab, phase, tab.d, newcol, Int(q),
                          _reset_basis_at(basis, k), tab.storephase)
        _set_support!(tab, newcol, (Int(q), Int(q)))
        tab.m = newcol
        _copy_gen!(res, stab, newcol)
        _after_append_measurement!(tab, L, newcol, res)
    end
    tab.iscanonical = false
    return tab
end

"""
    reset!(tab::AbstractTableau, sites; basis=:Z)

Reset the qudits `sites` to a fixed eigenstate without recording an outcome, and
return `tab`: the channel traces out `sites` and prepares each one in the state
that `state=:product` gives it for the same basis, so the rest of the register
becomes mixed if it was entangled with `sites`.

`sites` is a single qudit index or an `AbstractVector` of them (a range such as
`2:3` included). `basis` is `:X`, `:Y` or `:Z` (lower case accepted), applied to
every site, or a vector or tuple of them with one entry per site. Sites outside
`1:n`, repeated sites, an unknown basis symbol, a `basis` collection whose length
differs from the number of sites and a `basis` vector with offset axes throw an `ArgumentError` before `tab` is modified. An
empty collection leaves `tab` unchanged.

Unlike [`measure!`](@ref) followed by a correction, no outcome is sampled or
returned, so `reset!` draws no random numbers and needs no phase handling beyond
the product preset's own. It supports both tableau types, every prime `d` and
`storephase=false`, and allocates nothing. The generator basis is no longer
canonical afterwards, and `tab.m` equals the rank after tracing out `sites` plus
`length(sites)`.

# Examples
```jldoctest
julia> tab = DestabilizerTableau(3, 3; state = :ghz);

julia> reset!(tab, 1);                         # qudit 1 is |0⟩, the other two are correlated but mixed

julia> expect!(tab, SinglePauli(1, 0, 1)), is_pure(tab)
(1.0 + 0.0im, false)

julia> reset!(tab, [2, 3]; basis = [:X, :Y]);  # per-site bases

julia> is_pure(tab)
true
```
"""
function reset!(tab::AbstractTableau, sites::AbstractVector; basis=:Z)
    sites = _unalias_site_workspaces(tab, sites)
    _check_subsystem!(tab, sites)
    _check_reset_basis(basis, length(sites))
    return _reset_sites!(tab, _layout_marker(tab), sites, basis)
end

function reset!(tab::AbstractTableau, site::Integer; basis=:Z)
    1 <= site <= tab.n || throw(ArgumentError(
        "The site must be in 1:$(tab.n); got $site."))
    _check_reset_basis(basis, 1)
    return _reset_sites!(tab, _layout_marker(tab), (Int(site),), basis)
end

# Trace out the checked `sites` and prepare each in its target basis.
function _reset_sites!(tab::AbstractTableau, L::TableauLayout, sites, basis)
    _traceout!(tab, L, sites)
    return _prepare_sites!(tab, L, sites, basis)
end

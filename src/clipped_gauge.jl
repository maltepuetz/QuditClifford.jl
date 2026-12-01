"""
    stabilizer_endpoints(tab::AbstractTableau) -> Vector{Tuple{Int,Int}}

Return a fresh vector of inclusive, 1-based endpoints for the **currently stored**
stabilizer generators. Pair `j` gives the first and last occupied sites of
column `j` of [`stabilizer_matrix`](@ref), in linear site order. Sites between
the endpoints may be identities. A singleton gives `(q, q)`; rank zero gives
an empty vector. An active identity generator has no endpoints and raises an
`ArgumentError`.

The query leaves the tableau untouched. Equivalent generator bases can have
different endpoints. For clipped pairs, call `stabilizer_endpoints(canonicalize_clip!(copy(tab)))`.

# Examples
```jldoctest
julia> tab = StabilizerTableau(2, [0 0; 0 0; 1 0; 1 1]);  # Z₁Z₂, Z₂

julia> stabilizer_endpoints(tab) == [(1, 2), (2, 2)]
true
```
"""
stabilizer_endpoints(tab::AbstractTableau) = _stored_endpoints(_stab(tab, _layout_marker(tab)), tab.m)

function _stored_endpoints(b::_AnyBlock, m::Int)
    endpoints = Vector{Tuple{Int,Int}}(undef, m)
    n = _nq(b)
    for j in 1:m
        left = _occupied_end(b, j, 1:n)
        right = _occupied_end(b, j, n:-1:left)
        endpoints[j] = (left, right)
    end
    return endpoints
end

function _occupied_end(b, j, sites)
    for q in sites
        (_xget(b, q, j) | _zget(b, q, j)) != 0 && return q
    end
    throw(ArgumentError("active stabilizer generator $j has empty support"))
end

# Subtract β times the donor column while preserving the signed subgroup and
# the inverse-transpose action on its symplectic dual basis.
function _clip_eliminate!(tab, b, dual, target, donor, β, inv2)
    β == 0 && return
    d = tab.d
    if tab.storephase
        phase = _phase(tab)
        phase[target] = _eliminated_phase(phase[target], phase[donor], β,
            dot_xz_col(b, donor, target, d), dot_xz_col(b, donor, d), d, phase_modulus(d), inv2)
    end
    tab.iscanonical = false
    _include_support!(tab, target, tab.support_lo[donor], tab.support_hi[donor])
    _gen_submul!(b, target, b, donor, β, d)
    _dual_addmul!(dual, donor, target, β, d)
    if dual !== nothing
        tab.xdotz_cache[target] = dot_xz_col(b, target, d)
    end
    return
end

@inline _clip_local(b, q, j) = (_xget(b, q, j), _zget(b, q, j))
@inline _clip_det(a, b, d) = sub_mod(mul_mod(a[1], b[2], d), mul_mod(a[2], b[1], d), d)

# Insert one generator into a sweep. Each site holds up to two donors with
# independent local (X,Z) vectors. A dependent vector cancels exactly, so the
# next occupied site is strictly farther along the sweep.
function _clip_insert!(tab, b, dual, donors, j, sites, inv2)
    d = tab.d
    for q in sites
        v = _clip_local(b, q, j)
        v == (0, 0) && continue
        i, k = donors[q]
        if i == 0
            donors[q] = (j, 0)
            return q
        end
        a = _clip_local(b, q, i)
        av = _clip_det(a, v, d)
        if k == 0
            if av != 0
                donors[q] = (i, j)
                return q
            end
            t = a[1] == 0 ? 2 : 1
            β = mul_mod(v[t], tab.inversemod(a[t], d), d)
            _clip_eliminate!(tab, b, dual, j, i, β, inv2)
        else
            c = _clip_local(b, q, k)
            invdet = tab.inversemod(_clip_det(a, c, d), d)
            β = mul_mod(_clip_det(v, c, d), invdet, d)
            γ = mul_mod(av, invdet, d)
            _clip_eliminate!(tab, b, dual, j, i, β, inv2)
            _clip_eliminate!(tab, b, dual, j, k, γ, inv2)
        end
    end
    throw(ArgumentError("active stabilizer generators must be independent"))
end

"""
    canonicalize_clip!(tab::AbstractTableau) -> tab

Put the active stabilizers into clipped gauge in linear site order, preserving
the state, generator phases, destabilizer duality and storage layout. Generators
that start at the same site have linearly independent local (X,Z) vectors over
the prime field. The same condition holds separately for generators ending
there. This applies at every rank and assumes valid, independent input
generators, including for tableaux constructed with `check=false`. Detecting
a dependence during elimination can leave such an invalid input partially
reduced. Generator slots keep their order and their contents can change.

Use [`stabilizer_endpoints`](@ref) to read the resulting endpoint pairs. A
basis change clears the RCEF certificate used by [`canonicalize!`](@ref).

# Examples
```jldoctest
julia> tab = StabilizerTableau(2, [0 0; 0 0; 1 0; 1 1]);

julia> canonicalize_clip!(tab) === tab
true

julia> stabilizer_endpoints(tab) == [(1, 1), (2, 2)]
true
```
"""
function canonicalize_clip!(tab::AbstractTableau)
    tab.m == 0 && return tab
    L = _layout_marker(tab)
    if tab.m == 1
        _read_support!(tab, _stab(tab, L), 1)
        return tab
    end
    _clip_basis!(tab, _stab(tab, L), _canon_destab(tab, L))
    return tab
end

function _clip_basis!(tab, b, dual)
    donors = fill((0, 0), tab.n)
    left = Vector{Int}(undef, tab.m)
    inv2 = tab.storephase && tab.d != 2 ? tab.inversemod(2, tab.d) : 0
    for j in 1:tab.m
        left[j] = _clip_insert!(tab, b, dual, donors, j, 1:tab.n, inv2)
    end
    # Later starts can eliminate a right end without extending the target
    # to its left. Within an equal-start group the column addition preserves
    # independence at that left end. sortperm breaks ties by column index.
    fill!(donors, (0, 0))
    for j in sortperm(left; rev=true)
        right = _clip_insert!(tab, b, dual, donors, j, tab.n:-1:left[j], inv2)
        _set_support!(tab, j, (left[j], right))
    end
    return
end

"""
    stabilizer_endpoints(tab::AbstractTableau) -> Vector{Tuple{Int,Int}}

Return a fresh vector of inclusive, 1-based endpoints for the **currently stored**
stabilizer generators. Pair `j` gives the first and last occupied sites of
column `j` of [`stabilizer_matrix`](@ref), in linear site order. Sites between
the endpoints may be identities. A singleton gives `(q, q)`; rank zero gives
an empty vector.

The query leaves the tableau untouched. Equivalent generator bases can have
different endpoints.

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

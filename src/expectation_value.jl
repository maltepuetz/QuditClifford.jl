"""
    expect_int!(tab::AbstractTableau, op)

Compute the expectation value ⟨P⟩ for a Pauli operator `op` in exponent form.

# Arguments
- `tab::AbstractTableau`: Stabilizer or destabilizer tableau.
- `op`: Pauli operator as `SinglePauli`, `DoublePauli`, `TriplePauli`, `NPauli`,
  `GeneralPauli`, or an `AbstractVector{<:Integer}` of length `2n` or `2n+1`.

# Returns
- `-1` if ⟨P⟩ = 0 (operator not in the stabilizer span).
- For odd prime `d`, returns `k` with ⟨P⟩ = ω^k (k mod `d`).
- For `d=2`, returns `k` with ⟨P⟩ = i^k (k mod 4).
- If `storephase=false` and `op` is in-span, returns `0` by convention.

# Notes
Uses shared span decomposition helpers:
1. `coeffs_from_generators!`
2. `residual_from_coeffs!` (qudit-major: up to the first nonzero qudit)
3. `phase_exponent_from_coeffs!` (or, see below, the phase from `op`)

A pure tableau (`m == n`) with `storephase=false` skips them: there `op` is in the
span exactly when it commutes with every generator. The generator basis and
`iscanonical` are unchanged; dense operators reuse the residual workspace.
This costs `O(km)` for a sparse Pauli on `k` qudits, or `O(nm)` for a dense Pauli.

A packed tableau (`eltype = Bits`) takes the same steps on 64 generators or
qudits per word, with identical results. A pure qudit-major one uses the
commutation test with phases too, and then computes only the phase.

On unpacked qudit-major storage at odd `d`, the phase of an in-span `op` comes
from `op` and the generators' cached `x·z`, in `O(m + k)` for an `op` on `k`
qudits (`O(m + n)` for a dense one) instead of up to `O(nm)`. It relies on the
generators commuting. A tableau built with `check=false` from generators that
do not commute can get a different phase than with `layout = :generator`.
"""
expect_int!(tab::AbstractTableau, op::AbstractPauli) = _expect_int!(tab, _layout_marker(tab), op)

_expect_int!(tab::AbstractTableau, L::TableauLayout, op::AbstractPauli) =
    _expect_int_generic!(tab, L, op)

# The per-generator `expect_int!`, for every layout and storage.
function _expect_int_generic!(tab::AbstractTableau, L::TableauLayout, op::AbstractPauli)
    _check_pauli_support(tab, op)
    d = tab.d
    kP = op.phase

    # Pure state: the span is exactly the Paulis commuting with every generator
    # (see `measure!`), and without phases the in-span answer is `0`.
    if tab.m == tab.n && !tab.storephase
        return _commutes_with_generators(tab, L, op) ? 0 : -1
    end

    in_span_and_coeffs!(tab, L, op) || return -1
    tab.storephase || return 0

    kacc = _phase_exponent_in_span!(tab, L, op)
    d_phase = phase_modulus(d)
    return mod(mod(kP, d_phase) - kacc, d_phase)
end

function expect_int!(tab::AbstractTableau, op::AbstractVector{<:Integer})
    gop = GeneralPauli(tab.n, tab.d, op)
    return expect_int!(tab, gop)
end

"""
    expect!(tab::AbstractTableau, op)

Return the expectation value ⟨P⟩ as a `ComplexF64` for a Pauli operator `op`.

# Arguments
- `tab::AbstractTableau`: Tableau (canonicalized if needed for stabilizers).
- `op`: Pauli operator as `SinglePauli`, `DoublePauli`, `TriplePauli`, `NPauli`,
  `GeneralPauli`, or an `AbstractVector{<:Integer}` of length `2n` or `2n+1`.

# Returns
- `ComplexF64` expectation value. Returns `0.0 + 0.0im` if ⟨P⟩ = 0.

# Examples
```jldoctest
julia> tab = DestabilizerTableau(3, 1; state = :product, basis = :Z);

julia> expect!(tab, SinglePauli(1, 0, 1))   # ⟨Z⟩
1.0 + 0.0im

julia> expect!(tab, SinglePauli(1, 1, 0))   # ⟨X⟩
0.0 + 0.0im
```

# Notes
Delegates to [`expect_int!`](@ref) and converts the exponent to a complex phase.
"""
function expect!(tab::AbstractTableau, op::AbstractPauli)
    k = expect_int!(tab, op)
    return _expect_from_exponent(tab, k)
end

function expect!(tab::AbstractTableau, op::AbstractVector{<:Integer})
    gop = GeneralPauli(tab.n, tab.d, op)
    return expect!(tab, gop)
end

@inline function _expect_from_exponent(tab::AbstractTableau, k::Int)
    k < 0 && return 0.0 + 0.0im

    d = tab.d
    d_phase = phase_modulus(d)

    if d == 2
        return cis((π / 2) * Float64(mod(k, d_phase)))
    else
        return cis(2π * (Float64(mod(k, d_phase)) / Float64(d)))
    end
end

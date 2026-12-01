# Inclusive site intervals for the stored stabilizer columns. Cancellations may
# leave a loose bound. An empty slot uses (n+1, 0), including n == 0.
@inline function _include_support!(tab, j, lo, hi)
    @inbounds begin
        tab.support_lo[j] = min(tab.support_lo[j], lo)
        tab.support_hi[j] = max(tab.support_hi[j], hi)
    end
    return nothing
end

function _full_support!(tab)
    m = tab.m
    0 <= m <= tab.n || throw(ArgumentError("m must satisfy 0 ≤ m ≤ n"))
    @inbounds for j in 1:m
        tab.support_lo[j] = 1
        tab.support_hi[j] = tab.n
    end
    tab.only_bounded_col = 0
    tab.support_gate_state = _BoundsFull
    return nothing
end

function _read_support!(tab, b, count)
    tab.only_bounded_col = 0
    tab.support_gate_state = _BoundsTracked
    n = tab.n
    @inbounds for j in 1:count
        lo, hi = n+1, 0
        for q in 1:n
            if (_xget(b, q, j) | _zget(b, q, j)) != 0
                lo = q
                break
            end
        end
        for q in n:-1:lo
            if (_xget(b, q, j) | _zget(b, q, j)) != 0
                hi = q
                break
            end
        end
        tab.support_lo[j], tab.support_hi[j] = lo, hi
    end
    return nothing
end

@inline function _operand_bounds(tab, op::_BuiltinFewQuditPauli)
    sites = _few_qudit_pauli_data(op)[1]
    return isempty(sites) ? (tab.n+1, 0) : extrema(sites)
end
@inline _operand_bounds(tab, op) = (1, tab.n)

# Test the operand sites themselves, including across a periodic boundary.
@inline function _may_hit(tab, j, op::NPauli)
    @inbounds lo, hi = tab.support_lo[j], tab.support_hi[j]
    for q in op.qudits
        lo <= q <= hi && return true
    end
    return false
end
@inline _may_hit(tab, j, op::AbstractVector) = true

# Certify full ranges once in a run of multisite gates. Enumerating thousands
# of occupied generators per packed gate can cost more than the gate itself.
@inline function _before_gate!(tab, L::TableauLayout, targets)
    length(targets) <= 1 && return
    tab.support_gate_state == _BoundsFull && return
    j = tab.only_bounded_col
    if j != 0
        # A measurement since the last burst tightened just this column.
        lo, hi = extrema(targets)
        _gate_column_support!(tab, _stab(tab, L), j, targets, lo, hi)
    elseif tab.support_gate_state == _BoundsAfterGate
        _full_support!(tab)
    else
        _gate_support!(tab, _stab(tab, L), targets)
        tab.support_gate_state = _BoundsAfterGate
    end
    return
end

# Read actual occupied targets before the gate mixes their X/Z entries.
function _gate_support!(tab, b, targets)
    lo, hi = extrema(targets)
    @inbounds for j in 1:tab.m
        _gate_column_support!(tab, b, j, targets, lo, hi)
    end
    return
end

@inline function _gate_column_support!(tab, b, j, targets, lo, hi)
    tab.support_lo[j] <= lo && hi <= tab.support_hi[j] && return
    for q in targets
        if (_xget(b, q, j) | _zget(b, q, j)) != 0
            _include_support!(tab, j, lo, hi)
            return
        end
    end
    return
end

@inline function _include_word_support!(tab, w, hits, lo, hi)
    while hits != 0
        j = (w - 1) * _WORD_BITS + trailing_zeros(hits) + 1
        _include_support!(tab, j, lo, hi)
        hits &= hits - UInt64(1)
    end
    return
end

# Installing a new local interval ends a run of gates even when the previous
# interval covered the whole register.
@inline function _set_support!(tab, col, interval)
    if tab.support_gate_state == _BoundsFull
        tab.only_bounded_col = col
    elseif tab.only_bounded_col != col
        tab.only_bounded_col = 0
    end
    tab.support_gate_state = _BoundsTracked
    tab.support_lo[col], tab.support_hi[col] = interval
    return nothing
end

##### modular-inverse strategies #####
#
# CONTRACT: an `InverseMod` maps `(x, d)` with `0 < x < d` to the inverse of `x`
# modulo `d`, as an `Int` reduced into `1:d-1`, and never mutates. The gate
# kernels and the phase arithmetic take that value as it is, without reducing
# it, so a congruent representative outside `1:d-1` can narrow or wrap in a
# machine-width product: a custom strategy must return the reduced inverse.
#
# `Int` throughout, deliberately. The rest of the package is `Int` arithmetic --
# `binom2_mod_oddprime` takes `Int`, and `measure!` forms
# `mod(-commutator * inv, d)`. Handed an unsigned inverse, that negation and
# multiply evaluate in unsigned arithmetic and wrap BEFORE the `mod`, silently
# leaving the tableau with non-commuting generators. Keeping the table `Int`
# means that cannot arise anywhere, rather than being patched downstream.
#
# `PrecomputedInvMod` therefore stores a `Vector{Int}` and converts whatever it
# is given. A table of a narrower or unsigned integer type is converted on
# construction; a non-integer one is rejected there, so the failure lands where
# the mistake is. A given table is also reduced and verified there, once, so
# the unchecked lookup never has to (`_reduce_inverse_table!`). If you want to
# avoid storing a table at all, that is what `JustInTimeInvMod` is for.

abstract type InverseMod end

struct JustInTimeInvMod <: InverseMod end

struct PrecomputedInvMod <: InverseMod
    lookuptable::Vector{Int}

    function PrecomputedInvMod(d::Integer)
        di = Int(d)
        !Primes.isprime(di) && throw(ArgumentError("Qudit dimension d must be a prime number."))
        lookuptable = ones(Int, di - 1)
        for x in 2:(di - 1)
            lookuptable[x] = invmod(x, di)
        end
        new(lookuptable)
    end

    function PrecomputedInvMod(lookuptable::AbstractVector)
        eltype(lookuptable) <: Integer || throw(ArgumentError(
            "InverseMod lookup tables must hold Integer values; got eltype $(eltype(lookuptable))."))
        # The conversion copies, and throws for a value outside Int.
        new(_reduce_inverse_table!(Vector{Int}(lookuptable)))
    end
end

# The table `table`, a private copy, reduced in place into `1:d-1`, where its
# length `d - 1` pins the dimension, after checking that entry `x` is the
# inverse of `x` modulo `d` for every `x`. Throws `ArgumentError` for an empty
# table, a length that implies a composite `d`, or naming the first wrong entry.
function _reduce_inverse_table!(table::Vector{Int})
    len = length(table)
    len >= 1 || throw(ArgumentError(
        "An inverse table needs one entry per nonzero residue, d - 1 >= 1 of " *
        "them; got an empty table. Build it as PrecomputedInvMod(d)."))
    d = len + 1
    Primes.isprime(d) || throw(ArgumentError(
        "An inverse table of length $len is for d = $d, which is not prime. " *
        "Build it as PrecomputedInvMod(d)."))
    for x in 1:len
        y = table[x]
        mod(widemul(x, y), d) == 1 || throw(ArgumentError(
            "Inverse table entry $x is $y, which is not the inverse of $x " *
            "modulo d = $d. Build it as PrecomputedInvMod(d)."))
        table[x] = mod(y, d)
    end
    return table
end

@inline (jit::JustInTimeInvMod)(x::Int, d::Int) = Base.invmod(x, d)
@inline (pre::PrecomputedInvMod)(x::Int, d::Int) = (@inbounds pre.lookuptable[x])

# The lookup is unchecked, so a table built for another dimension would be read
# past its end. Its length pins the dimension it was built for.
_check_inversemod(::InverseMod, ::Int) = nothing
function _check_inversemod(inv::PrecomputedInvMod, d::Int)
    len = length(inv.lookuptable)
    len == d - 1 || throw(ArgumentError(
        "inversemod holds an inverse table of length $len, but d = $d needs " *
        "length d - 1 = $(d - 1). Build it as PrecomputedInvMod(d)."))
    return nothing
end

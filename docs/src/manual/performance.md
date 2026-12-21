```@meta
CurrentModule = QuditClifford
DocTestSetup = :(using QuditClifford)
```

# Limitations and Performance

The first part of this page lists the limits that affect correctness: which
dimensions work, how large `d` may be, and what may not be shared between
tasks. The second part shows how to keep a simulation fast.

## Limitations

### Prime dimensions only

The tableau algorithms divide by residues mod `d`, which requires a field, so
`d` must be prime. Constructors throw `ArgumentError` for any other `d`.
Composite dimensions such as `d = 4` or `d = 6` are not supported.

### Supported arithmetic envelope

Phases and dot products are computed in `Int`, whatever type the entries are
stored in. Every phase and symplectic dot product sums `n` terms of size up to
``(d-1)^2``, and the odd-`d` phase update adds two such terms, so results are exact only while

```math
\max(n, 2)\,(d-1)^2 \le \texttt{typemax(Int)}
```

Past that the accumulators wrap silently, and there is no error to notice. The
tableau constructors therefore emit a warning when `d` is too large for the
given `n`, naming the largest safe dimension. The bound is the worst case --
every entry equal to `d-1` -- so it is a warning rather than an error: sparse
tableaux past it often still compute correctly.

On a 64-bit host the limit is `d ≤ 2147483648` at `n = 1`, `d ≤ 189812532` at
`n = 256`, and `d ≤ 94906266` at `n = 1024`. In practice only
`JustInTimeInvMod` can reach it, since `PrecomputedInvMod` allocates a table of
`d-1` integers and exhausts memory first.

### Modular inversion strategies

Every tableau carries a strategy for inverting residues mod `d`, selected with
the `inversemod` keyword at construction. Neither strategy is exported, so name
them through the module:

```jldoctest
julia> jit = QuditClifford.JustInTimeInvMod();

julia> tab = StabilizerTableau(5, 4; state = :ghz, inversemod = jit);

julia> is_pure(tab)
true
```

The default is `QuditClifford.PrecomputedInvMod(d)`, which builds a `d-1` entry
lookup table once; a table built for another dimension is rejected.
`QuditClifford.JustInTimeInvMod()` calls `Base.invmod` per query and stores
nothing, which is what makes the large dimensions above reachable at all.

`PrecomputedInvMod` stores its table as a `Vector{Int}`, and both strategies
return an `Int`. The tableau entries are stored in the tableau's element type
(see [Storage](@ref)), and the rank eliminations behind the entanglement
measures run on bits at `d = 2` and on that type otherwise (see
[Cost and scratch space](@ref)). A table given in a narrower or unsigned
integer type is converted on construction; one whose element type is not an
`Integer` is rejected there.

You can supply a table directly with `QuditClifford.PrecomputedInvMod(table)`.
Its length determines the prime dimension `d = length(table) + 1`. Each
`table[x]` must fit in an `Int` and be congruent to the inverse of `x` modulo
`d`. The constructor copies the table, checks it once and stores the inverses
in `1:d-1`. An empty table or a composite dimension raises `ArgumentError`.
For an incorrect inverse, the error identifies the first bad entry.

```jldoctest
julia> inverses = QuditClifford.PrecomputedInvMod([1, 3, 2, -1]);  # d = 5

julia> inverses(4, 5)
4

julia> QuditClifford.PrecomputedInvMod([1, 1])
ERROR: ArgumentError: Inverse table entry 2 is 1, which is not the inverse of 2 modulo d = 3. Build it as PrecomputedInvMod(d).
```

For a custom subtype of `QuditClifford.InverseMod`, implement the call
`(strategy::MyInv)(x::Int, d::Int)` for `0 < x < d`. It must return the
reduced inverse as an `Int` in `1:d-1` and leave the strategy unchanged.
The tableau constructor assumes a custom strategy meets this contract.
Some gate kernels use the value without reducing it again.

### Tasks and threads

Every tableau and every stored operator carries preallocated workspaces, and
they are written even by functions that do not change the represented state: [`expect!`](@ref), [`expect_int!`](@ref), the entanglement measures and
[`is_pure`](@ref)`(tab; verify=true)` all use them, and a
[`StabilizerTableau`](@ref) may be canonicalized in place. A stored
[`CliffordOperator`](@ref) likewise uses its own scratch during
[`apply!`](@ref) and [`random_clifford!`](@ref). So a tableau or an operator
must be used by one task at a time. To parallelize over trajectories, give
every task its own tableau and its own operators, made with `copy`; named gates
and Pauli operators are immutable values and can be shared freely.

## Performance

### Allocation-free loops

Once compiled, the operations of a simulation loop allocate nothing:
[`apply!`](@ref) with a named gate or a stored [`CliffordOperator`](@ref),
[`measure!`](@ref), [`expect!`](@ref), the entanglement measures, and the
in-place forms below, because each tableau and each operator works in its own
preallocated workspaces. Three patterns keep allocation out of the loop entirely:

- branch trajectories with `copy!(branch, tab)` into one preallocated tableau
  instead of `copy(tab)`;
- refill a random gate with [`random_clifford!`](@ref) instead of drawing a new
  one with [`random_clifford`](@ref);
- collect entropy profiles with [`entanglement_profile!`](@ref) into one output
  vector.

Construction, [`random_state!`](@ref), `inv`, `∘` and the dense conversions of
[Inspecting States](@ref) allocate.

### Skipping checks

Validation that costs more than the operation it guards can be skipped:

- `check=false` on the raw-matrix tableau constructors skips the ``O(n^3)``
  commutation, independence and Hermiticity check ([The generator contract](@ref));
- `check=false` on [`CliffordOperator`](@ref) skips the ``O(k^3)``
  symplecticity check;
- `check=false` on [`entanglement_entropy`](@ref) skips the ``O(n)`` subsystem
  check.

Each makes its precondition the caller's responsibility, and nothing
downstream re-checks it: invalid input gives wrong results, and in the last
case may read or write out of bounds.

### Dropping phases

`storephase=false` removes the generator phases. Phase-sensitive results then report
phase exponent `0` by convention: a deterministic measurement returns `0`,
[`expect_int!`](@ref) returns `0` and [`expect!`](@ref) returns `1` for an
operator in the stabilizer group. Dense conversions are refused. Everything that
depends only on the stabilizer group still works: random outcomes, the
generator structure, and every entanglement measure. For a pure
[`StabilizerTableau`](@ref), deterministic measurements and expectation values
then need only a commutation check (see [Choosing a tableau type](@ref)).

### Packed storage for qubits

At `d = 2`, `eltype = Bits` packs the generators of a tableau into bits (see
[Packed qubit storage](@ref)). The tableau is about 4 to 6 times smaller
from `n = 1024` on, and gates, measurements, [`canonicalize!`](@ref) and the
entanglement measures are mostly faster, qudit-major gates by an order of
magnitude. In the generator-major layout, one-qubit gates and circuits on
a [`DestabilizerTableau`](@ref) can be slower than with `UInt8`. `Bits` is
the default at `d = 2`; pass `eltype = UInt8` for one byte per entry. The
benchmark that compares the storage types on a given machine is in
`benchmark/storage/README.md`.

### First-call latency

Julia compiles each method on its first call. The package ships a precompile
workload that runs construction, gates, random sampling, measurements,
channels, expectation values, [`stabilizer_matrix`](@ref) and the common
entanglement measures for both tableau types at `d = 2` and `d = 3`, and at
`d = 2` also on packed storage (`eltype = Bits`) in both layouts, so these
first calls are fast in a new session. The workload uses PrecompileTools and
can be switched off through its preferences. Other argument types, such as a
tableau built with `eltype = Int`, a different integer type or an unusual
Pauli representation, compile on first use as usual.

### Measurements on short generators

Both storage layouts keep an inclusive interval around the occupied sites of
each stored stabilizer generator. On a random measurement, the kernel gathers
the old pivot inside this interval. Generators that absorb the pivot inherit
its observed extent. Generator-major storage can also skip a commutator when
all sites of a sparse operand fall outside the generator's interval.
Qudit-major storage still computes commutators across generators at the
operand sites. For packed qubits, an operand on up to four sites that reads at
most four X and Z columns needs only one pass to form the commutator mask. On a
`StabilizerTableau` with phases off, if the anticommuting generators occupy
few packed words, measurement also updates those generators and clears the
old pivot in one pass over its interval.
Phase tracking, the commuting-branch span solve and the
previous destabilizer's support can each require work outside the pivot interval.

The cache uses two machine integers per generator slot (64 KiB total at
4096 sites on a 64-bit machine). Cancellation can leave an interval wider
than its generator. A multisite gate widens intervals for generators acting
on its targets. After consecutive gates, the kernel can widen all active
intervals once. Subsequent gates then skip the bounds pass. If a measurement
tightens just one column, the next gate needs to check only that column.
`canonicalize!`, `canonicalize_clip!` and loading a tableau restore exact
bounds. A periodic bond across the ends of a register spans the full linear
interval. Use [`stabilizer_endpoints`](@ref) for exact endpoints in the
current basis.

At 4,096 sites, one circuit step consisted of 8,192 public `measure!` calls
on a pure `StabilizerTableau` with phases off. The table shows median ms/step
on one Intel Core i7-13700 core with Julia 1.13.4. Each revision ran three
times from the same equilibrated checkpoint with live event and outcome draws.

| Circuit | Storage | Qudit-major, base → bounded | Generator-major, base → bounded |
|:--------|:--------|----------------------------:|--------------------------------:|
| Open Ising, d=2 | `Bits` | 55.4 → 0.77 (71.6×) | 53.4 → 25.61 (2.1×) |
| Periodic Majorana, d=2 | `Bits` | 72.3 → 2.07 (35.0×) | 95.4 → 62.41 (1.5×) |
| Open Ising, d=3 | `UInt8` | 377.5 → 11.22 (33.6×) | 517.8 → 19.36 (26.7×) |

Wide generators and interleaved gates change the cost. For example, on a
2,048-site packed qudit-major tableau prepared with a depth-two brickwork
circuit, two SUM gates and one measurement took 1.26 µs, up from 1.03 µs.

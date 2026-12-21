using Test
using Random
using QuditClifford
include(joinpath(@__DIR__, "env_switch.jl"))

# `reset!` measured behind a function barrier, so the dynamic keyword call of
# the testset scope is not counted.
function init_reset_allocs(tab, args...; kwargs...)
    reset!(tab, args...; kwargs...)
    return @allocated reset!(tab, args...; kwargs...)
end

@testset "Initialization presets" begin
    for (label, TT) in [("StabilizerTableau", StabilizerTableau), ("DestabilizerTableau", DestabilizerTableau)]
        @testset "$label" begin
            @testset "Qubit (d=2)" begin
                # Mixed state
                tab_mixed = TT(2, 3; state=:mixed, storephase=true)
                @test tab_mixed.m == 0
                @test all(stabilizer_matrix(tab_mixed) .== 0)

                # Accept transposed tableau inputs (m × (2n+1))
                tab_row = reshape(Int[0, 1, 0], 1, 3)
                tab_row = TT(2, tab_row; m=1, storephase=true)
                @test stabilizer_matrix(tab_row)[2, 1] == 1

                # Product states in Z and X bases
                tab_z = TT(2, 2; state=:product, basis=:Z, storephase=true)
                @test tab_z.m == 2
                @test stabilizer_matrix(tab_z)[3, 1] == 1
                @test stabilizer_matrix(tab_z)[4, 2] == 1

                tab_x = TT(2, 2; state=:product, basis=:X, storephase=true)
                @test stabilizer_matrix(tab_x)[1, 1] == 1
                @test stabilizer_matrix(tab_x)[2, 2] == 1
                tab_x_alias = TT(2, 1; state=:X)
                @test stabilizer_matrix(tab_x_alias)[1, 1] == 1

                # Y basis (qubits only) requires phase row
                tab_y = TT(2, 1; state=:product, basis=:Y, storephase=true)
                @test stabilizer_matrix(tab_y)[1, 1] == 1
                @test stabilizer_matrix(tab_y)[2, 1] == 1
                @test stabilizer_matrix(tab_y)[3, 1] == 1

                # GHZ state
                tab_ghz = TT(2, 3; state=:ghz, storephase=true)
                @test tab_ghz.m == 3
                @test stabilizer_matrix(tab_ghz)[1, 1] == 1
                @test stabilizer_matrix(tab_ghz)[2, 1] == 1
                @test stabilizer_matrix(tab_ghz)[3, 1] == 1
                @test stabilizer_matrix(tab_ghz)[4, 2] == 1
                @test stabilizer_matrix(tab_ghz)[5, 2] == 1
                @test stabilizer_matrix(tab_ghz)[5, 3] == 1
                @test stabilizer_matrix(tab_ghz)[6, 3] == 1

                # reset! to presets
                tab_reset = TT(2, 2; state=:mixed, storephase=true)
                reset!(tab_reset; state=:product, basis=:Z)
                @test tab_reset.m == 2
                @test stabilizer_matrix(tab_reset)[3, 1] == 1
                @test stabilizer_matrix(tab_reset)[4, 2] == 1
                reset!(tab_reset, :ghz)
                @test stabilizer_matrix(tab_reset)[1, 1] == 1
                @test stabilizer_matrix(tab_reset)[2, 1] == 1
                @test stabilizer_matrix(tab_reset)[3, 2] == 1

                tab_nophase = TT(2, 1; state=:mixed, storephase=false)
                reset!(tab_nophase; state=:product, basis=:Y)

                # reset! should not allocate (after warm-up)
                @test init_reset_allocs(tab_reset; state=:mixed) == 0
                @test init_reset_allocs(tab_reset; state=:product, basis=:Y) == 0
                basis_vec = [:Z, :X]
                @test init_reset_allocs(tab_reset; state=:product, basis=basis_vec) == 0
                @test init_reset_allocs(tab_reset, :ghz) == 0
            end

            @testset "Qudit (d=3)" begin
                tab_mixed = TT(3, 2; state=:mixed, storephase=true)
                @test tab_mixed.m == 0
                @test all(stabilizer_matrix(tab_mixed) .== 0)

                tab_z = TT(3, 2; state=:product, basis=:Z, storephase=true)
                @test tab_z.m == 2
                @test stabilizer_matrix(tab_z)[3, 1] == 1
                @test stabilizer_matrix(tab_z)[4, 2] == 1

                tab_x = TT(3, 2; state=:product, basis=:X, storephase=true)
                @test stabilizer_matrix(tab_x)[1, 1] == 1
                @test stabilizer_matrix(tab_x)[2, 2] == 1
                tab_x_alias = TT(3, 1; state=:X)
                @test stabilizer_matrix(tab_x_alias)[1, 1] == 1

                tab_ghz = TT(3, 3; state=:ghz, storephase=true)
                @test tab_ghz.m == 3
                @test stabilizer_matrix(tab_ghz)[1, 1] == 1
                @test stabilizer_matrix(tab_ghz)[2, 1] == 1
                @test stabilizer_matrix(tab_ghz)[3, 1] == 1
                @test stabilizer_matrix(tab_ghz)[4, 2] == 1
                @test stabilizer_matrix(tab_ghz)[5, 2] == 2 # d-1 for qudits
                @test stabilizer_matrix(tab_ghz)[5, 3] == 1
                @test stabilizer_matrix(tab_ghz)[6, 3] == 2 # d-1 for qudits

                tab_reset = TT(3, 2; state=:mixed, storephase=true)
                reset!(tab_reset; state=:product, basis=:Z)
                @test tab_reset.m == 2
                reset!(tab_reset, :ghz)
                @test stabilizer_matrix(tab_reset)[1, 1] == 1
                @test stabilizer_matrix(tab_reset)[2, 1] == 1
                @test stabilizer_matrix(tab_reset)[3, 2] == 1
            end
        end
    end
end

@testset "Matrix construction and validation" begin
    for (label, TT) in [
        ("StabilizerTableau", StabilizerTableau),
        ("DestabilizerTableau", DestabilizerTableau),
    ]
        @testset "$label" begin
            # A compact active-generator matrix is padded to the inferred capacity.
            partial = reshape(Int[0, 0, 1, 0, 0], 5, 1) # Z₁ on a two-qudit system
            tab = TT(3, partial)
            @test tab.n == 2
            @test tab.m == 1
            @test size(stabilizer_matrix(tab)) == (5, 2)
            @test stabilizer_matrix(tab)[:, 1] == partial[:, 1]
            @test all(iszero, stabilizer_matrix(tab)[:, 2])

            full = zeros(Int, 5, 2)
            full[3, 1] = 1
            full[4, 2] = 1
            full_tab = TT(3, full)
            @test full_tab.n == full_tab.m == 2
            @test stabilizer_matrix(full_tab) == full

            # Positional state construction is an exact alias of the keyword API.
            positional = TT(2, 1, :X)
            keyword = TT(2, 1; state=:X)
            @test stabilizer_matrix(positional) == stabilizer_matrix(keyword)
            @test positional.m == keyword.m == 1

            @test_throws ArgumentError TT(2, zeros(Int, 4, 3))
            @test_throws ArgumentError TT(2, zeros(Int, 4, 2); storephase=true)
            @test_throws ArgumentError TT(2, zeros(Int, 5, 2); m=-1)
            @test_throws ArgumentError TT(2, zeros(Int, 5, 2); m=3)
            @test_throws ArgumentError TT(2, zeros(Int, 6, 2); m=1, storephase=false)
            @test_throws ArgumentError TT(4, 1; state=:mixed)
        end
    end
end

@testset "State aliases, heterogeneous bases, and validation" begin
    for (label, TT) in [
        ("StabilizerTableau", StabilizerTableau),
        ("DestabilizerTableau", DestabilizerTableau),
    ]
        @testset "$label" begin
            tab = TT(2, 3; state=:product, basis=(:x, :Y, :z))
            @test stabilizer_matrix(tab)[:, 1] == Int[1, 0, 0, 0, 0, 0, 0]
            @test stabilizer_matrix(tab)[:, 2] == Int[0, 1, 0, 0, 1, 0, 1]
            @test stabilizer_matrix(tab)[:, 3] == Int[0, 0, 0, 0, 0, 1, 0]

            mixed_alias = TT(2, 1; state=:maximally_mixed, basis=:z)
            @test mixed_alias.m == 0
            @test all(iszero, stabilizer_matrix(mixed_alias))

            @test_throws ArgumentError TT(2, 1; state=:X, basis=:Y)
            @test_throws ArgumentError TT(2, 1; state=:X, basis=[:X])
            @test_throws ArgumentError TT(2, 1; state=:mixed, basis=[:Z])
            @test_throws ArgumentError TT(2, 1; state=:ghz, basis=:X)
            @test_throws ArgumentError TT(2, 1; state=:unknown)
            @test_throws ArgumentError TT(2, 1; state=:product, basis=:unknown)
            @test_throws ArgumentError TT(2, 2; state=:product, basis=(:X,))
            @test_throws ArgumentError TT(2, 2; state=:product, basis=(:X, 1))
            @test_throws ArgumentError TT(2, 1; state=:product, basis=1)
        end
    end

    for TT in (StabilizerTableau, DestabilizerTableau)
        for (d, kw) in ((2, (;)), (2, (; eltype=Bits)), (3, (;)), (3, (; eltype=Int)))
            err = try TT(d, -1; kw...) catch e; e end
            @test err isa ArgumentError
            @test occursin("n must be nonnegative", sprint(showerror, err))
            @test_throws ArgumentError TT(d, -1; state=:product, kw...)
        end
        @test TT(2, 0; eltype=Bits).n == 0
    end

    # The preset builder has its own defensive contract in addition to the
    # public normalization layer.
    block = QuditClifford.XZBlock{QuditClifford.GeneratorMajor}(zeros(Int, 1, 1), zeros(Int, 1, 1))
    @test_throws ArgumentError QuditClifford._preset_tableau!(
        block,
        zeros(Int, 1),
        2,
        1,
        :unknown,
        nothing,
        true,
    )
    @test_throws ArgumentError QuditClifford._preset_tableau!(
        block, zeros(Int, 1), 2, 1, :product, 1, true,
    )
end

@testset "Narrow and unsigned inverse tables behave as Int tables" begin
    # The package is Int arithmetic throughout: binom2_mod_oddprime takes an
    # Int, and measure! forms mod(-commutator * inv, d). Handed an unsigned
    # inverse, that negation and multiply would wrap in unsigned arithmetic
    # BEFORE the mod, leaving both tableau types with non-commuting generators
    # and no error at all -- a corrupt state, not an exception -- and an Int32
    # table would hit a MethodError in binom2_mod_oddprime. PrecomputedInvMod
    # therefore converts to Vector{Int} on construction, so neither can arise;
    # these assert that every accepted table type behaves exactly as the Int
    # control.
    tables = (Int[1, 2], Int32[1, 2], UInt64[1, 2])
    mk(TT, tbl; kw...) = TT(3, 2; inversemod=QuditClifford.PrecomputedInvMod(tbl), kw...)

    for TT in (StabilizerTableau, DestabilizerTableau)
        # 1+2. canonicalization of a GHZ tableau agrees with the Int control
        ref = (t = mk(TT, tables[1]; state=:ghz); canonicalize!(t); copy(stabilizer_matrix(t)))
        for tbl in tables
            t = mk(TT, tbl; state=:ghz)
            canonicalize!(t)
            @test stabilizer_matrix(t) == ref
        end

        # 3. expectation / span reconstruction agrees
        op = DoublePauli(1, 0, 1, 2, 0, 1)
        want = expect_int!(mk(TT, tables[1]; state=:ghz), op)
        for tbl in tables
            @test expect_int!(mk(TT, tbl; state=:ghz), op) == want
        end

        # 4. a non-commuting measurement leaves the generators mutually
        #    commuting -- this is the assertion the corrupt state failed.
        ctrl = (t = mk(TT, tables[1]; state=:product, basis=:X);
                measure!(t, op; outcome=0); t)
        for tbl in tables
            tab = mk(TT, tbl; state=:product, basis=:X)
            @test measure!(tab, op; outcome=0) == 0
            for i in 1:tab.m, j in 1:tab.m
                @test mod(QuditClifford.commutation_col(QuditClifford._stab(tab, QuditClifford._layout_marker(tab)), i, stabilizer_matrix(tab)[:, j]), tab.d) == 0
            end
            @test stabilizer_matrix(tab) == stabilizer_matrix(ctrl)
            @test tab.m == ctrl.m
            @test all(stabilizer_matrix(tab)[:, (tab.m+1):end] .== 0)      # capacity stays zeroed

            # 5. destabilizer duality and the x.z cache survive too
            if TT === DestabilizerTableau
                @test destabilizer_matrix(tab) == destabilizer_matrix(ctrl)
                for i in 1:tab.m, j in 1:tab.m
                    v = mod(sum(destabilizer_matrix(tab)[q, i] * stabilizer_matrix(tab)[tab.n + q, j] -
                                destabilizer_matrix(tab)[tab.n + q, i] * stabilizer_matrix(tab)[q, j] for q in 1:tab.n), tab.d)
                    @test v == (i == j ? 1 : 0)
                end
                for j in 1:tab.m
                    @test tab.xdotz_cache[j] == QuditClifford.dot_xz_col(QuditClifford._stab(tab, QuditClifford._layout_marker(tab)), j, tab.d)
                end
            end
        end
    end
end

@testset "Large-dimension overflow warning" begin
    # Every phase and symplectic dot product accumulates n terms of size up to
    # (d-1)^2, and the odd-d phase update sums two such terms, so a tableau is
    # only safe while max(n, 2)*(d-1)^2 fits in an Int. Past that those sums
    # wrap and every result is silently wrong, so the constructors warn.
    safe_d(n) = isqrt(typemax(Int) ÷ max(n, 2)) + 1
    n = 4
    over, under = Sys.WORD_SIZE == 64 ? (3037000507, 1518500213) : (65537, 8191)
    @test over > safe_d(n)
    @test under <= safe_d(n)

    jit = QuditClifford.JustInTimeInvMod()
    @test_logs (:warn, r"overflow") StabilizerTableau(over, n; state=:mixed, inversemod=jit)
    @test_logs (:warn, r"overflow") DestabilizerTableau(over, n; state=:mixed, inversemod=jit)

    # Inside the bound, silence -- from both builders, preset and raw paths.
    @test_logs StabilizerTableau(under, n; state=:mixed, inversemod=jit)
    @test_logs DestabilizerTableau(under, n; state=:mixed, inversemod=jit)
    @test_logs StabilizerTableau(3, 4; state=:ghz)
    @test_logs DestabilizerTableau(2, 8; state=:product, basis=:Z)
    # Z₁, Z₂ rather than an all-zero matrix: zero columns are rank 0, which the
    # raw-matrix constructor rejects. This line is here to prove the raw path is
    # silent, not to probe the generator contract.
    @test_logs StabilizerTableau(3, [0 0; 0 0; 1 0; 0 1; 0 0]; m=2, storephase=true)

    # The bound is on n*(d-1)^2, not on d alone: the same d is safe at n = 2
    # and not at n = 256. A check on d by itself could not express this.
    d_mid = Sys.WORD_SIZE == 64 ? 1000000007 : 32749
    @test d_mid <= safe_d(2)
    @test d_mid > safe_d(256)
    @test_logs StabilizerTableau(d_mid, 2; state=:mixed, inversemod=jit)
    @test_logs (:warn, r"overflow") StabilizerTableau(d_mid, 256; state=:mixed, inversemod=jit)

    # n = 0 has no dot products at all and must not warn or divide by zero.
    @test_logs StabilizerTableau(over, 0; state=:mixed, inversemod=jit)

    # The boundary value itself is safe and one past it is not. Exercised on
    # the helper directly: the constructors also demand a prime d, and
    # max_safe_dimension(n) is not prime, so no tableau can sit exactly there.
    @test_logs QuditClifford._warn_if_dimension_unsafe(safe_d(4), 4)
    @test_logs (:warn, r"overflow") QuditClifford._warn_if_dimension_unsafe(safe_d(4) + 1, 4)

    # The bound is exact, not approximate: max_safe_dimension(n) is the largest
    # d whose worst-case accumulator still fits, and one more does not. Computed
    # in Int128 so the check cannot itself overflow. This is what pins the
    # max(n, 2) factor -- without it n = 1 would be off by 2x.
    for nn in (1, 2, 4, 64, 256, 1024)
        dm = Int128(QuditClifford.max_safe_dimension(nn))
        terms = Int128(max(nn, 2))
        @test terms * (dm - 1)^2 <= typemax(Int)
        @test terms * dm^2 > typemax(Int)
    end

    # maxlog=1 budgets by the log message's id. With the default id -- the call
    # site -- one unsafe tableau would spend the budget for every dimension there
    # will ever be, silencing a later, strictly worse (d, n). The id therefore
    # carries (d, n), and the policy that follows is identity, not severity:
    # EVERY distinct pair warns once, including one that is unsafe by less than
    # a pair already reported. n = 2 last pins that half -- its accumulator is
    # the smallest of the three and it still speaks, which is what separates
    # this policy from "only a worse pair warns". Asserted in one logger so the
    # suppression is real rather than reset between blocks.
    @testset "suppression is per (d, n), not per call site" begin
        logger = Test.TestLogger(; respect_maxlog=true)
        Base.CoreLogging.with_logger(logger) do
            StabilizerTableau(over, 4; state=:mixed, inversemod=jit)
            StabilizerTableau(over, 4; state=:mixed, inversemod=jit)  # repeat: silent
            StabilizerTableau(over, 8; state=:mixed, inversemod=jit)  # new pair: warns
            StabilizerTableau(over, 2; state=:mixed, inversemod=jit)  # less unsafe: warns
        end
        warns = [r for r in logger.logs if r.level == Base.CoreLogging.Warn]
        @test length(warns) == 3
        @test [r.kwargs[:n] for r in warns] == [4, 8, 2]
        @test all(r -> r.kwargs[:d] == over, warns)
    end
end

@testset "Modular inversion strategies" begin
    @test_throws ArgumentError QuditClifford.PrecomputedInvMod(4)

    # Integer tables are converted to Vector{Int}; non-integer ones are
    # rejected, so the error names the actual mistake. An accepted Float64 table
    # would behave differently per dimension: fine at d = 2, which never takes
    # the odd-d phase branch, but a MethodError from inside binom2_mod_oddprime
    # at every odd prime.
    @test_throws ArgumentError QuditClifford.PrecomputedInvMod([1.0])
    @test_throws ArgumentError QuditClifford.PrecomputedInvMod([1 // 1])
    # A table given in any integer type is converted to Vector{Int} on
    # construction, so nothing downstream ever sees another type. Pinned by
    # storage type, not just by value.
    for tbl in (Int[1, 2], Int32[1, 2], UInt64[1, 2])
        p = QuditClifford.PrecomputedInvMod(tbl)
        @test p.lookuptable isa Vector{Int}
        @test p(2, 3) === 2
    end
    @test QuditClifford.PrecomputedInvMod(Int32(5)).lookuptable isa Vector{Int}

    precomputed = QuditClifford.PrecomputedInvMod(Int[1, 2])
    just_in_time = QuditClifford.JustInTimeInvMod()
    @test precomputed(1, 3) == 1
    @test precomputed(2, 3) == 2
    @test just_in_time(2, 3) == 2

    tab = StabilizerTableau(3, 2; state=:ghz, inversemod=just_in_time)
    canonicalize!(tab)
    @test tab.iscanonical
    @test is_pure(tab; verify=true)
end

@testset "Tableau metadata and display" begin
    mixed = StabilizerTableau(2, 2; state=:mixed)
    @test QuditClifford.ngens(mixed) == 0
    @test QuditClifford.is_mixed(mixed)
    reset!(mixed; state=:product, basis=:Z)
    @test QuditClifford.ngens(mixed) == 2
    @test !QuditClifford.is_mixed(mixed)

    stab_mixed_text = sprint(show, StabilizerTableau(2, 2; state=:mixed))
    @test occursin("Stabilizer Tableau:", stab_mixed_text)
    @test occursin("no generators", stab_mixed_text)

    stab_one_text = sprint(show, StabilizerTableau(2, 1; state=:product, basis=:Z))
    @test occursin("    Tableau:", stab_one_text)
    @test occursin("X", stab_one_text)
    @test occursin("Z", stab_one_text)

    stab_two_text = sprint(show, StabilizerTableau(2, 2; state=:product, basis=:Z))
    @test occursin(" X     Z ", stab_two_text)

    partial = reshape(Int[10, 0, 0, 0, 0, 0, 0], 7, 1)
    stab_partial_text = sprint(show, StabilizerTableau(11, partial))
    @test occursin("Mixed tableau", stab_partial_text)
    @test occursin("10", stab_partial_text)

    stab_large_text = sprint(show, StabilizerTableau(2, 30; state=:mixed))
    @test occursin("too large to display", stab_large_text)

    destab_mixed_text = sprint(show, DestabilizerTableau(2, 2; state=:mixed))
    @test occursin("Destabilizer Tableau:", destab_mixed_text)
    @test occursin("no generators", destab_mixed_text)

    destab_one_text = sprint(show, DestabilizerTableau(2, 1; state=:product, basis=:Z))
    @test occursin("Stabilizers:", destab_one_text)
    @test occursin("Destabilizers:", destab_one_text)

    destab_two_text = sprint(show, DestabilizerTableau(2, 2; state=:product, basis=:Z))
    @test occursin(" X     Z ", destab_two_text)
    @test occursin("Destabilizers:", destab_two_text)

    destab_partial_text = sprint(show, DestabilizerTableau(11, partial))
    @test occursin("Mixed tableau", destab_partial_text)
    @test occursin("10", destab_partial_text)

    destab_large_text = sprint(show, DestabilizerTableau(2, 30; state=:mixed))
    @test occursin("too large to display", destab_large_text)

    # The storage line follows the generator count and names the element type.
    for (TT, head) in ((StabilizerTableau, "Stabilizer"), (DestabilizerTableau, "Destabilizer")),
        (d, kw, E) in ((3, (;), UInt8), (257, (;), UInt16), (3, (; eltype=Int), Int))

        text = sprint(show, TT(d, 2; state=:product, layout=:generator, kw...))
        @test startswith(text, "$head Tableau:\n" *
                               "    Qudit dimension:  d = $d\n" *
                               "    Number of Qudits: n = 2\n" *
                               "    Generators:       m = 2\n" *
                               "    Storage:          generator-major, $(string(E))\n" *
                               "    Tableau:\n")
        large_text = sprint(show, TT(d, 30; layout=:generator, kw...))
        @test occursin("    Generators:       m = 0\n" *
                       "    Storage:          generator-major, $(string(E))\n" *
                       "    Tableau is too large to display.", large_text)
    end
end

@testset "Default storage element type" begin
    for TT in (StabilizerTableau, DestabilizerTableau)
        for (d, E) in ((2, QuditClifford._default_qubit_eltype()), (3, UInt8), (251, UInt8), (257, UInt16),
                       (65521, UInt16), (65537, Int))
            @test QuditClifford._storage_eltype(TT(d, 1)) === E
            @test QuditClifford._storage_eltype(TT(d, 1; state=:product)) === E
            @test QuditClifford._storage_eltype(TT(d, reshape([0, 1, 0], 3, 1))) === E
        end
        @test QuditClifford._storage_eltype(TT(3, 1; eltype=Int)) === Int
        @test QuditClifford._storage_eltype(TT(3, 1; eltype=UInt16)) === UInt16
    end
end

# Preset construction writes values that are already reduced, so it needs no
# separate mod pass over the (2n + storephase) × n matrix. Nothing else
# guarantees that: the GHZ generators are the natural place to write a literal
# -1, and only an assertion like this catches it once the pass is gone.
@testset "Preset tableaux are built already reduced" begin
    for TT in (StabilizerTableau, DestabilizerTableau),
        d in (2, 3, 5, 7), n in (1, 3, 4), storephase in (true, false)

        specs = Any[(:mixed, :Z), (:ghz, :Z),
                    (:product, :X), (:product, :Y), (:product, :Z)]
        n >= 3 && push!(specs, (:product, [:X, :Y, :Z][mod1.(1:n, 3)]))

        for (state, basis) in specs
            fresh = TT(d, n; state=state, basis=basis, storephase=storephase)
            after_reset = reset!(TT(d, n; state=:mixed, storephase=storephase);
                                 state=state, basis=basis)

            for tab in (fresh, after_reset)
                @test all(v -> 0 <= v < d, @view stabilizer_matrix(tab)[1:(2n), :])
                if storephase
                    dphase = QuditClifford.phase_modulus(d)
                    @test all(v -> 0 <= v < dphase, @view stabilizer_matrix(tab)[2n + 1, :])
                end
            end
        end
    end
end

# The raw-matrix constructors reduce their input and then keep mutating it as
# the tableau evolves, so they must work on a private copy whatever the input's
# layout and element type.
@testset "Raw-matrix constructors own their storage" begin
    for (label, TT) in [("StabilizerTableau", StabilizerTableau),
                        ("DestabilizerTableau", DestabilizerTableau)]
        @testset "$label d=$d" for d in (2, 3)
            pm = QuditClifford.phase_modulus(d)
            # Z₁, Z₂ on two qudits with a phase row.
            reduced = zeros(Int, 5, 2); reduced[3, 1] = 1; reduced[4, 2] = 1
            unreduced = copy(reduced); unreduced[3, 1] += d; unreduced[4, 2] -= d
            unreduced[5, 1] = pm
            inputs = [
                ("reduced", copy(reduced), (;)),
                ("unreduced", unreduced, (;)),
                ("transposed", permutedims(reduced), (;)),
                ("m columns", reduced[:, 1:1], (;)),
                ("n columns, m < n", copy(reduced), (; m=1)),
                ("Int8", Int8.(reduced), (;)),
            ]
            for (name, raw, kw) in inputs
                @testset "$name" begin
                    raw0 = copy(raw)
                    a = TT(d, raw; kw...)
                    b = TT(d, raw; kw...)
                    @test raw == raw0                       # construction leaves it alone
                    ref0 = copy(stabilizer_matrix(b))
                    c = TT(d, raw; kw...)
                    QuditClifford._load_stabilizer_matrix!(c, zero(stabilizer_matrix(c)))
                    @test stabilizer_matrix(b) == ref0       # a and b share no storage
                    @test raw == raw0                        # nor does the tableau share it with raw

                    ref = copy(stabilizer_matrix(b))
                    measure!(a, SinglePauli(1, 1, 0); outcome=0)   # anticommutes with Z₁
                    @test raw == raw0                       # so does a later update
                    @test stabilizer_matrix(b) == ref                     # and b is unaffected

                    raw .= 0
                    @test stabilizer_matrix(b) == ref                     # nor does the caller reach in
                    @test all(v -> 0 <= v < d, @view stabilizer_matrix(b)[1:4, :])
                    @test 0 <= stabilizer_matrix(b)[5, 1] < pm
                end
            end
        end
    end
end

@testset "An inverse table must match the dimension" begin
    for TT in (StabilizerTableau, DestabilizerTableau)
        raw = zeros(Int, 5, 2); raw[3, 1] = 1; raw[4, 2] = 1
        for (d, wrong) in ((7, 3), (2, 3), (3, 5))
            inv = QuditClifford.PrecomputedInvMod(wrong)
            @test_throws ArgumentError TT(d, 2; state=:ghz, inversemod=inv)
            @test_throws ArgumentError TT(d, raw; inversemod=inv)
            msg = try; TT(d, raw; inversemod=inv); "" catch e; e.msg end
            @test occursin("d - 1 = $(d - 1)", msg)
        end
        for d in (2, 3, 7)
            @test TT(d, raw; inversemod=QuditClifford.PrecomputedInvMod(d)) isa TT
            @test TT(d, raw; inversemod=QuditClifford.JustInTimeInvMod()) isa TT
        end
    end
end

@testset "Raw constructors accept an empty register" begin
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3)
        for (raw, sp) in ((zeros(Int, 0, 0), false), (zeros(Int, 1, 0), true))
            tab = TT(d, raw; m=0, storephase=sp)
            @test tab.n == tab.m == 0
            @test size(stabilizer_matrix(tab)) == (sp ? 1 : 0, 0)
            @test tab.storephase == sp
        end
    end
end

# The raw-matrix constructors read any integer matrix entry by entry in its own
# type: narrow and signed inputs, entries beyond `Int` (`BigInt`, `UInt64`
# above `typemax(Int)`) and transposed inputs are reduced like the `Int`
# matrix of their residues, and no converted or transposed copy of the input
# is made.
@testset "Raw-matrix constructors reduce any integer input in place" begin
    for d in (2, 3, 257), TT in (StabilizerTableau, DestabilizerTableau)
        n = 6
        Es = d == 2 ? (UInt8, Int, Bits) : d == 3 ? (UInt8, UInt16, Int) : (UInt16, Int)
        r = StabilizerTableau(d, n; eltype = Int, layout = :generator)
        random_state!(Xoshiro(d + n), r)
        S = stabilizer_matrix(r)
        pm = QuditClifford.phase_modulus(d)
        off = rand(Xoshiro(d), -3:3, size(S))
        # Each input together with the `Int` matrix of its residues.
        inputs = Any[
            S .+ d .* off,
            (d < 60 ? Int8 : Int16).(S) .- (d < 60 ? Int8 : Int16)(2d),
            UInt8.(S .% 256),
            BigInt.(S) .+ big(d * pm)^40 .* off,
            UInt64.(S) .+ UInt64(d * pm) * (typemax(UInt64) ÷ UInt64(2d * pm)),
            permutedims(BigInt.(S) .- big(d * pm)^30),
            permutedims(UInt8.(S .% 256)),
        ]
        for inp in inputs, E in Es, layout in (:generator, :qudit)
            G = size(inp) == size(S) ? inp : permutedims(inp)
            ref = vcat(Int.(mod.(G[1:2n, :], d)), Int.(mod.(G[2n+1:2n+1, :], pm)))
            t = TT(d, inp; eltype = E, layout)
            @test stabilizer_matrix(t) == ref
            @test t == TT(d, ref; eltype = E, layout)
        end
    end
    # No `Int` or transposed copy: a narrow input costs about the tableau.
    n = 256
    r = StabilizerTableau(2, n)
    random_state!(Xoshiro(n), r)
    S8 = UInt8.(stabilizer_matrix(r))
    for TT in (StabilizerTableau, DestabilizerTableau), E in (UInt8, Bits), inp in (S8, permutedims(S8))
        f() = TT(2, inp; eltype = E, check = false)
        f()
        @test @allocated(f()) < 1.5 * Base.summarysize(f())
    end
end

# A matrix indexed from 0, for the test below.
struct init_ZeroBased{T} <: AbstractMatrix{T}
    A::Matrix{T}
end
Base.size(o::init_ZeroBased) = size(o.A)
Base.axes(o::init_ZeroBased) = (0:(size(o.A, 1) - 1), 0:(size(o.A, 2) - 1))
Base.getindex(o::init_ZeroBased, i::Int, j::Int) = o.A[i + 1, j + 1]

# The raw-matrix constructors read their input with 1-based indices, so an
# offset-indexed input is rejected instead of being read out of bounds.
@testset "Raw-matrix constructors reject offset-indexed input" begin
    for d in (2, 3), TT in (StabilizerTableau, DestabilizerTableau)
        S = stabilizer_matrix(TT(d, 3; state = :ghz))
        for E in (d == 2 ? (UInt8, Int, Bits) : (UInt8, Int)), layout in (:generator, :qudit),
            inp in (init_ZeroBased(S), init_ZeroBased(permutedims(S)))
            @test_throws ArgumentError TT(d, inp; eltype = E, layout)
        end
    end
end

# A symbol vector indexed from 0, for the preset `basis` validation.
struct init_ZeroBasedBasis <: AbstractVector{Symbol}
    v::Vector{Symbol}
end
Base.size(o::init_ZeroBasedBasis) = size(o.v)
Base.axes(o::init_ZeroBasedBasis) = (0:(length(o.v) - 1),)
Base.getindex(o::init_ZeroBasedBasis, i::Int) = o.v[i + 1]

struct init_WideLengthBasis <: AbstractVector{Symbol}
    v::Vector{Symbol}
end
Base.size(o::init_WideLengthBasis) = size(o.v)
Base.length(o::init_WideLengthBasis) = Int128(length(o.v))
Base.getindex(o::init_WideLengthBasis, i::Int) = o.v[i]

# Every field of a tableau as independent copies; the inversion strategy, never
# mutated, by identity.
init_snapshot(tab) = Tuple(f === :inversemod ? objectid(tab.inversemod) :
                           deepcopy(getfield(tab, f)) for f in fieldnames(typeof(tab)))

# A rejected product basis must leave the whole tableau as it was: the preset
# writer clears the blocks and fills them site by site, so a basis that is
# validated only while it is written leaves a partly overwritten state behind,
# with stale m, support, pivots and duals. The next measurement then acts on a
# corrupted state.
@testset "A rejected preset basis leaves the tableau unchanged" begin
    bad_bases = (
        :invalid,                            # unknown scalar
        [:X, :invalid],                      # bad last entry
        [:X, :Z, :Y],                        # wrong length
        [:X],                                # too short
        (:X, :invalid),                      # bad tuple entry
        (:X, 1),                             # non-symbol tuple entry
        (:X, :Z, :Z),                        # tuple of the wrong length
        Any[:X, :Z],                         # vector type the writer does not take
        init_ZeroBasedBasis([:X, :Z]),       # offset axes
        1,                                   # not a basis at all
    )
    for TT in (StabilizerTableau, DestabilizerTableau), d in (2, 3, 5, 7),
        layout in (:generator, :qudit), start in (:mixed, :product, :ghz_canonical)

        tab = start === :mixed ? TT(d, 2; state=:mixed, layout) :
              start === :product ? TT(d, 2; state=:product, basis=:X, layout) :
                                   TT(d, 2; state=:ghz, layout)
        start === :ghz_canonical && canonicalize!(tab)
        ref = copy(tab)
        for bad in bad_bases
            snap = init_snapshot(tab)
            @test_throws ArgumentError reset!(tab; state=:product, basis=bad)
            @test init_snapshot(tab) == snap
            @test_throws ArgumentError TT(d, 2; state=:product, basis=bad, layout)
        end
        @test tab == ref
        # With the same outcome, the next measurement must leave the same
        # state as it does on the saved copy.
        tz = measure!(tab, SinglePauli(2, 0, 1); outcome=0)
        rz = measure!(ref, SinglePauli(2, 0, 1); outcome=0)
        @test tz == rz
        @test stabilizer_matrix(tab) == stabilizer_matrix(ref)
        TT === DestabilizerTableau && @test destabilizer_matrix(tab) == destabilizer_matrix(ref)
        @test isapprox(density_matrix(tab), density_matrix(ref); atol=1e-12)
    end

    # After the failed reset and a Z₂ measurement, site 1 stays maximally
    # mixed and only Z₂ is stabilized.
    for TT in (StabilizerTableau, DestabilizerTableau), layout in (:generator, :qudit)
        t = TT(3, 2; state=:mixed, layout)
        @test_throws ArgumentError reset!(t; state=:product, basis=[:X, :invalid])
        @test t.m == 0
        measure!(t, SinglePauli(2, 0, 1); outcome=0)
        @test stabilizer_matrix(t)[:, 1] == [0, 0, 0, 1, 0]
        ρ = density_matrix(t)
        # Qudit 1 is the most significant digit of the basis index.
        p1 = [sum(real(ρ[1 + 3a + b, 1 + 3a + b]) for b in 0:2) for a in 0:2]
        @test isapprox(p1, fill(1 / 3, 3); atol=1e-12)
    end

    for TT in (StabilizerTableau, DestabilizerTableau), storephase in (true, false)
        t = TT(2, 2; state=:Y, eltype=Int, storephase)
        snap = init_snapshot(t)
        for (state, basis) in ((:prod, [:X, :invalid]), (:product_state, (:X, 2)),
                               (:X, :Y), (:X, [:X, :X]), (:mixed, :X), (:ghz, :X),
                               (:unknown, :Z), (:product, init_WideLengthBasis([:X])))
            @test_throws ArgumentError reset!(t; state, basis)
            @test init_snapshot(t) == snap
        end
        reset!(t; state=:product, basis=init_WideLengthBasis([:X, :Z]))
        @test t == TT(2, 2; state=:product, basis=(:X, :Z), eltype=Int, storephase)
    end

    # Valid bases still work, through every accepted container, and reuse the
    # tableau's storage.
    for TT in (StabilizerTableau, DestabilizerTableau), layout in (:generator, :qudit)
        t = TT(2, 3; state=:mixed, layout)
        sx, sz, phase = t.stab_x, t.stab_z, t.phase
        duals = TT === DestabilizerTableau ? (t.destab_x, t.destab_z) : nothing
        for basis in (:y, [:x, :Y, :z], (:X, :y, :Z), view([:Z, :X, :Y, :Z], 2:4))
            reset!(t; state=:product, basis)
            @test t == TT(2, 3; state=:product, basis, layout)
            @test t.stab_x === sx && t.stab_z === sz && t.phase === phase
            if TT === DestabilizerTableau
                @test (t.destab_x, t.destab_z) === duals
            end
        end
    end
end

@testset "Product basis validation reuses vectors and snapshots views" begin
    basis = [:x, :Y, :z]
    @test QuditClifford._checked_product_basis(basis, 3) === basis
    @test basis == [:x, :Y, :z]

    snapshot = QuditClifford._checked_product_basis(view(basis, :), 3)
    basis[2] = :Z
    @test snapshot == [:X, :Y, :Z]
end

@testset "A product reset uses the same basis for stabilizers and duals" begin
    for d in (2, 3), layout in (:generator, :qudit), other in (:Z, :invalid)
        t = DestabilizerTableau(d, 2; state=:ghz, layout)
        # The indices change from [1, 1] to [1, 2] during reset, before
        # the dual builder reads the basis.
        basis = view([:X, other], t.support_lo)
        @test basis == [:X, :X]
        ref = DestabilizerTableau(d, 2; state=:product, basis=copy(basis), layout)
        reset!(t; state=:product, basis)
        @test stabilizer_matrix(t) == stabilizer_matrix(ref)
        @test destabilizer_matrix(t) == destabilizer_matrix(ref)
    end
end

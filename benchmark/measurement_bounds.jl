# End-to-end timing, separate from the CI microbenchmarks.
# For steady-state comparisons, prepare one checkpoint and use it for both
# revisions. See benchmark/README.md for the two commands.
# Optional trailing arguments: checkpoint, draw|replay|audit|prepare, seed. A checkpoint
# serializes (raw X/Z generator matrix, RNG). Use "-" for a fresh X product.
# prepare accepts a final step count (default 4L) and writes a new checkpoint.
using QuditClifford, Random, Serialization, SHA, Statistics

function event(rng, circuit, n)
    if circuit == :open
        return rand(rng) < 0.5 ? rand(rng, 1:n) : -rand(rng, 1:n-1)
    end
    if rand(rng) < 0.688
        a = rand(rng, 1:2n)
        rand(rng, 1:1) # Preserve the event RNG draw for the fixed exponent b = 1.
        return n + a
    end
    j = rand(rng, 1:n)
    return rand(rng) < 0.5 ? j : -j
end

function parity_string(n, x, z1, z2)
    v = zeros(Int, 2n)
    v[1:n] .= 1
    x != 0 && (v[x] = 0)
    v[n+z1] = v[n+z2] = 1
    return GeneralPauli(v, 0)
end

function run_event!(rng, tab, code)
    n = tab.n
    if code < 0
        j = -code
        j == n && return measure!(rng, tab, parity_string(n, 0, n, 1))
        return measure!(rng, tab, DoublePauli(j, 0, tab.d-1, j+1, 0, 1))
    elseif code <= n
        return measure!(rng, tab, SinglePauli(code, 1, 0))
    end
    a = code - n
    j = cld(a, 2)
    k, l = mod1(j+1, n), mod1(j+2, n)
    if isodd(a)
        j == n-1 && return measure!(rng, tab, parity_string(n, j, k, l))
        return measure!(rng, tab, TriplePauli(j, 1, 0, k, 0, 1, l, 0, 1))
    end
    j == n && return measure!(rng, tab, parity_string(n, l, j, k))
    return measure!(rng, tab, TriplePauli(j, 0, 1, k, 0, 1, l, 1, 0))
end

function advance!(tab, rng, circuit, count, trace, offset)
    for i in 1:count
        code = isnothing(trace) ? event(rng, circuit, tab.n) : trace[offset+i]
        run_event!(rng, tab, code)
    end
end

function make_checkpoint(circuit, d, layout, n, seed, steps, path)
    rng = Xoshiro(seed)
    tab = StabilizerTableau(d, n; state=:X, storephase=false, layout,
                             eltype=d == 2 ? Bits : UInt8)
    advance!(tab, rng, circuit, steps * 2n, nothing, 0)
    serialize(path, (UInt8.(stabilizer_matrix(tab)), rng))
end

function audit!(tab, rng, circuit)
    outcomes = UInt8[]
    for steps in (64, 20, 20, 20, 20, 20, 20)
        for _ in 1:(2tab.n * steps)
            code = event(rng, circuit, tab.n)
            push!(outcomes, run_event!(rng, tab, code))
        end
        width = sum(r - l + 1 for (l, r) in stabilizer_endpoints(tab))
        if hasproperty(tab, :support_lo)
            cached = sum(tab.support_hi) - sum(tab.support_lo) + tab.m
            println((; mean_width=width/tab.m, cached_over_exact=cached/width))
        else
            println((; mean_width=width/tab.m))
        end
    end
    @assert length(outcomes) == (64 + 6*20) * 2tab.n
    println((; outcomes_sha256=bytes2hex(sha256(outcomes))))
end

function main(args)
    circuit, d = Symbol(args[1]), parse(Int, args[2])
    layout, n = Symbol(args[3]), parse(Int, args[4])
    circuit in (:open, :ring) && n >= 3 || error("expected open or ring and L ≥ 3")
    d in (2, 3) || error("expected d = 2 or 3")
    circuit == :ring && d != 2 && error("Majorana ring requires d = 2")
    path = get(args, 5, "-")
    mode = get(args, 6, "draw")
    seed = parse(Int, get(args, 7, "1"))
    if mode == "prepare"
        path == "-" && error("prepare needs an output checkpoint path")
        ispath(path) && error("checkpoint already exists at $path")
        steps = parse(Int, get(args, 8, string(4n)))
        steps >= 0 || error("checkpoint steps must be nonnegative")
        return make_checkpoint(circuit, d, layout, n, seed, steps, path)
    end
    mode in ("draw", "replay", "audit") || error("expected draw, replay, audit or prepare")
    rng = Xoshiro(seed)
    E = d == 2 ? Bits : UInt8
    setup = @elapsed if path == "-"
        tab = StabilizerTableau(d, n; state=:X, storephase=false, layout, eltype=E)
    else
        raw, rng = deserialize(path)
        size(raw) == (2n, n) || error("checkpoint shape")
        tab = StabilizerTableau(d, raw; check=false, storephase=false, layout, eltype=E)
    end
    # In replay mode the events follow the same live trajectory as in draw
    # mode. The timed RNG supplies outcomes only, so compare its state within
    # each mode. Phases are off and outcomes do not influence later events.
    trace = if mode == "replay"
        ref, rr = copy(tab), copy(rng)
        map(1:((64 + 6*20) * 2n)) do _
            code = event(rr, circuit, n)
            run_event!(rr, ref, code)
            code
        end
    end
    samples = Float64[]
    allocations = Int[]
    if mode == "audit"
        audit!(tab, rng, circuit)
    else
        advance!(tab, rng, circuit, 64*2n, trace, 0)
        for w in 0:5
            trial = @timed advance!(tab, rng, circuit, 20*2n, trace, (64 + 20w)*2n)
            if w > 0
                push!(samples, 1000trial.time/20)
                push!(allocations, trial.bytes)
            end
        end
    end
    # Stable across layouts and host endianness: signed little-endian 64-bit
    # entries of the logical X-over-Z matrix, in Julia column-major order.
    matrix = htol.(Int64.(stabilizer_matrix(tab)))
    digest = bytes2hex(sha256(reinterpret(UInt8, vec(matrix))))
    package = pkgdir(QuditClifford)
    revision = ispath(joinpath(package, ".git")) ?
        readchomp(`git -C $package rev-parse HEAD`) : "source archive"
    println((; circuit, d, layout, n, mode, package, revision, julia=VERSION,
             setup, ms_per_step=samples, median=isempty(samples) ? missing : median(samples),
             bytes_per_window=allocations, digest, next_rng=rand(rng, UInt64)))
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)

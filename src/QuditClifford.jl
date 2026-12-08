"""
    QuditClifford

Tools for prime-dimensional qudit stabilizer states represented by stabilizer
and destabilizer tableaux. The package supports pure and mixed states, Clifford
unitaries and uniformly random Cliffords and stabilizer states, Pauli
measurements, expectation values, dephasing, trace-out and reset channels,
canonicalization, entanglement entropy and negativity, mutual and conditional
information, and exact or dense state vectors for inspecting small states.
"""
module QuditClifford

export AbstractTableau, StabilizerTableau, DestabilizerTableau,
    reset!, entanglement_entropy, entanglement_profile, entanglement_profile!,
    entanglement_negativity, mutual_information, tripartite_information,
    conditional_mutual_information,
    measure!, dephase!, traceout!, AbstractPauli, FewQuditPauli, GeneralPauli,
    SinglePauli, DoublePauli, TriplePauli, NPauli, canonicalize!, canonicalize_clip!,
    stabilizer_endpoints, expect!, expect_int!, is_pure,
    AbstractClifford, Fourier, Phase, Multiplier, PauliGate, SUM, CPhase, SWAP,
    CliffordOperator,
    apply!, conjugate,
    random_clifford, random_clifford!, random_state!,
    StabilizerKet, ket, state_vector, density_matrix,
    stabilizer_matrix, destabilizer_matrix,
    qudit_major!, generator_major!, tableau_layout,
    Bits, tableau_eltype

import Random, Primes
import Random.rand!
import LoopVectorization
import LoopVectorization.@turbo
import PrecompileTools


# include the sub files
include("modular.jl")
include("helper.jl")
include("xz_block.jl")
include("bit_block.jl")
include("byte_transpose.jl")
include("clifford_arithmetic.jl")
include("inversemod.jl")
include("rank_workspaces.jl")
include("abstract_tableau.jl")
include("stabilizer_tableau.jl")
include("destabilizer_tableau.jl")
include("tableau_storage.jl")
include("layout.jl")
include("canonicalize.jl")
include("tableau_equality.jl")
include("operator.jl")
include("support_bounds.jl")
include("span_decomposition.jl")
include("rank_copies_bits.jl")
include("projective_measurement.jl")
include("measure_qudit_major.jl")
include("span_qudit_major.jl")
include("measure_bits.jl")
include("span_decomposition_bits.jl")
include("canonicalize_qudit_major.jl")
include("canonicalize_bits.jl")
include("clipped_gauge.jl")
include("entanglement_entropy.jl")
include("channels.jl")
include("entanglement_negativity.jl")
include("mutual_information.jl")
include("conditional_mutual_information.jl")
include("check_purity.jl")
include("expectation_value.jl")
include("clifford_gates.jl")
include("apply_clifford.jl")
include("apply_qudit_major.jl")
include("apply_bits.jl")
include("apply_named.jl")
include("clifford_operator.jl")
include("random_clifford.jl")
include("state_expansion.jl")
include("dense_states.jl")
include("precompile.jl")

end

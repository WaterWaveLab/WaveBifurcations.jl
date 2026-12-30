# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)

using Aqua
using Documenter
using DoubleFloats
using ExplicitImports
using LinearAlgebra
using Printf
using Random
using Test
using WaterWaveBase
using WaterWaveTestSuite
using WaveBifurcations
using WaveContinuation
using WaveOrbits

@testset "WaveBifurcations.jl" begin
    @testset "Types, linear algebra, and exact Taylor-jet multilinear AD" begin
        include("test_types_ad.jl")
    end

    @testset "Equilibria, bordered systems, Lyapunov–Schmidt, and Kuznetsov normal forms" begin
        include("test_equilibria_normal_forms.jl")
    end

    @testset "Reversible spatial dynamics, Wilton ripples, and equivariant PDE snaking" begin
        include("test_spatial_equivariant.jl")
    end

    @testset "Limit-cycle bifurcations, PRC/dPRC, BT-homoclinic startup, and discrete maps" begin
        include("test_cycles_maps.jl")
    end

    @testset "Package quality (Aqua, ExplicitImports, and help coverage)" begin
        Aqua.test_all(WaveBifurcations; ambiguities = false)
        @test isempty(Test.detect_ambiguities(WaveBifurcations))
        @test ExplicitImports.check_no_implicit_imports(WaveBifurcations) === nothing
        @test ExplicitImports.check_no_stale_explicit_imports(WaveBifurcations) === nothing
        @test ExplicitImports.check_all_explicit_imports_via_owners(WaveBifurcations) === nothing
        help = WaterWaveTestSuite.check_help(WaveBifurcations)
        @test isempty(help.data.absent)
        @test WaterWaveTestSuite.passed(help)
    end

    @testset "Docstring jldoctests" begin
        DocMeta.setdocmeta!(WaveBifurcations, :DocTestSetup, :(using WaveBifurcations); recursive = true)
        doctest(WaveBifurcations; manual = false)
    end
end

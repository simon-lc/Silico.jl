################################################################################
# Headless, reduced reproduction of the single-level vs bilevel comparison of the
# paper (Fig. 9: failure rate / collision violation / iteration count on the
# object-dropping scenario, and Fig. 11: solve time).
#
# It follows examples/benchmark/benchmark_performance.jl (same mechanisms, same
# solver options, same initial-condition sampler, same 1.5 s horizon) but skips
# the MeshCat visualisation and Plots heat maps, and runs on a subset of the
# (frequency, relaxation) grid with fewer initial conditions. The numbers are
# compared with the authors' data in examples/benchmark/performance_data/*.dat.
#
# Environment variables:
#   SILICO_N_IC        initial conditions per grid cell        (default 10)
#   SILICO_FREQS       simulation frequencies in Hz, comma sep (default 10,30,100)
#   SILICO_TOLS        relaxation values, comma separated      (default 1e-3,1e-6)
#   SILICO_OUTPUT_DIR  where results.csv is written            (default: a tempdir)
################################################################################
using Printf
using Random
using Statistics
using Silico
using Silico: get_polytope_collision, get_bilevel_polytope_collision, set_timestep!, simulate!
using Silico.Mehrotra

const REPO = normpath(joinpath(@__DIR__, ".."))
const BENCH = joinpath(REPO, "examples", "benchmark")

# Same sampler as examples/benchmark/benchmark_methods.jl (seeded with 0).
function generate_initial_conditions(N::Int, z_max::Vector{T}, z_min::Vector{T}) where T
    Random.seed!(0)
    nz = length(z_min)
    return [z_min + rand(nz) .* (z_max .- z_min) for _ = 1:N]
end

# Collision violation as in benchmark_methods.jl::contact_violation (max floor
# penetration over the trajectory, measured with the bilevel collision detector).
# Upstream later switched get_polytope_collision's floor contact from EnvContact2D
# to PolyHalfSpace, which that function does not recognise (it would silently
# report 0 for the single-level method), so PolyHalfSpace is accepted here too.
function contact_violation(mechanism, storage)
    violation = 0.0
    for contact in mechanism.contacts
        contact isa Union{Silico.EnvContact2D,Silico.EnvBilevelContact2D,Silico.PolyHalfSpace} || continue
        detector = Silico.CollisionDetector(contact.parent_shape, contact.child_shape)
        idx = Silico.find_body_index(mechanism.bodies, contact.parent_name)
        for x in storage.x
            ϕ = Silico.contact_data(x[idx], zeros(3), detector)[1]
            violation = max(violation, max(-ϕ[1], 0.0))
        end
    end
    return violation
end

parse_list(s) = parse.(Float64, split(s, ","))
n_ic = parse(Int, get(ENV, "SILICO_N_IC", "10"))
freqs = parse_list(get(ENV, "SILICO_FREQS", "10,30,100"))
tols = parse_list(get(ENV, "SILICO_TOLS", "1e-3,1e-6"))
outdir = get(ENV, "SILICO_OUTPUT_DIR", mktempdir())
mkpath(outdir)

# Full grid of the paper, used to index the authors' .dat files.
paper_freqs = [10, 20, 30, 50, 70, 100]
paper_tols = [1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10]

function read_pgf(path, offset_i)
    # save_pgf_matrix writes 4 corner lines per cell; the first one of each cell is
    # (offset_i + i - 1.5, j - 1.5, value).
    vals = Dict{Tuple{Int,Int},Float64}()
    lines = filter(l -> !isempty(strip(l)), readlines(path))
    for k in 1:4:length(lines)
        f = parse.(Float64, split(strip(lines[k])))
        vals[(Int(round(f[1] - offset_i + 1.5)), Int(round(f[2] + 1.5)))] = f[3]
    end
    return vals
end
paper = Dict{String,Dict{Tuple{Int,Int},Float64}}()
for (suffix, off) in (("single_level", 0), ("bilevel", 1 + length(paper_freqs)))
    for metric in ("failure_rate", "violation_rate", "iterations")
        paper["$(metric)_$(suffix)"] = read_pgf(
            joinpath(BENCH, "performance_data", "$(metric)_$(suffix).dat"), off)
    end
end

################################################################################
# mechanisms (identical to benchmark_performance.jl)
################################################################################
A0 = [[+1.0 +0.2; -0.0 +1.0; -1.0 -0.3; +0.0 -1.0; +0.8 -0.8]]
b0 = [0.40 * [+1.0, +1.0, +1.0, +1.0, +1.0]]
timestep = 0.02
gravity = -9.81
mass = 1.0
inertia = 0.2 * ones(1, 1)
friction_coefficient = 0.20

println("[demo] building single-level mechanism (symbolic derivatives)")
mech = get_polytope_collision(;
    timestep=timestep, gravity=gravity, mass=mass, inertia=inertia,
    friction_coefficient=friction_coefficient, method_type=:symbolic,
    A=A0, b=b0,
    options=Mehrotra.Options(verbose=false, complementarity_tolerance=1e-4,
        compressed_search_direction=true, max_iterations=30,
        sparse_solver=true, warm_start=false))

println("[demo] building bilevel mechanism (finite-difference derivatives)")
bilevel_mech = get_bilevel_polytope_collision(;
    timestep=timestep, gravity=gravity, mass=mass, inertia=inertia,
    friction_coefficient=friction_coefficient, method_type=:finite_difference,
    A=A0, b=b0,
    options=Mehrotra.Options(verbose=false, complementarity_tolerance=1e-4,
        compressed_search_direction=false, max_iterations=30,
        sparse_solver=true, warm_start=false))

z_min = [0.0, +sqrt(2) / 2, 0, -1, -2, -1]
z_max = [0.0, +1.5, 2π, +1, +0, +1]
initial_conditions = generate_initial_conditions(100, z_min, z_max)[1:n_ic]
horizon = 1.5

function evaluate(mechanism, timestep, tol, z0, H)
    set_timestep!(mechanism, timestep)
    mechanism.solver.options.complementarity_tolerance = tol
    mechanism.solver.options.residual_tolerance = tol / 10
    Mehrotra.initialize_solver!(mechanism.solver)
    max_it = mechanism.solver.options.max_iterations
    try
        storage, t = simulate!(mechanism, copy(z0), H, timing=true)
        failed = any(storage.iterations .== max_it)
        return (violation=contact_violation(mechanism, storage),
            iterations=mean(storage.iterations), failed=failed, time=t, steps=H)
    catch e
        @warn "Solver errored" exception = e
        return (violation=0.0, iterations=Float64(max_it), failed=true, time=NaN, steps=H)
    end
end

# warm-up (compilation) on one short run each
evaluate(mech, 0.1, 1e-3, initial_conditions[1], 5)
evaluate(bilevel_mech, 0.1, 1e-3, initial_conditions[1], 5)

csv = open(joinpath(outdir, "results.csv"), "w")
println(csv, "method,freq_hz,rho,n_ic,failure_rate,violation,iterations,solve_us_per_step,paper_failure_rate,paper_violation,paper_iterations")
rows = []
for f in freqs, ρ in tols
    H = Int(floor(horizon * f))
    i = findfirst(==(Int(f)), paper_freqs)
    j = findfirst(x -> isapprox(x, ρ), paper_tols)
    for (name, m, suffix) in (("single", mech, "single_level"), ("bilevel", bilevel_mech, "bilevel"))
        res = [evaluate(m, 1 / f, ρ, z0, H) for z0 in initial_conditions]
        fr = mean(getfield.(res, :failed))
        vio = mean(getfield.(res, :violation))
        it = mean(getfield.(res, :iterations))
        ok = filter(r -> !isnan(r.time), res)
        us = isempty(ok) ? NaN : 1e6 * sum(getfield.(ok, :time)) / sum(getfield.(ok, :steps))
        p = (i === nothing || j === nothing) ? (NaN, NaN, NaN) :
            (paper["failure_rate_$suffix"][(i, j)], paper["violation_rate_$suffix"][(i, j)],
             paper["iterations_$suffix"][(i, j)])
        @printf("[demo] %-7s f=%3d Hz rho=%.0e: failure %.2f (paper %.2f)  violation %.2e (paper %.2e)  iterations %5.2f (paper %5.2f)  %.0f us/step\n",
            name, f, ρ, fr, p[1], vio, p[2], it, p[3], us)
        println(csv, join((name, f, ρ, n_ic, fr, vio, it, us, p...), ","))
        push!(rows, (name=name, f=f, ρ=ρ, fr=fr, vio=vio, it=it, us=us))
    end
end
close(csv)

single = filter(r -> r.name == "single", rows)
bilevel = filter(r -> r.name == "bilevel", rows)
fr_s, fr_b = mean(getfield.(single, :fr)), mean(getfield.(bilevel, :fr))
vio_s, vio_b = mean(getfield.(single, :vio)), mean(getfield.(bilevel, :vio))
us_s, us_b = mean(filter(!isnan, getfield.(single, :us))), mean(filter(!isnan, getfield.(bilevel, :us)))
@printf("[demo] SUMMARY failure rate: single-level %.3f vs bilevel %.3f (paper: ~0.001 vs 0.55-0.95)\n", fr_s, fr_b)
@printf("[demo] SUMMARY mean collision violation: single-level %.2e vs bilevel %.2e (ratio %.0fx; paper: >100x)\n", vio_s, vio_b, vio_b / max(vio_s, eps()))
@printf("[demo] SUMMARY mean solve time per step: single-level %.0f us vs bilevel %.0f us (ratio %.1fx; paper Fig. 11: ~30x)\n", us_s, us_b, us_b / us_s)
println("[demo] results written to ", joinpath(outdir, "results.csv"))

pass = fr_s < fr_b && vio_s <= vio_b && fr_s <= 0.1
println("[demo] benchmark: ", pass ? "PASS" : "FAIL")
exit(pass ? 0 : 1)

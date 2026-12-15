# Silico.jl (RAL 2023, "Single-Level Differentiable Contact Simulation") -- headless CPU demo.
#
# Build:
#   docker build -t osrr/simon-lc__silico.jl:demo .
# Run (unit tests + headless reproduction of the paper's performance benchmark):
#   docker run --rm osrr/simon-lc__silico.jl:demo
# Only the test suite:
#   docker run --rm osrr/simon-lc__silico.jl:demo julia --project=/opt/Silico.jl -e 'using Pkg; Pkg.test()'
#
# Julia 1.7 matches the upstream CI and test/Manifest.toml (julia_version 1.7.2).
# Mehrotra.jl (the interior-point solver) is added from GitHub at the v0.3.0 tag
# required by Project.toml [compat], as in the upstream CI.
# StaticArraysCore is pinned to 1.4.0: with 1.4.5 the pinned StaticArrays 1.5.9 fails
# to precompile on Julia 1.7 (UndefVarError: require_one_based_indexing).
FROM julia:1.7.3

ENV JULIA_DEPOT_PATH=/opt/julia_depot \
    JULIA_NUM_THREADS=1 \
    JULIA_PKG_PRECOMPILE_AUTO=0 \
    JULIA_NUM_PRECOMPILE_TASKS=3

# Blink.jl (a MeshCat dependency) needs unzip in its build step. The bullseye-security
# pool of this 2022 image now returns 404, so that suite is dropped for this one package.
RUN sed -i '/bullseye-security/d' /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends unzip \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 silico \
    && mkdir -p /opt/Silico.jl /opt/julia_depot \
    && chown silico:silico /opt/Silico.jl /opt/julia_depot
USER silico

WORKDIR /opt/Silico.jl
COPY --chown=silico:silico Project.toml ./
COPY --chown=silico:silico src ./src
COPY --chown=silico:silico environment ./environment
COPY --chown=silico:silico test ./test
COPY --chown=silico:silico examples/benchmark ./examples/benchmark

RUN julia --project=. -e 'using Pkg; \
        Pkg.add(PackageSpec(url="https://github.com/simon-lc/Mehrotra.jl", rev="v0.3.0")); \
        Pkg.add(PackageSpec(name="StaticArraysCore", version="1.4.0")); \
        Pkg.pin("StaticArraysCore"); \
        Pkg.instantiate(); \
        Pkg.add(["Test", "BenchmarkTools", "FiniteDiff", "Random", "SparseArrays", "Statistics"]); \
        Pkg.precompile(); \
        using Silico'

COPY --chown=silico:silico docker ./docker

CMD ["bash", "/opt/Silico.jl/docker/run_demo.bash"]

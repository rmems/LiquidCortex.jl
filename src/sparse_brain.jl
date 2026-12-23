# SPDX-License-Identifier: MIT OR Apache-2.0
#
# sparse_brain.jl — Ensemble 65,536-Neuron Sparse CUDA Liquid State Machine
#
# LiquidCortex V2 "Brain" — 4-Lobe Ensemble Architecture
#
# Architecture:
#   4 parallel lobes × 65,536 LIF neurons each
#   Varying time constants: τ_m ∈ {10ms, 25ms, 50ms, 100ms}
#   Xavier/Glorot W_out initialization (breaks zero-readout deadlock)
#   Sparse connectivity (1% connection probability, Float16 weights)
#   Recurrent W rescaled to a measured spectral radius (Krylov estimate)
#   STDP covariance learning rule
#   Rolling 1,000-tick spike history for deep temporal covariance
#   Generic inhibition interface (caller provides stress signal)
#
# ═══════════════════════════════════════════════════════════════════════════════

using CUDA
using SparseArrays
using LinearAlgebra
using Statistics
using Random
using Printf
using ArnoldiMethod: ArnoldiMethod

# ─── Constants ────────────────────────────────────────────────────────────────

const N = 65_536        # Reservoir neuron count per lobe
const CONN_PROB = 0.01          # 1% sparse connectivity → ~42M non-zero synapses
const DT = 1.0f0         # Simulation timestep (normalized to tick interval)
const HIST_DEPTH = 1000          # Rolling history depth (ticks) for deep temporal covariance
const COV_SUBSAMPLE = 8192          # Subsampled neurons for tractable covariance (avoids 17 GB N×N)
const SPECTRAL_RADIUS = 0.9f0       # Target spectral radius ρ(W) of the recurrent matrix
const RHO_MAX_RESTARTS = 500        # Implicit Arnoldi restarts for the ρ(W) estimate
const RHO_KRYLOV_DIM = 80           # Krylov basis vectors per restart cycle
const RHO_REL_TOL = 1.0f-4          # Ritz residual tolerance ‖Wx − λx‖ ≤ rel_tol·|λ| (floored at ε‖H‖)
const RHO_REL_TOL_RETRY = 1.0f-2    # Looser tolerance tried once when the first run does not converge

# ── Lobe time constants (membrane τ_m in ms) ─────────────────────────────────
const LOBE_TAUS = Float32[10.0, 25.0, 50.0, 100.0]
const LOBE_NAMES = ["Fast", "Medium", "Slow", "Integrator"]
const N_LOBES = 4

# ── Ensemble Aggregation Weights ─────────────────────────────────────────────
# Fast lobe reacts quickest → highest weight for immediate signals
const LOBE_WEIGHTS = Float32[0.4, 0.3, 0.2, 0.1]

# ── Ornstein-Uhlenbeck SDE Parameters ────────────────────────────────────────
# dV_j = ((V_rest - V_j) / τ_m + Σᵢ Wᵢⱼ · Sᵢ(t)) dt + σ dWₜ

const V_REST = -65.0f0       # Resting potential (mV)
const V_THRESH = -50.0f0       # Spike threshold (mV)
const V_RESET = -70.0f0       # Post-spike reset (mV)
const SIGMA = 2.0f0         # OU noise amplitude
const REFRAC_T = 5             # Refractory period (timesteps)

# ── STDP Parameters ──────────────────────────────────────────────────────────
# Pair-based trace rule applied to the sparse recurrent edges
# (see `_pair_stdp_kernel!`):
#   Δwᵢⱼ = η · (trace_pre[i] · s[j] − s[i] · trace_post[j])
# Both traces decay with TAU_TRACE.

const ETA = 0.001f0       # Learning rate
const TAU_TRACE = 20.0f0        # Eligibility trace decay
const W_MAX = 1.0f0         # Weight saturation (Float16 range)

# Precompute Float32 scalars on the CPU so CUDA broadcasts stay monomorphic.
# Used as the default noise scale; per-brain steps use `cfg.sigma * sqrt(cfg.dt)`.
const OU_NOISE_SCALE = SIGMA * sqrt(DT)

# ── Inhibition parameters ───────────────────────────────────────────────────
const INHIBITION_GAIN = 15.0f0    # mV increase per unit of inhibition
const MAX_INHIBITION = 3.0f0       # Maximum inhibition clamp

"""
    BrainConfig

Runtime hyperparameters for a [`SparseBrain`](@ref) lobe. Module-level
constants (`N`, `CONN_PROB`, …) remain the defaults; pass a customized
`BrainConfig` to sweep reservoir size, sparsity, spectral radius, LIF
biophysics, or the RNG stream.

`cov_subsample` is clamped to `min(cov_subsample, N)` so small reservoirs
do not `BoundsError` in [`compute_reservoir_covariance!`](@ref).

# Fields
- `N`: reservoir neuron count
- `conn_prob`: recurrent connection probability
- `spectral_radius`: target spectral radius ρ(W) of the sparse recurrent
  matrix. `W` is rescaled by a measured ρ (Krylov estimate, see
  [`estimate_spectral_radius`](@ref)), so the achieved value is within a few
  percent of this target plus Float16 rounding. ρ < 1 is a necessary, not
  sufficient, condition for the echo state property of a *linear* reservoir,
  and for this hard-threshold spiking LSM it is a linearisation statistic
  only — it does not by itself guarantee fading memory.
- `dt`: Euler–Maruyama step
- `hist_depth`: rolling spike-history rows
- `cov_subsample`: neurons kept for covariance (clamped to `N`)
- `v_rest`, `v_thresh`, `v_reset`: LIF voltages (mV)
- `sigma`: OU noise amplitude
- `refrac_t`: refractory period (ticks)
- `tau_trace`: STDP eligibility decay
- `w_max`: weight clamp for STDP / readout Hebbian
- `inhibition_gain`, `max_inhibition`: public `inhibition` kwarg scaling
- `rng`: host `AbstractRNG` used for topology, weight init, host noise, and
  covariance subsampling. Default is `Random.default_rng()` (same
  `Random.seed!` path as before). Pass `Random.Xoshiro(seed)` to isolate
  the reservoir from unrelated `rand` calls. A CUDA device generator is
  not valid here — use `use_device_noise=true` on [`step!`](@ref), which
  is seeded with `CUDA.seed!`, not `Random.seed!`.

# Examples
```julia
using LiquidCortex, Random
cfg = BrainConfig(N=256, spectral_radius=0.8f0, rng=Random.Xoshiro(42))
```
"""
struct BrainConfig
    N::Int
    conn_prob::Float64
    spectral_radius::Float32
    dt::Float32
    hist_depth::Int
    cov_subsample::Int
    v_rest::Float32
    v_thresh::Float32
    v_reset::Float32
    sigma::Float32
    refrac_t::Int
    tau_trace::Float32
    w_max::Float32
    inhibition_gain::Float32
    max_inhibition::Float32
    rng::AbstractRNG

    function BrainConfig(
        N::Int, conn_prob::Float64, spectral_radius::Float32, dt::Float32,
        hist_depth::Int, cov_subsample::Int, v_rest::Float32, v_thresh::Float32,
        v_reset::Float32, sigma::Float32, refrac_t::Int, tau_trace::Float32,
        w_max::Float32, inhibition_gain::Float32, max_inhibition::Float32,
        rng::AbstractRNG,
    )
        _validate_brain_config(
            N, conn_prob, spectral_radius, dt, hist_depth, cov_subsample,
            v_rest, v_thresh, v_reset, sigma, refrac_t, tau_trace, w_max,
            inhibition_gain, max_inhibition)
        _uses_device_rng(rng) && throw(ArgumentError(
            "BrainConfig.rng must be a host RNG; pass use_device_noise=true to step! for CUDA device noise"))
        return new(
            N, conn_prob, spectral_radius, dt, hist_depth, min(cov_subsample, N),
            v_rest, v_thresh, v_reset, sigma, refrac_t, tau_trace, w_max,
            inhibition_gain, max_inhibition, rng)
    end
end

function _validate_brain_config(
    n::Int, conn_prob::Float64, spectral_radius::Float32, dt::Float32,
    hist_depth::Int, cov_subsample::Int, v_rest::Float32, v_thresh::Float32,
    v_reset::Float32, sigma::Float32, refrac_t::Int, tau_trace::Float32,
    w_max::Float32, inhibition_gain::Float32, max_inhibition::Float32,
)
    n > 0 || throw(ArgumentError("N must be positive, got $n"))
    (isfinite(conn_prob) && 0 <= conn_prob <= 1) || throw(ArgumentError(
        "conn_prob must be in [0, 1], got $conn_prob"))
    (isfinite(spectral_radius) && 0 <= spectral_radius <= floatmax(Float16)) || throw(ArgumentError(
        "spectral_radius must be finite, ≥ 0, and ≤ floatmax(Float16), got $spectral_radius"))
    (isfinite(dt) && dt > 0) || throw(ArgumentError(
        "dt must be positive and finite, got $dt"))
    hist_depth >= 2 || throw(ArgumentError(
        "hist_depth must be ≥ 2 for a defined sample covariance, got $hist_depth"))
    cov_subsample > 0 || throw(ArgumentError(
        "cov_subsample must be positive, got $cov_subsample"))
    isfinite(v_rest) || throw(ArgumentError("v_rest must be finite, got $v_rest"))
    isfinite(v_thresh) || throw(ArgumentError("v_thresh must be finite, got $v_thresh"))
    isfinite(v_reset) || throw(ArgumentError("v_reset must be finite, got $v_reset"))
    (isfinite(sigma) && sigma >= 0) || throw(ArgumentError(
        "sigma must be finite and ≥ 0, got $sigma"))
    isfinite(sigma * sqrt(dt)) || throw(ArgumentError(
        "sigma * sqrt(dt) must be finite, got sigma=$sigma, dt=$dt"))
    (0 <= refrac_t <= typemax(Int32)) || throw(ArgumentError(
        "refrac_t must be in [0, typemax(Int32)], got $refrac_t"))
    (isfinite(tau_trace) && tau_trace > 0) || throw(ArgumentError(
        "tau_trace must be positive and finite, got $tau_trace"))
    dt < tau_trace || throw(ArgumentError(
        "dt must be < tau_trace so eligibility traces decay (got dt=$dt, tau_trace=$tau_trace)"))
    (isfinite(w_max) && 0 < w_max <= floatmax(Float16)) || throw(ArgumentError(
        "w_max must be finite, > 0, and ≤ floatmax(Float16), got $w_max"))
    (isfinite(inhibition_gain) && inhibition_gain >= 0) || throw(ArgumentError(
        "inhibition_gain must be finite and ≥ 0, got $inhibition_gain"))
    (isfinite(max_inhibition) && max_inhibition >= 0) || throw(ArgumentError(
        "max_inhibition must be finite and ≥ 0, got $max_inhibition"))
    return nothing
end

"""
    BrainConfig(; N=N, conn_prob=CONN_PROB, spectral_radius=SPECTRAL_RADIUS, ...) -> BrainConfig

Keyword constructor. Numeric arguments are converted to the stored types.
`cov_subsample` is stored as `min(cov_subsample, N)`.
"""
function BrainConfig(;
    N::Integer=N,
    conn_prob::Real=CONN_PROB,
    spectral_radius::Real=SPECTRAL_RADIUS,
    dt::Real=DT,
    hist_depth::Integer=HIST_DEPTH,
    cov_subsample::Integer=COV_SUBSAMPLE,
    v_rest::Real=V_REST,
    v_thresh::Real=V_THRESH,
    v_reset::Real=V_RESET,
    sigma::Real=SIGMA,
    refrac_t::Integer=REFRAC_T,
    tau_trace::Real=TAU_TRACE,
    w_max::Real=W_MAX,
    inhibition_gain::Real=INHIBITION_GAIN,
    max_inhibition::Real=MAX_INHIBITION,
    rng::AbstractRNG=Random.default_rng(),
)
    n = Int(N)
    cp = Float64(conn_prob)
    rho = Float32(spectral_radius)
    dt32 = Float32(dt)
    hd = Int(hist_depth)
    cov = Int(cov_subsample)
    vr = Float32(v_rest)
    vt = Float32(v_thresh)
    vreset = Float32(v_reset)
    sig = Float32(sigma)
    rt = Int(refrac_t)
    tt = Float32(tau_trace)
    wm = Float32(w_max)
    ig = Float32(inhibition_gain)
    mi = Float32(max_inhibition)
    return BrainConfig(n, cp, rho, dt32, hd, cov, vr, vt, vreset, sig, rt, tt, wm, ig, mi, rng)
end

function Base.show(io::IO, cfg::BrainConfig)
    print(io, "BrainConfig(N=", cfg.N,
        ", conn_prob=", cfg.conn_prob,
        ", spectral_radius=", cfg.spectral_radius,
        ", dt=", cfg.dt,
        ", hist_depth=", cfg.hist_depth,
        ", cov_subsample=", cfg.cov_subsample, ")")
end

@inline _ou_noise_scale(cfg::BrainConfig) = cfg.sigma * sqrt(cfg.dt)

# CUDA.jl 6: the device generator is `CUDA.RNG` (`CUDA.default_rng()` / `CUDA.seed!`).
function _uses_device_rng(rng::AbstractRNG)
    T = typeof(rng)
    return nameof(T) === :RNG && parentmodule(T) === CUDA
end

"""
    cpu_randn_cu(rng, dims...) -> CuArray{Float32}

Work around CUDA.jl RNG compilation failures on this stack by generating
Float32 Gaussian samples on the host (from `rng`) and uploading them.
"""
function cpu_randn_cu(rng::AbstractRNG, dims::Integer...)
    return cu(randn(rng, Float32, Int.(dims)...))
end
cpu_randn_cu(dims::Integer...) = cpu_randn_cu(Random.default_rng(), dims...)

# The estimator always runs on the host in Float32. A Float16 reservoir is
# widened (Float16 Krylov vectors would lose the ρ estimate to rounding), and a
# device matrix is downloaded once: cuSPARSE has no mixed Float16×Float32 SpMV
# and ArnoldiMethod.jl allocates its Krylov basis on the host anyway. At the
# shipped size this is ~42 M nnz × (4 B value + 4 B row index) ≈ 340 MB.
_estimator_operand(W::SparseMatrixCSC) = SparseMatrixCSC{Float32,Int32}(W)
_estimator_operand(W::AbstractMatrix) = Matrix{Float32}(W)
# CSC/CSR use GPUArrays supertypes in CUDA 6, not AbstractCuSparseMatrix.
_estimator_operand(W::CUDA.CUSPARSE.CuSparseMatrix) = _estimator_operand(SparseMatrixCSC(W))
_estimator_operand(W::CuMatrix) = Matrix{Float32}(Array(W))

"""
    estimate_spectral_radius(W; max_iters=RHO_MAX_RESTARTS, rel_tol=RHO_REL_TOL, rng, krylov_dim=RHO_KRYLOV_DIM) -> Float32

Estimate the spectral radius ρ(W) = max |λ| of a square matrix `W` with
implicitly restarted Arnoldi (ArnoldiMethod.jl `partialschur`, `nev=1`,
`which=:LM`). The matrix is widened to a host `Float32` operand first (see
`_estimator_operand`); the Krylov subspace holds at most `krylov_dim`
vectors and is restarted up to `max_iters` times until the Ritz pair
satisfies ‖W x − λ x‖ ≤ max(ε‖H‖, rel_tol·|λ|).

Random, non-symmetric sparse matrices have an almost circular spectrum
with poorly separated edge eigenvalues; an unrestarted Krylov iteration
with a plateau stop under-estimates ρ by several percent at `N = 65_536`
(review of GH #53 PR). Restarts with a residual criterion remove that bias.

`rng` seeds the start vector. If no Ritz pair converges within `max_iters`
restarts the run is retried once at `max(RHO_REL_TOL_RETRY, 10·rel_tol)`, and
failing that the best Ritz value of a single `krylov_dim`-vector Krylov cycle
is returned; both fallbacks emit a `@warn` saying which one was used. An
`ArgumentError` is thrown only if even that single cycle yields no Ritz
value. Returns `0f0` for an empty or all-zero matrix.

Accepts host `SparseMatrixCSC`, dense matrices, `CuSparseMatrixCSC`, and
`CuMatrix` (device inputs are copied to the host).
"""
function estimate_spectral_radius(W::AbstractMatrix;
    max_iters::Integer=RHO_MAX_RESTARTS,
    rel_tol::Real=RHO_REL_TOL,
    rng::AbstractRNG=Random.default_rng(),
    krylov_dim::Integer=RHO_KRYLOV_DIM)
    rho, _ = _estimate_spectral_radius(W; max_iters=max_iters, rel_tol=rel_tol,
        rng=rng, krylov_dim=krylov_dim)
    return rho
end

# Internal: also returns the converged Schur vector (or `nothing`) so a second
# estimate on a rescaled copy of the same matrix can be warm-started with it
# (`start` kwarg), which cuts the restart count to a handful.
function _estimate_spectral_radius(W::AbstractMatrix;
    max_iters::Integer=RHO_MAX_RESTARTS,
    rel_tol::Real=RHO_REL_TOL,
    rng::AbstractRNG=Random.default_rng(),
    krylov_dim::Integer=RHO_KRYLOV_DIM,
    start::Union{Nothing,AbstractVector}=nothing)
    n = size(W, 1)
    size(W, 2) == n || throw(ArgumentError(
        "estimate_spectral_radius needs a square matrix, got $(size(W))"))
    max_iters >= 1 || throw(ArgumentError("max_iters must be ≥ 1, got $max_iters"))
    (isfinite(rel_tol) && rel_tol >= 0) || throw(ArgumentError(
        "rel_tol must be finite and ≥ 0, got $rel_tol"))
    krylov_dim >= 2 || throw(ArgumentError("krylov_dim must be ≥ 2, got $krylov_dim"))
    n == 0 && return 0.0f0, nothing
    A = _estimator_operand(W)
    all(isfinite, _nonzero_values(A)) || throw(ArgumentError(
        "estimate_spectral_radius: matrix has non-finite entries"))
    iszero(_nonzero_values(A)) && return 0.0f0, nothing
    if n == 1
        return Float32(abs(A[1, 1])), nothing
    end
    maxdim = min(Int(krylov_dim), n)
    mindim = min(max(2, maxdim ÷ 2), maxdim)
    v1 = if start === nothing || length(start) != n || !all(isfinite, start)
        randn(rng, Float32, n)
    else
        Vector{Float32}(start)
    end
    tol = Float32(rel_tol)
    res = _partialschur_rho(A, v1, tol, mindim, maxdim, Int(max_iters))
    res === nothing || return res
    # ArnoldiMethod 0.4 returns only *converged* Ritz values, so a run that
    # exhausts `restarts` yields an empty spectrum. Retry once at a looser
    # tolerance (still far inside the constructor's 5 % check) before falling
    # back to the best Ritz value of a single `maxdim` Krylov cycle, which a
    # non-finite tolerance always accepts.
    retry_tol = max(RHO_REL_TOL_RETRY, 10 * tol)
    res = _partialschur_rho(A, v1, retry_tol, mindim, maxdim, Int(max_iters))
    if res !== nothing
        @warn "estimate_spectral_radius: not converged at rel_tol=$tol after $max_iters restarts; converged at rel_tol=$retry_tol" krylov_dim = maxdim
        return res
    end
    res = _partialschur_rho(A, v1, floatmax(Float32), mindim, maxdim, 1)
    res === nothing && throw(ArgumentError(
        "estimate_spectral_radius: Arnoldi returned no Ritz value even for a single Krylov cycle"))
    @warn "estimate_spectral_radius: not converged at rel_tol=$tol or $retry_tol after $max_iters restarts; returning the best Ritz value of one $maxdim-vector Krylov cycle (unconverged estimate)" krylov_dim = maxdim
    return res
end

# One `partialschur` run. Returns `nothing` when no Ritz pair converged
# (ArnoldiMethod reports only converged values), else `(max |λ|, schur_vector)`
# where the vector spans the dominant Schur direction (usable as a warm start).
function _partialschur_rho(A, v1::Vector{Float32}, tol::Float32, mindim::Int, maxdim::Int,
                           restarts::Int)
    decomp, history = ArnoldiMethod.partialschur(A;
        v1=copy(v1), nev=1, which=:LM, tol=tol,
        mindim=mindim, maxdim=maxdim, restarts=restarts)
    (history.converged && !isempty(decomp.eigenvalues)) || return nothing
    return Float32(maximum(abs, decomp.eigenvalues)), Vector{Float32}(real.(decomp.Q[:, 1]))
end

_nonzero_values(A::SparseMatrixCSC) = nonzeros(A)
_nonzero_values(A::AbstractMatrix) = A

"""
    _scale_to_spectral_radius!(W_cpu, target; rng) -> (W_cpu, rho_before, rho_after)

Rescale the sparse Float16 matrix `W_cpu` in place so its measured spectral
radius is `target`. `rho_before` is the Krylov estimate on the input,
`rho_after` is a fresh estimate on the rescaled Float16 matrix (so it
includes Float16 rounding of the scaled entries). Returns the matrix
unchanged with `(0, 0)` when it has no nonzeros or when ρ is not measurable.
"""
function _scale_to_spectral_radius!(W_cpu::SparseMatrixCSC{Float16}, target::Float32;
    rng::AbstractRNG=Random.default_rng())
    nnz(W_cpu) == 0 && return W_cpu, 0.0f0, 0.0f0
    rho_before, q1 = _estimate_spectral_radius(W_cpu; rng=rng)
    (rho_before > 0 && isfinite(rho_before)) || return W_cpu, rho_before, rho_before
    scale_factor = Float32(target) / rho_before
    nz = nonzeros(W_cpu)
    # Only the *scaled weights* must fit Float16; the scale itself may exceed it.
    w_peak = Float32(maximum(abs, nz)) * scale_factor
    w_peak <= floatmax(Float16) || throw(ArgumentError(
        "recurrent Float16 overflow: max |w| after scaling = $w_peak (scale=$scale_factor, measured ρ=$rho_before, target ρ=$target)"))
    # Scale in Float32 and round once, instead of multiplying Float16×Float16.
    @inbounds for i in eachindex(nz)
        nz[i] = Float16(Float32(nz[i]) * scale_factor)
    end
    dropzeros!(W_cpu)
    # Rescaling preserves eigenvectors up to Float16 rounding, so the first
    # run's Schur vector is a near-converged start for the re-measure.
    rho_after = nnz(W_cpu) == 0 ? 0.0f0 :
        first(_estimate_spectral_radius(W_cpu; rng=rng, start=q1))
    return W_cpu, rho_before, rho_after
end

"""
    _generate_recurrent_cpu(cfg) -> (W::SparseMatrixCSC{Float16,Int}, rho_measured::Float32)

CPU-side sparse recurrent matrix: independent Bernoulli edges at
`cfg.conn_prob` (`sprand`), zero diagonal, then rescaled so the **measured**
spectral radius (Krylov estimate, [`estimate_spectral_radius`](@ref)) equals
`cfg.spectral_radius`. `rho_measured` is re-estimated on the final Float16
matrix, so it is a measurement of what ships, not the target. Uses `cfg.rng`.

Before this fix the scale factor used `norm(W)/sqrt(nnz(W))`, which is the
RMS of the nonzeros (≈ the 0.02 init std) and carries no spectral
information; at `N = 65_536`, `conn_prob = 0.01` that shipped ρ ≈ 23 under a
log line that printed the target 0.9 (GH #53).
"""
function _generate_recurrent_cpu(cfg::BrainConfig)
    n = cfg.N
    p = cfg.conn_prob
    if p <= 0 || n <= 1
        return spzeros(Float16, n, n), 0.0f0
    end
    rng = cfg.rng
    W_cpu = sprand(rng, n, n, p, (r, len) -> Float16.(randn(r, Float32, len) .* 0.02f0))
    @inbounds for i in 1:n
        W_cpu[i, i] = Float16(0)
    end
    dropzeros!(W_cpu)
    nnz(W_cpu) == 0 && return W_cpu, 0.0f0
    W_cpu, _, rho_after = _scale_to_spectral_radius!(W_cpu, cfg.spectral_radius; rng=rng)
    return W_cpu, rho_after
end

# ── Host-side kernels (plain arrays; unit-tested on CPU) ─────────────────────
# GPU-locked only by SparseBrain field types. Hosted CI asserts the same
# arithmetic the CUDA path uses (#55). `_pair_stdp_kernel!` calls `_pair_stdp_dw`.

"""Dynamic spike threshold after clamping `inhibition` to `[0, max_inhibition]`."""
function _inhibited_threshold(inhibition::Real;
    v_thresh::Float32=V_THRESH,
    inhibition_gain::Float32=INHIBITION_GAIN,
    max_inhibition::Float32=MAX_INHIBITION)
    inhib = clamp(Float32(inhibition), 0.0f0, max_inhibition)
    return v_thresh + inhib * inhibition_gain
end

"""Fast-lobe readout rate: 5× when `|reflex_signal| > 0.1`."""
function _reflex_fast_eta(reflex_eta::Float32, reflex_signal::Float32)
    return abs(reflex_signal) > 0.1f0 ? reflex_eta * 5.0f0 : reflex_eta
end

@inline function _lobe_reflex_eta(lobe_index::Int, reflex_eta::Float32, reflex_fast::Float32,
                                 fast_lobe_index::Int=1)
    return lobe_index == fast_lobe_index ? reflex_fast : reflex_eta
end

"""Index of the fastest (minimum-τ) lobe; ties keep the earliest index."""
function _fast_lobe_index(taus)
    imin = firstindex(taus)
    tmin = taus[imin]
    @inbounds for i in eachindex(taus)
        if taus[i] < tmin
            tmin = taus[i]
            imin = i
        end
    end
    return imin
end

@inline function _trace_decay_factor(dt::Float32, tau_trace::Float32)
    return 1.0f0 - dt / tau_trace
end

@inline function _spike_rate(n_spikes, n::Integer)
    return Float32(n_spikes) / Float32(n)
end

"""Advance circular history index. Returns `(next_idx, wrapped)`."""
function _advance_history_index(hist_idx::Integer, hist_depth::Integer)
    next = Int(hist_idx) + 1
    if next > hist_depth
        return 1, true
    end
    return next, false
end

"""Pair-STDP Δw on one edge. LTP when pre-trace co-occurs with a post spike."""
@inline function _pair_stdp_dw(trace_pre_i::Float32, s_j::Float32, s_i::Float32,
                                trace_post_j::Float32, eta::Float32)
    return eta * (trace_pre_i * s_j - s_i * trace_post_j)
end

"""Apply pair STDP to existing sparse edges (host arrays or GPU vectors)."""
function _pair_stdp_apply!(nzVal, pre_idx, post_idx, trace_pre, trace_post, S,
                           eta::Float32, w_max::Float32)
    @inbounds for i in eachindex(nzVal)
        pre = Int(pre_idx[i])
        post = Int(post_idx[i])
        dw = _pair_stdp_dw(Float32(trace_pre[pre]), Float32(S[post]),
                            Float32(S[pre]), Float32(trace_post[post]), eta)
        if dw != 0.0f0
            nzVal[i] = Float16(clamp(Float32(nzVal[i]) + dw, -w_max, w_max))
        end
    end
    return nzVal
end

"""Experimental signed Hebbian rule with traces centered across neurons."""
function _readout_hebbian_update!(W_out, output, trace_pre, reflex_eta::Float32, w_max::Float32)
    # Keep the reduction on device even when stepping asynchronously.
    centered = trace_pre .- mean(trace_pre; dims=1)
    W_out .+= reflex_eta .* sign.(output) .* centered'
    clamp!(W_out, -w_max, w_max)
    return nothing
end

function _validate_csc(colPtr::AbstractVector{<:Integer}, edge_nnz::Int)
    isempty(colPtr) &&
        throw(ArgumentError("Malformed CSC: empty colPtr"))
    colPtr[1] == 1 ||
        throw(ArgumentError("Malformed CSC: colPtr[1]=$(colPtr[1]), expected 1"))
    colPtr[end] == edge_nnz + 1 ||
        throw(ArgumentError("Malformed CSC: colPtr[end]=$(colPtr[end]) vs nnz+1=$(edge_nnz + 1)"))
    n_cols = length(colPtr) - 1
    @inbounds for col in 1:n_cols
        colPtr[col + 1] >= colPtr[col] ||
            throw(ArgumentError(
                "Malformed CSC: non-monotonic colPtr at col=$col ($(colPtr[col]) > $(colPtr[col + 1]))"))
    end
    return nothing
end

function _csc_edge_lists(colPtr::AbstractVector{<:Integer}, rowVal::AbstractVector{<:Integer})
    edge_nnz = length(rowVal)
    _validate_csc(colPtr, edge_nnz)
    n_cols = length(colPtr) - 1
    pre = Vector{Int32}(undef, edge_nnz)
    post = Vector{Int32}(undef, edge_nnz)
    k = 1
    @inbounds for col in 1:n_cols
        p_lo = Int(colPtr[col])
        p_hi = Int(colPtr[col + 1]) - 1
        p_hi > edge_nnz && throw(ArgumentError(
            "Malformed CSC: colPtr[$(col + 1)]=$(colPtr[col + 1]) exceeds nnz=$edge_nnz"))
        for p in p_lo:p_hi
            post[k] = Int32(rowVal[p])
            pre[k] = Int32(col)
            k += 1
        end
    end
    return pre, post
end

function _weighted_sum!(agg, weights, outputs)
    n = length(outputs)
    length(weights) == n || throw(LiquidCortexValidationError(
        "weights length $(length(weights)) does not match output count $n"))
    fill!(agg, zero(eltype(agg)))
    for (w, y) in zip(weights, outputs)
        agg .+= w .* y
    end
    return agg
end

function _cov_subsample_count(n::Int, cov_subsample::Int)
    return min(cov_subsample, n)
end

function _cov_subsample_indices(n::Int, cov_subsample::Int,
                               rng::AbstractRNG=Random.default_rng())
    k = _cov_subsample_count(n, cov_subsample)
    return sort(randperm(rng, n)[1:k])
end

function _spike_history_covariance(X, hist_depth::Integer)
    μ = mean(X, dims=1)
    X_centered = X .- μ
    return (X_centered' * X_centered) ./ Float32(hist_depth - 1)
end

function _format_diagnostics(tick_count, total_spikes, last_spike_rate,
                             v_thresh_dynamic, w_out_norm; name::String="")
    label = isempty(name) ? "[brain]" : "[brain:$name]"
    return string(
        label, " tick=", tick_count,
        " spikes=", total_spikes,
        " rate=", round(last_spike_rate * 100, digits=2), "%",
        " V_thresh=", round(v_thresh_dynamic, digits=1),
        " W_out_norm=", round(Float64(w_out_norm), digits=4)
    )
end

function _format_lobe_diagnostics(name, tau_m, tick_count, rate_pct)
    return @sprintf("[%s:τ=%g] tick=%d rate=%.2f%% W=n/a",
        name, tau_m, tick_count, rate_pct)
end

function _format_lobe_diagnostics(name, tau_m, tick_count, rate_pct, w_norm)
    return @sprintf("[%s:τ=%g] tick=%d rate=%.2f%% W=%.4f",
        name, tau_m, tick_count, rate_pct, w_norm)
end

# ── Pair STDP on existing sparse edges (experimental plasticity=:recurrent_stdp) ─
function _pair_stdp_kernel!(nzVal, pre_idx, post_idx, trace_pre, trace_post, S,
                            eta::Float32, w_max::Float32, nnz::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if i <= nnz
        pre = pre_idx[i]
        post = post_idx[i]
        # Pair rule: LTP when pre-trace co-occurs with post spike; LTD reverse
        dw = _pair_stdp_dw(trace_pre[pre], S[post], S[pre], trace_post[post], eta)
        # Skip clamp/write when dw==0 so eta=0 (or silent edges) never truncates
        # constructor weights that may exceed |W_MAX| before any learning.
        if dw != 0.0f0
            w = clamp(Float32(nzVal[i]) + dw, -w_max, w_max)
            nzVal[i] = Float16(w)
        end
    end
    return nothing
end

# ═══════════════════════════════════════════════════════════════════════════════
# SparseBrain: The 65,536-Neuron CUDA Reservoir
# ═══════════════════════════════════════════════════════════════════════════════

"""
    SparseBrain

A sparse CUDA reservoir lobe with OU-SDE membrane dynamics,
STDP-capable recurrent weights, and a dense readout.

Requires a CUDA GPU. Construct with
`SparseBrain(tau_m; cfg=BrainConfig(), n_in, n_out, name)` — `tau_m` accepts
any `Real` and is stored as `Float32`. Default `cfg.N` is 65,536 and needs
≥14 GB VRAM; a smaller `cfg.N` skips that floor. Constructing on a CPU-only
host fails immediately, before the recurrent COO draw. Reuse a lobe across
trials with [`reset!`](@ref); release device memory (including the host-`step!`
input buffer) with [`free!`](@ref). CuArray finalizers run if the caller never
calls `free!`.

# Fields
- `W::CuSparseMatrixCSC{Float16,Int32}`: sparse recurrent weights
- `pre_idx::CuVector{Int32}`: pre-synaptic edge indices (lazy; empty until STDP)
- `post_idx::CuVector{Int32}`: post-synaptic edge indices (lazy; empty until STDP)
- `nnz::Int`: number of recurrent nonzeros
- `W_in::CuMatrix{Float32}`: dense input weights (`cfg.N × n_in`)
- `W_out::CuMatrix{Float32}`: dense readout weights (`n_out × cfg.N`)
- `V::CuVector{Float32}`: membrane potential
- `S::CuVector{Float32}`: spike state (0 or 1)
- `refrac::CuVector{Int32}`: refractory counters
- `S_f16::CuVector{Float16}`: Float16 spike buffer for cuSPARSE SpMV
- `I_rec::CuVector{Float32}`: recurrent current
- `I_ext::CuVector{Float32}`: external (input) current
- `noise::CuVector{Float32}`: OU process noise
- `trace_pre::CuVector{Float32}`: pre-synaptic eligibility traces
- `trace_post::CuVector{Float32}`: post-synaptic eligibility traces
- `output::CuVector{Float32}`: GPU readout (`n_out`)
- `n_in::Int`: input dimension
- `n_out::Int`: output dimension
- `tau_m::Float32`: membrane time constant (ms)
- `spectral_radius_measured::Float32`: Krylov estimate of ρ(W) on the shipped
  Float16 matrix at construction (`0` when `W` has no nonzeros); compare with
  `cfg.spectral_radius`
- `cfg::BrainConfig`: reservoir hyperparameters and RNG
- `history::CuMatrix{Float32}`: rolling spike history (`cfg.hist_depth × cfg.N`)
- `hist_idx::Int64`: next history write index (circular)
- `hist_full::Bool`: `true` once the history buffer has wrapped
- `v_thresh_dynamic::Float32`: adaptive spike threshold (mV)
- `tick_count::Int64`: completed timesteps
- `total_spikes::Int64`: cumulative spike count (committed with the tick when `sync=true`)
- `last_spike_rate::Float32`: last-tick spike fraction (committed with the tick when `sync=true`)
- `name::String`: constructor label (used by `diagnostics` / `show`)
- `u_buf::CuVector{Float32}`: preallocated input buffer for host-vector `step!`

# Examples
```julia
using LiquidCortex, CUDA, Random
brain = SparseBrain(20.0; n_in=8, n_out=4, name="demo")
cfg = BrainConfig(N=256, rng=Random.Xoshiro(1))
small = SparseBrain(20.0f0; cfg=cfg, n_in=8, n_out=4)
u = zeros(Float32, 8)
step!(brain, u; inhibition=0.3f0)
y = get_output(brain)
```
"""
mutable struct SparseBrain
    # ── Synaptic weights (sparse, Float16 on GPU) ────────────────────────────
    W::CUDA.CUSPARSE.CuSparseMatrixCSC{Float16,Int32}

    # Edge lists aligned with W.nzVal (1-based): pre = column, post = row for W*S
    pre_idx::CuVector{Int32}
    post_idx::CuVector{Int32}
    nnz::Int

    # ── Input / Output weight matrices (dense, Float32) ──────────────────────
    W_in::CuMatrix{Float32}
    W_out::CuMatrix{Float32}

    # ── Neuron state vectors (Float32 on GPU) ────────────────────────────────
    V::CuVector{Float32}          # Membrane potential
    S::CuVector{Float32}          # Spike state (0 or 1)
    refrac::CuVector{Int32}       # Refractory counter

    # ── Work buffers (reused every tick) ─────────────────────────────────────
    S_f16::CuVector{Float16}
    I_rec::CuVector{Float32}
    I_ext::CuVector{Float32}
    noise::CuVector{Float32}

    # ── STDP eligibility traces ──────────────────────────────────────────────
    trace_pre::CuVector{Float32}  # Pre-synaptic trace
    trace_post::CuVector{Float32} # Post-synaptic trace

    # ── Readout state ────────────────────────────────────────────────────────
    output::CuVector{Float32}     # n_out-element readout

    # ── Dimensions ───────────────────────────────────────────────────────────
    n_in::Int                     # Input dimension
    n_out::Int                    # Output dimension

    # ── Per-lobe membrane time constant ──────────────────────────────────────
    tau_m::Float32                # τ_m in ms

    # ── Measured spectral radius of W at construction (Krylov estimate) ──────
    spectral_radius_measured::Float32

    # ── Runtime hyperparameters + RNG ───────────────────────────────────────
    cfg::BrainConfig

    # ── Rolling spike history (hist_depth × N) for deep temporal covariance ──
    history::CuMatrix{Float32}
    hist_idx::Int64               # Current write index (circular)
    hist_full::Bool               # True once buffer wraps at least once

    # ── Adaptive threshold (global inhibition) ───────────────────────────────
    v_thresh_dynamic::Float32

    # ── Diagnostics ──────────────────────────────────────────────────────────
    tick_count::Int64
    total_spikes::Int64
    last_spike_rate::Float32
    name::String
    u_buf::CuVector{Float32}

    # ── Lifecycle ────────────────────────────────────────────────────────────
    freed::Bool                       # true after free!; blocks step!/reset!/get_output

    # Hide the auto-generated all-fields positional constructor (it otherwise
    # dominates MethodError "closest candidates" with an unreadable wall).
    # `new(args...)` would otherwise accept a prefix and leave later fields
    # undefined (`SparseBrain(Val(:new))` must not succeed).
    function SparseBrain(::Val{:new}, args...)
        n = fieldcount(SparseBrain)
        length(args) == n || throw(ArgumentError(
            "internal SparseBrain constructor expected $n fields, got $(length(args))"))
        return new(args...)
    end
end

function _validate_lobe_dims(n_in::Int, n_out::Int)
    n_in > 0 || throw(ArgumentError("n_in must be positive, got $n_in"))
    n_out > 0 || throw(ArgumentError("n_out must be positive, got $n_out"))
    return nothing
end

function _validate_tau_m(tau_m::Float32)
    (isfinite(tau_m) && tau_m > 0) || throw(ArgumentError(
        "tau_m must be positive and finite, got $tau_m"))
    return nothing
end

"""Forward-Euler leak `1 - dt/tau_m` decays only when `dt < 2*tau_m`."""
function _validate_euler_leak(dt::Float32, tau_m::Float32)
    dt < 2 * tau_m || throw(ArgumentError(
        "dt must be < 2*tau_m so the Euler leak decays (got dt=$dt, tau_m=$tau_m)"))
    return nothing
end

"""
    SparseBrain(tau_m; cfg=BrainConfig(), n_in=14, n_out=16, name="default") -> SparseBrain

Initialize a sparse CUDA reservoir lobe.

Weight initialization:
  - W_recurrent: Sparse CSC, `cfg.conn_prob` connectivity, Float16.
    Rescaled so the *measured* spectral radius (Krylov estimate) equals
    `cfg.spectral_radius`; the achieved value is stored in
    `brain.spectral_radius_measured` and logged at `@debug`. A measured value
    more than 5 % off target emits a `@warn`.
  - W_in: Dense Float32, Xavier initialization √(2/n_in)
  - W_out: Dense Float32, Xavier/Glorot initialization √(2/N)
    (Breaks zero-readout deadlock — reservoir produces signals from tick 1)

# Arguments
- `tau_m::Real`: membrane time constant in milliseconds, stored as `Float32`
  (must be positive and finite). All of `0`, negatives, `NaN`, and `Inf` are
  rejected. `V` starts at `cfg.v_rest`, so the first membrane term is
  `0 / tau_m`; only `0` and `NaN` make that term `NaN`.

# Keyword Arguments
- `cfg::BrainConfig=BrainConfig()`: reservoir size, sparsity, LIF
  parameters, and RNG. Defaults match the module constants (`N=65_536`, …).
- `n_in::Int=14`: input dimension (must be positive)
- `n_out::Int=16`: readout dimension (must be positive)
- `name::AbstractString="default"`: stored label used in `diagnostics` / `show`

Prefer [`free!`](@ref) when peak VRAM matters; CuArray finalizers are the
GC fallback and must not be used as a substitute for `free!` after
`step!(; sync=false)`.

# Returns
- `SparseBrain`: GPU-resident lobe ready for [`step!`](@ref)

# Examples
```julia
using LiquidCortex, CUDA, Random
brain = SparseBrain(20.0)                       # Float64 / Int accepted
brain = SparseBrain(25; n_in=8, n_out=4, name="custom")
small = SparseBrain(20.0f0; cfg=BrainConfig(N=256, rng=Random.Xoshiro(1)))
step!(brain, zeros(Float32, brain.n_in); inhibition=0.5f0)
```
"""
function SparseBrain(tau_m::Real; cfg::BrainConfig=BrainConfig(),
    n_in::Int=14, n_out::Int=16, name::AbstractString="default")
    tau_m = Float32(tau_m)
    _validate_lobe_dims(n_in, n_out)
    _validate_tau_m(tau_m)
    _validate_euler_leak(cfg.dt, tau_m)
    # 14 GB is the floor for the default 65,536-neuron lobe. Smaller cfg.N
    # still requires a CUDA device, but not that card size.
    _require_cuda("SparseBrain"; min_vram_gb=cfg.N == N ? 14 : nothing)
    name = String(name)
    n = cfg.N
    @debug "[brain:$name] Initializing $(n)-neuron lobe (τ_m=$(tau_m)ms, in=$(n_in), out=$(n_out))..."

    xavier_std_in = sqrt(2.0f0 / Float32(n_in))
    xavier_std_out = sqrt(2.0f0 / Float32(n))
    rng = cfg.rng

    # ── 1. Sparse recurrent weight matrix (Float16, cfg.conn_prob) ──────────
    nnz_expected = round(Int, n * n * cfg.conn_prob)
    @debug "[brain:$name] Generating sparse connectivity (~$(round(nnz_expected / 1e6, digits=1))M synapses)..."

    W_cpu, rho_measured = _generate_recurrent_cpu(cfg)

    # `rho_measured` is a Krylov estimate on the shipped Float16 matrix, not
    # the target (GH #53: the old line echoed `cfg.spectral_radius`).
    @debug "[brain:$name] W_sparse: $(nnz(W_cpu)) nnz, measured ρ=$(round(rho_measured, digits=3)) (target $(cfg.spectral_radius))"
    if nnz(W_cpu) > 0 && !isapprox(rho_measured, cfg.spectral_radius; rtol=0.05)
        @warn "[brain:$name] recurrent spectral radius off target" measured = rho_measured target = cfg.spectral_radius
    end

    # Transfer to GPU as CuSparseMatrixCSC
    # Edge lists for pair STDP are built lazily in `_ensure_edge_indices!`
    # (saves ~2×Int32×nnz ≈ 340 MB/lobe when STDP is unused).
    W_gpu = CUDA.CUSPARSE.CuSparseMatrixCSC(W_cpu)
    edge_nnz = nnz(W_cpu)
    pre_idx = CUDA.zeros(Int32, 0)
    post_idx = CUDA.zeros(Int32, 0)

    # ── 2. Input weight matrix (Dense, Xavier init) ──────────────────────────
    W_in = cpu_randn_cu(rng, n, n_in)
    W_in .*= xavier_std_in

    # ── 3. Output weight matrix — Xavier/Glorot (breaks zero-readout deadlock)
    # W_out ~ N(0, √(2/N)) — ensures non-trivial readout from tick 1
    W_out = cpu_randn_cu(rng, n_out, n)
    W_out .*= xavier_std_out
    @debug "[brain:$name] W_out: Xavier/Glorot init σ=$(round(Float64(xavier_std_out), sigdigits=4))"

    # ── 4. Neuron state vectors ──────────────────────────────────────────────
    V = CUDA.fill(Float32(cfg.v_rest), n)
    S = CUDA.zeros(Float32, n)
    refrac = CUDA.zeros(Int32, n)
    S_f16 = CUDA.zeros(Float16, n)
    I_rec = CUDA.zeros(Float32, n)
    I_ext = CUDA.zeros(Float32, n)
    noise = CUDA.zeros(Float32, n)

    # ── 5. STDP traces ──────────────────────────────────────────────────────
    trace_pre = CUDA.zeros(Float32, n)
    trace_post = CUDA.zeros(Float32, n)

    # ── 6. Output + host-input scratch ───────────────────────────────────────
    output = CUDA.zeros(Float32, n_out)
    u_buf = CUDA.zeros(Float32, n_in)

    # ── 7. Rolling spike history for deep temporal covariance (on GPU) ───────
    history = CUDA.zeros(Float32, cfg.hist_depth, n)
    @debug "[brain:$name] History buffer: $(cfg.hist_depth)×$(n) = $(round(cfg.hist_depth * n * 4 / 1e6, digits=1)) MB"

    CUDA.synchronize()
    @debug "[brain:$name] ✓ Lobe initialized (τ_m=$(tau_m)ms)"

    SparseBrain(Val(:new),
        W_gpu, pre_idx, post_idx, edge_nnz,
        W_in, W_out,
        V, S, refrac,
        S_f16, I_rec, I_ext, noise,
        trace_pre, trace_post,
        output,
        n_in, n_out,
        tau_m,
        rho_measured,
        cfg,
        history, 1, false,
        Float32(cfg.v_thresh),
        0, 0, 0.0f0,
        name, u_buf,
        false)  # freed
end

const PLASTICITY_MODES = (:readout_only, :recurrent_stdp, :none)

"""Materialize CSC edge lists for pair STDP (lazy — avoids ~300MB/lobe when unused)."""
function _ensure_edge_indices!(brain::SparseBrain)
    # Both buffers must be complete; a partial upload (pre ok, post failed) must rebuild.
    length(brain.pre_idx) == brain.nnz && length(brain.post_idx) == brain.nnz &&
        brain.nnz > 0 && return nothing
    colPtr = Array(brain.W.colPtr)
    rowVal = Array(brain.W.rowVal)
    # CSC invariants (1-based Julia SparseArrays). Failures here are internal
    # faults (not LiquidCortexValidationError).
    pre, post = _csc_edge_lists(colPtr, rowVal)
    brain.pre_idx = CuArray(pre)
    brain.post_idx = CuArray(post)
    brain.nnz = length(rowVal)
    return nothing
end

function _apply_pair_stdp!(brain; eta::Float32)
    # eta==0: no learning and no clamp/rewrite of existing weights
    eta == 0.0f0 && return nothing
    _ensure_edge_indices!(brain)
    nnz = Int32(brain.nnz)
    nnz == 0 && return nothing
    threads = 256
    blocks = cld(Int(nnz), threads)
    @cuda threads=threads blocks=blocks _pair_stdp_kernel!(
        brain.W.nzVal, brain.pre_idx, brain.post_idx,
        brain.trace_pre, brain.trace_post, brain.S,
        eta, brain.cfg.w_max, nnz)
    return nothing
end

"""Fill `brain.noise` from `cfg.rng`, or CUDA's device RNG when requested."""
function _fill_noise!(brain::SparseBrain; use_device_noise::Bool)
    cfg = brain.cfg
    rng = cfg.rng
    n = cfg.N
    want_device = use_device_noise || _uses_device_rng(rng)
    if want_device
        try
            if _uses_device_rng(rng)
                Random.randn!(rng, brain.noise)
            else
                Random.randn!(brain.noise)
            end
        catch e
            # Preserve cancel / GPU faults; only fall back for RNG path failures.
            e isa InterruptException && rethrow()
            e isa CUDA.OutOfGPUMemoryError && rethrow()
            e isa CUDA.CuError && rethrow()
            @warn "LiquidCortex: device RNG failed; falling back to host rng on BrainConfig. This desynchronizes the noise stream from a pure-device run." exception = e maxlog = 1
            copyto!(brain.noise, randn(rng, Float32, n))
        end
    else
        copyto!(brain.noise, randn(rng, Float32, n))
    end
    return nothing
end

# ═══════════════════════════════════════════════════════════════════════════════
# Simulation Step: OU-SDE Dynamics + STDP Learning
# ═══════════════════════════════════════════════════════════════════════════════

"""CPU-safe plasticity/recurrent_eta checks (no GPU types)."""
function _validate_plasticity_kwargs(; plasticity::Symbol, recurrent_eta::Real)
    plasticity in PLASTICITY_MODES || throw(LiquidCortexValidationError(
        "plasticity must be one of $PLASTICITY_MODES, got :$plasticity"))
    if plasticity === :recurrent_stdp
        isfinite(Float32(recurrent_eta)) || throw(LiquidCortexValidationError(
            "recurrent_eta must be finite, got $recurrent_eta"))
    end
    return nothing
end

"""Validate public step kwargs. Throws `LiquidCortexValidationError` on misuse."""
function _validate_step_kwargs!(brain::SparseBrain, u::AbstractVector;
    plasticity::Symbol, recurrent_eta::Real)
    _assert_not_freed(brain)
    length(u) == brain.n_in || throw(LiquidCortexValidationError(
        "input has length $(length(u)), expected $(brain.n_in)"))
    _validate_plasticity_kwargs(; plasticity=plasticity, recurrent_eta=recurrent_eta)
    return nothing
end

"""Copy `u` into the preallocated `dest` buffer (no per-tick `cu(u)` alloc)."""
function _upload_input!(dest::CuVector{Float32}, u::AbstractVector)
    length(u) == length(dest) || throw(LiquidCortexValidationError(
        "input has length $(length(u)), expected $(length(dest))"))
    if u isa CuArray
        dest .= Float32.(u)
    elseif eltype(u) === Float32
        copyto!(dest, u)
    else
        copyto!(dest, convert(Vector{Float32}, u))
    end
    return dest
end

"""Queue a history row. Host `hist_idx` / `tick_count` stay unchanged until `_advance_lobe_clock!`."""
function _queue_history_row!(brain::SparseBrain, record_history::Bool)
    if record_history
        brain.history[brain.hist_idx, :] .= brain.S
    end
    return nothing
end

"""Advance `hist_idx` / `tick_count` after GPU work (including any queued history write) has succeeded."""
function _advance_lobe_clock!(brain::SparseBrain, upcoming_tick::Int64, record_history::Bool)
    if record_history
        brain.hist_idx, wrapped = _advance_history_index(brain.hist_idx, brain.cfg.hist_depth)
        wrapped && (brain.hist_full = true)
    end
    brain.tick_count = upcoming_tick
    return nothing
end

# Internal implementation; public entry point is `step!`.
function _step_impl!(brain::SparseBrain, u::CuVector{Float32};
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false,
    commit_clock::Bool=true)
    _validate_step_kwargs!(brain, u; plasticity=plasticity, recurrent_eta=recurrent_eta)
    upcoming_tick = brain.tick_count + 1
    inhibition = Float32(inhibition)
    reflex_eta = Float32(reflex_eta)
    recurrent_eta = Float32(recurrent_eta)

    cfg = brain.cfg

    # ── 1. Global Inhibition ─────────────────────────────────────────────────
    brain.v_thresh_dynamic = _inhibited_threshold(inhibition;
        v_thresh=cfg.v_thresh,
        inhibition_gain=cfg.inhibition_gain,
        max_inhibition=cfg.max_inhibition)

    # ── 2. OU-SDE Membrane Dynamics (per-lobe τ_m) ──────────────────────────
    # F16×F16 SpMV via * (generic mul! on F16 CSC can hit scalar indexing)
    brain.S_f16 .= Float16.(brain.S)
    y_sp = brain.W * brain.S_f16
    brain.I_rec .= Float32.(y_sp)

    mul!(brain.I_ext, brain.W_in, u)

    # Host noise is the portable default; `use_device_noise=true` uses
    # CUDA.default_rng() (seeded with CUDA.seed!).
    _fill_noise!(brain; use_device_noise=use_device_noise)
    brain.noise .*= _ou_noise_scale(cfg)

    dV = ((cfg.v_rest .- brain.V) ./ brain.tau_m .+ brain.I_rec .+ brain.I_ext) .* cfg.dt .+ brain.noise

    active_mask = brain.refrac .<= 0
    brain.V .+= dV .* Float32.(active_mask)

    # ── 3. Spike Detection ───────────────────────────────────────────────────
    spiked = brain.V .> brain.v_thresh_dynamic
    brain.S .= Float32.(spiked)

    brain.V .= ifelse.(spiked, Float32(cfg.v_reset), brain.V)
    brain.refrac .= ifelse.(spiked, Int32(cfg.refrac_t), max.(brain.refrac .- Int32(1), Int32(0)))

    # Host reductions force a stream wait. Skip when sync=false so ensemble
    # mid-lobe loops do not reintroduce implicit barriers (bench / chain mode).
    # Apply the host fields only after the later barrier / clock commit so a
    # failed readout does not inflate `total_spikes` on a tick that did not
    # complete.
    n_spikes = 0.0f0
    if sync
        n_spikes = sum(brain.S)
    end

    # ── 4. Traces + learning ─────────────────────────────────────────────────
    decay = _trace_decay_factor(cfg.dt, cfg.tau_trace)
    brain.trace_pre .= brain.trace_pre .* decay .+ brain.S
    brain.trace_post .= brain.trace_post .* decay .+ brain.S

    if plasticity === :recurrent_stdp
        _apply_pair_stdp!(brain; eta=recurrent_eta)
    end

    if plasticity !== :none && upcoming_tick % 10 == 0
        _readout_hebbian_update!(brain.W_out, brain.output, brain.trace_pre, reflex_eta, cfg.w_max)
    end

    # ── 5. Readout ───────────────────────────────────────────────────────────
    mul!(brain.output, brain.W_out, brain.S)

    # Queue history before the optional barrier so a failed synchronize()
    # leaves `hist_idx` unchanged (the next successful tick overwrites the
    # same slot). Host clocks and spike diagnostics commit only afterward.
    if commit_clock
        _queue_history_row!(brain, record_history)
    end
    sync && CUDA.synchronize()
    if commit_clock
        if sync
            brain.total_spikes += round(Int64, n_spikes)
            brain.last_spike_rate = _spike_rate(n_spikes, cfg.N)
        end
        _advance_lobe_clock!(brain, upcoming_tick, record_history)
    end
    return nothing
end

"""
    step!(brain::SparseBrain, u; inhibition=0.0, reflex_eta=ETA,
          plasticity=:none, recurrent_eta=1f-4, sync=true,
          record_history=true, use_device_noise=false) -> Nothing

Execute one OU-SDE simulation timestep on a single lobe.

This is a `CommonSolve.step!` method, so `using DifferentialEquations, LiquidCortex`
does not produce a `step!` name collision.

# Arguments
- `brain::SparseBrain`: reservoir lobe (mutated in place)
- `u`: input current; `length(u)` must equal `brain.n_in`. `CuVector{Float32}`
  is used as-is. Any other `AbstractVector` is copied into the preallocated
  `brain.u_buf` (host `Vector{Float32}` / `CuVector{Float64}` / etc.).

# Keyword Arguments
- `inhibition`: global inhibition level (default `0.0`, clamped to
  `[0, brain.cfg.max_inhibition]`). Raises the spike threshold by
  `inhibition * brain.cfg.inhibition_gain` mV.
- `reflex_eta`: Hebbian learning rate for `W_out` (default `ETA` = $(ETA)).
- `plasticity`: `:none` (default) freezes both weight matrices. Experimental
  `:readout_only` adds `η sign(previous output) (trace_pre - mean(trace_pre))ᵀ`
  every 10 ticks, clamped to ±`cfg.w_max`. This is unsupervised.
  `:recurrent_stdp` also applies pair STDP to sparse `W` nonzeros every tick.
  With `N=1`, the centered trace is zero, so both modes only clamp `W_out`.
- `recurrent_eta`: learning rate for pair STDP (default `1f-4`; must be finite when
  `plasticity=:recurrent_stdp`). Independent of `reflex_eta` / reflex gating.
- `sync`: call `CUDA.synchronize()` at end (default `true`).
- `record_history`: write spike history row (default `true`).
- `use_device_noise`: force CUDA's device RNG (default `false`, host samples
  from `brain.cfg.rng`). `true` uses `CUDA.default_rng()`, which is seeded
  by `CUDA.seed!` — not `Random.seed!`. `BrainConfig.rng` must remain a
  host generator so topology init can run on CPU.

API misuse raises `LiquidCortexValidationError`.

# Returns
- `Nothing`: the lobe is updated in place; read the readout with [`get_output`](@ref)

# Examples
```julia
using LiquidCortex, CUDA
brain = SparseBrain(20.0; n_in=8, n_out=4)
u = zeros(Float32, 8)
step!(brain, u; inhibition=0.5f0)          # raise threshold (quieter lobe)
step!(brain, u; plasticity=:none)          # freeze all weights
y = get_output(brain)                      # Vector{Float32} of length 4
```
"""
function step!(brain::SparseBrain, u::CuVector{Float32};
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    _step_impl!(brain, u;
        inhibition=inhibition,
        reflex_eta=reflex_eta,
        plasticity=plasticity,
        recurrent_eta=recurrent_eta,
        sync=sync,
        record_history=record_history,
        use_device_noise=use_device_noise)
end

function step!(brain::SparseBrain, u::AbstractVector;
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    _upload_input!(brain.u_buf, u)
    return step!(brain, brain.u_buf;
        inhibition=inhibition,
        reflex_eta=reflex_eta,
        plasticity=plasticity,
        recurrent_eta=recurrent_eta,
        sync=sync,
        record_history=record_history,
        use_device_noise=use_device_noise)
end

"""
    get_output(brain::SparseBrain) -> Vector{Float32}

Copy the lobe readout from GPU to CPU.

# Arguments
- `brain::SparseBrain`: lobe whose `output` buffer is copied

# Returns
- `Vector{Float32}`: host copy of the `n_out`-element readout

# Examples
```julia
using LiquidCortex, CUDA
brain = SparseBrain(20.0; n_in=8, n_out=4)
step!(brain, zeros(Float32, 8); inhibition=0.2f0)
y = get_output(brain)
length(y) == 4
```
"""
function get_output(brain::SparseBrain)
    _assert_not_freed(brain)
    return Array(brain.output)
end

"""
    spikes(brain::SparseBrain) -> Vector{Float32}

Host copy of the current spike state (`0` or `1` per neuron).
"""
spikes(brain::SparseBrain) = Array(brain.S)

"""
    membrane(brain::SparseBrain) -> Vector{Float32}

Host copy of membrane potentials in mV.
"""
membrane(brain::SparseBrain) = Array(brain.V)

"""
    traces(brain::SparseBrain) -> Tuple{Vector{Float32},Vector{Float32}}

Host copies of `(trace_pre, trace_post)` eligibility traces.
"""
traces(brain::SparseBrain) = (Array(brain.trace_pre), Array(brain.trace_post))

function Base.show(io::IO, brain::SparseBrain)
    print(io, "SparseBrain(\"", brain.name, "\", τ_m=", brain.tau_m,
          " ms, n_in=", brain.n_in, ", n_out=", brain.n_out,
          ", ticks=", brain.tick_count, ", nnz=", brain.nnz, ")")
end

function Base.show(io::IO, ::MIME"text/plain", brain::SparseBrain)
    println(io, "SparseBrain \"", brain.name, "\"")
    println(io, "  τ_m: ", brain.tau_m, " ms")
    println(io, "  n_in: ", brain.n_in, ", n_out: ", brain.n_out)
    println(io, "  neurons: ", brain.cfg.N, ", recurrent nnz: ", brain.nnz)
    println(io, "  spectral radius: measured ", round(brain.spectral_radius_measured, digits=3),
            " (target ", brain.cfg.spectral_radius, ")")
    println(io, "  ticks: ", brain.tick_count,
            ", hist_full: ", brain.hist_full)
    print(io, "  last spike rate: ",
          round(brain.last_spike_rate * 100, digits=2), "%")
end

"""
    diagnostics(brain::SparseBrain) -> String

Return a one-line diagnostic string with current lobe state.

# Arguments
- `brain::SparseBrain`: lobe to summarize

# Returns
- `String`: name, tick count, cumulative spikes, last spike rate, dynamic
  threshold, and `W_out` Frobenius norm. Spike totals/rates are only
  refreshed when the last [`step!`](@ref) used `sync=true`.

# Examples
```julia
using LiquidCortex, CUDA
brain = SparseBrain(20.0; n_in=8, n_out=4, name="demo")
step!(brain, zeros(Float32, 8))
println(diagnostics(brain))
# [brain:demo] tick=1 spikes=… rate=…% V_thresh=-50.0 W_out_norm=…
```
"""
function diagnostics(brain::SparseBrain)
    return _format_diagnostics(
        brain.tick_count, brain.total_spikes, brain.last_spike_rate,
        brain.v_thresh_dynamic, norm(brain.W_out); name=brain.name)
end

# ═══════════════════════════════════════════════════════════════════════════════
# High-Frequency Covariance Computation (GPU-intensive)
# ═══════════════════════════════════════════════════════════════════════════════

"""
    compute_reservoir_covariance(brain::SparseBrain) -> Tuple{CuMatrix{Float32},Vector{Int}}

Compute a subsampled covariance matrix of reservoir spike history.
Subsamples `brain.cfg.cov_subsample` neurons (clamped to `cfg.N` at
config construction) so the full N×N matrix is never materialized.

Default `cov_subsample` is 8192 (8192² × 4 bytes ≈ 268 MB).

Uses the brain's internal rolling history buffer
(`cfg.hist_depth × cfg.N`). Neuron indices are drawn from `cfg.rng`.
Throws [`LiquidCortexValidationError`](@ref) until the circular history has
wrapped at least once (`brain.hist_full`). This is a **read-only** operation;
`compute_reservoir_covariance!` is a compatibility alias and does not mutate
`brain`.

# Arguments
- `brain::SparseBrain`: lobe with a filled history buffer

# Returns
- `(C, indices)` where `C::CuMatrix{Float32}` is `k × k`
  (`k = cfg.cov_subsample`) and `indices::Vector{Int}` are the subsampled
  neuron ids

# Examples
```julia
using LiquidCortex, CUDA, Random
cfg = BrainConfig(N=256, hist_depth=16, rng=Random.Xoshiro(1))
brain = SparseBrain(20.0; cfg=cfg, n_in=8, n_out=4)
u = zeros(Float32, 8)
for _ in 1:16
    step!(brain, u; inhibition=0.1f0)
end
C, indices = compute_reservoir_covariance(brain)  # cov_subsample clamped to N
size(C) == (256, 256)
```
"""
function compute_reservoir_covariance(brain::SparseBrain)
    cfg = brain.cfg
    brain.hist_full || throw(LiquidCortexValidationError(
        "compute_reservoir_covariance needs a full rolling history " *
        "($(cfg.hist_depth) ticks with record_history=true); " *
        "got tick_count=$(brain.tick_count), hist_full=false"))
    # Subsample (clamped so N < cov_subsample does not BoundsError).
    indices = _cov_subsample_indices(cfg.N, cfg.cov_subsample, cfg.rng)
    X = brain.history[:, indices]  # hist_depth × k on GPU

    # Covariance via CUBLAS SYRK: C = (1/(T-1)) * Xᵀ * X
    C = _spike_history_covariance(X, cfg.hist_depth)

    CUDA.synchronize()
    return (C, indices)
end

const compute_reservoir_covariance! = compute_reservoir_covariance

# ═══════════════════════════════════════════════════════════════════════════════
# EnsembleBrain: 4-Lobe Parallel Architecture
# ═══════════════════════════════════════════════════════════════════════════════

"""
    EnsembleBrain

Parallel [`SparseBrain`](@ref) lobes with distinct membrane time constants,
combined by a weighted sum of their readouts.

Default construction uses four lobes:

| Lobe        | `τ_m` | Default weight | Role                    |
|-------------|-------|----------------|-------------------------|
| Fast        | 10 ms | 0.4            | micro-structure         |
| Medium      | 25 ms | 0.3            | short-term patterns     |
| Slow        | 50 ms | 0.2            | multi-period swings     |
| Integrator  | 100 ms| 0.1            | trend following         |

Pass `taus` / `weights` / `names` to change the lobe count. Aggregation:
`agg_output = Σᵢ weights[i] * lobes[i].output`. Default weights are
`LOBE_WEIGHTS = Float32[0.4, 0.3, 0.2, 0.1]` (copied into `weights`).

# Fields
- `lobes::Vector{SparseBrain}`: lobes in constructor order
- `lobe_names::Vector{String}`: display names (default Fast → Integrator)
- `agg_output::CuVector{Float32}`: weighted-sum readout (`n_out`)
- `weights::Vector{Float32}`: per-lobe aggregation weights (sum to 1.0)
- `desynchronized::Bool`: `true` after a failed [`ensemble_step!`](@ref);
  further steps and reads raise [`EnsembleDesynchronizedError`](@ref)

Reuse an ensemble across trials with [`reset!`](@ref); release device memory
with [`free!`](@ref). Do not rely on GC after `ensemble_step!(; sync=false)`.

# Examples
```julia
using LiquidCortex, CUDA
ensemble = EnsembleBrain(; n_in=8, n_out=4)
u = CUDA.zeros(Float32, 8)
ensemble_step!(ensemble, u; inhibition=0.3f0)
y = get_ensemble_output(ensemble)
```
"""
mutable struct EnsembleBrain
    lobes::Vector{SparseBrain}
    lobe_names::Vector{String}
    agg_output::CuVector{Float32}   # Aggregated readout
    weights::Vector{Float32}        # Per-lobe aggregation weights
    desynchronized::Bool            # Failed step: do not mix mixed-time readouts
end

"""
    EnsembleDesynchronizedError <: Exception

Lobe `tick_count`s disagree, or a prior [`ensemble_step!`](@ref) failed after
partially mutating the ensemble, so aggregated output would mix simulated times.

Raised by [`ensemble_step!`](@ref) and [`get_ensemble_output`](@ref).
GPU neuron state is not rolled back; the ensemble is unusable until discarded.

# Classification

This is a **caller-handled** exception: callers are expected to catch it (e.g.
with `@test_throws` in tests, or a `try/catch` in application code). It does
**not** indicate an internal library fault. Any telemetry or error-capture
layer wrapping `ensemble_step!` should exclude this type (alongside
`LiquidCortexValidationError`) from automatic capture.

Note: checking `eb.desynchronized` alone is not a sufficient pre-call guard.
The exception is raised on two distinct paths — a poisoned ensemble
(`desynchronized == true`) *and* a clock mismatch between lobes
(`desynchronized` may still be `false`). Callers wishing to avoid the throw
must check both conditions: `eb.desynchronized` and that all lobe
`tick_count`s agree. The simplest and most reliable approach is to catch the
exported exception directly.
"""
struct EnsembleDesynchronizedError <: Exception
    msg::String
end
Base.showerror(io::IO, e::EnsembleDesynchronizedError) =
    print(io, "EnsembleDesynchronizedError: ", e.msg)

function _ensemble_tick_mismatch(ticks::AbstractVector{<:Integer})
    isempty(ticks) && return nothing
    t0 = Int64(first(ticks))
    for i in eachindex(ticks)
        ti = Int64(ticks[i])
        ti == t0 && continue
        return (t0, Int(i), ti)
    end
    return nothing
end

function _assert_ticks_synchronized(ticks::AbstractVector{<:Integer})
    mismatch = _ensemble_tick_mismatch(ticks)
    mismatch === nothing && return nothing
    t0, i, ti = mismatch
    throw(EnsembleDesynchronizedError(
        "ensemble lobes desynchronized: lobe 1 tick=$(t0), lobe $i tick=$(ti)"))
end

function _assert_ensemble_clocks(ticks::AbstractVector{<:Integer}; desynchronized::Bool=false)
    if desynchronized
        throw(EnsembleDesynchronizedError(
            "ensemble is unusable after a failed step; lobe state may mix simulated times"))
    end
    _assert_ticks_synchronized(ticks)
    return nothing
end

function _assert_ensemble_synchronized!(eb::EnsembleBrain)
    ticks = Vector{Int64}(undef, length(eb.lobes))
    @inbounds for i in eachindex(eb.lobes)
        ticks[i] = eb.lobes[i].tick_count
    end
    _assert_ensemble_clocks(ticks; desynchronized=eb.desynchronized)
    return nothing
end

function _poison_ensemble!(eb::EnsembleBrain, prev_agg)
    eb.desynchronized = true
    try
        copyto!(eb.agg_output, prev_agg)
    catch
        # Best-effort: keep the poison flag even if restore fails.
    end
    return nothing
end

function _commit_ensemble_aggregate!(eb::EnsembleBrain)
    prev = copy(eb.agg_output)
    try
        _weighted_sum!(eb.agg_output, eb.weights, (lobe.output for lobe in eb.lobes))
    catch
        copyto!(eb.agg_output, prev)
        rethrow()
    end
    return nothing
end

function Base.show(io::IO, eb::EnsembleBrain)
    n_in = isempty(eb.lobes) ? 0 : eb.lobes[1].n_in
    n_out = length(eb.agg_output)
    print(io, "EnsembleBrain(n_in=", n_in, ", n_out=", n_out,
          ", lobes=", length(eb.lobes), ")")
end

function Base.show(io::IO, ::MIME"text/plain", eb::EnsembleBrain)
    n_in = isempty(eb.lobes) ? 0 : eb.lobes[1].n_in
    println(io, "EnsembleBrain")
    println(io, "  lobes: ", length(eb.lobes), " (", join(eb.lobe_names, ", "), ")")
    println(io, "  n_in: ", n_in, ", n_out: ", length(eb.agg_output))
    print(io, "  weights: ", eb.weights)
end

"""
    EnsembleBrain(; n_in=14, n_out=16, cfg=BrainConfig(),
                  taus=LOBE_TAUS, weights=LOBE_WEIGHTS, names=nothing) -> EnsembleBrain

Initialize parallel lobes sharing `n_in` / `n_out` / `cfg`.

Default: 4 lobes × 65,536 neurons = 262,144 total neurons on GPU,
`τ_m ∈ {10, 25, 50, 100}` ms, weights `[0.4, 0.3, 0.2, 0.1]`.
Requires ≥14 GB VRAM at those defaults. Smaller `cfg.N` is the
supported way to prototype.

# Keyword Arguments
- `n_in::Int=14`: input dimension shared by every lobe (must be positive)
- `n_out::Int=16`: readout dimension shared by every lobe (must be positive)
- `cfg::BrainConfig=BrainConfig()`: shared reservoir hyperparameters / RNG
  stream (lobes draw topology sequentially from `cfg.rng`)
- `taus`: membrane time constants (ms); length sets the lobe count
- `weights`: per-lobe aggregation weights (same length as `taus`)
- `names`: optional display names (same length as `taus`); defaults to
  `LOBE_NAMES` when the count matches, otherwise `"Lobe1"`, `"Lobe2"`, …

# Returns
- `EnsembleBrain`: initialized lobes plus an aggregated readout buffer

# Examples
```julia
using LiquidCortex, CUDA, Random
ensemble = EnsembleBrain()                    # defaults: n_in=14, n_out=16
ensemble = EnsembleBrain(; n_in=8, n_out=4)
small = EnsembleBrain(; n_in=4, n_out=2,
    cfg=BrainConfig(N=128, hist_depth=8, rng=Random.Xoshiro(1)),
    taus=Float32[10, 50], weights=Float32[0.6, 0.4])
u = CUDA.zeros(Float32, 8)
ensemble_step!(ensemble, u; inhibition=0.3f0)
y = get_ensemble_output(ensemble)             # Vector{Float32} of length 4
```
"""
function _validate_ensemble_spec(taus, weights, names)
    n_lobes = length(taus)
    n_lobes > 0 || throw(ArgumentError("taus must be non-empty"))
    length(weights) == n_lobes || throw(ArgumentError(
        "weights has length $(length(weights)), expected $n_lobes to match taus"))
    tau32 = Vector{Float32}(undef, n_lobes)
    for i in 1:n_lobes
        t = Float32(taus[i])
        (isfinite(t) && t > 0) || throw(ArgumentError(
            "taus[$i] must be positive and finite, got $(taus[i])"))
        tau32[i] = t
    end
    for (i, wt) in enumerate(weights)
        isfinite(Float32(wt)) || throw(ArgumentError(
            "weights[$i] must be finite, got $wt"))
    end
    if names !== nothing
        length(names) == n_lobes || throw(ArgumentError(
            "names has length $(length(names)), expected $n_lobes to match taus"))
    end
    return n_lobes, tau32
end

function _ensemble_lobe_names(n_lobes::Int, names)
    if names === nothing
        return n_lobes == length(LOBE_NAMES) ? copy(LOBE_NAMES) :
            ["Lobe$i" for i in 1:n_lobes]
    end
    return String[string(n) for n in names]
end

function EnsembleBrain(; n_in::Int=14, n_out::Int=16,
    cfg::BrainConfig=BrainConfig(),
    taus::AbstractVector{<:Real}=LOBE_TAUS,
    weights::AbstractVector{<:Real}=LOBE_WEIGHTS,
    names::Union{Nothing,AbstractVector}=nothing)
    _validate_lobe_dims(n_in, n_out)
    n_lobes, tau32 = _validate_ensemble_spec(taus, weights, names)
    lobe_names = _ensemble_lobe_names(n_lobes, names)
    w = Float32[Float32(x) for x in weights]
    for t in tau32
        _validate_euler_leak(cfg.dt, t)
    end
    _require_cuda("EnsembleBrain"; min_vram_gb=cfg.N == N ? 14 : nothing)
    @debug "[ensemble] Initializing $(n_lobes) lobes × $(cfg.N) = $(n_lobes * cfg.N) neurons"

    lobes = SparseBrain[]
    for i in 1:n_lobes
        @debug "[ensemble] Lobe $i/$(n_lobes): $(lobe_names[i]) (τ_m=$(tau32[i])ms)"
        push!(lobes, SparseBrain(tau32[i]; cfg=cfg, n_in=n_in, n_out=n_out, name=lobe_names[i]))
    end

    agg_output = CUDA.zeros(Float32, n_out)

    CUDA.synchronize()
    # CUDA.jl 6+: free_memory() replaces available_memory()
    free_mem = CUDA.free_memory() / 1e9
    total_mem = CUDA.total_memory() / 1e9
    used = total_mem - free_mem
    @debug @sprintf("[ensemble] ✓ All %d lobes online — %d total neurons", n_lobes, n_lobes * cfg.N)
    @debug @sprintf("[ensemble] VRAM: %.2f / %.2f GB (%.0f%% used)", used, total_mem, used / total_mem * 100)

    EnsembleBrain(lobes, lobe_names, agg_output, w, false)
end

# Internal implementation; public entry point is `ensemble_step!`.
function _ensemble_step_impl!(eb::EnsembleBrain, u::CuVector{Float32};
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    reflex_signal::Real=0.0f0,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    inhibition = Float32(inhibition)
    reflex_eta = Float32(reflex_eta)
    reflex_signal = Float32(reflex_signal)
    # Reflex gating boosts the fastest (min-τ) lobe's *readout* Hebbian only.
    # Recurrent pair-STDP always uses the caller's `recurrent_eta` (independent).
    reflex_fast = _reflex_fast_eta(reflex_eta, reflex_signal)

    # Validate once before any STDP edge prewarm (avoids large allocs on bad kwargs).
    isempty(eb.lobes) || _validate_step_kwargs!(eb.lobes[1], u;
        plasticity=plasticity, recurrent_eta=recurrent_eta)
    _assert_ensemble_synchronized!(eb)

    prev_agg = copy(eb.agg_output)
    try
        # Validate weights length inside the try block so a mismatch poisons the
        # ensemble (desynchronized=true) via the catch below, matching the contract
        # that any failed ensemble_step! leaves the ensemble unusable.
        length(eb.weights) == length(eb.lobes) || throw(LiquidCortexValidationError(
            "weights length $(length(eb.weights)) does not match lobe count $(length(eb.lobes))"))

        # Prewarm STDP edge lists before the async lobe loop so the first
        # :recurrent_stdp ensemble step does not host-sync mid-loop per lobe.
        if plasticity === :recurrent_stdp && Float32(recurrent_eta) != 0.0f0
            for lobe in eb.lobes
                _ensure_edge_indices!(lobe)
            end
        end

        # Step all lobes without committing clocks, history, or mid-lobe sync.
        # Clocks and history advance together after aggregate + optional device
        # barrier so a later CUDA.synchronize() failure cannot look like a
        # completed tick or leave a ghost history row.
        fast_idx = _fast_lobe_index([lobe.tau_m for lobe in eb.lobes])
        for (i, lobe) in enumerate(eb.lobes)
            eta_lobe = _lobe_reflex_eta(i, reflex_eta, reflex_fast, fast_idx)
            _step_impl!(lobe, u;
                inhibition=inhibition,
                reflex_eta=eta_lobe,
                plasticity=plasticity,
                recurrent_eta=recurrent_eta,
                sync=false,
                record_history=record_history,
                use_device_noise=use_device_noise,
                commit_clock=false)
        end

        # Aggregate readouts: weighted sum across lobes. Restore the previous
        # complete vector if this loop throws, so get_ensemble_output is never
        # a partial sum.
        _commit_ensemble_aggregate!(eb)

        # Queue history, then optional barrier, then host clocks / spike
        # fields. A failed synchronize() leaves hist_idx unchanged.
        for lobe in eb.lobes
            _queue_history_row!(lobe, record_history)
        end
        if sync
            n_spikes = [sum(lobe.S) for lobe in eb.lobes]
            CUDA.synchronize()
            for (i, lobe) in enumerate(eb.lobes)
                lobe.total_spikes += round(Int64, n_spikes[i])
                lobe.last_spike_rate = _spike_rate(n_spikes[i], lobe.cfg.N)
            end
        end

        for lobe in eb.lobes
            _advance_lobe_clock!(lobe, lobe.tick_count + 1, record_history)
        end
    catch
        _poison_ensemble!(eb, prev_agg)
        rethrow()
    end
    return nothing
end

"""
    ensemble_step!(eb, u; inhibition=0.0, reflex_eta=ETA, reflex_signal=0.0,
                   plasticity=:none, recurrent_eta=1f-4, sync=true,
                   record_history=true, use_device_noise=false) -> Nothing

Step all lobes independently on the same input, then aggregate readouts
with `eb.weights`.

# Arguments
- `eb::EnsembleBrain`: ensemble (mutated in place)
- `u::CuVector{Float32}`: input shared by every lobe; `length(u)` must
  equal each lobe's `n_in`. Other `AbstractVector`s are uploaded into lobe 1's
  `u_buf`.

# Keyword Arguments
- `inhibition`, `reflex_eta`, `plasticity`, `recurrent_eta`, `sync`,
  `record_history`, `use_device_noise`: forwarded to each lobe's `step!`.
- `reflex_signal`: when `|reflex_signal| > 0.1`, the minimum-τ lobe (earliest
  index on a tie) gets a 5× **readout** learning-rate boost (`reflex_eta` only).
  This only affects every tenth tick with `:readout_only` or `:recurrent_stdp`.
  Does not scale `recurrent_eta` / pair STDP. Default taus put that lobe first
  (`τ_m=10`).

Mid-lobe `CUDA.synchronize()` is suppressed; one sync runs after aggregation
when `sync=true`. Spike-rate host reductions also run only when `sync=true`.

If lobe `tick_count`s disagree, or a prior ensemble step failed partway,
raises [`EnsembleDesynchronizedError`](@ref) before any lobe is stepped.
A throw after that check poisons the ensemble (`desynchronized=true`) so
a later read cannot mix simulated times or return a stale aggregate.

# Returns
- `Nothing`: read the aggregated readout with [`get_ensemble_output`](@ref)

# Examples
```julia
using LiquidCortex, CUDA
ensemble = EnsembleBrain(; n_in=8, n_out=4)
u = CUDA.zeros(Float32, 8)
for _ in 1:9
    ensemble_step!(ensemble, u; inhibition=0.3f0)
end
# Tick 10: boost the minimum-τ lobe's readout learning rate.
ensemble_step!(ensemble, u; inhibition=0.1f0, reflex_signal=0.5f0,
               plasticity=:readout_only)
y = get_ensemble_output(ensemble)
```
"""
function ensemble_step!(eb::EnsembleBrain, u::CuVector{Float32};
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    reflex_signal::Real=0.0f0,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    _ensemble_step_impl!(eb, u;
        inhibition=inhibition,
        reflex_eta=reflex_eta,
        reflex_signal=reflex_signal,
        plasticity=plasticity,
        recurrent_eta=recurrent_eta,
        sync=sync,
        record_history=record_history,
        use_device_noise=use_device_noise)
end

function ensemble_step!(eb::EnsembleBrain, u::AbstractVector;
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    reflex_signal::Real=0.0f0,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    isempty(eb.lobes) && throw(LiquidCortexValidationError("EnsembleBrain has no lobes"))
    buf = eb.lobes[1].u_buf
    _upload_input!(buf, u)
    return ensemble_step!(eb, buf;
        inhibition=inhibition,
        reflex_eta=reflex_eta,
        reflex_signal=reflex_signal,
        plasticity=plasticity,
        recurrent_eta=recurrent_eta,
        sync=sync,
        record_history=record_history,
        use_device_noise=use_device_noise)
end

"""
    get_ensemble_output(eb::EnsembleBrain) -> Vector{Float32}

Copy the weighted-sum ensemble readout from GPU to CPU.

Raises [`EnsembleDesynchronizedError`](@ref) if lobe clocks disagree or a
prior ensemble step failed, so a caller cannot silently read a mix of
simulated times.

# Arguments
- `eb::EnsembleBrain`: ensemble whose `agg_output` is copied

# Returns
- `Vector{Float32}`: host copy of the `n_out`-element aggregated readout

# Examples
```julia
using LiquidCortex, CUDA
ensemble = EnsembleBrain(; n_in=8, n_out=4)
ensemble_step!(ensemble, CUDA.zeros(Float32, 8); inhibition=0.3f0)
y = get_ensemble_output(ensemble)
length(y) == 4
```
"""
function get_ensemble_output(eb::EnsembleBrain)
    _assert_ensemble_synchronized!(eb)
    return Array(eb.agg_output)
end

# Host-only desync predicate. Lives above `ensemble_diagnostics` so the
# public docstring attaches to the exported function, not this helper.
function _ensemble_diag_desync(desynchronized::Bool, ticks::AbstractVector{<:Integer})
    return desynchronized || _ensemble_tick_mismatch(ticks) !== nothing
end

# `%g` keeps integer taus as `10` and fractional ones as `12.5` without
# `Int(tau_m)`, which throws `InexactError` for non-integer membrane constants.
function _ensemble_diag_line(name::AbstractString, tau_m::Real, tick_count::Integer,
                             last_spike_rate::Real, w_out_norm::Real)
    rate_pct = round(last_spike_rate * 100, digits=2)
    w_norm = round(Float64(w_out_norm), digits=4)
    return _format_lobe_diagnostics(name, tau_m, tick_count, rate_pct, w_norm)
end

"""
    ensemble_diagnostics(eb::EnsembleBrain) -> String

One-line-per-lobe diagnostic summary, joined with ` | `.

# Arguments
- `eb::EnsembleBrain`: ensemble to summarize

# Returns
- `String`: for each lobe, name, `τ_m`, tick, spike rate, and `W_out` norm.
  Prefixed with `[DESYNC] ` when lobe clocks disagree or the ensemble was
  poisoned by a failed step; that path is host-only (`W=n/a`) so a sticky
  device error cannot hide the prefix. Example shape:
  `[Fast:τ=10] tick=1 rate=1.23% W=0.4567 | [Medium:τ=25] …`

# Examples
```julia
using LiquidCortex, CUDA
ensemble = EnsembleBrain(; n_in=8, n_out=4)
ensemble_step!(ensemble, CUDA.zeros(Float32, 8))
println(ensemble_diagnostics(ensemble))
# [Fast:τ=10] tick=1 rate=…% W=… | [Medium:τ=25] tick=1 rate=…% W=… | …
```
"""
function ensemble_diagnostics(eb::EnsembleBrain)
    ticks = Vector{Int64}(undef, length(eb.lobes))
    @inbounds for i in eachindex(eb.lobes)
        ticks[i] = eb.lobes[i].tick_count
    end
    # Poison / clock mismatch is host-only. Skip `norm(W_out)` so a sticky
    # CUDA fault that poisoned the ensemble cannot hide the `[DESYNC]` line.
    desync = _ensemble_diag_desync(eb.desynchronized, ticks)
    lines = String[]
    for (i, lobe) in enumerate(eb.lobes)
        rate_pct = round(lobe.last_spike_rate * 100, digits=2)
        if desync
            push!(lines, _format_lobe_diagnostics(
                eb.lobe_names[i], lobe.tau_m, lobe.tick_count, rate_pct))
        else
            w_norm = round(Float64(norm(lobe.W_out)), digits=4)
            push!(lines, _format_lobe_diagnostics(
                eb.lobe_names[i], lobe.tau_m, lobe.tick_count, rate_pct, w_norm))
        end
    end
    prefix = desync ? "[DESYNC] " : ""
    return prefix * join(lines, " | ")
end

# ── step! for EnsembleBrain ──

"""
    step!(eb::EnsembleBrain, u; inhibition=0.0, reflex_eta=ETA, reflex_signal=0.0,
          plasticity=:none, recurrent_eta=1f-4, sync=true,
          record_history=true, use_device_noise=false) -> Nothing

Forwards to [`ensemble_step!`](@ref). Same arguments, keywords, and
aggregation weights as that method.

# Arguments
- `eb::EnsembleBrain`: ensemble (mutated in place)
- `u::CuVector{Float32}`: input shared by every lobe

# Keyword Arguments
- `reflex_signal` (default `0`): min-τ lobe readout-learning boost when
  `|reflex_signal| > 0.1` on every tenth tick with readout learning enabled.
- `inhibition`, `reflex_eta`, `plasticity`, `recurrent_eta`, `sync`,
  `record_history`, `use_device_noise`: forwarded unchanged

# Returns
- `Nothing`: read the aggregated readout with [`get_ensemble_output`](@ref)

# Examples
```julia
using LiquidCortex, CUDA
ensemble = EnsembleBrain(; n_in=8, n_out=4)
step!(ensemble, CUDA.zeros(Float32, 8); inhibition=0.3f0, reflex_signal=0.0)
```
"""
function step!(eb::EnsembleBrain, u::CuVector{Float32};
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    reflex_signal::Real=0.0f0,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    ensemble_step!(eb, u;
        inhibition=inhibition,
        reflex_eta=reflex_eta,
        reflex_signal=reflex_signal,
        plasticity=plasticity,
        recurrent_eta=recurrent_eta,
        sync=sync,
        record_history=record_history,
        use_device_noise=use_device_noise)
    return nothing
end

function step!(eb::EnsembleBrain, u::AbstractVector;
    inhibition::Real=0.0f0,
    reflex_eta::Real=ETA,
    reflex_signal::Real=0.0f0,
    plasticity::Symbol=:none,
    recurrent_eta::Real=1.0f-4,
    sync::Bool=true,
    record_history::Bool=true,
    use_device_noise::Bool=false)
    ensemble_step!(eb, u;
        inhibition=inhibition,
        reflex_eta=reflex_eta,
        reflex_signal=reflex_signal,
        plasticity=plasticity,
        recurrent_eta=recurrent_eta,
        sync=sync,
        record_history=record_history,
        use_device_noise=use_device_noise)
    return nothing
end


![LiquidCortex](docs/logo.png)

# LiquidCortex.jl

Experimental GPU-accelerated sparse liquid state machine (LSM) for neuromorphic research

[![Julia](https://img.shields.io/badge/language-Julia-9558B2)](https://julialang.org)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue)](LICENSE)
[![Coverage](https://codecov.io/gh/rmems/LiquidCortex.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/rmems/LiquidCortex.jl)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://rmems.github.io/LiquidCortex.jl/dev/)

---

An **experimental** CUDA-accelerated sparse Liquid State Machine (LSM) with
OU-SDE membrane dynamics, a multi-lobe ensemble architecture, cuSPARSE mat-vec,
opt-in recurrent pair-STDP, and spike-history covariance analysis. The API and
defaults may change under 0.x; treat results as research, not production
guarantees.

## Where LiquidCortex Fits

LiquidCortex is the large-GPU **research teacher** in a three-stage path:

1. **Research** — explore reservoir dynamics, timescales and readouts on a big GPU
   reservoir (this repository), e.g. the
   [Machine Interoception Benchmark](docs/machine-interoception.md).
2. **Distillation** — keep only the behavior that earns its cost and distill it, see
   [SynapticDistill.jl](https://github.com/rmems/SynapticDistill.jl).
3. **Small SNN** — deploy the distilled student as a compact spiking network, see
   [Spikenaut-SNN](https://github.com/rmems/Spikenaut-SNN).

The package itself stays application-neutral: it steps any time series you feed it.

## Features

- `SparseBrain` — configurable reservoir via `BrainConfig`: N neurons, connectivity, spectral radius, Float16 sparse weights on GPU
- Recurrent weights are rescaled to a *measured* spectral radius (Krylov estimate, `estimate_spectral_radius`); the achieved value is stored in `brain.spectral_radius_measured`. Note that ρ(W) < 1 is a necessary, not sufficient, condition for the echo state property of a linear reservoir, and for this spiking LSM it is a linearisation statistic — tune it empirically (kernel quality / memory capacity), do not read it as a guarantee of fading memory.
- Configurable input/output dimensions (`n_in`, `n_out`) and an explicit `rng` for reproducible topology / noise
- OU-SDE dynamics: `dV = ((V_rest - V)/τ + I_rec + I_ext)dt + σ dW`
- cuSPARSE Float16 sparse mat-vec on GPU (fits 65k neurons in 16 GB VRAM)
- Opt-in recurrent pair-STDP (`plasticity=:recurrent_stdp`) with eligibility traces; the default `:none` freezes both recurrent and readout weights
- Configurable rolling spike history buffer (circular, on-GPU; default 1000 ticks) feeding read-only covariance analysis (`compute_reservoir_covariance`)
- `EnsembleBrain` — multi-lobe: multiple reservoirs with different time constants (`taus` / `weights`)
- Generic inhibition interface — caller provides a stress signal

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/rmems/LiquidCortex.jl")
```

## Quick Start

```julia
using LiquidCortex, CUDA, Random

# Create a 65,536-neuron sparse LSM lobe
# tau_m accepts Float64 / Int: SparseBrain(20.0) and SparseBrain(20) both work
brain = SparseBrain(20.0)  # τ_m = 20ms, default n_in=14, n_out=16

# Or with custom dimensions:
#   brain = SparseBrain(20.0; n_in=8, n_out=4)

# Or a small, seeded reservoir for sweeps / tests:
#   cfg = BrainConfig(N=256, spectral_radius=0.8f0, rng=Random.Xoshiro(42))
#   brain = SparseBrain(20.0f0; cfg=cfg, n_in=8, n_out=4)

# Or create the full 4-lobe ensemble (262,144 neurons)
ensemble = EnsembleBrain()

# Step with a host or device vector — length(u) must equal brain.n_in
u = zeros(Float32, 14)
step!(brain, u; inhibition=0.3f0)

# Read the output
output = get_output(brain)
```

`using LiquidCortex` succeeds on CPU-only machines. Constructing `SparseBrain`
or `EnsembleBrain`, or calling `run_lsm_step`, fails immediately with a CUDA /
VRAM message (no ~40 s host COO draw). Default `N=65_536` asks for ≥14 GB VRAM;
smaller reservoirs pass `BrainConfig(N=...)`. The 2,048-neuron reference LSM
remains the dense small-scale path.

## Public API

| Type / Function | Description |
|-----------------|-------------|
| `BrainConfig(; N, conn_prob, spectral_radius, rng, ...)` | Reservoir hyperparameters (defaults match module constants) |
| `SparseBrain(tau_m; cfg, n_in, n_out, name)` | Sparse reservoir lobe (`tau_m::Real`, default `N=65_536`) |
| `EnsembleBrain(; n_in, n_out, cfg, taus, weights)` | Multi-lobe ensemble (default 4 × 65,536) |
| `step!(brain, u; inhibition, reflex_eta, ...)` | One timestep (`CommonSolve.step!`; host vector or `CuVector`) |
| `ensemble_step!(eb, u; inhibition, reflex_eta, reflex_signal, ...)` | Step all lobes and aggregate |
| `get_output(brain)` | Copy readout from GPU to CPU |
| `get_ensemble_output(eb)` | Copy aggregated readout |
| `spikes(brain)` / `membrane(brain)` / `traces(brain)` | Host copies of spike state, `V`, eligibility traces |
| `compute_reservoir_covariance(brain)` | Subsampled covariance (throws until history is full; `!` is a read-only alias) |
| `compute_reservoir_covariance!(brain)` | Compute subsampled covariance matrix |
| `diagnostics(brain)` | Return diagnostic string |
| `ensemble_diagnostics(eb)` | Per-lobe diagnostic summary |
| `ReferenceLSM(; n_in, n_out, N, rng, gpu)` | Isolated dense reference reservoir (default `N=2048`) |
| `run_lsm_step!(lsm, u, inhibit)` | Step a `ReferenceLSM` (host `Vector{Float32}`) |
| `run_lsm_step(u, inhibit)` | Step the process-wide default reference LSM (host `Vector{Float32}`) |
| `LiquidCortexValidationError` | Thrown on API misuse (`step!` kwargs / input size) |
| `ETA` / `MAX_INHIBITION` | Default `reflex_eta` (`0.001`) and inhibition clamp (`3`) |
| `reset!(brain)` / `reset!(eb)` | Rewind neuron state; keep weights for another trial |
| `free!(brain)` / `free!(eb)` | Release GPU buffers into the CUDA.jl pool |
| `EnsembleDesynchronizedError` | Raised when lobe clocks disagree or a prior ensemble step failed |

## Experimental step API

LiquidCortex is an experimental Julia package. Defaults are intentional:

| Keyword | Default / values | Meaning |
|---------|------------------|---------|
| `plasticity` | **default** `:none` | Preserve recurrent `W` and Xavier-initialized `W_out` |
| | opt-in `:readout_only` | Experimental signed Hebbian update every 10 ticks |
| | opt-in `:recurrent_stdp` | Same readout update plus recurrent pair STDP every tick |
| `recurrent_eta` | default `1f-4` | Learning rate for `:recurrent_stdp` |
| `sync` | default `true` | `CUDA.synchronize()` at end of step; host spike diagnostics only when true |
| `record_history` | default `true` | Write spike history; if false, covariance helpers may see stale/incomplete history |
| `use_device_noise` | default `false` | Host Gaussian noise from `brain.cfg.rng`; `true` uses CUDA's device RNG (`CUDA.seed!`, not `Random.seed!`) with a one-shot host fallback if the device generator fails |

Recurrent reservoir weights are **not** trained under the default path.
Requires **CUDA.jl 6.x**. Local verification and CI workflows use **Julia 1.13**.

## OU-SDE Membrane Dynamics

```
dV = ((V_rest - V)/τ  +  W_rec·s(t)  +  W_in·x(t)) dt  +  σ dW
```

Discretized as Euler-Maruyama. Spike when `V > θ_dynamic` (the inhibition-shifted
threshold); reset to `V_reset` = −70 mV, which is distinct from `V_rest` = −65 mV.

*Ornstein & Uhlenbeck (1930); Maass, Natschläger & Markram (2002)*

## Recurrent Pair-STDP vs. Covariance Analysis

These are two different things:

- **Recurrent pair-STDP** (`plasticity=:recurrent_stdp`, opt-in) *changes* the sparse
  recurrent weights every tick from pre/post eligibility traces: potentiation when a
  pre-trace coincides with a post spike, depression for the reverse order. Strength is set
  by `recurrent_eta`.
- **Covariance analysis** (`compute_reservoir_covariance`) is a *read-only* diagnostic. It
  computes the covariance of the rolling spike history on a subsample
  (`BrainConfig.cov_subsample`, default 8192, clamped to `N`) and never updates any weight.

Both experimental modes update each readout row by
`reflex_eta * sign(previous_output) * (trace_pre - mean(trace_pre))`, then
clamp to ±`cfg.w_max`. Centering across neurons lets below-average traces
weaken weights for a positive output. With `N=1`, centering always gives zero,
so both experimental modes only clamp the readout weights.
This unsupervised rule can perform
worse than a frozen readout and does not fit a target. See the [seeded replay](docs/readout-replay.md).

*Bi & Poo (1998); Hebb (1949)*

## Offline supervised readout

Use the default frozen reservoir. For a small model, collect one host spike
vector per tick and fit a ridge decoder after washout. Here `inputs` is a
vector of input vectors and `target[t]` is the scalar signal to reconstruct
one tick later. Keep the last quarter for evaluation.

```julia
using LinearAlgebra
X = Matrix{Float32}(undef, brain.cfg.N, length(inputs))
for t in eachindex(inputs)
    step!(brain, inputs[t])
    X[:, t] = spikes(brain)
end
split = 3 * length(inputs) ÷ 4
train = 65:split  # discard the first 64 ticks
A = X[:, train]
w = (A * A' + 1f0I) \ (A * target[train .- 1])
prediction = X[:, split+1:end]' * w  # compare with target[split:end-1]
```

This decoder stays on the host and leaves `brain.W_out` unchanged. The
dense solve uses quadratic memory in neuron count. Subsample neurons or
use a smaller reservoir before forming the Gram matrix.


## Machine Interoception Benchmark

[`examples/interoception`](examples/interoception) is a deterministic replay benchmark that
compares readout-only LiquidCortex against persistence, linear and MLP baselines on held-out
telemetry sessions (design note: [docs/machine-interoception.md](docs/machine-interoception.md)).
It lives outside the core package; the bundled fixture is synthetic.

## Provenance

Extracted from [Eagle-Lander](https://github.com/rmems/Eagle-Lander), a private
neuromorphic GPU supervisor. The LSM core has been fully decoupled from
domain-specific logic so it works with any time-series application.

## License

Licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.

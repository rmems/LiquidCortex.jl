# AGENTS.md

## Project Overview

LiquidCortex.jl — GPU-accelerated sparse Liquid State Machine (LSM) for neuromorphic computing.
Julia package with CUDA acceleration, cuSPARSE Float16, STDP covariance learning.

## Setup Commands

- Install: `julia --project -e 'using Pkg; Pkg.instantiate()'`
- Run tests: `julia --project -e 'using Pkg; Pkg.test()'`
- Test with coverage: `julia --project -e 'using Pkg; Pkg.test(; coverage=true)'`
- Build docs: `julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()' && julia --project=docs docs/make.jl`

## Architecture

- `src/LiquidCortex.jl` — Module definition, exports, `__init__`
- `src/sparse_brain.jl` — SparseBrain (65k neurons/lobe), EnsembleBrain (4 lobes),
  BrainConfig, `step!()`, STDP
- `src/brain_lifecycle.jl` — `reset!(; keep_weights=true)`, `free!`
- `src/reference_lsm.jl` — `ReferenceLSM` dense reservoir (default 2,048 neurons,
  seedable, isolated instances). `run_lsm_step` / `_init_ref_lsm!` still use a
  process-wide default GPU instance for compatibility.
- `test/runtests.jl` — Test suite (CPU + GPU tests gated by `_cuda_available`)
- `docs/make.jl` — Documenter.jl site (CPU-buildable; examples are not doctested)

## Code Style

- Julia standard formatting
- No domain-specific code in core (market/mining removed in PR #12)
- Generic inhibition interface: `step!(brain::SparseBrain, u::CuVector{Float32}; inhibition::Real=0.0, reflex_eta::Real=ETA)`
- Step kwargs: `plasticity=:none` (default), `:readout_only`, `:recurrent_stdp`; plus `sync`, `record_history`, `use_device_noise`, `recurrent_eta`
- Configurable dimensions: `SparseBrain(tau_m::Real; cfg::BrainConfig=BrainConfig(), n_in::Int=14, n_out::Int=16, name::AbstractString="default")` — `tau_m` is stored as `Float32`; `BrainConfig` carries `N`, connectivity, spectral radius, LIF/STDP knobs, and `rng`
- Compat: CUDA.jl `6` (latest); local TDD/verify on Julia 1.13.2

## Testing

- CPU tests always run (package load, API exports, config validation, **host-side
  reservoir kernels**: pair STDP, readout Hebbian, CSC, inhibition, aggregation)
- GPU tests gated by `LiquidCortex._cuda_available[]` (no `@test_skip` literals)
- Stochastic GPU cases seed host `Random` and `CUDA.seed!`
- CI workflows run Julia **1.13.2**. Compat declares `1.10, 1.11, 1.12`, which resolves to the range `[1.10, 2.0)` and therefore already admits 1.13 — but 1.10 and 1.11 are never built.
- **CPU smoke:** `.github/workflows/ci.yml` → `ubuntu-latest`
- **GPU tests (manual):** In Actions on upstream `main`, dispatch **GPU runner
  canary** first. After a canary job succeeds, dispatch **GPU CI (self-hosted)**
  on `main` within 30 minutes. The picker selects an idle Linux `gpu` or
  Windows `liquidcortex` runner with a fresh heartbeat. GPU CI skips if neither
  qualifies. PRs and pushes run their automatic checks on GitHub-hosted runners.
- GPU jobs use a repo-wide concurrency group so only one GPU suite runs at a time
- **Windows coverage exception:** the Windows GPU job cannot use
  `julia-actions/julia-processcoverage` — the composite action runs plain
  `julia`, which the host's Application Control policy blocks through
  pkgimages. It runs `.github/scripts/process-coverage.jl` with
  `julia --pkgimages=no` instead; keep that flag on the step. The same
  converter is smoke-tested in `ci.yml` on real `.cov` output.
- **CI script tests:** `ci.yml`'s `ci-scripts` job syntax-checks every `.sh`
  under `.github/scripts` and runs two end-to-end harnesses:
  `.github/scripts/tests/pick-gpu-runner.test.sh` (runner picker against a
  fake `gh api`: fresh/stale/cancelled canaries, busy hosts, queued-job
  races) and `.github/scripts/tests/install-juliaup.test.sh` (the juliaup
  installer under pwsh against a fake juliaup: catalog-vs-installed channel
  detection plus `add`/`default` ordering).

## PR Instructions

- Branch naming: `feature/`, `fix/`, `ci/`, `refactor/`, `docs/`
- Run tests before pushing
- All CI checks must pass (Julia 1.13.2, Codacy, CodeRabbit)
- Address all bot review threads before merge
- Pin GitHub Actions to full commit SHAs (not tags)
- Use `julia-actions/julia-processcoverage` for coverage — not Coverage.jl in Project.toml
- README must use pure markdown — no HTML elements (Codacy lints `<a>` and `<img>`)
## Cursor Cloud specific instructions

- Julia is provided via `juliaup` with default channel **1.13** (admitted by this repo's `1.10, 1.11, 1.12` compat, which spans [1.10, 2.0)). Standard setup applies: `julia --project -e 'using Pkg; Pkg.instantiate()'` then `julia --project -e 'using Pkg; Pkg.test()'`.
- The Cursor Cloud VM has **no CUDA GPU**. The test command loads CUDA artifacts and runs the CPU tests; the GPU test block is skipped (this is expected — the suite still passes). GPU paths (`step!` and cuSPARSE ops) require a real device and cannot be exercised here.
